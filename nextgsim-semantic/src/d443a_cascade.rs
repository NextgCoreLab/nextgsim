//! The models of demo D443A's cascade run (nextgsim#474). **Non-normative.**
//!
//! The UE classifies each sample with a small linear model and keeps the
//! answer when it is confident enough; otherwise it may ask the EAS that the
//! EES selected, which runs a larger model of the same family. Both are a
//! placeholder classifier over D444A's pinned synthetic task
//! ([`FeatureGenerator`]): a projection on the first `k` principal components
//! and a nearest-centroid decision written as linear logits, with a softmax at
//! temperature `T` for the confidence. Accuracies are properties of that
//! generator, not of any real workload.
//!
//! # The rule that fixes k, T and tau
//!
//! Written before any number was computed, and applied to the validation
//! samples only ([`VALIDATION_BASE`]; training is at `2^40`, and D444A and
//! D444C score `0..2000`):
//!
//! 1. The large model has [`K_LARGE`] components.
//! 2. The small model has the largest `k` of [`K_GRID`] whose accuracy is at
//!    least [`MIN_GAP`] below the large model's.
//! 3. Each model's `T` is the value of [`T_GRID`] with the lowest mean
//!    negative log-likelihood (the smaller `T` on a tie).
//! 4. `tau` is the smallest value of [`TAU_GRID`] (percent) at which the
//!    cascade is within [`MAX_LOSS`] of the large model's accuracy while it
//!    escalates at most [`MAX_ESCALATED`] of the samples.
//!
//! No `k` or no `tau` under this rule means the demo has no escalation window:
//! [`select`] then returns an error, and the rule is not changed to get one.
//!
//! The held-out samples ([`HELDOUT_BASE`]) are scored once, after that choice.
//! [`Report::accept`] is what they must show: the cascade beats the small
//! model alone, at least one sample is escalated and at least one is not, no
//! confidence is within [`MIN_MARGIN`] of `tau`, no top-two logit difference is
//! within [`MIN_MARGIN`], and `f32` and `f64` arithmetic decide alike. The
//! margins are what lets two CPU architectures give the same answers.
//!
//! # What it picked
//!
//! | | samples | small, k=3 | large, k=64 | cascade, tau 0.88 | escalated |
//! |---|---|---|---|---|---|
//! | validation | 4000 | 0.8405 | 0.9640 | 0.9543 | 0.4472 |
//! | held-out | 200 | 172 | 197 | 193 | 77 |
//!
//! The first row holds shares, the second counts. On the validation samples a
//! model with 8 components is as good as the one with 64: the large model is
//! large by definition here, not because this task needs its size.

use std::cmp::Ordering;
use std::fmt::Write as _;

use sha2::{Digest, Sha256};

use crate::rate_adapt::{
    quantise, D444aModel, EncoderId, FeatureGenerator, NearestCentroid, CLASSES, DEFAULT_SEED,
    FEATURE_DIM,
};

/// First sequence number of the validation samples.
pub const VALIDATION_BASE: u64 = 1 << 41;
/// Validation samples.
pub const VALIDATION_SAMPLES: u64 = 4000;
/// First sequence number of the held-out samples.
pub const HELDOUT_BASE: u64 = 1 << 42;
/// Held-out samples: the batch the demo runs.
pub const HELDOUT_SAMPLES: usize = 200;
/// Components of the large model.
pub const K_LARGE: usize = 64;
/// Candidate components of the small model.
pub const K_GRID: &[usize] = &[1, 2, 3, 4, 6, 8, 12, 16, 24, 32];
/// Candidate temperatures.
pub const T_GRID: &[f32] = &[0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0];
/// Candidate confidence thresholds, in percent.
pub const TAU_GRID: std::ops::RangeInclusive<u32> = 50..=99;
/// Accuracy the small model must lack against the large one.
pub const MIN_GAP: f64 = 0.10;
/// Accuracy the cascade may lose against the large model.
pub const MAX_LOSS: f64 = 0.01;
/// Largest share of escalated samples.
pub const MAX_ESCALATED: f64 = 0.6;
/// Distance every held-out confidence keeps from `tau`, and every top logit
/// from the second.
pub const MIN_MARGIN: f64 = 1e-4;

const WEIGHTS_MAGIC: &[u8; 4] = b"D44W";
const HELDOUT_MAGIC: &[u8; 4] = b"D44H";
const VERSION: u8 = 1;
/// Magic, version, a zero octet, `k` (u16) and the temperature (f32).
const WEIGHTS_HEADER: usize = 12;
/// Magic, version, three zero octets and the sample count (u32).
const HELDOUT_HEADER: usize = 12;
/// A sample's octets on the wire and in the held-out file: the scale (f32) and
/// the features (i16).
pub const SAMPLE_LEN: usize = 4 + 2 * FEATURE_DIM;
/// The largest feature magnitude a sample may state: the generator cannot make
/// a larger one. A feature is a row of an orthonormal matrix times the latent
/// `z = mu + n`, so it is at most `|mu| + |n|`. The generator's uniform draws
/// are at least `2^-53`, so its normal draws are at most `sqrt(106 ln 2)`, 8.6.
/// Hence `|n| <= sqrt(128) * 8.6 = 97` and, with means `1.6 * 0.93^k * g`,
/// `|mu| <= 1.6 * 8.6 * 2.72 = 38`: 135 in all, and 256 is the next power of
/// two. Samples come from the network, and a much larger scale overflows `f32`
/// in the models.
pub const MAX_FEATURE: f32 = 256.0;
const MAX_SCALE: f32 = MAX_FEATURE / i16::MAX as f32;

/// The committed weights of the UE's model.
pub const SMALL_WEIGHTS: &[u8] = include_bytes!("../data/d443a-cascade/small.weights");
/// Their SHA-256.
pub const SMALL_SHA256: &str = "f891bbbe25b4a76a9db0309df5aa4bcbfd6175cbb2a30ce7d55c3e6e04848eb1";
/// The committed weights of the EAS's model.
pub const LARGE_WEIGHTS: &[u8] = include_bytes!("../data/d443a-cascade/large.weights");
/// Their SHA-256.
pub const LARGE_SHA256: &str = "91c720c5d5d1bc958db8863e8e50a496dc699eaf14f21772a9d32fe8638dd5d3";
/// The committed threshold, in percent.
pub const TAU_PERCENT: u32 = 88;
/// SHA-256 of the committed held-out samples.
pub const HELDOUT_SHA256: &str = "7880beb7e8cb7520204121983886eeb3bded48650160badc2c69568a372d41fd";
/// SHA-256 of their truth list.
pub const HELDOUT_TRUTH_SHA256: &str =
    "1b989e2736edabd6e17c2149221cc98cb605637c2e3c9de41ea628176220bf98";
const HELDOUT_FILE: &[u8] = include_bytes!("../data/d443a-cascade/heldout.bin");
const HELDOUT_TRUTH: &str = include_str!("../data/d443a-cascade/heldout-truth.txt");

/// The lower-case hexadecimal SHA-256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
}

/// One sample as it crosses the wire: i16 features and their scale. Both
/// models read this form, so the UE and the EAS classify the same input.
#[derive(Debug, Clone, PartialEq)]
pub struct WireSample {
    scale: f32,
    q: Vec<i16>,
}

impl WireSample {
    /// Quantise [`FEATURE_DIM`] features. [`WireSample::from_bytes`] refuses
    /// the result if one is beyond [`MAX_FEATURE`]; none of the generator's is.
    pub fn from_features(x: &[f32]) -> Self {
        let (scale, q) = quantise(x);
        Self { scale, q }
    }

    /// The features a receiver computes with.
    pub fn features(&self) -> Vec<f32> {
        self.q.iter().map(|v| f32::from(*v) * self.scale).collect()
    }

    /// The [`SAMPLE_LEN`] octets, big-endian.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(SAMPLE_LEN);
        out.extend_from_slice(&self.scale.to_be_bytes());
        for v in &self.q {
            out.extend_from_slice(&v.to_be_bytes());
        }
        out
    }

    /// Parse [`SAMPLE_LEN`] octets. `None` for another length, or a scale that
    /// is not positive, or that states features beyond [`MAX_FEATURE`].
    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        if b.len() != SAMPLE_LEN {
            return None;
        }
        let scale = f32::from_be_bytes(b[..4].try_into().ok()?);
        // A NaN is in no range.
        if !(scale > 0.0 && scale <= MAX_SCALE) {
            return None;
        }
        let q = b[4..]
            .chunks_exact(2)
            .map(|c| i16::from_be_bytes([c[0], c[1]]))
            .collect();
        Some(Self { scale, q })
    }
}

/// What a model answers for one sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Decision {
    /// The class.
    pub label: u8,
    /// Its softmax probability.
    pub confidence: f64,
    /// The top logit minus the second.
    pub margin: f64,
}

/// A linear classifier: `z = P x - o`, `logit[c] = (C[c] . z - |C[c]|^2 / 2) / T`.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearModel {
    k: usize,
    temperature: f32,
    /// Row-major `k x FEATURE_DIM`.
    projection: Vec<f32>,
    offset: Vec<f32>,
    /// Row-major `CLASSES x k`.
    centroids: Vec<f32>,
}

impl LinearModel {
    /// Components of the projection.
    pub fn k(&self) -> usize {
        self.k
    }

    /// The softmax temperature.
    pub fn temperature(&self) -> f32 {
        self.temperature
    }

    /// The first `k` components of this model, at `temperature`.
    fn truncated(&self, k: usize, temperature: f32) -> Self {
        Self {
            k,
            temperature,
            projection: self.projection[..k * FEATURE_DIM].to_vec(),
            offset: self.offset[..k].to_vec(),
            centroids: self
                .centroids
                .chunks_exact(self.k)
                .flat_map(|c| c[..k].iter().copied())
                .collect(),
        }
    }

    fn values(&self) -> impl Iterator<Item = f32> + '_ {
        self.projection
            .iter()
            .chain(&self.offset)
            .chain(&self.centroids)
            .copied()
    }

    /// The weights file: a header, then every value as a big-endian `f32`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(WEIGHTS_MAGIC);
        out.extend_from_slice(&[VERSION, 0]);
        out.extend_from_slice(&(self.k as u16).to_be_bytes());
        out.extend_from_slice(&self.temperature.to_be_bytes());
        for v in self.values() {
            out.extend_from_slice(&v.to_be_bytes());
        }
        out
    }

    /// Load a weights file whose SHA-256 must be `sha256` (hexadecimal, any
    /// case).
    ///
    /// # Errors
    /// The hash differs, or the file is not a well-formed model. Nothing falls
    /// back to other weights.
    pub fn load(bytes: &[u8], sha256: &str) -> Result<Self, String> {
        let got = sha256_hex(bytes);
        if !got.eq_ignore_ascii_case(sha256) {
            return Err(format!("sha256 {got}, expected {sha256:?}"));
        }
        Self::parse(bytes)
    }

    fn parse(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < WEIGHTS_HEADER || &bytes[..4] != WEIGHTS_MAGIC {
            return Err("not a cascade weights file".into());
        }
        if bytes[4] != VERSION || bytes[5] != 0 {
            return Err(format!("unsupported version {}", bytes[4]));
        }
        let k = usize::from(u16::from_be_bytes([bytes[6], bytes[7]]));
        if !(1..=FEATURE_DIM).contains(&k) {
            return Err(format!("k {k} is not in 1..={FEATURE_DIM}"));
        }
        let want = WEIGHTS_HEADER + 4 * (k * FEATURE_DIM + k + CLASSES * k);
        if bytes.len() != want {
            return Err(format!("{} octets, expected {want}", bytes.len()));
        }
        let mut values: Vec<f32> = bytes[8..]
            .chunks_exact(4)
            .map(|c| f32::from_be_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if values.iter().any(|v| !v.is_finite()) || values[0] <= 0.0 {
            return Err("a value is not finite, or the temperature is not positive".into());
        }
        let centroids = values.split_off(1 + k * FEATURE_DIM + k);
        let offset = values.split_off(1 + k * FEATURE_DIM);
        let projection = values.split_off(1);
        Ok(Self {
            k,
            temperature: values[0],
            projection,
            offset,
            centroids,
        })
    }

    fn logits(&self, x: &[f32]) -> Vec<f64> {
        let z: Vec<f32> = self
            .projection
            .chunks_exact(FEATURE_DIM)
            .zip(&self.offset)
            .map(|(p, o)| p.iter().zip(x).map(|(a, b)| a * b).sum::<f32>() - o)
            .collect();
        self.centroids
            .chunks_exact(self.k)
            .map(|c| {
                let dot: f32 = c.iter().zip(&z).map(|(a, b)| a * b).sum();
                let norm: f32 = c.iter().map(|a| a * a).sum();
                f64::from((dot - norm / 2.0) / self.temperature)
            })
            .collect()
    }

    /// Classify `x` ([`FEATURE_DIM`] features) in `f32`, as the demo does.
    /// `None` if a logit is not finite: the model has no answer for `x`.
    pub fn infer(&self, x: &[f32]) -> Option<Decision> {
        decide(&self.logits(x))
    }

    /// [`LinearModel::infer`] in `f64`: the reference the `f32` result is
    /// checked against.
    pub fn infer_f64(&self, x: &[f32]) -> Option<Decision> {
        let z: Vec<f64> = self
            .projection
            .chunks_exact(FEATURE_DIM)
            .zip(&self.offset)
            .map(|(p, o)| {
                p.iter()
                    .zip(x)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum::<f64>()
                    - f64::from(*o)
            })
            .collect();
        let logits: Vec<f64> = self
            .centroids
            .chunks_exact(self.k)
            .map(|c| {
                let dot: f64 = c.iter().zip(&z).map(|(a, b)| f64::from(*a) * b).sum();
                let norm: f64 = c.iter().map(|a| f64::from(*a).powi(2)).sum();
                (dot - norm / 2.0) / f64::from(self.temperature)
            })
            .collect();
        decide(&logits)
    }
}

/// `None` unless every logit, the confidence and the margin are finite. With a
/// NaN no comparison holds: class 0 would win, and its NaN confidence would not
/// be below any threshold.
fn decide(logits: &[f64]) -> Option<Decision> {
    if !logits.iter().all(|l| l.is_finite()) {
        return None;
    }
    let mut top = 0;
    for (c, l) in logits.iter().enumerate() {
        if *l > logits[top] {
            top = c;
        }
    }
    let rest = || logits.iter().enumerate().filter(|(c, _)| *c != top);
    // The softmax relative to the top logit, so no exponential overflows.
    let others: f64 = rest().map(|(_, l)| (l - logits[top]).exp()).sum();
    let second = rest().map(|(_, l)| *l).fold(f64::NEG_INFINITY, f64::max);
    let d = Decision {
        label: top as u8,
        confidence: 1.0 / (1.0 + others),
        margin: logits[top] - second,
    };
    (d.confidence.is_finite() && d.margin.is_finite()).then_some(d)
}

/// A labelled sample in its wire form.
pub type Labelled = (u8, WireSample);

/// `n` generator samples from sequence number `base`, quantised for the wire.
pub fn samples(base: u64, n: u64) -> Vec<Labelled> {
    let generator = FeatureGenerator::new(DEFAULT_SEED);
    (base..base + n)
        .map(|seq| {
            let (label, x) = generator.sample(seq);
            (label, WireSample::from_features(&x))
        })
        .collect()
}

/// The unscaled large model fitted on D444A's training samples (`T` 1). The
/// components are ordered, so a smaller model is its [`LinearModel::truncated`].
fn fit() -> LinearModel {
    let model = D444aModel::new(DEFAULT_SEED);
    let pca = model.pca();
    let centroids = NearestCentroid::fit(
        model
            .generator()
            .training_set()
            .map(|(l, x)| (l, model.encoder(EncoderId::Pca).encode(&x, K_LARGE))),
    );
    let components = &pca.components()[..K_LARGE];
    LinearModel {
        k: K_LARGE,
        temperature: 1.0,
        projection: components.iter().flatten().map(|v| *v as f32).collect(),
        offset: components
            .iter()
            .map(|c| c.iter().zip(pca.mean()).map(|(a, b)| a * b).sum::<f64>() as f32)
            .collect(),
        centroids: centroids.centroids().iter().flatten().copied().collect(),
    }
}

/// Mean negative log-likelihood and accuracy of `model` on `set`.
fn likelihood(model: &LinearModel, set: &[(u8, Vec<f32>)]) -> (f64, f64) {
    let (mut nll, mut correct) = (0.0, 0usize);
    for (truth, x) in set {
        let logits = model.logits(x);
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let log_sum = max + logits.iter().map(|l| (l - max).exp()).sum::<f64>().ln();
        nll += log_sum - logits[usize::from(*truth)];
        correct += usize::from(decide(&logits).is_some_and(|d| d.label == *truth));
    }
    let n = set.len().max(1) as f64;
    (nll / n, correct as f64 / n)
}

/// The two models and the threshold.
#[derive(Debug, Clone, PartialEq)]
pub struct Cascade {
    /// The UE's model.
    pub small: LinearModel,
    /// The EAS's model.
    pub large: LinearModel,
    /// The confidence below which the UE wants a second opinion, in percent.
    pub tau_percent: u32,
}

/// The outcome of [`select`], with the table it was read from.
#[derive(Debug, Clone)]
pub struct Selection {
    /// The chosen models and threshold.
    pub cascade: Cascade,
    /// What the rule looked at, one line per candidate.
    pub table: String,
}

/// Apply the module's rule to `validation`.
///
/// # Errors
/// The rule finds no small model or no threshold. The message holds the table.
pub fn select(validation: &[Labelled]) -> Result<Selection, String> {
    select_from(&fit(), validation)
}

fn select_from(base: &LinearModel, validation: &[Labelled]) -> Result<Selection, String> {
    let set: Vec<(u8, Vec<f32>)> = validation.iter().map(|(l, w)| (*l, w.features())).collect();
    let mut table = String::new();
    let calibrated = |k: usize, table: &mut String| {
        let mut best: Option<(f64, f64, LinearModel)> = None;
        for t in T_GRID {
            let m = base.truncated(k, *t);
            let (nll, acc) = likelihood(&m, &set);
            if best.as_ref().is_none_or(|(b, _, _)| nll < *b) {
                best = Some((nll, acc, m));
            }
        }
        let (nll, acc, m) = best.expect("T_GRID is not empty");
        let _ = writeln!(table, "k={k} T={} nll={nll:.4} acc={acc:.4}", m.temperature);
        (acc, m)
    };
    let (acc_large, large) = calibrated(K_LARGE, &mut table);
    let small = K_GRID
        .iter()
        .map(|k| calibrated(*k, &mut table))
        .filter(|(acc, _)| acc_large - acc >= MIN_GAP)
        .max_by_key(|(_, m)| m.k);
    let Some((acc_small, small)) = small else {
        return Err(format!(
            "no small model is {MIN_GAP} below the large one\n{table}"
        ));
    };
    let _ = writeln!(
        table,
        "small k={} acc={acc_small:.4}, large acc={acc_large:.4}",
        small.k
    );
    let decisions: Vec<_> = set
        .iter()
        .map(|(l, x)| Some((*l, small.infer(x)?, large.infer(x)?)))
        .collect::<Option<_>>()
        .ok_or("a model has no finite answer for a validation sample")?;
    let n = decisions.len().max(1) as f64;
    let mut tau_percent = None;
    for tau in TAU_GRID {
        let (escalated, correct) = cascade_counts(&decisions, tau);
        let (escalated, acc) = (escalated as f64 / n, correct as f64 / n);
        let _ = writeln!(table, "tau={tau}% escalated={escalated:.4} acc={acc:.4}");
        if acc >= acc_large - MAX_LOSS && escalated <= MAX_ESCALATED {
            tau_percent = Some(tau);
            break;
        }
    }
    match tau_percent {
        Some(tau_percent) => Ok(Selection {
            cascade: Cascade {
                small,
                large,
                tau_percent,
            },
            table,
        }),
        None => Err(format!("no tau is in the escalation window\n{table}")),
    }
}

/// Escalated samples and correct cascade answers at `tau_percent`.
fn cascade_counts(decisions: &[(u8, Decision, Decision)], tau_percent: u32) -> (usize, usize) {
    let tau = f64::from(tau_percent) / 100.0;
    decisions
        .iter()
        .fold((0, 0), |(e, c), (truth, small, large)| {
            let up = small.confidence < tau;
            let label = if up { large.label } else { small.label };
            (e + usize::from(up), c + usize::from(label == *truth))
        })
}

/// The cascade scored on a sample set.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// Samples.
    pub n: usize,
    /// Samples whose small-model confidence is below `tau`.
    pub escalated: usize,
    /// Correct answers of the small model alone.
    pub correct_small: usize,
    /// Correct answers of the large model alone.
    pub correct_large: usize,
    /// Correct answers of the cascade.
    pub correct_cascade: usize,
    /// The smallest distance of a small-model confidence from `tau`.
    pub tau_gap: f64,
    /// The smallest top-two logit difference of either model.
    pub logit_gap: f64,
    /// Samples on which `f32` and `f64` differ in a label or in the escalation.
    pub f64_disagreements: usize,
}

impl Report {
    /// The held-out conditions of the module's rule.
    ///
    /// # Errors
    /// Every condition that does not hold, by name.
    pub fn accept(&self) -> Result<(), String> {
        let mut failed = Vec::new();
        if self.correct_cascade <= self.correct_small {
            failed.push("the cascade is not better than the small model alone");
        }
        if self.escalated == 0 || self.escalated >= self.n {
            failed.push("the escalations are not between 1 and n-1");
        }
        // A NaN is not greater, so it fails too.
        let clear = |gap: f64| gap.partial_cmp(&MIN_MARGIN) == Some(Ordering::Greater);
        if !clear(self.tau_gap) {
            failed.push("a confidence is too close to tau");
        }
        if !clear(self.logit_gap) {
            failed.push("the top two logits are too close");
        }
        if self.f64_disagreements != 0 {
            failed.push("f32 and f64 decide differently");
        }
        if failed.is_empty() {
            Ok(())
        } else {
            Err(failed.join("; "))
        }
    }
}

impl Cascade {
    /// The threshold as a probability.
    pub fn tau(&self) -> f64 {
        f64::from(self.tau_percent) / 100.0
    }

    /// Score the small model, the large model and the cascade on `set`.
    ///
    /// # Errors
    /// A model has no finite answer for a sample.
    pub fn score(&self, set: &[Labelled]) -> Result<Report, String> {
        let tau = self.tau();
        let mut decisions = Vec::with_capacity(set.len());
        let (mut tau_gap, mut logit_gap) = (f64::INFINITY, f64::INFINITY);
        let mut f64_disagreements = 0;
        for (i, (truth, wire)) in set.iter().enumerate() {
            let x = wire.features();
            let answers = || {
                Some((
                    self.small.infer(&x)?,
                    self.large.infer(&x)?,
                    self.small.infer_f64(&x)?,
                    self.large.infer_f64(&x)?,
                ))
            };
            let (s, l, s64, l64) =
                answers().ok_or_else(|| format!("no finite answer for sample {i}"))?;
            tau_gap = smaller(tau_gap, (s.confidence - tau).abs());
            logit_gap = smaller(smaller(logit_gap, s.margin), l.margin);
            f64_disagreements += usize::from(
                s.label != s64.label
                    || l.label != l64.label
                    || (s.confidence < tau) != (s64.confidence < tau),
            );
            decisions.push((*truth, s, l));
        }
        let (escalated, correct_cascade) = cascade_counts(&decisions, self.tau_percent);
        Ok(Report {
            n: set.len(),
            escalated,
            correct_small: decisions.iter().filter(|(t, s, _)| s.label == *t).count(),
            correct_large: decisions.iter().filter(|(t, _, l)| l.label == *t).count(),
            correct_cascade,
            tau_gap,
            logit_gap,
            f64_disagreements,
        })
    }
}

/// The smaller of two gaps; a NaN wins, where `f64::min` would drop it.
fn smaller(a: f64, b: f64) -> f64 {
    if a.is_nan() || a < b {
        a
    } else {
        b
    }
}

/// The held-out file: a header, then every sample's wire octets. The labels are
/// not in it; they are the truth list ([`truth_list`]).
pub fn heldout_file(set: &[Labelled]) -> Vec<u8> {
    let mut out = Vec::with_capacity(HELDOUT_HEADER + set.len() * SAMPLE_LEN);
    out.extend_from_slice(HELDOUT_MAGIC);
    out.extend_from_slice(&[VERSION, 0, 0, 0]);
    out.extend_from_slice(&(set.len() as u32).to_be_bytes());
    for (_, wire) in set {
        out.extend_from_slice(&wire.to_bytes());
    }
    out
}

/// The truth list: one `<n> <label>` line per sample.
pub fn truth_list(set: &[Labelled]) -> String {
    set.iter()
        .enumerate()
        .fold(String::new(), |mut s, (n, (label, _))| {
            let _ = writeln!(s, "{n} {label}");
            s
        })
}

/// Read a held-out file and its truth list back.
///
/// # Errors
/// Either is malformed, or they do not describe the same samples.
pub fn read_heldout(file: &[u8], truth: &str) -> Result<Vec<Labelled>, String> {
    let body = file
        .get(HELDOUT_HEADER..)
        .filter(|_| &file[..4] == HELDOUT_MAGIC && file[4..8] == [VERSION, 0, 0, 0])
        .ok_or("not a held-out file")?;
    let n = u32::from_be_bytes([file[8], file[9], file[10], file[11]]) as usize;
    if body.len() != n * SAMPLE_LEN || truth.lines().count() != n {
        return Err(format!(
            "{n} samples stated, {} octets and {} labels found",
            body.len(),
            truth.lines().count()
        ));
    }
    body.chunks_exact(SAMPLE_LEN)
        .zip(truth.lines())
        .enumerate()
        .map(|(i, (sample, line))| {
            let label = line
                .strip_prefix(&format!("{i} "))
                .and_then(|l| l.parse::<u8>().ok())
                .filter(|l| usize::from(*l) < CLASSES)
                .ok_or_else(|| format!("truth line {i}: {line:?}"))?;
            let wire =
                WireSample::from_bytes(sample).ok_or_else(|| format!("sample {i} is malformed"))?;
            Ok((label, wire))
        })
        .collect()
}

/// The committed held-out samples with their labels.
///
/// # Errors
/// The compiled-in files do not have the pinned hashes, or are malformed.
pub fn committed_heldout() -> Result<Vec<Labelled>, String> {
    for (name, bytes, want) in [
        ("samples", HELDOUT_FILE, HELDOUT_SHA256),
        ("truth", HELDOUT_TRUTH.as_bytes(), HELDOUT_TRUTH_SHA256),
    ] {
        let got = sha256_hex(bytes);
        if got != want {
            return Err(format!("held-out {name}: sha256 {got}, expected {want}"));
        }
    }
    read_heldout(HELDOUT_FILE, HELDOUT_TRUTH)
}

#[cfg(test)]
mod tests;
