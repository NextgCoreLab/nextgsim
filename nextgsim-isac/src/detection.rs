//! A seeded monostatic detection stage (nextgsim#713, #469 S2).
//!
//! The engine's measurement types ([`SensingMeasurement`]) carry a value and its
//! uncertainty, but nothing in the engine produced the value: there was no noise
//! model. [`DetectionStage`] is that model. Given where a sensor stands and the
//! points of a scene, it produces the polar detections a monostatic sensor at
//! that position would report, with configured noise, missed detections, false
//! alarms and multipath ghosts.
//!
//! It is additive: no existing engine path calls it, and recording its output
//! into the engine ([`Detection::to_measurements`]) is the caller's choice.
//!
//! # Geometry
//!
//! Positions are local ENU metres. For a point at `d = target - sensor`, with
//! `r = |d|`:
//! - range is `r`;
//! - azimuth is `atan2(d.y, d.x)` in degrees, in `[-180, 180)`;
//! - elevation is `asin(d.z / r)` in degrees, in `[-90, 90]`;
//! - Doppler is `-2 * v_r * carrier_hz / c`, where `v_r = velocity . d / r` is
//!   the range rate (positive receding), so an approaching point has a
//!   positive Doppler. It is present only when the scene point has a velocity.
//!
//! # Determinism
//!
//! The stage holds one [`ChaCha8Rng`], seeded once in [`DetectionStage::new`].
//! ChaCha8's output stream is value-stable across `rand_chacha` versions and
//! platforms (unlike `StdRng`), so a seed and a sequence of scenes give the
//! same draws everywhere: the same detections, false alarms and ghosts, in the
//! same order. The values are not bit-identical across platforms. The noise
//! and geometry go through `ln`, `cos`, `atan2`, `asin` and `cbrt`, which the
//! platform's libm does not round correctly, so a value can differ in the last
//! bit (one ulp in a Doppler, between macOS arm64 and x86_64 glibc). Compare
//! values across platforms with a tolerance. A value that lands exactly on an
//! edge, such as a noisy range at `max_range_m`, could in principle be kept on
//! one platform and dropped on another. On one platform a run repeats bit for
//! bit. Each [`DetectionStage::detect`] call draws in this fixed order:
//!
//! 1. **Targets**, in scene order. A point beyond `max_range_m`, or within
//!    1 mm of the sensor (no defined angle), is skipped with no draw. For each
//!    other point: one uniform against `pd`; if detected, one Gaussian each
//!    for range, azimuth and elevation, then one for Doppler if the point has
//!    a velocity. A detection whose noisy range lands beyond `max_range_m` is
//!    dropped after its draws: a sensor reports nothing past its range.
//! 2. **False alarms.** One Poisson count with mean `fa_rate` (Knuth's method,
//!    a variable but deterministic number of uniforms), then for each false
//!    alarm three uniforms: range `max_range_m * U^(1/3)` (uniform over the
//!    coverage sphere's volume), azimuth uniform in `[-180, 180)`, elevation
//!    `asin(2U - 1)` (uniform over the sphere's surface). False alarms have no
//!    Doppler.
//! 3. **Ghosts.** For each target detection, in order, one uniform against
//!    `ghost_rate`; if it fires, one more uniform `U` for a multipath-style
//!    copy: the same azimuth and Doppler, the elevation mirrored (`-el`, a
//!    ground bounce), and the range `range + ghost_extra_range_m * (1 + U)`.
//!    A ghost beyond `max_range_m` is dropped after its draws.
//! 4. **Shuffle.** A Fisher-Yates shuffle of the list, so a detection's
//!    position does not tell a receiver whether it is a target, a false alarm
//!    or a ghost. Then the list is cut to the stage's limit
//!    ([`DetectionStage::set_max_detections`], at most
//!    [`MAX_DETECTIONS_PER_REPORT`]). The cut runs after the shuffle, so it
//!    drops detections at random, real ones included; the stage counts what
//!    it cut ([`DetectionStage::last_cut`], [`DetectionStage::cut_total`]).
//!
//! Each Gaussian is one Box-Muller transform of two uniforms (the second
//! variate is discarded, so every Gaussian costs exactly two draws). The first
//! uniform is taken as `1 - U`, in `(0, 1]`, so its logarithm is finite.
//!
//! # Rates
//!
//! The stage is called once per report period, so `pd` is the probability of
//! detecting one in-range point per period, `fa_rate` the mean number of false
//! alarms per period, and `ghost_rate` the probability per target detection
//! per period.
//!
//! # Identity
//!
//! A scene point has no identity and a detection carries none: no UE id, STI
//! or address enters or leaves the stage. [`Detection::kind`] says what made a
//! detection, for tests and counters; it is not serialised.

use std::f64::consts::PI;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::{SensingMeasurement, SensingType, Vector3};

/// Speed of light, m/s.
const C: f64 = 299_792_458.0;

/// The most detections one call returns: the SEN2 report bound (#469 plan §7
/// item 10). Beyond it the shuffled list is cut.
pub const MAX_DETECTIONS_PER_REPORT: usize = 64;

/// The largest `fa_rate` accepted: a mean of more false alarms per period
/// than a report can carry is a configuration error.
pub const MAX_FA_RATE: f64 = MAX_DETECTIONS_PER_REPORT as f64;

/// A noisy range is clamped to at least this (m): a sensor reports no
/// non-positive range.
const MIN_RANGE_M: f64 = 0.01;

/// A point closer than this to the sensor (m) has no defined angle, and is
/// skipped.
const MIN_TARGET_RANGE_M: f64 = 0.001;

/// The detection stage's noise and detection model. Every rate is per report
/// period (see the module docs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectionModel {
    /// Range noise standard deviation, metres.
    pub sigma_range_m: f64,
    /// Azimuth noise standard deviation, degrees.
    pub sigma_az_deg: f64,
    /// Elevation noise standard deviation, degrees.
    pub sigma_el_deg: f64,
    /// Doppler noise standard deviation, Hz.
    pub sigma_doppler_hz: f64,
    /// Carrier frequency the Doppler is computed at, Hz.
    pub carrier_hz: f64,
    /// Probability of detecting an in-range point, per period.
    pub pd: f64,
    /// Mean number of false alarms per period.
    pub fa_rate: f64,
    /// Probability of a ghost per target detection, per period.
    pub ghost_rate: f64,
    /// A ghost's extra path length is `ghost_extra_range_m * (1 + U)`, metres.
    pub ghost_extra_range_m: f64,
    /// Points beyond this range are not detected, and false alarms fall within
    /// it, metres.
    pub max_range_m: f64,
}

impl DetectionModel {
    /// Checks every field: finite, sigmas and the ghost offset at least 0,
    /// `carrier_hz` and `max_range_m` above 0, `pd` and `ghost_rate` in
    /// `[0, 1]`, and `fa_rate` in `[0, MAX_FA_RATE]`.
    ///
    /// # Errors
    ///
    /// The first field out of range, named.
    pub fn validate(&self) -> Result<(), String> {
        let non_negative = [
            ("sigma_range_m", self.sigma_range_m),
            ("sigma_az_deg", self.sigma_az_deg),
            ("sigma_el_deg", self.sigma_el_deg),
            ("sigma_doppler_hz", self.sigma_doppler_hz),
            ("ghost_extra_range_m", self.ghost_extra_range_m),
        ];
        for (name, v) in non_negative {
            if !v.is_finite() || v < 0.0 {
                return Err(format!("{name} must be a finite number >= 0, not {v}"));
            }
        }
        for (name, v) in [
            ("carrier_hz", self.carrier_hz),
            ("max_range_m", self.max_range_m),
        ] {
            if !v.is_finite() || v <= 0.0 {
                return Err(format!("{name} must be a finite number > 0, not {v}"));
            }
        }
        for (name, v) in [("pd", self.pd), ("ghost_rate", self.ghost_rate)] {
            if !(0.0..=1.0).contains(&v) {
                return Err(format!("{name} must be in [0, 1], not {v}"));
            }
        }
        if !(0.0..=MAX_FA_RATE).contains(&self.fa_rate) {
            return Err(format!(
                "fa_rate must be in [0, {MAX_FA_RATE}], not {}",
                self.fa_rate
            ));
        }
        Ok(())
    }
}

/// One point of the scene: where it is and, if known, how it moves. It has no
/// identity.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScenePoint {
    /// Position, local ENU metres.
    pub position: Vector3,
    /// Velocity, m/s. `None`: the detection reports no Doppler.
    pub velocity: Option<Vector3>,
}

/// What produced a detection. For tests and counters only: never serialised,
/// so it never leaves the gNB.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DetectionKind {
    /// A scene point, detected.
    Target,
    /// A false alarm.
    FalseAlarm,
    /// A multipath copy of a target detection.
    Ghost,
}

/// One polar detection, as the sensor reports it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Detection {
    /// Range, metres.
    pub range_m: f64,
    /// Azimuth, degrees in `[-180, 180)`.
    pub az_deg: f64,
    /// Elevation, degrees in `[-90, 90]`.
    pub el_deg: f64,
    /// Doppler, Hz (positive approaching). `None` when the scene point had no
    /// velocity, and for every false alarm.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub doppler_hz: Option<f64>,
    /// The reported range standard deviation, metres.
    pub sigma_range_m: f64,
    /// The reported azimuth standard deviation, degrees.
    pub sigma_az_deg: f64,
    /// The reported elevation standard deviation, degrees.
    pub sigma_el_deg: f64,
    /// The reported Doppler standard deviation, Hz, when there is a Doppler.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sigma_doppler_hz: Option<f64>,
    /// What produced it. Not serialised.
    #[serde(skip, default = "default_kind")]
    pub kind: DetectionKind,
}

fn default_kind() -> DetectionKind {
    DetectionKind::Target
}

impl Detection {
    /// The detection as the engine's own measurements, for
    /// `IsacManager::record_sensing_data`: range as [`SensingType::Rtt`]
    /// (metres, as the engine's fusion reads it), azimuth as
    /// [`SensingType::AoA`] and elevation as [`SensingType::ZoA`] (radians, as
    /// the engine's EKF takes them), and Doppler as [`SensingType::Doppler`]
    /// (Hz) when present. Each carries its standard deviation in the same unit.
    ///
    /// `anchor_id` is the sensor's anchor. The caller keys the resulting
    /// `SensingData` by an anonymous per-report index, never a UE id.
    pub fn to_measurements(&self, anchor_id: i32, timestamp_ms: u64) -> Vec<SensingMeasurement> {
        let m = |measurement_type, value, uncertainty| SensingMeasurement {
            measurement_type,
            anchor_id,
            value,
            uncertainty,
            timestamp_ms,
        };
        let mut out = vec![
            m(SensingType::Rtt, self.range_m, self.sigma_range_m),
            m(
                SensingType::AoA,
                self.az_deg.to_radians(),
                self.sigma_az_deg.to_radians(),
            ),
            m(
                SensingType::ZoA,
                self.el_deg.to_radians(),
                self.sigma_el_deg.to_radians(),
            ),
        ];
        if let (Some(doppler), Some(sigma)) = (self.doppler_hz, self.sigma_doppler_hz) {
            out.push(m(SensingType::Doppler, doppler, sigma));
        }
        out
    }
}

/// The seeded detection stage: a [`DetectionModel`] and the one random stream
/// every call draws from, in the order the module docs fix.
#[derive(Debug, Clone)]
pub struct DetectionStage {
    model: DetectionModel,
    rng: ChaCha8Rng,
    max_detections: usize,
    last_cut: usize,
    cut_total: u64,
    last_range_dropped: usize,
    last_sources: Vec<Option<usize>>,
}

impl DetectionStage {
    /// A stage for `model`, its random stream seeded once from `seed`.
    ///
    /// # Errors
    ///
    /// The model does not validate ([`DetectionModel::validate`]).
    pub fn new(model: DetectionModel, seed: u64) -> Result<Self, String> {
        model.validate()?;
        Ok(Self {
            model,
            rng: ChaCha8Rng::seed_from_u64(seed),
            max_detections: MAX_DETECTIONS_PER_REPORT,
            last_cut: 0,
            cut_total: 0,
            last_range_dropped: 0,
            last_sources: Vec::new(),
        })
    }

    /// The model in force.
    pub fn model(&self) -> &DetectionModel {
        &self.model
    }

    /// Return at most `n` detections per call, `n` taken into
    /// `1..=`[`MAX_DETECTIONS_PER_REPORT`]. It changes no draw: the cut runs
    /// after the shuffle.
    pub fn set_max_detections(&mut self, n: usize) {
        self.max_detections = n.clamp(1, MAX_DETECTIONS_PER_REPORT);
    }

    /// The most detections one call returns.
    pub fn max_detections(&self) -> usize {
        self.max_detections
    }

    /// How many detections the last call cut.
    pub fn last_cut(&self) -> usize {
        self.last_cut
    }

    /// How many detections the last call dropped for a range beyond
    /// `max_range_m`: a target whose noisy range landed past it, or a ghost
    /// that would have (sen2/v0 §4.2: the SenE drops them, and counts them).
    pub fn last_range_dropped(&self) -> usize {
        self.last_range_dropped
    }

    /// For each detection the last call returned, in order, the index in its
    /// `scene` of the point it detected: `Some` for a target, `None` for a
    /// false alarm or a ghost. Kept beside the detections, never in them, so
    /// nothing about where a detection came from is serialised; it costs no
    /// draw.
    pub fn last_sources(&self) -> &[Option<usize>] {
        &self.last_sources
    }

    /// How many detections every call so far has cut.
    pub fn cut_total(&self) -> u64 {
        self.cut_total
    }

    /// One report period's detections by a sensor at `sensor` of `scene`.
    pub fn detect(&mut self, sensor: Vector3, scene: &[ScenePoint]) -> Vec<Detection> {
        let model = self.model.clone();
        let mut out: Vec<Detection> = Vec::new();
        let mut sources: Vec<Option<usize>> = Vec::new();
        self.last_range_dropped = 0;

        // 1. Targets.
        for (index, point) in scene.iter().enumerate() {
            let d = Vector3::new(
                point.position.x - sensor.x,
                point.position.y - sensor.y,
                point.position.z - sensor.z,
            );
            let r = (d.x * d.x + d.y * d.y + d.z * d.z).sqrt();
            if !r.is_finite() || r > model.max_range_m || r < MIN_TARGET_RANGE_M {
                continue;
            }
            if self.uniform() >= model.pd {
                continue;
            }
            let az = d.y.atan2(d.x).to_degrees();
            let el = (d.z / r).clamp(-1.0, 1.0).asin().to_degrees();
            let range_m = (r + model.sigma_range_m * self.gaussian()).max(MIN_RANGE_M);
            let az_deg = wrap_deg(az + model.sigma_az_deg * self.gaussian());
            let el_deg = (el + model.sigma_el_deg * self.gaussian()).clamp(-90.0, 90.0);
            let doppler_hz = point.velocity.map(|v| {
                let range_rate = (v.x * d.x + v.y * d.y + v.z * d.z) / r;
                let doppler = -2.0 * range_rate * model.carrier_hz / C;
                doppler + model.sigma_doppler_hz * self.gaussian()
            });
            if range_m > model.max_range_m {
                self.last_range_dropped += 1;
                continue;
            }
            out.push(Detection {
                range_m,
                az_deg,
                el_deg,
                doppler_hz,
                sigma_range_m: model.sigma_range_m,
                sigma_az_deg: model.sigma_az_deg,
                sigma_el_deg: model.sigma_el_deg,
                sigma_doppler_hz: doppler_hz.map(|_| model.sigma_doppler_hz),
                kind: DetectionKind::Target,
            });
            sources.push(Some(index));
        }

        // 2. False alarms.
        let fa_count = self.poisson(model.fa_rate);
        for _ in 0..fa_count {
            let range_m = (model.max_range_m * self.uniform().cbrt()).max(MIN_RANGE_M);
            let az_deg = wrap_deg(self.uniform() * 360.0 - 180.0);
            let el_deg = (2.0 * self.uniform() - 1.0).asin().to_degrees();
            out.push(Detection {
                range_m,
                az_deg,
                el_deg,
                doppler_hz: None,
                sigma_range_m: model.sigma_range_m,
                sigma_az_deg: model.sigma_az_deg,
                sigma_el_deg: model.sigma_el_deg,
                sigma_doppler_hz: None,
                kind: DetectionKind::FalseAlarm,
            });
            sources.push(None);
        }

        // 3. Ghosts, of the target detections only.
        let targets: Vec<Detection> = out
            .iter()
            .filter(|d| d.kind == DetectionKind::Target)
            .cloned()
            .collect();
        for det in targets {
            if self.uniform() >= model.ghost_rate {
                continue;
            }
            let range_m = det.range_m + model.ghost_extra_range_m * (1.0 + self.uniform());
            if range_m > model.max_range_m {
                self.last_range_dropped += 1;
                continue;
            }
            out.push(Detection {
                range_m,
                el_deg: -det.el_deg,
                kind: DetectionKind::Ghost,
                ..det
            });
            sources.push(None);
        }

        // 4. Shuffle, then cut.
        for i in (1..out.len()).rev() {
            let j = self.rng.gen_range(0..=i);
            out.swap(i, j);
            sources.swap(i, j);
        }
        self.last_cut = out.len().saturating_sub(self.max_detections);
        self.cut_total += self.last_cut as u64;
        out.truncate(self.max_detections);
        sources.truncate(self.max_detections);
        self.last_sources = sources;
        out
    }

    /// One uniform in `[0, 1)`.
    fn uniform(&mut self) -> f64 {
        self.rng.gen::<f64>()
    }

    /// One standard normal: Box-Muller on two uniforms, the second variate
    /// discarded, so it always costs exactly two draws.
    fn gaussian(&mut self) -> f64 {
        let u1 = open_zero(self.uniform());
        let u2 = self.uniform();
        box_muller(u1, u2)
    }

    /// One Poisson count with mean `lambda` (Knuth), at most
    /// [`MAX_DETECTIONS_PER_REPORT`].
    fn poisson(&mut self, lambda: f64) -> usize {
        if lambda <= 0.0 {
            return 0;
        }
        let limit = (-lambda).exp();
        let mut k = 0usize;
        let mut p = 1.0;
        loop {
            p *= self.uniform();
            if p <= limit || k >= MAX_DETECTIONS_PER_REPORT {
                return k;
            }
            k += 1;
        }
    }
}

/// `u` in `[0, 1)` mapped to `1 - u`, in `(0, 1]`: never 0.
fn open_zero(u: f64) -> f64 {
    1.0 - u
}

/// The first Box-Muller variate of `u1` in `(0, 1]` and `u2` in `[0, 1)`.
fn box_muller(u1: f64, u2: f64) -> f64 {
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

/// `deg` wrapped into `[-180, 180)`.
fn wrap_deg(deg: f64) -> f64 {
    let wrapped = (deg + 180.0).rem_euclid(360.0) - 180.0;
    // rem_euclid can return exactly 360.0 for a tiny negative input.
    if wrapped >= 180.0 {
        wrapped - 360.0
    } else {
        wrapped
    }
}

#[cfg(test)]
mod tests;
