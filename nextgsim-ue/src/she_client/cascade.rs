//! `she-offload cascade`: the cascade run of demo D443A at the UE
//! (nextgsim#474). **Non-normative.**
//!
//! A batch classifies the first `count` held-out samples, one after the other,
//! through [`nextgsim_she::d443a::cascade`]. It logs one `CASCADE` line per
//! sample and one `CASCADE-SUMMARY` line at the end. The samples, their truth
//! and the small model's weights are compiled in. The `eec.cascade` block
//! states the hash the weights must have: with another hash, or a block that
//! cannot be used, no batch runs. The UE does not go on with the small model
//! alone.

use std::sync::Mutex;
use std::time::Duration;

use nextgsim_common::config::{EecCascadeConfig, EecClientConfig};
use nextgsim_demo::demo_log;
use nextgsim_sbi_client::SbiClient;
use nextgsim_semantic::d443a_cascade::{
    committed_heldout, Labelled, LinearModel, HELDOUT_BASE, HELDOUT_SAMPLES, HELDOUT_SHA256,
    SMALL_WEIGHTS,
};
use nextgsim_she::d443a::cascade::{classify, Gate, Policy, Route, Summary};
use nextgsim_she::d443a::KEY;

/// The least time between the starts of two escalated samples. It keeps the
/// UE below the EAS's rate for one source
/// ([`RATE`](nextgsim_she::d443a::infer::RATE)).
const ESCALATION_SPACING: Duration = Duration::from_millis(40);

/// The run's state: what the block configured, and the current batch.
#[derive(Debug)]
pub(super) struct Runner {
    gate: Gate,
    small: LinearModel,
    heldout: Vec<Labelled>,
    state: Mutex<State>,
}

#[derive(Debug, Default)]
struct State {
    /// The policy of the running batch.
    policy: Option<Policy>,
    last_batch: u32,
    last: Option<String>,
}

/// A batch to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Batch {
    pub(super) id: u32,
    pub(super) count: usize,
    pub(super) policy: Policy,
}

/// The arguments of `she-offload cascade`.
pub(super) fn parse_batch(args: &[&str]) -> Result<Batch, String> {
    let (mut id, mut count, mut policy) = (None, HELDOUT_SAMPLES, Policy::default());
    for a in args {
        match a.split_once('=') {
            Some(("batch", v)) => {
                id = Some(
                    v.parse()
                        .ok()
                        .filter(|n| *n > 0)
                        .ok_or_else(|| format!("batch={v}: a positive number"))?,
                );
            }
            Some(("count", v)) => {
                count = v
                    .parse()
                    .ok()
                    .filter(|n| (1..=HELDOUT_SAMPLES).contains(n))
                    .ok_or_else(|| format!("count={v}: 1..={HELDOUT_SAMPLES}"))?;
            }
            Some(("policy", v)) => policy = v.parse()?,
            _ => return Err(format!("unknown argument {a:?}")),
        }
    }
    Ok(Batch {
        id: id.ok_or("batch=<id> is required")?,
        count,
        policy,
    })
}

impl Runner {
    /// Check the block and load what it names.
    ///
    /// # Errors
    /// Why no batch can run.
    pub(super) fn new(cfg: &EecCascadeConfig) -> Result<Self, String> {
        if cfg.tau_percent > 100 {
            return Err(format!("tau_percent {}: 0..=100", cfg.tau_percent));
        }
        for (what, value) in [
            ("deadline_ms", cfg.deadline_ms),
            ("answer_timeout_ms", cfg.answer_timeout_ms),
            ("infer_port", u32::from(cfg.infer_port)),
        ] {
            if value == 0 {
                return Err(format!("{what} must be positive"));
            }
        }
        let small = LinearModel::load(SMALL_WEIGHTS, &cfg.small_sha256)
            .map_err(|e| format!("small weights: {e}"))?;
        let heldout = committed_heldout()?;
        demo_log!(
            info,
            KEY,
            "cascade weights verified id=small k={} sha256={} tau={}% deadline={} ms; held-out \
             first_seq={HELDOUT_BASE} n={} sha256={HELDOUT_SHA256}",
            small.k(),
            cfg.small_sha256,
            cfg.tau_percent,
            cfg.deadline_ms,
            heldout.len()
        );
        Ok(Self {
            gate: Gate {
                tau: f64::from(cfg.tau_percent) / 100.0,
                deadline_ms: cfg.deadline_ms,
                infer_port: cfg.infer_port,
                answer_timeout: Duration::from_millis(u64::from(cfg.answer_timeout_ms)),
            },
            small,
            heldout,
            state: Mutex::default(),
        })
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Take `batch` as the running one. Its number must be above the last
    /// one's, so that a number names one batch in the log.
    pub(super) fn begin(&self, batch: Batch) -> Result<(), String> {
        let mut s = self.state();
        if batch.id <= s.last_batch {
            return Err(format!(
                "batch={}: must be above the last one, {}",
                batch.id, s.last_batch
            ));
        }
        s.last_batch = batch.id;
        s.policy = Some(batch.policy);
        Ok(())
    }

    /// Change the running batch's policy from its next sample on.
    pub(super) fn set_policy(&self, policy: Policy) -> Result<String, String> {
        let mut s = self.state();
        let batch = s.last_batch;
        let old = s
            .policy
            .as_mut()
            .ok_or("no batch is running; give the policy to she-offload cascade")?;
        let line = format!("CASCADE-POLICY batch={batch} from={old} to={policy}");
        *old = policy;
        demo_log!(info, KEY, "{line}");
        Ok(line)
    }

    /// The fields `she-offload status` adds.
    pub(super) fn status(&self) -> String {
        let s = self.state();
        format!(
            "cascade={} batch={} last_cascade={}",
            s.policy.map_or("idle".into(), |p| p.to_string()),
            s.last_batch,
            s.last.as_deref().unwrap_or("-")
        )
    }

    /// Run `batch`, which [`Runner::begin`] took.
    pub(super) async fn run(
        &self,
        sbi: Result<&SbiClient, &String>,
        cfg: &EecClientConfig,
        batch: Batch,
    ) {
        let line = match self.classify_all(sbi, cfg, batch).await {
            Ok(summary) => {
                let line = summary.line(batch.id);
                demo_log!(info, KEY, "{line}");
                line
            }
            Err(e) => {
                let line = format!("CASCADE-ABORT batch={} {e}", batch.id);
                demo_log!(error, KEY, "{line}");
                line
            }
        };
        let mut s = self.state();
        s.policy = None;
        s.last = Some(line);
    }

    /// One line per sample of `batch`, and their counts, or why it stopped.
    async fn classify_all(
        &self,
        sbi: Result<&SbiClient, &String>,
        cfg: &EecClientConfig,
        batch: Batch,
    ) -> Result<Summary, String> {
        let sbi = sbi.map_err(|e| format!("eec-client: {e}"))?;
        let mut summary = Summary::default();
        for (n, sample) in (0u32..).zip(&self.heldout[..batch.count]) {
            let started = tokio::time::Instant::now();
            let policy = self.state().policy.unwrap_or(batch.policy);
            let o = classify(
                sbi,
                cfg,
                &self.gate,
                &self.small,
                policy,
                batch.id,
                n,
                sample,
            )
            .await
            .ok_or_else(|| format!("n={n}: the small model has no finite answer"))?;
            demo_log!(info, KEY, "{}", o.line(&self.gate));
            summary.add(&o);
            match o.route {
                Route::Escalated { .. } => {
                    tokio::time::sleep_until(started + ESCALATION_SPACING).await;
                }
                Route::Kept(_) => tokio::task::yield_now().await,
            }
        }
        Ok(summary)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Arc;

    use nextgsim_semantic::d443a_cascade::{WireSample, SMALL_SHA256, TAU_PERCENT};

    use super::*;

    /// A sample the small model has no finite answer for ends the batch: the
    /// line names it, nothing is counted, and neither it nor a later sample
    /// asks the EES. The committed samples cannot do this, so one is replaced.
    #[tokio::test]
    async fn a_sample_without_a_finite_answer_aborts_the_batch_474() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let ees = format!("http://{}", listener.local_addr().unwrap());
        let asked = Arc::new(AtomicU32::new(0));
        let count = asked.clone();
        tokio::spawn(async move {
            while listener.accept().await.is_ok() {
                count.fetch_add(1, Ordering::SeqCst);
            }
        });
        let cfg: EecClientConfig = serde_yaml::from_str(&format!(
            "ees: \"{ees}\"\neec_id: eec-474\ndevice: lo\neass: [eas-local]\n"
        ))
        .unwrap();
        let sbi = nextgsim_she::d443a::ees_client(None, None, Duration::from_secs(1))
            .await
            .unwrap();
        let block = format!("small_sha256: {SMALL_SHA256}\ntau_percent: {TAU_PERCENT}\n");
        let mut runner = Runner::new(&serde_yaml::from_str(&block).unwrap()).unwrap();
        let good = std::mem::replace(
            &mut runner.heldout[0].1,
            WireSample::from_features(&[f32::MAX; 128]),
        );
        let mut batch = Batch {
            id: 1,
            count: 3,
            policy: Policy::AlwaysOffload,
        };
        runner.begin(batch).unwrap();
        runner.run(Ok(&sbi), &cfg, batch).await;
        assert_eq!(
            runner.status(),
            "cascade=idle batch=1 last_cascade=CASCADE-ABORT batch=1 n=0: the small model has no \
             finite answer"
        );
        assert_eq!(asked.load(Ordering::SeqCst), 0);

        // Not the first sample: the ones before it give no summary either.
        let bad = std::mem::replace(&mut runner.heldout[0].1, good.clone());
        let second = std::mem::replace(&mut runner.heldout[1].1, bad);
        (batch.id, batch.policy) = (2, Policy::UeOnly);
        runner.begin(batch).unwrap();
        runner.run(Ok(&sbi), &cfg, batch).await;
        assert!(runner.status().contains("CASCADE-ABORT batch=2 n=1: "));

        // The control: with its own samples the same runner asks the EES.
        runner.heldout[1].1 = second;
        (batch.id, batch.policy) = (3, Policy::AlwaysOffload);
        runner.begin(batch).unwrap();
        runner.run(Ok(&sbi), &cfg, batch).await;
        assert!(runner.status().contains("CASCADE-SUMMARY batch=3 n=3 "));
        assert!(asked.load(Ordering::SeqCst) >= 1);
    }
}
