//! The cascade run's gate at the UE (nextgsim#474). **Non-normative.**
//!
//! For each sample the UE runs the small model. It keeps that answer when it
//! is confident enough, or when the policy says so. Otherwise it asks the EES
//! for a selection ([`eec::select`]) and sends the sample to the first
//! `discoveredEas`, unless eesd's `achievableLatency` is missing or beyond the
//! UE's deadline. Every sample ends with a label: whatever goes wrong on the
//! way, the local one is kept and the reason is logged.
//!
//! The deadline here is the UE's own check of eesd's budget. eesd filters on
//! its local policy first, and answers 404 if nothing fits that.

use std::fmt;
use std::net::SocketAddr;
use std::str::FromStr;
use std::time::Duration;

use nextgsim_common::config::EecClientConfig;
use nextgsim_sbi_client::SbiClient;
use nextgsim_semantic::d443a_cascade::{Decision, Labelled, LinearModel};

use super::eec;
use super::eel::Selected;
use super::infer::{self, AskError, Request};

/// Which samples may leave the UE.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Policy {
    /// Those the small model is not confident about.
    #[default]
    Cascade,
    /// None (a baseline).
    UeOnly,
    /// All (a baseline). The budget is still checked.
    AlwaysOffload,
}

impl fmt::Display for Policy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Cascade => "cascade",
            Self::UeOnly => "ue-only",
            Self::AlwaysOffload => "always-offload",
        })
    }
}

impl FromStr for Policy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "cascade" => Ok(Self::Cascade),
            "ue-only" => Ok(Self::UeOnly),
            "always-offload" => Ok(Self::AlwaysOffload),
            _ => Err(format!("policy {s:?}: cascade, ue-only or always-offload")),
        }
    }
}

/// The UE's side of the gate.
#[derive(Debug, Clone, PartialEq)]
pub struct Gate {
    /// Below this confidence the UE wants a second opinion.
    pub tau: f64,
    /// The largest `achievableLatency` (ms) the UE accepts.
    pub deadline_ms: u32,
    /// The EASes' infer port.
    pub infer_port: u16,
    /// How long an answer may take. Separate from `deadline_ms`, which judges
    /// the prediction: a slow host must not turn an answer into a decline.
    pub answer_timeout: Duration,
}

/// Why a sample stays at the UE.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Keep {
    /// The policy keeps every sample.
    Policy,
    /// The confidence is at least `tau`.
    Confident,
    /// The EES gave no selection ([`eec::select`]'s reason).
    Ees(String),
    /// The selected EAS has no address.
    NoAddress,
    /// The selection states no `achievableLatency`.
    NoBudget,
    /// The `achievableLatency` (ms) is beyond the deadline.
    Deadline(u32),
}

/// Where an escalated sample goes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Target {
    pub eas_id: String,
    pub addr: SocketAddr,
    /// eesd's `achievableLatency`, ms.
    pub budget_ms: u32,
}

impl Gate {
    /// The first step: whether `policy` and the small model's `confidence` let
    /// the sample leave the UE.
    pub fn wants_help(&self, policy: Policy, confidence: f64) -> Result<(), Keep> {
        match policy {
            Policy::UeOnly => Err(Keep::Policy),
            Policy::Cascade if confidence >= self.tau => Err(Keep::Confident),
            Policy::Cascade | Policy::AlwaysOffload => Ok(()),
        }
    }

    /// The second step: whether the EES's selection is good enough.
    pub fn admit(&self, selection: Result<Vec<Selected>, String>) -> Result<Target, Keep> {
        let selection = selection.map_err(Keep::Ees)?;
        let first = selection
            .into_iter()
            .next()
            .ok_or_else(|| Keep::Ees("no-discovered-eas".into()))?;
        let budget_ms = first.achievable_latency_ms.ok_or(Keep::NoBudget)?;
        if budget_ms > self.deadline_ms {
            return Err(Keep::Deadline(budget_ms));
        }
        let ip = first.ip.ok_or(Keep::NoAddress)?;
        Ok(Target {
            eas_id: first.eas_id,
            addr: SocketAddr::new(ip, self.infer_port),
            budget_ms,
        })
    }
}

/// What happened to a sample.
#[derive(Debug, Clone, PartialEq)]
pub enum Route {
    /// It stayed at the UE.
    Kept(Keep),
    /// It was sent to the target.
    Escalated {
        target: Target,
        /// The EAS's label and confidence, and the round trip (ms).
        answer: Result<(u8, f32, u32), AskError>,
    },
}

/// One classified sample.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    pub batch: u32,
    pub n: u32,
    pub policy: Policy,
    pub truth: u8,
    pub local: Decision,
    pub route: Route,
}

impl Outcome {
    /// The label the UE ends up with: the EAS's if it answered, else its own.
    pub fn label(&self) -> u8 {
        match &self.route {
            Route::Escalated {
                answer: Ok((label, ..)),
                ..
            } => *label,
            _ => self.local.label,
        }
    }

    /// The log line (after the `[demo:<key>]` prefix). Every value is one word,
    /// so a scorer can split it at spaces and `=`.
    pub fn line(&self, gate: &Gate) -> String {
        let deadline = gate.deadline_ms;
        let route = match &self.route {
            Route::Kept(Keep::Deadline(budget)) => {
                format!("decision=keep reason=deadline budget={budget} deadline={deadline}")
            }
            Route::Kept(keep) => format!(
                "decision=keep reason={}",
                match keep {
                    Keep::Policy => "policy".into(),
                    Keep::Confident => "confident".into(),
                    Keep::NoAddress => "eas-without-address".into(),
                    Keep::NoBudget => "no-budget".into(),
                    Keep::Deadline(_) => "deadline".into(),
                    Keep::Ees(why) => one_word(why),
                }
            ),
            Route::Escalated { target, answer } => {
                let result = match answer {
                    Ok((label, conf, rtt)) => {
                        format!("result=answered rtt={rtt} remote={label}/{conf:.6}")
                    }
                    Err(AskError::NoAnswer(why)) => {
                        format!("result=no-answer why={}", one_word(why))
                    }
                    Err(AskError::BadAnswer(why)) => {
                        format!("result=bad-answer why={}", one_word(why))
                    }
                };
                format!(
                    "decision=escalate eas={} budget={} deadline={deadline} {result}",
                    one_word(&target.eas_id),
                    target.budget_ms
                )
            }
        };
        format!(
            "CASCADE batch={} n={} policy={} truth={} local={}/{:.6} {route} final={}",
            self.batch,
            self.n,
            self.policy,
            self.truth,
            self.local.label,
            self.local.confidence,
            self.label()
        )
    }
}

/// `text` with no whitespace, `=` or control character, so that nothing the
/// network sent can add a field to a line or a line to the log.
fn one_word(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c.is_whitespace() || c.is_control() || c == '=' {
                '_'
            } else {
                c
            }
        })
        .collect()
}

/// Classify sample `n` of batch `batch` under `policy`. `None`, and nothing is
/// asked, if the small model has no finite answer for it.
#[allow(clippy::too_many_arguments)] // what one sample needs, all distinct
pub async fn classify(
    client: &SbiClient,
    cfg: &EecClientConfig,
    gate: &Gate,
    small: &LinearModel,
    policy: Policy,
    batch: u32,
    n: u32,
    (truth, sample): &Labelled,
) -> Option<Outcome> {
    let local = small.infer(&sample.features())?;
    let route = match gate.wants_help(policy, local.confidence) {
        Err(keep) => Route::Kept(keep),
        Ok(()) => match gate.admit(eec::select(client, cfg).await) {
            Err(keep) => Route::Kept(keep),
            Ok(target) => {
                let request = Request {
                    batch,
                    n,
                    sample: sample.clone(),
                };
                let answer = infer::ask(
                    target.addr,
                    cfg.device.as_deref(),
                    &target.eas_id,
                    &request,
                    gate.answer_timeout,
                )
                .await
                .map(|(r, rtt)| (r.label, r.confidence, rtt));
                Route::Escalated { target, answer }
            }
        },
    };
    Some(Outcome {
        batch,
        n,
        policy,
        truth: *truth,
        local,
        route,
    })
}

/// A batch's counts, for its summary line.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Summary {
    pub n: u32,
    pub escalated: u32,
    pub answered: u32,
    pub no_answer: u32,
    pub bad_answer: u32,
    pub declined_deadline: u32,
    /// The gate wanted help and got no target, for another reason.
    pub declined_other: u32,
    pub correct: u32,
    /// Correct answers had every sample stayed at the UE.
    pub correct_ue_only: u32,
}

impl Summary {
    /// Count `o`.
    pub fn add(&mut self, o: &Outcome) {
        self.n += 1;
        self.correct += u32::from(o.label() == o.truth);
        self.correct_ue_only += u32::from(o.local.label == o.truth);
        match &o.route {
            Route::Kept(Keep::Policy | Keep::Confident) => {}
            Route::Kept(Keep::Deadline(_)) => self.declined_deadline += 1,
            Route::Kept(Keep::Ees(_) | Keep::NoAddress | Keep::NoBudget) => {
                self.declined_other += 1;
            }
            Route::Escalated { answer, .. } => {
                self.escalated += 1;
                match answer {
                    Ok(_) => self.answered += 1,
                    Err(AskError::NoAnswer(_)) => self.no_answer += 1,
                    Err(AskError::BadAnswer(_)) => self.bad_answer += 1,
                }
            }
        }
    }

    /// The summary line of batch `batch`.
    pub fn line(&self, batch: u32) -> String {
        format!(
            "CASCADE-SUMMARY batch={batch} n={} escalated={} answered={} no_answer={} \
             bad_answer={} declined_deadline={} declined_other={} correct={} correct_ue_only={}",
            self.n,
            self.escalated,
            self.answered,
            self.no_answer,
            self.bad_answer,
            self.declined_deadline,
            self.declined_other,
            self.correct,
            self.correct_ue_only
        )
    }
}
