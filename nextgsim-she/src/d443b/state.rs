//! The UE's cached selection and its re-rank on notifications. Pure: no
//! I/O, so every rule is a unit test.
//!
//! The rule (TS 23.558 §8.5.2.3.3 step 2 lets the EEC pick among the
//! discovered EASes; this rule is the demo's, non-normative): an ENABLED EAS
//! replaces the current one when its estimate
//! ([`estimate_ms`](super::notify::estimate_ms)) is **strictly** below the
//! current one's latency (eesd's `achievableLatency` for a selected EAS, the
//! estimate for a notified one). A tie keeps the current EAS, and an EAS
//! without an estimate never wins. In the demo eas-local-2 (maxRespTime 8,
//! compute 1) is 9 against eas-regional's 13: a 4 ms margin.

use std::collections::BTreeMap;
use std::net::IpAddr;

use crate::d443a::eel::Selected;

use super::notify::{Event, Status};

/// The EAS jobs go to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Current {
    pub eas_id: String,
    pub ip: IpAddr,
    /// eesd's `achievableLatency`, or the estimate it was switched in with.
    pub latency_ms: Option<u32>,
    /// eesd's `budgetSrc`, or `notify` for a notified EAS.
    pub src: Option<String>,
}

/// An ENABLED EAS the UE was notified of.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Candidate {
    ip: Option<IpAddr>,
    estimate_ms: Option<u32>,
}

/// What a notification asks of the caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// Nothing changes.
    None,
    /// Jobs now go to `to` (already applied).
    Switch { from: String, to: String },
    /// The current EAS `from` is gone: re-select at the EES.
    Reselect { from: String },
}

/// The cached selection and what the notifications said.
#[derive(Debug, Default, Clone)]
pub struct Lifecycle {
    current: Option<Current>,
    candidates: BTreeMap<String, Candidate>,
}

impl Lifecycle {
    /// The EAS jobs go to, if any.
    pub fn current(&self) -> Option<&Current> {
        self.current.as_ref()
    }

    /// Forget the selection (a re-select found none, or the demo left
    /// Act 2); the candidates are kept.
    pub fn clear(&mut self) {
        self.current = None;
    }

    /// The EES selected `sel` (first wins). Returns the EAS jobs go to after
    /// a re-rank against the notified candidates: `Some((selected, better))`
    /// when a candidate beats the selection.
    pub fn on_selected(&mut self, sel: &Selected) -> Option<(String, String)> {
        let Some(ip) = sel.ip else {
            self.current = None;
            return None;
        };
        self.current = Some(Current {
            eas_id: sel.eas_id.clone(),
            ip,
            latency_ms: sel.achievable_latency_ms,
            src: sel.budget_src.clone(),
        });
        let best = self
            .candidates
            .iter()
            .filter(|(id, _)| **id != sel.eas_id)
            .filter_map(|(id, c)| Some((id.clone(), c.ip?, c.estimate_ms?)))
            .min_by_key(|(_, _, est)| *est)?;
        self.beats(best.2).then(|| {
            let from = sel.eas_id.clone();
            self.switch_to(best.0.clone(), best.1, best.2);
            (from, best.0)
        })
    }

    /// Apply one notified entry.
    pub fn on_event(&mut self, ev: &Event) -> Action {
        match ev.status {
            Status::Enabled => {
                self.candidates.insert(
                    ev.eas_id.clone(),
                    Candidate {
                        ip: ev.ip,
                        estimate_ms: ev.estimate_ms,
                    },
                );
                let Some(cur) = &self.current else {
                    return Action::None;
                };
                if cur.eas_id == ev.eas_id {
                    return Action::None;
                }
                match (ev.ip, ev.estimate_ms) {
                    (Some(ip), Some(est)) if self.beats(est) => {
                        let from = cur.eas_id.clone();
                        self.switch_to(ev.eas_id.clone(), ip, est);
                        Action::Switch {
                            from,
                            to: ev.eas_id.clone(),
                        }
                    }
                    _ => Action::None,
                }
            }
            Status::Disabled => {
                self.candidates.remove(&ev.eas_id);
                match &self.current {
                    Some(cur) if cur.eas_id == ev.eas_id => Action::Reselect {
                        from: cur.eas_id.clone(),
                    },
                    _ => Action::None,
                }
            }
            Status::Other(_) => Action::None,
        }
    }

    /// `eas_id` left jobs unanswered: forget what a notification said of it,
    /// so that the re-selection is not re-ranked back to it. A later ENABLED
    /// notification makes it a candidate again, and the EES may still select
    /// it.
    pub fn on_unanswered(&mut self, eas_id: &str) {
        self.candidates.remove(eas_id);
    }

    /// Whether an estimate of `est` beats the current EAS (strictly).
    fn beats(&self, est: u32) -> bool {
        self.current
            .as_ref()
            .and_then(|c| c.latency_ms)
            .is_some_and(|cur| est < cur)
    }

    fn switch_to(&mut self, eas_id: String, ip: IpAddr, est: u32) {
        self.current = Some(Current {
            eas_id,
            ip,
            latency_ms: Some(est),
            src: Some("notify".into()),
        });
    }
}
