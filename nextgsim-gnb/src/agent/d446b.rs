//! Demo D446B (nextgsim#484): two agents with opposing QoS intents on one UE's
//! downlink flow, arbitrated by the gNB's agent coordinator into exactly one
//! Npcf_PolicyAuthorization_Create, which the core enforces at the UPF as an
//! MBR.
//!
//! - **The contest.** At the first tick that finds the cell serving a UE in mode
//!   `arbitrated`, `premium-qos` (e.g. `premium-1`, priority 5, `marBwDl` above
//!   the link) and `fair-share` (e.g. `fair-1`, priority 8, the cap) each submit
//!   `AdjustQos target=ue:<ipv4>/dl`. Both write `QosFlow:ue:<ipv4>/dl`, so the
//!   coordinator's queue (PriorityBased) keeps the higher priority and
//!   supersedes or blocks the other. `process_intents_full` then runs exactly
//!   once and executes the winner alone. The priorities are configured policy,
//!   non-normative.
//! - **The actuation.** The winner's `marBwDl` becomes one
//!   Npcf_PolicyAuthorization_Create (TS 29.514 §4.2.2) to the configured PCF
//!   ([`af_request_json`]). The gNB acts as a trusted AF with no token, the UE
//!   address comes from config, and nothing serves `notifUri` (honesty labels
//!   of the demo). The POST runs in a spawned task; its result returns to the
//!   Agent task as an `AgentMessage::ActuationResult` routed by owner
//!   ([`D446b::owns`]).
//! - **Retries.** Only when nothing can have taken effect: the PCF was not
//!   reachable, or it answered 500 `PDU_SESSION_NOT_AVAILABLE` (the UE's session
//!   is not bound yet, TS 29.514 §4.2.2.2). Then the same request goes again at
//!   the first tick at least [`RETRY_BACKOFF`] after the failure that finds a
//!   UE served, [`MAX_POST_ATTEMPTS`] in all. A retry still pending when the
//!   mode leaves `arbitrated` is cancelled (audited `Cancelled`) and never
//!   fires, not even after a switch back. A timeout, another 5xx or a 2xx other
//!   than 201 may have taken effect: final, `ActuationUnknown`. A 4xx is final,
//!   `ActuationFailed`.
//! - **A switch while a POST is out.** The POST completes; its result is
//!   audited `ActuationLate` with the mode it arrived in, never as a success or
//!   failure of a demo that is no longer arbitrating, and nothing follows it.
//!
//! **Stated limits.**
//! - The UE is matched by "the cell serves a UE", not by `ue_ipv4`: the gNB
//!   cannot see the NAS-assigned address. A session not yet bound at the PCF is
//!   covered by pcfd's 500 `PDU_SESSION_NOT_AVAILABLE`, which is retried.
//! - Nothing deletes the app session: not a switch to `no-agents`, and not a
//!   gNB shutdown (no Npcf_PolicyAuthorization_Delete). It lives until the PDU
//!   session is released; a second run against the same core creates a second
//!   app session.
//!
//! Every step is audited in the agent demos' shared audit ([`super::audit`],
//! `nr-cli <gnb> agent-audit [--json]`) with the `[demo:d446b-agent-mbr]`
//! prefix. Nothing runs unless the demo is active in mode `arbitrated`; its
//! agents are registered with the coordinator only then.

use nextgsim_agent::{
    AgentCapabilities, AgentCoordinator, AgentId, AgentType, ConflictResolutionOutcome, Intent,
    IntentStatus, IntentType,
};
use nextgsim_common::config::{AgentRuleConfig, AgentRuleKind, PolicyAuthorizationConfig};
use nextgsim_sbi_client::{SbiClientConfig, SbiError, SbiResponse};
use serde_json::{json, Value};

use crate::demo::D446B_KEY;

use super::audit::Audit;

/// The least time between a failure that signalled nothing and its retry.
pub const RETRY_BACKOFF: std::time::Duration = std::time::Duration::from_secs(2);

/// The mode in which the agents run.
pub const MODE_ARBITRATED: &str = "arbitrated";

/// How many times one decision is POSTed at most: the first attempt and the
/// retries after a failure that signalled nothing.
pub const MAX_POST_ATTEMPTS: u32 = 3;

/// The Npcf_PolicyAuthorization collection (TS 29.514 §5.3.2).
pub const APP_SESSIONS_PATH: &str = "/npcf-policyauthorization/v1/app-sessions";

/// The media component's `qosReference`: pcfd reads a numeric one as the 5QI
/// (a nextgcore convention, not TS 29.514's), so the rule stays on the default
/// 5QI 9.
pub const QOS_REFERENCE: &str = "9";

/// The `ActuationResult` detail prefix of a final refusal (audited
/// `ActuationFailed`); any other final failure is `ActuationUnknown`.
pub const REJECTED: &str = "rejected: ";

/// The `ActuationResult` detail prefix of an outcome that may have taken effect.
pub const UNKNOWN: &str = "unknown: ";

/// The intent parameter carrying the agent's requested downlink MBR.
const PARAM_MAR_BW_DL: &str = "mar_bw_dl";

/// The client D446B POSTs with: h2c, no OAuth2 (the gNB is a trusted AF and
/// sends no Authorization header), one attempt (a POST is never retried by the
/// client), `timeout` per attempt.
pub fn client_config(timeout: std::time::Duration) -> SbiClientConfig {
    SbiClientConfig {
        timeout,
        oauth2: None,
        ..SbiClientConfig::default()
    }
}

/// The timeout of a production POST.
pub const POST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// The body of the Npcf_PolicyAuthorization_Create request
/// (`AppSessionContextReqData`, TS 29.514 §5.6.2.3) asking for `mar_bw_dl` on
/// the configured downlink flow of the configured UE. `notifUri` and `suppFeat`
/// are mandatory; the one media component carries the MBR and the flow.
pub fn af_request_json(pa: &PolicyAuthorizationConfig, mar_bw_dl: &str) -> Value {
    json!({
        "notifUri": pa.notif_uri,
        "suppFeat": "0",
        "ueIpv4": pa.ue_ipv4.to_string(),
        "medComponents": {
            "1": {
                "medCompN": 1,
                "qosReference": QOS_REFERENCE,
                "marBwDl": mar_bw_dl,
                "fStatus": "ENABLED",
                "medSubComps": {
                    "1": { "fNum": 1, "fDescs": [pa.flow_description] }
                }
            }
        }
    })
}

/// What one POST came to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PostOutcome {
    /// 201: the app session exists, with this id (the `Location` header's last
    /// segment) when the PCF named one.
    Created(Option<String>),
    /// Nothing can have taken effect; the request may go again.
    NotSignalled(String),
    /// Refused; final.
    Rejected(String),
    /// May have taken effect; final.
    Unknown(String),
}

impl PostOutcome {
    /// Classifies the sbi-client's answer to the POST.
    pub fn from_response(res: &Result<SbiResponse, SbiError>) -> Self {
        let resp = match res {
            Ok(resp) => resp,
            // Nothing was sent: the connection was never made.
            Err(e @ SbiError::Connect { .. }) => return Self::NotSignalled(e.to_string()),
            // Sent, and the answer did not come (or came broken): it may have
            // been acted on.
            Err(e @ (SbiError::Timeout(_) | SbiError::Http2(_) | SbiError::BodyTooLarge(_))) => {
                return Self::Unknown(e.to_string())
            }
            // The producer refused, or the request could not be made here (a
            // bad URI, TLS, token or body): retrying changes nothing.
            Err(e) => return Self::Rejected(e.to_string()),
        };
        let status = resp.status.as_u16();
        let cause = resp
            .json::<Value>()
            .ok()
            .and_then(|v| v.get("cause").and_then(Value::as_str).map(str::to_string));
        let with_cause = |what: &str| match &cause {
            Some(c) => format!("{status} {c}"),
            None => format!("{status} {what}"),
        };
        match status {
            201 => Self::Created(
                resp.headers
                    .get("location")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|l| l.rsplit('/').next())
                    .filter(|id| !id.is_empty())
                    .map(str::to_string),
            ),
            500 if cause.as_deref() == Some("PDU_SESSION_NOT_AVAILABLE") => {
                Self::NotSignalled(with_cause(""))
            }
            400..=499 => Self::Rejected(with_cause("(no cause)")),
            _ => Self::Unknown(with_cause("(no cause)")),
        }
    }

    /// The `ActuationResult` fields: `(success, signalled, detail)`.
    pub fn actuation(&self) -> (bool, bool, String) {
        match self {
            Self::Created(id) => (
                true,
                true,
                format!("201 Created, appSessionId={}", id.as_deref().unwrap_or("-")),
            ),
            Self::NotSignalled(d) => (false, false, d.clone()),
            Self::Rejected(d) => (false, true, format!("{REJECTED}{d}")),
            Self::Unknown(d) => (false, true, format!("{UNKNOWN}{d}")),
        }
    }
}

/// One POST for the Agent task to send.
#[derive(Debug, Clone, PartialEq)]
pub struct Post {
    /// The executed intent the POST actuates: the `ActuationResult` owner key.
    pub intent_id: String,
    /// `{pcf_uri}/npcf-policyauthorization/v1/app-sessions`.
    pub uri: String,
    /// [`af_request_json`].
    pub body: Value,
    /// 1-based, at most [`MAX_POST_ATTEMPTS`].
    pub attempt: u32,
}

#[derive(Debug, Clone)]
struct Decision {
    intent_id: String,
    agent: String,
    mar_bw_dl: String,
}

/// The demo's agents on one gNB.
#[derive(Debug)]
pub struct D446b {
    fair: AgentRuleConfig,
    premium: AgentRuleConfig,
    pa: PolicyAuthorizationConfig,
    audit: Audit,
    registered: bool,
    decision: Option<Decision>,
    in_flight: Option<String>,
    attempts: u32,
    done: bool,
    seen_conflicts: usize,
    retry_backoff: std::time::Duration,
    retry_at: Option<std::time::Instant>,
}

impl D446b {
    /// The demo from the gNB config: the first `fair-share` and the first
    /// `premium-qos` agent, and the `policy_authorization:` block. `None` when
    /// any of the three is missing (the startup check refuses that config while
    /// the demo is active).
    pub fn from_config(
        agents: &[AgentRuleConfig],
        pa: Option<&PolicyAuthorizationConfig>,
        audit: Audit,
    ) -> Option<Self> {
        let pick = |k| agents.iter().find(|a| a.kind == k).cloned();
        Some(Self {
            fair: pick(AgentRuleKind::FairShare)?,
            premium: pick(AgentRuleKind::PremiumQos)?,
            pa: pa?.clone(),
            audit,
            registered: false,
            decision: None,
            in_flight: None,
            attempts: 0,
            done: false,
            seen_conflicts: 0,
            retry_backoff: RETRY_BACKOFF,
            retry_at: None,
        })
    }

    /// The contested resource: the configured UE's downlink flow.
    pub fn target(&self) -> String {
        format!("ue:{}/dl", self.pa.ue_ipv4)
    }

    /// Whether `intent_id` is this demo's POST in flight: its
    /// `ActuationResult` is this demo's to audit.
    pub fn owns(&self, intent_id: &str) -> bool {
        self.in_flight.as_deref() == Some(intent_id)
    }

    /// Whether the demo has reached a final outcome.
    pub fn is_done(&self) -> bool {
        self.done
    }

    fn record(&self, event: &str, agent: &str, detail: String) {
        super::audit::record(&self.audit, D446B_KEY, event, agent, detail);
    }

    /// One Agent tick in demo `mode` (`None` when the demo is not active).
    /// `served`: the cell serves a UE. The POST to send, if any: the first after
    /// the arbitration, or a retry; never a second while one is in flight.
    pub fn on_tick(
        &mut self,
        coordinator: &mut AgentCoordinator,
        now: std::time::Instant,
        served: bool,
        mode: Option<&str>,
    ) -> Option<Post> {
        if mode != Some(MODE_ARBITRATED) {
            self.cancel_retry(mode);
            return None;
        }
        if self.done || self.in_flight.is_some() || !served {
            return None;
        }
        if self.retry_at.is_some_and(|at| now < at) {
            return None;
        }
        if self.decision.is_none() {
            self.arbitrate(coordinator, false);
        }
        self.next_post()
    }

    /// Overrides [`RETRY_BACKOFF`] (tests).
    #[cfg(test)]
    pub fn set_retry_backoff(&mut self, backoff: std::time::Duration) {
        self.retry_backoff = backoff;
    }

    /// A retry pending when the mode leaves `arbitrated` never fires.
    fn cancel_retry(&mut self, mode: Option<&str>) {
        if self.done || self.in_flight.is_some() || self.retry_at.is_none() {
            return;
        }
        self.done = true;
        self.retry_at = None;
        let agent = self
            .decision
            .as_ref()
            .map_or_else(|| "-".to_string(), |d| d.agent.clone());
        self.record(
            "Cancelled",
            &agent,
            format!(
                "retry {}/{MAX_POST_ATTEMPTS} cancelled: mode {}",
                self.attempts + 1,
                mode.unwrap_or("off")
            ),
        );
    }

    /// The contest: both agents submit, in the configured order (premium
    /// first) or reversed, and the coordinator executes the winner once.
    fn arbitrate(&mut self, coordinator: &mut AgentCoordinator, fair_first: bool) {
        if !self.registered {
            for a in [&self.premium, &self.fair] {
                coordinator.register_agent(
                    AgentId::new(&a.id),
                    AgentType::Qos,
                    AgentCapabilities {
                        read_state: true,
                        trigger_actions: true,
                        ..Default::default()
                    },
                );
            }
            self.registered = true;
        }
        let target = self.target();
        let mut order = [self.premium.clone(), self.fair.clone()];
        if fair_first {
            order.reverse();
        }
        // (intent id, agent id, requested MBR)
        let mut ours: Vec<(String, String, String)> = Vec::new();
        for a in &order {
            let mbr = a.mar_bw_dl.clone().unwrap_or_default();
            let intent = Intent::new(AgentId::new(&a.id), IntentType::AdjustQos)
                .with_target(target.clone())
                .with_param(PARAM_MAR_BW_DL, mbr.clone())
                .with_priority(a.priority());
            ours.push((intent.id.clone(), a.id.clone(), mbr.clone()));
            self.record(
                "IntentSubmitted",
                &a.id,
                format!(
                    "AdjustQos target={target} marBwDl={mbr} priority={}",
                    a.priority()
                ),
            );
            // A loss to the queued intent comes back as Err and is audited
            // from the notifications below; anything else is a refusal here.
            if let Err(e) = coordinator.submit_intent(intent) {
                if !e.starts_with("Intent blocked by conflict") {
                    self.record("Rejected", &a.id, e);
                }
            }
        }
        let agent_of = |id: &str| {
            ours.iter()
                .find(|(i, _, _)| i == id)
                .map(|(_, a, _)| a.clone())
        };
        let log = coordinator.conflict_log();
        let fresh: Vec<_> = log[self.seen_conflicts.min(log.len())..].to_vec();
        self.seen_conflicts = log.len();
        for c in fresh {
            let (Some(a), Some(b)) = (agent_of(&c.intent_a), agent_of(&c.intent_b)) else {
                continue;
            };
            let on: Vec<String> = c
                .contested_resources
                .iter()
                .map(|r| format!("{:?}:{}", r.kind, r.id))
                .collect();
            self.record(
                "ConflictDetected",
                &a,
                format!("{a} vs {b} on {}", on.join(",")),
            );
            let winner = match c.resolution {
                Some(ConflictResolutionOutcome::WinnerA) => Some(&a),
                Some(ConflictResolutionOutcome::WinnerB) => Some(&b),
                _ => None,
            };
            if let Some(w) = winner {
                self.record(
                    "Resolved",
                    w,
                    format!("winner {w} (PriorityBased; priorities are configured policy)"),
                );
            }
        }
        for n in coordinator.take_blocked_notifications() {
            let (Some(loser), Some(winner)) =
                (agent_of(&n.intent_id), agent_of(&n.winner_intent_id))
            else {
                continue;
            };
            let event = if n.reason.starts_with("Superseded") {
                "Superseded"
            } else {
                "Blocked"
            };
            self.record(event, &loser, format!("by {winner}: not executed"));
        }
        // Exactly once per arbitration: the queue holds only the winner.
        for result in coordinator.process_intents_full() {
            let Some((_, agent, mbr)) = ours.iter().find(|(i, _, _)| *i == result.intent_id) else {
                continue;
            };
            if result.status == IntentStatus::Success {
                self.record(
                    "Executed",
                    agent,
                    format!(
                        "AdjustQos {target} marBwDl={mbr}: Npcf_PolicyAuthorization_Create to {}",
                        self.pa.pcf_uri
                    ),
                );
                self.decision = Some(Decision {
                    intent_id: result.intent_id.clone(),
                    agent: agent.clone(),
                    mar_bw_dl: mbr.clone(),
                });
            } else {
                self.record(
                    "Failed",
                    agent,
                    result
                        .message
                        .clone()
                        .unwrap_or_else(|| format!("{:?}", result.status)),
                );
            }
        }
        if self.decision.is_none() {
            self.done = true;
        }
    }

    fn next_post(&mut self) -> Option<Post> {
        let d = self.decision.clone()?;
        self.retry_at = None;
        self.attempts += 1;
        self.in_flight = Some(d.intent_id.clone());
        let uri = format!(
            "{}{APP_SESSIONS_PATH}",
            self.pa.pcf_uri.trim_end_matches('/')
        );
        nextgsim_demo::demo_log!(
            info,
            D446B_KEY,
            "Npcf_PolicyAuthorization_Create POST {uri} ueIpv4={} marBwDl={} for {} \
             (attempt {}/{MAX_POST_ATTEMPTS})",
            self.pa.ue_ipv4,
            d.mar_bw_dl,
            d.agent,
            self.attempts
        );
        Some(Post {
            intent_id: d.intent_id,
            uri,
            body: af_request_json(&self.pa, &d.mar_bw_dl),
            attempt: self.attempts,
        })
    }

    /// Audits the outcome of this demo's POST `intent_id`, arriving at `now` in
    /// demo `mode`. Returns `false`, auditing nothing, for any other intent.
    /// A result arriving after the mode left `arbitrated` is late: audited as
    /// such and final.
    pub fn on_actuation(
        &mut self,
        intent_id: &str,
        success: bool,
        signalled: bool,
        detail: &str,
        now: std::time::Instant,
        mode: Option<&str>,
    ) -> bool {
        if !self.owns(intent_id) {
            return false;
        }
        self.in_flight = None;
        let agent = self
            .decision
            .as_ref()
            .map_or_else(|| "-".to_string(), |d| d.agent.clone());
        let n = self.attempts;
        if mode != Some(MODE_ARBITRATED) {
            self.done = true;
            let mode = mode.unwrap_or("off");
            nextgsim_demo::demo_log!(
                warn,
                D446B_KEY,
                "late result for intent {intent_id} after the switch to mode {mode}: {detail}"
            );
            self.record(
                "ActuationLate",
                &agent,
                format!(
                    "intent {intent_id} attempt {n}/{MAX_POST_ATTEMPTS} answered in mode {mode}: \
                     {detail}"
                ),
            );
            return true;
        }
        let (event, note) = if success {
            self.done = true;
            ("ActuationSucceeded", String::new())
        } else if !signalled {
            if n < MAX_POST_ATTEMPTS {
                self.retry_at = Some(now + self.retry_backoff);
                (
                    "ActuationFailed",
                    format!(
                        "; not signalled, retried in {} ms or later",
                        self.retry_backoff.as_millis()
                    ),
                )
            } else {
                self.done = true;
                (
                    "ActuationFailed",
                    "; not signalled, attempts exhausted".to_string(),
                )
            }
        } else {
            self.done = true;
            let event = if detail.starts_with(REJECTED) {
                "ActuationFailed"
            } else {
                "ActuationUnknown"
            };
            (event, String::new())
        };
        self.record(
            event,
            &agent,
            format!("intent {intent_id} attempt {n}/{MAX_POST_ATTEMPTS}: {detail}{note}"),
        );
        true
    }
}

#[cfg(test)]
mod tests;
