//! Demo D442S, sense-to-connect: the per-gNB state its parts share
//! (nextgsim#451 S2).
//!
//! senfd's SEN2 `HINT` says a tracked object is about to cross to the next
//! SenE. The SEN2 client (`crate::sene`) links the HINT's detections to a UE
//! and decides; RRC hands the UE over; NGAP reports how the preparation ended.
//! They share one [`SensingHints`], as they share `UeDistances`: a reader only
//! needs the latest value, and no task waits on another.
//!
//! **Consent.** A detection is linked to a UE only if that UE consents:
//! `sen2.link_consent.default` until `nr-cli <gnb> isac-consent <ue> on|off`
//! overrides it. RRC refreshes the *linkable* set (the connected UEs that
//! consent) every [`LINKABLE_PERIOD`], so a revoked consent stops new links
//! within that period, and the SEN2 client checks the set again when a HINT
//! arrives, so an older link is not used either. This is a gNB-local stand-in
//! for the TS 33.501 Annex V consent the UDM/UDR stores against the SUPI.
//!
//! **Hold-off.** A UE handed over on a HINT is not handed over on another for
//! [`HOLD_OFF`]; a failed or superseded preparation clears it, so a later A3
//! still hands the UE over. A released UE's consent override, hold-off and
//! pending outcome are forgotten ([`SensingHints::forget_ue`]): ids are reused.
//!
//! **Non-normative.** TS 23.137 gives a gNB sensing parameters, not results
//! (§4.5.2, §5.4.1); TS 38.413 has no sensing cause, so the handover keeps the
//! radio reason. Read only while `d442s-sense-to-connect` is active.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use serde::Serialize;
use tokio::time::Instant;

use crate::demo::D442S_KEY;

/// A HINT whose crossing is further off than this is `waiting` (ms).
pub const LEAD_MS: i64 = 1_000;
/// A HINT whose crossing passed longer ago than this is `too_late` (ms): the
/// UE's own A3 is about to fire, and a second preparation would only collide.
pub const LATE_CAP_MS: i64 = -300;
/// How long a UE handed over on a HINT is not handed over on another.
pub const HOLD_OFF: Duration = Duration::from_secs(5);
/// How long a report's links are kept: senfd answers a report's HINT in the
/// response to a later one (sen2/v0 §5.4).
pub const LINK_TTL: Duration = Duration::from_secs(5);
/// The most reports whose links are kept at once.
pub const MAX_LINKED_REPORTS: usize = 128;
/// How often RRC refreshes the linkable set.
pub const LINKABLE_PERIOD: Duration = Duration::from_secs(1);
/// With no HINT this long after the first SEN2 report, the gNB says so once.
pub const NO_HINT_AFTER: Duration = Duration::from_secs(60);
/// The most objects `isac-hints` remembers.
pub const MAX_LEDGER: usize = 64;

/// Why a HINT was not acted on: a fixed set, so the counters stay bounded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Refusal {
    /// Not a HINT sen2/v0 §5.4 allows (a member missing or of the wrong
    /// type, an integer `objectId`, ...).
    Malformed,
    /// `crossingInMs` outside [-1000, 3000].
    CrossingOutOfRange,
    /// `validation` not PASS, FAIL or UNKNOWN.
    UnknownValidation,
    /// `reportSeq` or a `detectionIds` entry names no detection of a report
    /// this gNB sent in the last [`LINK_TTL`].
    UnknownDetection,
    /// The detections link to no consenting UE.
    Unlinked,
    /// The detections link to more than one UE.
    AmbiguousLink,
    /// `validation` is not PASS.
    ValidationNotPass,
    /// `nextSenE.nci` is no configured handover neighbour.
    UnknownNci,
    /// The UE is in its hold-off.
    DuplicateInHoldoff,
    /// The crossing passed more than [`LATE_CAP_MS`] ago.
    TooLate,
}

impl Refusal {
    /// The counter label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Malformed => "malformed",
            Self::CrossingOutOfRange => "crossing_out_of_range",
            Self::UnknownValidation => "unknown_validation",
            Self::UnknownDetection => "unknown_detection",
            Self::Unlinked => "unlinked",
            Self::AmbiguousLink => "ambiguous_link",
            Self::ValidationNotPass => "validation_not_pass",
            Self::UnknownNci => "unknown_nci",
            Self::DuplicateInHoldoff => "duplicate_in_holdoff",
            Self::TooLate => "too_late",
        }
    }
}

/// What became of one HINT at the SEN2 client.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case", tag = "decision", content = "reason")]
pub enum Decision {
    /// Not acted on.
    Refused(Refusal),
    /// Linked and valid, but the crossing is beyond the lead.
    Waiting,
    /// Mode `observe`: everything passed, and nothing was done.
    Observed,
    /// Given to RRC.
    Sent,
    /// RRC's queue was full.
    Dropped,
}

/// How a hinted handover's preparation ended (NGAP).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case", tag = "outcome", content = "cause")]
pub enum Outcome {
    /// The AMF answered with a HANDOVER COMMAND, which went to the UE.
    Acted,
    /// The preparation failed (the cause as NGAP names it).
    Failed(String),
    /// A preparation of the UE was already running (its A3, say), so the
    /// hint started none.
    Superseded,
}

/// One object's latest HINT, for `isac-hints`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HintRecord {
    /// When, Unix ms.
    pub t_ms: u64,
    /// The UE it linked to, gNB-internal (absent when unlinked).
    pub ue_id: Option<i32>,
    /// The target cell (NCI), when it got that far.
    pub target_cell: Option<i32>,
    /// `crossingInMs` as received.
    pub crossing_in_ms: Option<i64>,
    /// What the client decided.
    #[serde(flatten)]
    pub decision: Decision,
    /// How the preparation ended, once it has.
    pub outcome: Option<Outcome>,
}

/// The counters `isac-hints` reports.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Counters {
    /// HINTs this gNB received with the demo active.
    pub received: u64,
    /// Refused, by reason.
    pub refused: BTreeMap<&'static str, u64>,
    /// Waiting for the lead.
    pub waiting: u64,
    /// Observed (mode `observe`).
    pub observed: u64,
    /// Given to RRC.
    pub sent: u64,
    /// Dropped at a full RRC queue.
    pub dropped: u64,
    /// Preparations that ended in a HANDOVER COMMAND.
    pub acted: u64,
    /// Preparations that failed.
    pub failed: u64,
    /// Hints a running preparation superseded.
    pub superseded: u64,
    /// Reports whose links were evicted before their TTL (the bound).
    pub links_evicted: u64,
}

#[derive(Debug, Default)]
struct Inner {
    consent_default: bool,
    overrides: HashMap<i32, bool>,
    linkable: HashSet<i32>,
    holdoff: HashMap<i32, (String, Instant)>,
    ledger: BTreeMap<String, HintRecord>,
    counters: Counters,
}

/// Demo D442S's shared state: consent, the linkable set, the hold-offs and the
/// `isac-hints` ledger. Cloning shares it.
#[derive(Debug, Clone, Default)]
pub struct SensingHints(Arc<Mutex<Inner>>);

impl SensingHints {
    /// The state for a gNB whose UEs consent by default when `consent_default`.
    pub fn new(consent_default: bool) -> Self {
        let s = Self::default();
        s.lock().consent_default = consent_default;
        s
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Override `ue_id`'s consent (`isac-consent`). It takes effect at the next
    /// linkable refresh; revoking it also drops the UE from the set now.
    pub fn set_consent(&self, ue_id: i32, on: bool) {
        let mut g = self.lock();
        g.overrides.insert(ue_id, on);
        if !on {
            g.linkable.remove(&ue_id);
        }
    }

    /// Whether `ue_id` consents.
    pub fn consents(&self, ue_id: i32) -> bool {
        let g = self.lock();
        g.overrides
            .get(&ue_id)
            .copied()
            .unwrap_or(g.consent_default)
    }

    /// Make the linkable set the UEs of `connected` that consent (RRC, every
    /// [`LINKABLE_PERIOD`]).
    pub fn refresh_linkable(&self, connected: impl IntoIterator<Item = i32>) {
        let mut g = self.lock();
        let default = g.consent_default;
        let linkable: HashSet<i32> = connected
            .into_iter()
            .filter(|u| g.overrides.get(u).copied().unwrap_or(default))
            .collect();
        g.linkable = linkable;
    }

    /// Whether a detection may be linked to `ue_id` now.
    pub fn is_linkable(&self, ue_id: i32) -> bool {
        self.lock().linkable.contains(&ue_id)
    }

    /// The object `ue_id` was handed over for, while its hold-off lasts.
    pub fn holdoff(&self, ue_id: i32, now: Instant) -> Option<String> {
        let mut g = self.lock();
        match g.holdoff.get(&ue_id) {
            Some((obj, until)) if now < *until => Some(obj.clone()),
            Some(_) => {
                g.holdoff.remove(&ue_id);
                None
            }
            None => None,
        }
    }

    /// Start `ue_id`'s hold-off for `object_id` at `now`.
    pub fn start_holdoff(&self, ue_id: i32, object_id: &str, now: Instant) {
        self.lock()
            .holdoff
            .insert(ue_id, (object_id.to_string(), now + HOLD_OFF));
    }

    /// End `ue_id`'s hold-off.
    pub fn clear_holdoff(&self, ue_id: i32) {
        self.lock().holdoff.remove(&ue_id);
    }

    /// Record what the client decided for `object_id`'s HINT.
    pub fn note(
        &self,
        object_id: &str,
        ue_id: Option<i32>,
        target_cell: Option<i32>,
        crossing_in_ms: Option<i64>,
        decision: Decision,
    ) {
        let mut g = self.lock();
        g.counters.received += 1;
        match &decision {
            Decision::Refused(r) => *g.counters.refused.entry(r.as_str()).or_default() += 1,
            Decision::Waiting => g.counters.waiting += 1,
            Decision::Observed => g.counters.observed += 1,
            Decision::Sent => g.counters.sent += 1,
            Decision::Dropped => g.counters.dropped += 1,
        }
        if !g.ledger.contains_key(object_id) && g.ledger.len() >= MAX_LEDGER {
            let oldest = g
                .ledger
                .iter()
                .min_by_key(|(_, r)| r.t_ms)
                .map(|(k, _)| k.clone());
            if let Some(k) = oldest {
                g.ledger.remove(&k);
            }
        }
        g.ledger.insert(
            object_id.to_string(),
            HintRecord {
                t_ms: crate::sene::unix_ms(),
                ue_id,
                target_cell,
                crossing_in_ms,
                decision,
                outcome: None,
            },
        );
    }

    /// Record how the preparation of `ue_id`'s hinted handover for `object_id`
    /// ended. A failed or superseded one clears the UE's hold-off, so its A3
    /// can still hand it over.
    pub fn outcome(&self, ue_id: i32, object_id: &str, outcome: Outcome) {
        let mut g = self.lock();
        if !matches!(outcome, Outcome::Acted) {
            g.holdoff.remove(&ue_id);
        }
        Self::record_outcome(&mut g, ue_id, object_id, outcome);
    }

    /// Record that RRC started no handover for `object_id`'s HINT of `ue_id`
    /// (`why`): failed, without touching the UE's hold-off, which this HINT
    /// never started.
    pub fn not_started(&self, ue_id: i32, object_id: &str, why: &str) {
        let mut g = self.lock();
        Self::record_outcome(&mut g, ue_id, object_id, Outcome::Failed(why.to_string()));
    }

    fn record_outcome(g: &mut Inner, ue_id: i32, object_id: &str, outcome: Outcome) {
        match &outcome {
            Outcome::Acted => g.counters.acted += 1,
            Outcome::Failed(_) => g.counters.failed += 1,
            Outcome::Superseded => g.counters.superseded += 1,
        }
        if let Some(r) = g.ledger.get_mut(object_id) {
            if r.ue_id == Some(ue_id) {
                r.outcome = Some(outcome);
            }
        }
    }

    /// Count reports whose links were evicted early.
    pub fn count_links_evicted(&self, n: u64) {
        self.lock().counters.links_evicted += n;
    }

    /// Forget `ue_id` (released): its consent override, its place in the
    /// linkable set, its hold-off, and the UE of any ledger entry still
    /// waiting for an outcome. A reused id starts clean.
    pub fn forget_ue(&self, ue_id: i32) {
        let mut g = self.lock();
        g.overrides.remove(&ue_id);
        g.linkable.remove(&ue_id);
        g.holdoff.remove(&ue_id);
        for r in g.ledger.values_mut() {
            if r.ue_id == Some(ue_id) && r.outcome.is_none() {
                r.ue_id = None;
            }
        }
    }

    /// Whether anything is held for `ue_id` (tests).
    pub fn holds_anything_for(&self, ue_id: i32) -> bool {
        let g = self.lock();
        g.overrides.contains_key(&ue_id)
            || g.linkable.contains(&ue_id)
            || g.holdoff.contains_key(&ue_id)
            || g.ledger
                .values()
                .any(|r| r.ue_id == Some(ue_id) && r.outcome.is_none())
    }

    /// The ledger entry for `object_id` (tests and the CLI).
    pub fn record(&self, object_id: &str) -> Option<HintRecord> {
        self.lock().ledger.get(object_id).cloned()
    }

    /// The counters.
    pub fn counters(&self) -> Counters {
        self.lock().counters.clone()
    }

    /// `isac-hints`: the counters and each object's latest HINT, as JSON.
    pub fn json(&self) -> Result<String, String> {
        let g = self.lock();
        let v = serde_json::json!({
            "schema": "nextgsim.isac-hints/1",
            "consentDefault": g.consent_default,
            "counters": g.counters,
            "hints": g.ledger,
        });
        serde_json::to_string_pretty(&v).map_err(|e| e.to_string())
    }
}

/// The name a `failed (<cause>)` outcome gives an NGAP cause: its value name
/// in TS 38.413's ASN.1 (`unknown-targetID`, `tngrelocprep-expiry`, as in
/// tools/ngap-17.9.asn), bare for the radio network group, which handover
/// causes come from, and `transport:`, `nas:`, `protocol:` or `misc:` before a
/// value of another group, so each group's `unspecified` stays apart. A value
/// the decoder carries without a name (`Other(n)`, and `UnknownMappedUeNgapId`,
/// which it never decodes) falls back to its Debug form.
pub fn ngap_cause_name(cause: &nextgsim_ngap::procedures::handover::HandoverCause) -> String {
    use nextgsim_ngap::procedures::ng_setup::{
        MiscCause as M, NasCause as N, NgSetupFailureCause as C, ProtocolCause as P,
        RadioNetworkCause as R, TransportCause as T,
    };
    let name = match cause {
        C::RadioNetwork(r) => match r {
            R::Unspecified => "unspecified",
            R::TxnrelocoverallExpiry => "txnrelocoverall-expiry",
            R::SuccessfulHandover => "successful-handover",
            R::ReleaseDueToNgranGeneratedReason => "release-due-to-ngran-generated-reason",
            R::ReleaseDueTo5gcGeneratedReason => "release-due-to-5gc-generated-reason",
            R::HandoverCancelled => "handover-cancelled",
            R::PartialHandover => "partial-handover",
            R::HoFailureInTarget5gcNgranNodeOrTargetSystem => {
                "ho-failure-in-target-5GC-ngran-node-or-target-system"
            }
            R::HoTargetNotAllowed => "ho-target-not-allowed",
            R::TngrelocOverallExpiry => "tngrelocoverall-expiry",
            R::TngrelocPrepExpiry => "tngrelocprep-expiry",
            R::CellNotAvailable => "cell-not-available",
            R::UnknownTargetId => "unknown-targetID",
            R::NoRadioResourcesAvailableInTargetCell => {
                "no-radio-resources-available-in-target-cell"
            }
            R::UnknownLocalUeNgapId => "unknown-local-UE-NGAP-ID",
            R::InconsistentRemoteUeNgapId => "inconsistent-remote-UE-NGAP-ID",
            R::HandoverDesirableForRadioReason => "handover-desirable-for-radio-reason",
            R::TimeCriticalHandover => "time-critical-handover",
            R::ResourceOptimisationHandover => "resource-optimisation-handover",
            R::ReduceLoadInServingCell => "reduce-load-in-serving-cell",
            R::UserInactivity => "user-inactivity",
            R::RadioConnectionWithUeLost => "radio-connection-with-ue-lost",
            R::RadioResourcesNotAvailable => "radio-resources-not-available",
            R::InvalidQosCombination => "invalid-qos-combination",
            R::FailureInRadioInterfaceProcedure => "failure-in-radio-interface-procedure",
            R::InteractionWithOtherProcedure => "interaction-with-other-procedure",
            R::UnknownPduSessionId => "unknown-PDU-session-ID",
            R::UnkownQosFlowId => "unkown-qos-flow-ID",
            R::MultipleQosFlowIdInstances => "multiple-qos-flow-ID-instances",
            R::UpIntegrityProtectionNotPossible => "up-integrity-protection-not-possible",
            R::UpConfidentialityProtectionNotPossible => {
                "up-confidentiality-protection-not-possible"
            }
            R::UeInRrcInactiveStateNotReachable => "ue-in-rrc-inactive-state-not-reachable",
            R::UnknownMappedUeNgapId | R::Other(_) => return format!("{cause:?}"),
        },
        C::Transport(t) => match t {
            T::TransportResourceUnavailable => "transport:transport-resource-unavailable",
            T::Unspecified => "transport:unspecified",
            T::Other(_) => return format!("{cause:?}"),
        },
        C::Nas(n) => match n {
            N::NormalRelease => "nas:normal-release",
            N::AuthenticationFailure => "nas:authentication-failure",
            N::Deregister => "nas:deregister",
            N::Unspecified => "nas:unspecified",
            N::Other(_) => return format!("{cause:?}"),
        },
        C::Protocol(p) => match p {
            P::TransferSyntaxError => "protocol:transfer-syntax-error",
            P::AbstractSyntaxErrorReject => "protocol:abstract-syntax-error-reject",
            P::AbstractSyntaxErrorIgnoreAndNotify => {
                "protocol:abstract-syntax-error-ignore-and-notify"
            }
            P::MessageNotCompatibleWithReceiverState => {
                "protocol:message-not-compatible-with-receiver-state"
            }
            P::SemanticError => "protocol:semantic-error",
            P::AbstractSyntaxErrorFalselyConstructedMessage => {
                "protocol:abstract-syntax-error-falsely-constructed-message"
            }
            P::Unspecified => "protocol:unspecified",
            P::Other(_) => return format!("{cause:?}"),
        },
        C::Misc(m) => match m {
            M::ControlProcessingOverload => "misc:control-processing-overload",
            M::NotEnoughUserPlaneProcessingResources => {
                "misc:not-enough-user-plane-processing-resources"
            }
            M::HardwareFailure => "misc:hardware-failure",
            M::OmIntervention => "misc:om-intervention",
            M::UnknownPlmnOrSnpn => "misc:unknown-PLMN-or-SNPN",
            M::Unspecified => "misc:unspecified",
            M::Other(_) => return format!("{cause:?}"),
        },
    };
    name.to_string()
}

/// The audit line for a D442S command refused because the demo is not active.
fn refusal_audit(verb: &str, source: &str) -> String {
    format!("audit: rejected {verb} from {source}: the demo is not active")
}

/// Answer `isac-consent <ue> on|off` and `isac-hints` against `hints`, from
/// `source`; `None` for any other command. Refused, with an audit line, when
/// D442S is not `active`: with the demo off nothing reads consent.
pub fn route_cli(
    command: &str,
    hints: &SensingHints,
    active: bool,
    source: &str,
) -> Option<Result<String, String>> {
    let mut words = command.split_whitespace();
    let verb = words.next()?;
    if verb != "isac-consent" && verb != "isac-hints" {
        return None;
    }
    if !active {
        nextgsim_demo::demo_log!(warn, D442S_KEY, "{}", refusal_audit(verb, source));
        return Some(Err(format!(
            "{verb}: demo {D442S_KEY} is not active in this gNB"
        )));
    }
    if verb == "isac-hints" {
        return Some(hints.json());
    }
    let usage = || Err("usage: isac-consent <ue-id> on|off".to_string());
    let (Some(ue), Some(state), None) = (words.next(), words.next(), words.next()) else {
        return Some(usage());
    };
    let Ok(ue) = ue.parse::<i32>() else {
        return Some(usage());
    };
    let on = match state {
        "on" => true,
        "off" => false,
        _ => return Some(usage()),
    };
    hints.set_consent(ue, on);
    nextgsim_demo::demo_log!(
        info,
        D442S_KEY,
        "isac-consent UE {ue} {state} (from {source})"
    );
    Some(Ok(format!("isac-consent: UE {ue} {state}")))
}

#[cfg(test)]
#[path = "sensing_hints_tests.rs"]
mod tests;
