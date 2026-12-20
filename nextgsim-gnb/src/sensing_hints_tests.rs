use super::*;

fn t0() -> Instant {
    Instant::now()
}

/// Consent is `sen2.link_consent.default` until `isac-consent` overrides it,
/// and the linkable set is the connected UEs that consent, as of the last
/// refresh. Revoking consent drops the UE from the set at once; granting it
/// waits for the refresh.
#[test]
fn the_linkable_set_is_the_connected_ues_that_consent() {
    for default in [false, true] {
        let h = SensingHints::new(default);
        assert_eq!(h.consents(7), default);
        h.refresh_linkable([7, 8]);
        assert_eq!(h.is_linkable(7), default, "default {default}");
        assert!(!h.is_linkable(9), "not connected");

        h.set_consent(7, false);
        assert!(!h.consents(7));
        assert!(!h.is_linkable(7), "revoked: out of the set now");
        h.set_consent(8, true);
        assert!(h.consents(8));
        h.refresh_linkable([7, 8]);
        assert!(!h.is_linkable(7));
        assert!(h.is_linkable(8));
        h.refresh_linkable([7]);
        assert!(!h.is_linkable(8), "no longer connected");
    }
}

/// The hold-off holds the object for `HOLD_OFF` and then lapses; clearing it
/// ends it early.
#[test]
fn the_hold_off_lasts_hold_off() {
    let h = SensingHints::new(true);
    let t = t0();
    assert_eq!(h.holdoff(7, t), None);
    h.start_holdoff(7, "42", t);
    assert_eq!(h.holdoff(7, t).as_deref(), Some("42"));
    assert_eq!(
        h.holdoff(7, t + HOLD_OFF - Duration::from_millis(1))
            .as_deref(),
        Some("42")
    );
    assert_eq!(h.holdoff(7, t + HOLD_OFF), None, "lapsed");
    assert!(!h.holds_anything_for(7), "a lapsed hold-off is dropped");
    h.start_holdoff(7, "42", t);
    h.clear_holdoff(7);
    assert_eq!(h.holdoff(7, t), None);
}

/// A failed or superseded preparation ends the UE's hold-off, so its A3 can
/// still hand it over; an acted one keeps it. Each outcome is counted and
/// lands on the object's ledger entry when it names the same UE.
#[test]
fn a_failed_or_superseded_outcome_clears_the_hold_off() {
    let h = SensingHints::new(true);
    let t = t0();
    for (obj, outcome, held) in [
        ("1", Outcome::Acted, true),
        ("2", Outcome::Failed("tngrelocprep-expiry".into()), false),
        ("3", Outcome::Superseded, false),
    ] {
        h.note(obj, Some(7), Some(32), Some(500), Decision::Sent);
        h.start_holdoff(7, obj, t);
        h.outcome(7, obj, outcome.clone());
        assert_eq!(h.holdoff(7, t).is_some(), held, "{outcome:?}");
        assert_eq!(h.record(obj).unwrap().outcome, Some(outcome));
    }
    let c = h.counters();
    assert_eq!((c.received, c.sent), (3, 3));
    assert_eq!((c.acted, c.failed, c.superseded), (1, 1, 1));

    // Not started at RRC: failed, and another HINT's hold-off stands.
    h.note("5", Some(7), Some(32), Some(500), Decision::Sent);
    h.start_holdoff(7, "1", t);
    h.not_started(7, "5", "in the hold-off of obj 1");
    assert_eq!(
        h.record("5").unwrap().outcome,
        Some(Outcome::Failed("in the hold-off of obj 1".into()))
    );
    assert_eq!(h.holdoff(7, t).as_deref(), Some("1"));
    assert_eq!(h.counters().failed, 2);

    // Another UE's outcome does not land on the entry.
    h.note("4", Some(7), Some(32), Some(500), Decision::Sent);
    h.outcome(8, "4", Outcome::Acted);
    assert_eq!(h.record("4").unwrap().outcome, None);
}

/// Each decision is counted under its own name, refusals by reason.
#[test]
fn every_decision_is_counted() {
    let h = SensingHints::new(false);
    h.note(
        "1",
        None,
        None,
        Some(1),
        Decision::Refused(Refusal::Unlinked),
    );
    h.note(
        "1",
        None,
        None,
        Some(1),
        Decision::Refused(Refusal::Unlinked),
    );
    h.note("2", Some(7), Some(32), Some(2_000), Decision::Waiting);
    h.note("3", Some(7), Some(32), Some(500), Decision::Observed);
    h.note("4", Some(7), Some(32), Some(500), Decision::Dropped);
    h.note(
        "5",
        Some(7),
        Some(32),
        Some(-400),
        Decision::Refused(Refusal::TooLate),
    );
    let c = h.counters();
    assert_eq!(c.received, 6);
    assert_eq!(c.refused.get("unlinked"), Some(&2));
    assert_eq!(c.refused.get("too_late"), Some(&1));
    assert_eq!((c.waiting, c.observed, c.dropped, c.sent), (1, 1, 1, 0));
    assert_eq!(
        h.record("1").unwrap().decision,
        Decision::Refused(Refusal::Unlinked)
    );
}

/// Every refusal has its own snake_case label, the one the counters use and
/// the one serde writes.
#[test]
fn every_refusal_has_its_own_label() {
    let all = [
        Refusal::Malformed,
        Refusal::CrossingOutOfRange,
        Refusal::UnknownValidation,
        Refusal::UnknownDetection,
        Refusal::Unlinked,
        Refusal::AmbiguousLink,
        Refusal::ValidationNotPass,
        Refusal::UnknownNci,
        Refusal::DuplicateInHoldoff,
        Refusal::TooLate,
    ];
    let labels: HashSet<&str> = all.iter().map(|r| r.as_str()).collect();
    assert_eq!(labels.len(), all.len());
    for r in all {
        assert_eq!(
            serde_json::to_value(r).unwrap(),
            serde_json::json!(r.as_str())
        );
    }
}

/// The ledger keeps at most `MAX_LEDGER` objects, dropping the oldest; a
/// known object's new HINT replaces its entry without evicting another.
#[test]
fn the_ledger_is_bounded() {
    let h = SensingHints::new(false);
    for i in 0..MAX_LEDGER + 10 {
        h.note(&i.to_string(), None, None, None, Decision::Waiting);
        // Distinct times, so "oldest" is well defined.
        std::thread::sleep(Duration::from_millis(1));
    }
    let json: serde_json::Value = serde_json::from_str(&h.json().unwrap()).unwrap();
    assert_eq!(json["hints"].as_object().unwrap().len(), MAX_LEDGER);
    assert!(h.record("0").is_none(), "the oldest went");
    assert!(h.record(&(MAX_LEDGER + 9).to_string()).is_some());
    h.note(
        &(MAX_LEDGER + 9).to_string(),
        None,
        None,
        None,
        Decision::Observed,
    );
    let json: serde_json::Value = serde_json::from_str(&h.json().unwrap()).unwrap();
    assert_eq!(json["hints"].as_object().unwrap().len(), MAX_LEDGER);
    assert!(h.record("10").is_some(), "a replaced entry evicts nothing");
}

/// A released UE is forgotten: its consent override, its place in the set,
/// its hold-off, and its UE on an entry still waiting for an outcome. A
/// finished entry keeps its UE (it is history).
#[test]
fn forget_ue_leaves_nothing_for_a_reused_id() {
    let h = SensingHints::new(false);
    let t = t0();
    h.set_consent(7, true);
    h.refresh_linkable([7]);
    h.start_holdoff(7, "42", t);
    h.note("42", Some(7), Some(32), Some(500), Decision::Sent);
    h.note("41", Some(7), Some(32), Some(500), Decision::Sent);
    h.outcome(7, "41", Outcome::Acted);
    assert!(h.holds_anything_for(7));

    h.forget_ue(7);
    assert!(!h.holds_anything_for(7));
    assert!(!h.consents(7), "back to the default");
    assert!(!h.is_linkable(7));
    assert_eq!(h.holdoff(7, t), None);
    assert_eq!(h.record("42").unwrap().ue_id, None);
    assert_eq!(h.record("41").unwrap().ue_id, Some(7));
    // A late outcome for the forgotten preparation lands nowhere.
    h.outcome(7, "42", Outcome::Acted);
    assert_eq!(h.record("42").unwrap().outcome, None);
}

/// `isac-hints` is versioned JSON with the consent default, the counters and
/// each object's latest HINT; the UE there is the gNB-internal id only.
#[test]
fn isac_hints_is_versioned_json() {
    let h = SensingHints::new(true);
    h.note("42", Some(7), Some(32), Some(850), Decision::Sent);
    h.outcome(7, "42", Outcome::Failed("UnknownTargetId".into()));
    let v: serde_json::Value = serde_json::from_str(&h.json().unwrap()).unwrap();
    assert_eq!(v["schema"], "nextgsim.isac-hints/1");
    assert_eq!(v["consentDefault"], true);
    assert_eq!(v["counters"]["sent"], 1);
    assert_eq!(v["counters"]["failed"], 1);
    let e = &v["hints"]["42"];
    assert_eq!(e["ue_id"], 7);
    assert_eq!(e["target_cell"], 32);
    assert_eq!(e["decision"], "sent");
    assert_eq!(e["outcome"]["outcome"], "failed");
    assert_eq!(e["outcome"]["cause"], "UnknownTargetId");
    let text = h.json().unwrap().to_lowercase();
    assert!(!text.contains("supi") && !text.contains("imsi"));
}

/// D-MINOR-3 / D1: with D442S not active nothing reads consent. Both
/// commands are refused (with the audit line, `refusal_audit`) and change
/// nothing; other commands are not D442S's.
#[test]
fn the_commands_are_refused_while_d442s_is_off() {
    let h = SensingHints::new(false);
    for cmd in ["isac-consent 7 on", "isac-hints", "isac-consent"] {
        let verb = cmd.split_whitespace().next().unwrap();
        assert_eq!(
            route_cli(cmd, &h, false, "nr-cli"),
            Some(Err(format!(
                "{verb}: demo d442s-sense-to-connect is not active in this gNB"
            ))),
            "{cmd}"
        );
    }
    assert!(!h.consents(7), "nothing was set");
    assert!(!h.holds_anything_for(7));
    assert_eq!(
        refusal_audit("isac-consent", "nr-cli"),
        "audit: rejected isac-consent from nr-cli: the demo is not active"
    );
    for other in ["", "status", "isac-config enable", "isac-consentx 7 on"] {
        assert_eq!(route_cli(other, &h, false, "nr-cli"), None, "{other:?}");
        assert_eq!(route_cli(other, &h, true, "nr-cli"), None, "{other:?}");
    }
}

/// Active: `isac-consent <ue> on|off` sets the override; anything else is a
/// usage error that changes nothing; `isac-hints` answers the JSON.
#[test]
fn the_commands_work_while_d442s_is_active() {
    let h = SensingHints::new(false);
    assert_eq!(
        route_cli("isac-consent 7 on", &h, true, "nr-cli"),
        Some(Ok("isac-consent: UE 7 on".into()))
    );
    assert!(h.consents(7));
    assert_eq!(
        route_cli("isac-consent  7   off", &h, true, "nr-cli"),
        Some(Ok("isac-consent: UE 7 off".into()))
    );
    assert!(!h.consents(7));
    for bad in [
        "isac-consent",
        "isac-consent 7",
        "isac-consent 7 yes",
        "isac-consent x on",
        "isac-consent 7 on extra",
        "isac-consent 99999999999 on",
    ] {
        assert_eq!(
            route_cli(bad, &h, true, "nr-cli"),
            Some(Err("usage: isac-consent <ue-id> on|off".into())),
            "{bad}"
        );
    }
    assert!(!h.consents(7), "a usage error changes nothing");
    let out = route_cli("isac-hints", &h, true, "nr-cli")
        .unwrap()
        .unwrap();
    assert!(out.contains("nextgsim.isac-hints/1"));
}

/// Every mapped NGAP cause, with the name a `failed (<cause>)` outcome gives
/// it; a group other than radio network carries its prefix.
fn mapped_causes() -> Vec<(
    nextgsim_ngap::procedures::handover::HandoverCause,
    &'static str,
)> {
    use nextgsim_ngap::procedures::ng_setup::{
        MiscCause as M, NasCause as N, NgSetupFailureCause as C, ProtocolCause as P,
        RadioNetworkCause as R, TransportCause as T,
    };
    vec![
        (C::RadioNetwork(R::Unspecified), "unspecified"),
        (
            C::RadioNetwork(R::TxnrelocoverallExpiry),
            "txnrelocoverall-expiry",
        ),
        (
            C::RadioNetwork(R::SuccessfulHandover),
            "successful-handover",
        ),
        (
            C::RadioNetwork(R::ReleaseDueToNgranGeneratedReason),
            "release-due-to-ngran-generated-reason",
        ),
        (
            C::RadioNetwork(R::ReleaseDueTo5gcGeneratedReason),
            "release-due-to-5gc-generated-reason",
        ),
        (C::RadioNetwork(R::HandoverCancelled), "handover-cancelled"),
        (C::RadioNetwork(R::PartialHandover), "partial-handover"),
        (
            C::RadioNetwork(R::HoFailureInTarget5gcNgranNodeOrTargetSystem),
            "ho-failure-in-target-5GC-ngran-node-or-target-system",
        ),
        (
            C::RadioNetwork(R::HoTargetNotAllowed),
            "ho-target-not-allowed",
        ),
        (
            C::RadioNetwork(R::TngrelocOverallExpiry),
            "tngrelocoverall-expiry",
        ),
        (
            C::RadioNetwork(R::TngrelocPrepExpiry),
            "tngrelocprep-expiry",
        ),
        (C::RadioNetwork(R::CellNotAvailable), "cell-not-available"),
        (C::RadioNetwork(R::UnknownTargetId), "unknown-targetID"),
        (
            C::RadioNetwork(R::NoRadioResourcesAvailableInTargetCell),
            "no-radio-resources-available-in-target-cell",
        ),
        (
            C::RadioNetwork(R::UnknownLocalUeNgapId),
            "unknown-local-UE-NGAP-ID",
        ),
        (
            C::RadioNetwork(R::InconsistentRemoteUeNgapId),
            "inconsistent-remote-UE-NGAP-ID",
        ),
        (
            C::RadioNetwork(R::HandoverDesirableForRadioReason),
            "handover-desirable-for-radio-reason",
        ),
        (
            C::RadioNetwork(R::TimeCriticalHandover),
            "time-critical-handover",
        ),
        (
            C::RadioNetwork(R::ResourceOptimisationHandover),
            "resource-optimisation-handover",
        ),
        (
            C::RadioNetwork(R::ReduceLoadInServingCell),
            "reduce-load-in-serving-cell",
        ),
        (C::RadioNetwork(R::UserInactivity), "user-inactivity"),
        (
            C::RadioNetwork(R::RadioConnectionWithUeLost),
            "radio-connection-with-ue-lost",
        ),
        (
            C::RadioNetwork(R::RadioResourcesNotAvailable),
            "radio-resources-not-available",
        ),
        (
            C::RadioNetwork(R::InvalidQosCombination),
            "invalid-qos-combination",
        ),
        (
            C::RadioNetwork(R::FailureInRadioInterfaceProcedure),
            "failure-in-radio-interface-procedure",
        ),
        (
            C::RadioNetwork(R::InteractionWithOtherProcedure),
            "interaction-with-other-procedure",
        ),
        (
            C::RadioNetwork(R::UnknownPduSessionId),
            "unknown-PDU-session-ID",
        ),
        (C::RadioNetwork(R::UnkownQosFlowId), "unkown-qos-flow-ID"),
        (
            C::RadioNetwork(R::MultipleQosFlowIdInstances),
            "multiple-qos-flow-ID-instances",
        ),
        (
            C::RadioNetwork(R::UpIntegrityProtectionNotPossible),
            "up-integrity-protection-not-possible",
        ),
        (
            C::RadioNetwork(R::UpConfidentialityProtectionNotPossible),
            "up-confidentiality-protection-not-possible",
        ),
        (
            C::Transport(T::TransportResourceUnavailable),
            "transport:transport-resource-unavailable",
        ),
        (C::Transport(T::Unspecified), "transport:unspecified"),
        (C::Nas(N::NormalRelease), "nas:normal-release"),
        (
            C::Nas(N::AuthenticationFailure),
            "nas:authentication-failure",
        ),
        (C::Nas(N::Deregister), "nas:deregister"),
        (C::Nas(N::Unspecified), "nas:unspecified"),
        (
            C::Protocol(P::TransferSyntaxError),
            "protocol:transfer-syntax-error",
        ),
        (
            C::Protocol(P::AbstractSyntaxErrorReject),
            "protocol:abstract-syntax-error-reject",
        ),
        (
            C::Protocol(P::AbstractSyntaxErrorIgnoreAndNotify),
            "protocol:abstract-syntax-error-ignore-and-notify",
        ),
        (
            C::Protocol(P::MessageNotCompatibleWithReceiverState),
            "protocol:message-not-compatible-with-receiver-state",
        ),
        (C::Protocol(P::SemanticError), "protocol:semantic-error"),
        (
            C::Protocol(P::AbstractSyntaxErrorFalselyConstructedMessage),
            "protocol:abstract-syntax-error-falsely-constructed-message",
        ),
        (C::Protocol(P::Unspecified), "protocol:unspecified"),
        (
            C::Misc(M::ControlProcessingOverload),
            "misc:control-processing-overload",
        ),
        (
            C::Misc(M::NotEnoughUserPlaneProcessingResources),
            "misc:not-enough-user-plane-processing-resources",
        ),
        (C::Misc(M::HardwareFailure), "misc:hardware-failure"),
        (C::Misc(M::OmIntervention), "misc:om-intervention"),
        (C::Misc(M::UnknownPlmnOrSnpn), "misc:unknown-PLMN-or-SNPN"),
        (C::Misc(M::Unspecified), "misc:unspecified"),
    ]
}

/// Each mapped cause gets its name, and the names are distinct.
#[test]
fn each_mapped_ngap_cause_has_its_asn1_name() {
    let mut seen = HashSet::new();
    for (cause, want) in mapped_causes() {
        assert_eq!(ngap_cause_name(&cause), want, "{cause:?}");
        assert!(seen.insert(want), "{want} twice");
    }
}

/// The names are TS 38.413's own: each one, without its group prefix, is a
/// value of its group's ENUMERATED in the ASN.1 the NGAP codec is built from.
#[test]
fn the_cause_names_are_the_asn1_values() {
    const ASN: &str = include_str!("../../tools/ngap-17.9.asn");
    let values = |ty: &str| -> Vec<String> {
        let start = ASN
            .find(&format!("{ty} ::= ENUMERATED {{"))
            .unwrap_or_else(|| panic!("{ty} not in the ASN.1"));
        let body = &ASN[start..];
        let body = &body[body.find('{').unwrap() + 1..body.find('}').unwrap()];
        body.split(',').map(|v| v.trim().to_string()).collect()
    };
    for (cause, name) in mapped_causes() {
        let (ty, bare) = match name.split_once(':') {
            Some(("transport", v)) => ("CauseTransport", v),
            Some(("nas", v)) => ("CauseNas", v),
            Some(("protocol", v)) => ("CauseProtocol", v),
            Some(("misc", v)) => ("CauseMisc", v),
            Some(other) => panic!("unknown group {other:?}"),
            None => ("CauseRadioNetwork", name),
        };
        assert!(
            values(ty).iter().any(|v| v == bare),
            "{cause:?}: {bare} is not a {ty} value"
        );
    }
}

/// A value the decoder holds without a name keeps its Debug form.
#[test]
fn an_unnamed_ngap_cause_falls_back_to_its_debug_form() {
    use nextgsim_ngap::procedures::ng_setup::{
        MiscCause as M, NasCause as N, NgSetupFailureCause as C, ProtocolCause as P,
        RadioNetworkCause as R, TransportCause as T,
    };
    for cause in [
        C::RadioNetwork(R::Other(77)),
        C::RadioNetwork(R::UnknownMappedUeNgapId),
        C::Transport(T::Other(5)),
        C::Nas(N::Other(9)),
        C::Protocol(P::Other(8)),
        C::Misc(M::Other(7)),
    ] {
        assert_eq!(ngap_cause_name(&cause), format!("{cause:?}"));
    }
}
