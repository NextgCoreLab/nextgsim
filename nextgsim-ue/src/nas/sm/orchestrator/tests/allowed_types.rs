//! The PDU session type that the network names as the only one it allows (#1023):
//! TS 24.501 §6.4.1.3 for an accept, §6.4.1.4.3 for a reject.

use super::*;
use PduSessionTypeValue::{Ethernet, Ipv4, Ipv4v6, Ipv6, Unstructured};

const HOME: Plmn = Plmn {
    mcc: 999,
    mnc: 70,
    long_mnc: false,
};

fn plmn(mnc: u16) -> Plmn {
    Plmn { mnc, ..HOME }
}

/// Registered on [`HOME`], which has the equivalent PLMN 71.
fn registered() -> SmOrchestrator {
    let mut orch = new_orch();
    orch.on_registered(HOME);
    orch.set_equivalent_plmns(vec![plmn(71)]);
    orch
}

fn params(session_type: PduSessionTypeValue) -> SmSessionParams {
    SmSessionParams {
        session_type,
        ..test_params()
    }
}

/// Asks for a session, and gives the type in the request, if one is sent.
fn asked(orch: &mut SmOrchestrator, params: SmSessionParams) -> Option<PduSessionTypeValue> {
    let outs = orch.start_establishment(params);
    type_in(&outs)
}

/// The type in the one establishment request of `outs`.
fn type_in(outs: &[SmOutput]) -> Option<PduSessionTypeValue> {
    if sent_establishment_requests(outs).is_empty() {
        return None;
    }
    one_request(outs);
    let (_, inner) = unwrap_ul(first_sent_pdu(outs));
    let req = PduSessionEstablishmentRequest::decode(&mut &inner[4..], inner[1], inner[2]).unwrap();
    Some(req.pdu_session_type.unwrap().value)
}

/// Asks for `requested` and gets `selected` with `cause`.
fn accepted(
    orch: &mut SmOrchestrator,
    requested: PduSessionTypeValue,
    selected: PduSessionTypeValue,
    cause: Option<SmCause>,
) {
    let (psi, pti) = one_request(&orch.start_establishment(params(requested)));
    let bytes = conformant_accept_bytes(psi, pti);
    let mut accept = PduSessionEstablishmentAccept::decode(&mut &bytes[4..], psi, pti).unwrap();
    accept.selected_pdu_session_type = IeSelectedPduSessionType::new(selected);
    accept.sm_cause = cause.map(nextgsim_nas::messages::sm::Ie5gSmCause::new);
    let mut bytes = Vec::new();
    accept.encode(&mut bytes);
    deliver(orch, bytes, psi);
    assert_eq!(orch.session(psi).unwrap().state, PsState::Active);
}

/// Asks for `requested` and is rejected with `cause`. Gives the type that the UE then
/// asks for by itself.
fn rejected(
    orch: &mut SmOrchestrator,
    requested: PduSessionTypeValue,
    cause: SmCause,
    re_attempt_indicator: Option<u8>,
) -> Option<PduSessionTypeValue> {
    let (psi, pti) = one_request(&orch.start_establishment(params(requested)));
    let mut reject = PduSessionEstablishmentReject::new(psi, pti, cause);
    reject.re_attempt_indicator = re_attempt_indicator;
    let mut bytes = Vec::new();
    reject.encode(&mut bytes);
    type_in(&deliver(orch, bytes, psi))
}

/// IPv4v6 asked for, one IP version given with its cause: the other version is not asked
/// for any more on that DNN and S-NSSAI, but on others it is.
#[test]
fn an_accept_with_the_cause_bars_the_other_version_1023() {
    for (selected, other, cause) in [
        (Ipv4, Ipv6, SmCause::PduSessionTypeIpv4OnlyAllowed),
        (Ipv6, Ipv4, SmCause::PduSessionTypeIpv6OnlyAllowed),
    ] {
        let mut orch = registered();
        accepted(&mut orch, Ipv4v6, selected, Some(cause));
        assert_eq!(asked(&mut orch, params(other)), Some(selected));
        assert_eq!(asked(&mut orch, params(Ipv4v6)), Some(selected));
        for elsewhere in [
            SmSessionParams {
                s_nssai: Some(vec![2]),
                ..params(other)
            },
            SmSessionParams {
                s_nssai: None,
                ..params(other)
            },
            SmSessionParams {
                dnn: None,
                ..params(other)
            },
        ] {
            assert_eq!(asked(&mut orch, elsewhere), Some(other));
        }
    }
}

/// §6.4.1.3: without the cause the UE may ask for the other version in a second session.
/// The cause says nothing if IPv4v6 was not asked for, or if it names another type.
#[test]
fn an_accept_bars_nothing_without_a_fitting_cause_1023() {
    let ipv4_only = Some(SmCause::PduSessionTypeIpv4OnlyAllowed);
    for (requested, selected, cause) in [
        (Ipv4v6, Ipv4, None),
        (Ipv4v6, Ipv6, None),
        (Ipv4, Ipv4, ipv4_only),
        (Ipv4v6, Ipv6, ipv4_only),
        (Ipv4v6, Ipv4, Some(SmCause::RegularDeactivation)),
    ] {
        let mut orch = registered();
        accepted(&mut orch, requested, selected, cause);
        for session_type in [Ipv4, Ipv6, Ipv4v6] {
            let sent = asked(&mut orch, params(session_type));
            assert_eq!(sent, Some(session_type), "{selected:?} {cause:?}");
        }
    }
}

/// A limit of one slice does not change the requests on another.
#[test]
fn a_reject_counts_for_its_slice_only_1023() {
    let mut orch = registered();
    let cause = SmCause::PduSessionTypeIpv4OnlyAllowed;
    assert_eq!(rejected(&mut orch, Ipv6, cause, None), Some(Ipv4));
    assert_eq!(asked(&mut orch, params(Ipv6)), Some(Ipv4));
    let other_slice = SmSessionParams {
        s_nssai: Some(vec![2]),
        ..params(Ipv6)
    };
    assert_eq!(asked(&mut orch, other_slice), Some(Ipv6));
}

/// #58 and #61, and an IP version for a session that is not IP: the UE cannot use the
/// allowed type instead, and does not ask for its own again.
#[test]
fn a_type_that_cannot_stand_in_is_not_asked_for_1023() {
    for (requested, cause, allowed) in [
        (Ipv4, SmCause::PduSessionTypeEthernetOnlyAllowed, Ethernet),
        (
            Ipv4,
            SmCause::PduSessionTypeUnstructuredOnlyAllowed,
            Unstructured,
        ),
        (Ethernet, SmCause::PduSessionTypeIpv4OnlyAllowed, Ipv4),
    ] {
        let mut orch = registered();
        assert_eq!(rejected(&mut orch, requested, cause, None), None);
        assert_eq!(asked(&mut orch, params(requested)), None);
        assert_eq!(asked(&mut orch, params(allowed)), Some(allowed));
    }
}

/// The limit ends on a new PLMN. After a reject it goes on in the PLMNs that were
/// equivalent then, if the network says so; after an accept it does not.
#[test]
fn a_new_plmn_ends_it_1023() {
    let cause = SmCause::PduSessionTypeIpv4OnlyAllowed;
    let after_reject = |indicator| {
        let mut orch = registered();
        rejected(&mut orch, Ipv6, cause, indicator);
        orch
    };
    let after_accept = || {
        let mut orch = registered();
        accepted(&mut orch, Ipv4v6, Ipv4, Some(cause));
        orch
    };
    for (case, mut orch, in_equivalent) in [
        ("accept", after_accept(), Ipv6),
        ("no indicator", after_reject(None), Ipv6),
        // RATC, which the UE ignores for these causes
        ("RATC only", after_reject(Some(0x01)), Ipv6),
        ("EPLMNC", after_reject(Some(0x02)), Ipv4),
    ] {
        orch.on_registered(HOME);
        assert_eq!(asked(&mut orch, params(Ipv6)), Some(Ipv4), "{case}");
        // Equivalent, but only since after the answer
        orch.set_equivalent_plmns(vec![plmn(71), plmn(72)]);
        orch.on_registered(plmn(71));
        assert_eq!(
            asked(&mut orch, params(Ipv6)),
            Some(in_equivalent),
            "{case}"
        );
        orch.on_registered(plmn(72));
        assert_eq!(asked(&mut orch, params(Ipv6)), Some(Ipv6), "{case}");
    }
}

/// De-registration is not a new PLMN: the limit holds for the next registration there.
#[test]
fn a_new_registration_on_the_same_plmn_keeps_it_1023() {
    let mut orch = registered();
    let cause = SmCause::PduSessionTypeIpv4OnlyAllowed;
    accepted(&mut orch, Ipv4v6, Ipv4, Some(cause));
    orch.release_all_locally();
    orch.on_registered(HOME);
    assert_eq!(asked(&mut orch, params(Ipv6)), Some(Ipv4));
}
