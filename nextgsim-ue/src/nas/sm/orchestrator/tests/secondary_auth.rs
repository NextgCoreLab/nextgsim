//! The secondary authentication by a DN-AAA server (TS 24.501 §6.3.1).

use super::*;
use crate::nas::sm::secondary_auth::credentials_for_test;

const IDENTITY: &[u8] = b"ue1@dn.example";
const EAP_IDENTITY_REQUEST: [u8; 5] = [1, 7, 0, 5, 1];

fn on_enterprise() -> SmSessionParams {
    SmSessionParams {
        dnn: Some("enterprise".into()),
        ..test_params()
    }
}

/// Asks for a session of `params`, with credentials for `enterprise`: the orchestrator, the
/// PSI, the PTI and the identity in the request.
fn asked(
    params: SmSessionParams,
    identity_in_request: bool,
) -> (SmOrchestrator, u8, u8, Option<Vec<u8>>) {
    let mut orch = new_orch();
    orch.set_dn_credentials(vec![credentials_for_test(
        "enterprise",
        identity_in_request,
    )]);
    let outs = orch.start_establishment(params);
    let (_, inner) = unwrap_ul(first_sent_pdu(&outs));
    let (psi, pti) = (inner[1], inner[2]);
    let request = PduSessionEstablishmentRequest::decode(&mut &inner[4..], psi, pti).unwrap();
    (orch, psi, pti, request.sm_pdu_dn_request_container)
}

/// A 5GSM message of the network with an EAP message as its first IE, without an IEI.
fn command(psi: u8, pti: u8, eap: &[u8]) -> Vec<u8> {
    let length = u8::try_from(eap.len()).unwrap();
    [&[0x2E, psi, pti, 0xC5, 0, length], eap].concat()
}

fn result(psi: u8, pti: u8) -> Vec<u8> {
    vec![0x2E, psi, pti, 0xC7, 0x78, 0, 4, 3, 7, 0, 4]
}

/// The one 5GSM message in `outs`.
fn sent(outs: &[SmOutput]) -> Vec<u8> {
    assert_eq!(outs.len(), 1, "{outs:?}");
    unwrap_ul(first_sent_pdu(outs)).1
}

#[test]
fn the_request_has_the_identity_for_its_dnn_only_2670() {
    assert_eq!(asked(on_enterprise(), true).3.as_deref(), Some(IDENTITY));
    assert_eq!(asked(on_enterprise(), false).3, None);
    assert_eq!(asked(test_params(), true).3, None);
    let emergency = SmSessionParams {
        emergency: true,
        ..on_enterprise()
    };
    assert_eq!(asked(emergency, true).3, None);
}

#[test]
fn the_ue_answers_and_the_establishment_goes_on_2670() {
    let (mut orch, psi, pti, _) = asked(on_enterprise(), false);
    // The network asks twice: its timer T3590 ran out
    for _ in 0..2 {
        let outs = deliver(&mut orch, command(psi, 0, &EAP_IDENTITY_REQUEST), psi);
        let (transport, complete) = unwrap_ul(first_sent_pdu(&outs));
        assert_eq!(outs.len(), 1);
        assert_eq!(transport.pdu_session_id, Some(psi));
        assert_eq!(transport.request_type, None);
        assert_eq!(
            complete,
            [&[0x2E, psi, 0, 0xC6, 0, 19, 2, 7, 0, 19, 1], IDENTITY].concat()
        );
    }
    assert_eq!(orch.session(psi).unwrap().state, PsState::ActivePending);
    assert!(orch.pending.contains_key(&pti), "T3580 goes on");

    let outs = deliver(&mut orch, conformant_accept_bytes(psi, pti), psi);
    assert!(outs
        .iter()
        .any(|out| matches!(out, SmOutput::SessionEstablished { .. })));

    // Re-authentication of the session, and its result
    let outs = deliver(&mut orch, command(psi, 0, &EAP_IDENTITY_REQUEST), psi);
    assert_eq!(sent(&outs)[3], 0xC6);
    assert_eq!(deliver(&mut orch, result(psi, 0), psi), []);
    assert_eq!(orch.session(psi).unwrap().state, PsState::Active);
}

/// Without credentials the UE answers with an empty identity, so that the network can end it.
#[test]
fn a_session_without_credentials_is_answered_too_2670() {
    let (mut orch, psi, _, _) = asked(test_params(), true);
    let outs = deliver(&mut orch, command(psi, 0, &EAP_IDENTITY_REQUEST), psi);
    assert_eq!(sent(&outs), [0x2E, psi, 0, 0xC6, 0, 5, 2, 7, 0, 5, 1]);
}

#[test]
fn a_refused_authentication_ends_the_attempt_2670() {
    let (mut orch, psi, pti, _) = asked(on_enterprise(), true);
    let mut reject =
        PduSessionEstablishmentReject::new(psi, pti, SmCause::UserAuthenticationFailed);
    reject.eap_message = Some(vec![4, 7, 0, 4]);
    let mut pdu = Vec::new();
    reject.encode(&mut pdu);
    assert_eq!(
        deliver(&mut orch, pdu, psi),
        [SmOutput::SessionEstablishmentFailed {
            psi,
            cause: SmCause::UserAuthenticationFailed
        }]
    );
    assert!(orch.session(psi).is_none());
}

/// TS 24.501 §6.3.1.2.4, §6.3.1.3.2 and §7.3.1 d) and f)
#[test]
fn a_command_or_result_that_does_not_fit_2670() {
    let (mut orch, psi, pti, _) = asked(on_enterprise(), true);
    let status = |psi, pti, cause| vec![0x2E, psi, pti, 0xD6, cause];
    let command = |psi, pti| command(psi, pti, &EAP_IDENTITY_REQUEST);
    for message in [command, result] {
        let outs = deliver(&mut orch, message(psi, pti), psi);
        assert_eq!(sent(&outs), status(psi, pti, 81));
        assert_eq!(deliver(&mut orch, message(psi, 255), psi), []);
        let other = psi + 1;
        let outs = deliver(&mut orch, message(other, 0), other);
        assert_eq!(sent(&outs), status(other, 0, 43));
    }
    // No EAP message, and one that the peer discards
    let outs = deliver(&mut orch, vec![0x2E, psi, 0, 0xC5], psi);
    assert_eq!(sent(&outs), status(psi, 0, 96));
    let response = super::secondary_auth::command(psi, 0, &[2, 7, 0, 5, 1]);
    assert_eq!(deliver(&mut orch, response, psi), []);

    // The UE releases the session: its release goes on
    deliver(&mut orch, conformant_accept_bytes(psi, pti), psi);
    orch.start_release(psi);
    for message in [command, result] {
        assert_eq!(deliver(&mut orch, message(psi, 0), psi), []);
    }
    assert_eq!(orch.session(psi).unwrap().state, PsState::InactivePending);
}

/// TS 24.501 §6.3.1.2.1: a command stops T3396, T3584 and T3585 of its session.
#[test]
fn a_command_stops_the_back_off_of_its_session_2670() {
    let (mut orch, psi, _, _) = asked(on_enterprise(), true);
    let (one, other) = (on_enterprise(), test_params());
    for params in [&one, &other] {
        let congestion = SmCause::InsufficientResources;
        orch.arm_backoff(congestion, Barred::Both, params, Some(two_s(9)));
    }
    let barred = |orch: &SmOrchestrator, p: &SmSessionParams| {
        orch.is_backed_off(p.s_nssai.as_deref(), p.dnn.as_deref())
    };
    assert!(barred(&orch, &one) && barred(&orch, &other));
    deliver(&mut orch, command(psi, 0, &EAP_IDENTITY_REQUEST), psi);
    assert!(!barred(&orch, &one) && barred(&orch, &other));
}
