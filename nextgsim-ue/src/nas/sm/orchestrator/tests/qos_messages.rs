//! The 5GSM messages for wrong QoS rules and QoS flow descriptions (TS 24.501
//! §6.3.2.4, §6.4.1.3).

use super::*;

const COMPLETE: u8 = 0xcc;
const COMMAND_REJECT: u8 = 0xcd;
const MODIFICATION_REQUEST: u8 = 0xc9;
const RELEASE_REQUEST: u8 = 0xd1;

/// The default rule 1 on QFI 9
const DEFAULT_RULE: [u8; 9] = [1, 0, 6, 0x31, 0x31, 1, 1, 255, 9];

/// The 5GSM messages in `outs`
fn sent(outs: &[SmOutput]) -> Vec<Vec<u8>> {
    outs.iter()
        .filter_map(|o| match o {
            SmOutput::SendNasPdu(pdu) => Some(unwrap_ul(pdu).1),
            _ => None,
        })
        .collect()
}

fn types(messages: &[Vec<u8>]) -> Vec<u8> {
    messages.iter().map(|m| m[3]).collect()
}

/// A rule for one IP protocol
fn rule(id: u8, protocol: u8, precedence: u8, qfi: u8) -> [u8; 10] {
    [id, 0, 7, 0x21, 0x31, 2, 0x30, protocol, precedence, qfi]
}

fn accept(rules: &[u8]) -> (SmOrchestrator, u8, Vec<SmOutput>) {
    let (mut orch, psi, pti) = started_establishment();
    let accept = PduSessionEstablishmentAccept::new(
        psi,
        pti,
        IeSelectedPduSessionType::new(PduSessionTypeValue::Ipv4),
        IeSelectedSscMode::new(SscModeValue::SscMode1),
        IeQosRules::new(rules.to_vec()),
        IeSessionAmbr::new(6, 200, 6, 50),
    );
    let mut pdu = Vec::new();
    accept.encode(&mut pdu);
    let outs = orch.handle_dl_nas_transport(&dl_with_container(pdu, psi));
    (orch, psi, outs)
}

/// A session with the default rule and rule 2 (UDP, precedence 10, QFI 5)
fn session() -> (SmOrchestrator, u8) {
    let (orch, psi, _) = accept(&[&DEFAULT_RULE[..], &rule(2, 17, 10, 5)].concat());
    (orch, psi)
}

fn command(orch: &mut SmOrchestrator, psi: u8, pti: u8, rules: &[u8]) -> Vec<SmOutput> {
    let mut command = PduSessionModificationCommand::new(psi, pti);
    command.session_ambr = Some(vec![6, 0, 7, 6, 0, 7]);
    command.authorized_qos_rules = Some(rules.to_vec());
    let mut pdu = Vec::new();
    command.encode(&mut pdu);
    orch.handle_dl_nas_transport(&dl_with_container(pdu, psi))
}

fn rule_ids(orch: &SmOrchestrator, psi: u8) -> Vec<u8> {
    let session = orch.session(psi).unwrap();
    session.qos.rules().iter().map(|r| r.id).collect()
}

/// The cause and the Requested QoS rules of a PDU SESSION MODIFICATION REQUEST
fn deletion(message: &[u8]) -> (u8, Option<Vec<u8>>) {
    assert_eq!(message[3], MODIFICATION_REQUEST);
    let (psi, pti) = (message[1], message[2]);
    let request = PduSessionModificationRequest::decode(&mut &message[4..], psi, pti).unwrap();
    (
        request.sm_cause.unwrap().value as u8,
        request.requested_qos_rules,
    )
}

#[test]
fn the_rules_are_reported_before_the_session() {
    let (orch, psi, outs) = accept(&DEFAULT_RULE);
    let qos = orch.session(psi).unwrap().qos.clone();
    let expected = [
        SmOutput::SessionQosChanged {
            psi,
            session_type: PduSessionTypeValue::Ipv4,
            qos,
        },
        SmOutput::SessionEstablished {
            psi,
            ipv4: None,
            interface_id: None,
            s_nssai: Some(vec![0x01]),
        },
    ];
    assert_eq!(outs, expected);
}

#[test]
fn an_accept_without_a_default_rule_releases_the_session_with_83() {
    let (orch, psi, outs) = accept(&rule(2, 17, 10, 5));
    let cause = SmCause::SemanticErrorInQosOperation;
    assert_eq!(outs[0], SmOutput::SessionEstablishmentFailed { psi, cause });
    let messages = sent(&outs);
    assert_eq!(types(&messages), [RELEASE_REQUEST]);
    assert_eq!(messages[0][4..6], [0x59, 83]);
    let state = &orch.session(psi).unwrap().state;
    assert_eq!(*state, PsState::InactivePending);
}

#[test]
fn an_accept_with_a_wrong_dedicated_rule_asks_to_delete_it() {
    let wrong = [2, 0, 3, 0x20, 10, 5]; // no packet filter
    let (orch, psi, outs) = accept(&[&DEFAULT_RULE[..], &wrong].concat());
    assert!(outs.contains(&SmOutput::SessionEstablished {
        psi,
        ipv4: None,
        interface_id: None,
        s_nssai: Some(vec![0x01]),
    }));
    let messages = sent(&outs);
    assert_eq!(messages.len(), 1);
    assert_eq!(deletion(&messages[0]), (84, Some(vec![2, 0, 1, 0x40])));
    assert_eq!(rule_ids(&orch, psi), [1]);
}

#[test]
fn a_command_changes_the_rules_and_is_completed() {
    let (mut orch, psi) = session();
    let outs = command(&mut orch, psi, 0, &rule(3, 6, 20, 9));
    assert_eq!(types(&sent(&outs)), [COMPLETE]);
    assert_eq!(rule_ids(&orch, psi), [2, 3, 1]);
    let qos = orch.session(psi).unwrap().qos.clone();
    let session_type = PduSessionTypeValue::Ipv4;
    assert!(outs.contains(&SmOutput::SessionQosChanged {
        psi,
        session_type,
        qos
    }));

    // The same again is no change
    let outs = command(&mut orch, psi, 0, &rule(3, 6, 20, 9));
    let changed = |o: &SmOutput| matches!(o, SmOutput::SessionQosChanged { .. });
    assert!(!outs.iter().any(changed));
}

#[test]
fn a_wrong_command_is_rejected_and_nothing_of_it_is_used() {
    let (mut orch, psi) = session();
    let before = orch.session(psi).unwrap().clone();
    // The rule of nextgcore's encoder without packet filters
    let outs = command(&mut orch, psi, 0, &[3, 0, 3, 0x20, 128, 5]);
    let messages = sent(&outs);
    assert_eq!(types(&messages), [COMMAND_REJECT]);
    assert_eq!(messages[0], [0x2e, psi, 0, COMMAND_REJECT, 84]);
    assert_eq!(outs.len(), 1, "{outs:?}");
    let after = orch.session(psi).unwrap();
    assert_eq!(after.qos, before.qos);
    assert_eq!(after.session_ambr, before.session_ambr);
    assert_eq!(after.state, PsState::Active);
}

#[test]
fn a_wrong_answer_to_the_ues_request_ends_that_request() {
    let (mut orch, psi) = session();
    let pti = sent(&orch.start_modification(psi))[0][2];
    let outs = command(&mut orch, psi, pti, &[3, 0, 3, 0x20, 128, 5]);
    let cause = SmCause::SyntacticalErrorInQosOperation;
    assert_eq!(outs[0], SmOutput::SessionModificationFailed { psi, cause });
    assert!(!outs.contains(&SmOutput::SessionModified { psi }));
    assert_eq!(sent(&outs)[0], [0x2e, psi, pti, COMMAND_REJECT, 84]);
    assert!(orch.pt.get(pti).unwrap().is_inactive());
}

#[test]
fn a_command_that_deletes_the_default_rule_releases_the_session() {
    let (mut orch, psi) = session();
    let outs = command(&mut orch, psi, 0, &[1, 0, 1, 0x40]);
    let messages = sent(&outs);
    assert_eq!(types(&messages), [RELEASE_REQUEST], "and no answer");
    assert_eq!(messages[0][4..6], [0x59, 83]);
}

#[test]
fn a_replaced_rule_is_deleted_after_the_complete() {
    let (mut orch, psi) = session();
    // The precedence of rule 2
    let outs = command(&mut orch, psi, 0, &rule(3, 6, 10, 9));
    let messages = sent(&outs);
    assert_eq!(types(&messages), [COMPLETE, MODIFICATION_REQUEST]);
    assert_eq!(deletion(&messages[1]), (83, Some(vec![2, 0, 1, 0x40])));
    assert_eq!(rule_ids(&orch, psi), [3, 1]);

    // The network agrees
    let outs = command(&mut orch, psi, messages[1][2], &[2, 0, 1, 0x40]);
    assert_eq!(types(&sent(&outs)), [COMPLETE]);
    assert_eq!(orch.session(psi).unwrap().state, PsState::Active);
}

#[test]
fn a_default_rule_on_a_gbr_flow_without_description_is_released_after_the_complete() {
    let (mut orch, psi) = session();
    let moved = [1, 0, 3, 0xd0, 255, 1];
    let outs = command(
        &mut orch,
        psi,
        0,
        &[&moved[..], &rule(3, 6, 20, 9)].concat(),
    );
    let messages = sent(&outs);
    assert_eq!(types(&messages), [COMPLETE, RELEASE_REQUEST]);
    assert_eq!(messages[1][4..6], [0x59, 84]);
}
