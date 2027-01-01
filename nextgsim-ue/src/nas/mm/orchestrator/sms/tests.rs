use std::time::Duration;

use super::super::tests::{
    build_registration_accept_pdu, establish_security_context_with, first_sent_pdu,
    open_registration_request, open_uplink, protect_downlink, test_identity,
};
use super::*;
use crate::nas::mm::config_update::{ConfigUpdateProcedure, ConfigurationUpdateCommand};
use crate::nas::sm::SmOrchestrator;
use crate::nas::sms::{Reason, State};
use crate::nas::{drive_sms, uplink_not_sent};
use nextgsim_common::config::SmsConfig;
use nextgsim_nas::messages::mm::ServiceAccept;
use nextgsim_nas::sms::UserData;

fn ue(enabled: bool) -> MmOrchestrator {
    let config = UeConfig {
        sms: SmsConfig {
            enabled,
            service_centre: "+15550100000".into(),
            ..SmsConfig::default()
        },
        ..UeConfig::default()
    };
    MmOrchestrator::from_config(test_identity(), &config)
}

/// A UE that asks for SMS, registered and connected.
fn registered(allowed: bool) -> MmOrchestrator {
    let mut orch = establish_security_context_with(ue(true));
    orch.on_rrc_connection_setup();
    accept(&mut orch, allowed, 1);
    assert!(orch.state().is_registered());
    orch
}

/// The `count`th message of the network is a REGISTRATION ACCEPT.
fn accept(orch: &mut MmOrchestrator, allowed: bool, count: u8) {
    let mut plain = build_registration_accept_pdu(true);
    if allowed {
        // Octet 3 of the 5GS registration result, bit 4 (TS 24.501 §9.11.3.6)
        plain[4] |= 0x08;
    }
    orch.handle_downlink(&protect_downlink(orch, &plain, count));
    assert_eq!(orch.sms_allowed(), allowed && orch.sms().is_some());
}

/// Give the UE a message to send. Returns its number.
fn send(orch: &mut MmOrchestrator) -> u32 {
    let text = UserData::new(4, false, 2, vec![1, 2]).expect("user data");
    let to = "+15550100002".parse().expect("a number");
    let sms = orch.sms_mut().expect("SMS is on");
    sms.send(to, vec![text], false).expect("taken")
}

fn send_text(orch: &mut MmOrchestrator, text: &str, forced: bool) -> u32 {
    let sms = orch.sms_mut().expect("SMS is on");
    let to = "+15550100002".parse().expect("a number");
    sms.send_text(to, text, false, forced).expect("taken").0
}

/// A CONFIGURATION UPDATE COMMAND with the octets `ies`. Returns whether the UE asks for SMS.
fn update(orch: &mut MmOrchestrator, ies: &[u8]) -> bool {
    let command = ConfigurationUpdateCommand::decode(&mut &*ies).expect("decodes");
    let result = ConfigUpdateProcedure::process_command(&command);
    orch.apply_config_update(&result);
    orch.registers_for_sms(&result)
}

fn state(orch: &MmOrchestrator, id: u32) -> State {
    let mut sent = orch.sms().expect("SMS is on").sent();
    sent.find(|m| m.id() == id).expect("the message").state()
}

/// The SMS container of the one message in `outs`.
fn container(orch: &MmOrchestrator, outs: &[MmOutput]) -> Vec<u8> {
    let [MmOutput::SendNasPdu(pdu)] = outs else {
        panic!("{outs:?}");
    };
    assert_eq!(pdu[1], 2, "ciphered");
    let plain = open_uplink(orch, pdu);
    let ul = UlNasTransport::decode(&mut &plain[3..]).expect("decodes");
    assert_eq!(ul.payload_container_type, PayloadContainerType::Sms);
    ul.payload_container
}

fn service_accept(orch: &mut MmOrchestrator) {
    orch.on_rrc_connection_setup();
    let mut plain = Vec::new();
    ServiceAccept::new().encode(&mut plain);
    orch.handle_downlink(&protect_downlink(orch, &plain, 2));
}

fn at(seconds: u64) -> Duration {
    Duration::from_secs(seconds)
}

/// The 5GS update type is the only difference that the setting makes, in every registration
/// but one for emergency services. It is never in the clear (§4.4.6).
#[test]
fn sms_is_asked_for_in_every_registration() {
    let update_type = [0x53, 1, 1];
    let initial = |enabled, reg_type| {
        let mut orch = ue(enabled);
        let outs = orch.start_registration(reg_type);
        let full = orch.last_registration_request.clone().expect("a request");
        (first_sent_pdu(&outs).to_vec(), full)
    };
    let update = |enabled, reg_type| {
        let mut orch = establish_security_context_with(ue(enabled));
        let accept = build_registration_accept_pdu(true);
        orch.handle_downlink(&protect_downlink(&orch, &accept, 1));
        orch.on_nas_signalling_connection_released();
        let outs = orch.start_registration(reg_type);
        let (cleartext, full) = open_registration_request(&orch, first_sent_pdu(&outs));
        let mut octets = Vec::new();
        full.encode(&mut octets);
        let mut clear = Vec::new();
        cleartext.encode(&mut clear);
        assert!(!clear.windows(3).any(|w| w == update_type), "{clear:02x?}");
        octets
    };

    let (sent, full) = initial(true, RegistrationType::InitialRegistration);
    let (sent_without, without) = initial(false, RegistrationType::InitialRegistration);
    assert_eq!(sent, sent_without, "the message in the clear");
    let requests = [
        RegistrationType::MobilityRegistrationUpdating,
        RegistrationType::PeriodicRegistrationUpdating,
    ]
    .map(|reg_type| (update(true, reg_type), update(false, reg_type)));
    for (with, without) in requests.into_iter().chain([(full, without)]) {
        let at = with.windows(3).position(|w| w == update_type);
        let at = at.expect("the 5GS update type");
        assert_eq!([&with[..at], &with[at + 3..]].concat(), without);
    }

    let emergency = RegistrationType::EmergencyRegistration;
    assert_eq!(initial(true, emergency), initial(false, emergency));
}

#[test]
fn the_answer_of_the_network() {
    assert!(registered(true).sms_allowed());
    assert!(!registered(false).sms_allowed());
    let mut orch = registered(true);
    orch.state
        .switch_mm_state(MmSubState::DeregisteredNormalService);
    assert!(!orch.sms_allowed());

    // A UE that did not ask has no SMS, whatever the network says.
    let mut orch = ue(false);
    orch.sms.allowed = true;
    assert!(!orch.sms_allowed() && orch.sms().is_none());
    assert!(orch.handle_sms_container(&[0x09, 0x04], None).is_empty());
    assert!(drive_sms(&mut orch, at(1)).is_empty());
}

/// Connected the message goes at once. The answer comes up, and the container that the AMF
/// sends back is a failure.
#[test]
fn a_message_of_a_connected_ue() {
    let mut orch = registered(true);
    let id = send(&mut orch);
    let outs = drive_sms(&mut orch, at(1));
    assert_eq!(container(&orch, &outs)[..2], [0x09, 1], "CP-DATA");
    // RP-ACK to the message with the reference 0
    let outs = orch.handle_sms_container(&[0x89, 1, 2, 3, 0], None);
    assert_eq!(container(&orch, &outs), [0x09, 4], "CP-ACK");
    assert_eq!(state(&orch, id), State::Accepted);

    let id = send(&mut orch);
    let outs = drive_sms(&mut orch, at(2));
    let sent = container(&orch, &outs);
    assert!(orch.handle_sms_container(&sent, Some(90)).is_empty());
    assert_eq!(state(&orch, id), State::Failed(Reason::Mm(90)));
}

/// An idle UE sends a SERVICE REQUEST first, with the access category of SMS, and the message
/// once that is accepted (§5.6.1.1).
#[test]
fn a_message_of_an_idle_ue() {
    let mut orch = registered(true);
    orch.on_nas_signalling_connection_released();
    assert!(drive_sms(&mut orch, at(1)).is_empty());
    send(&mut orch);
    let outs = drive_sms(&mut orch, at(2));
    let request = first_sent_pdu(&outs);
    assert_eq!(request[9], u8::from(MmMessageType::ServiceRequest));
    assert_eq!(orch.pending_service_type, Some(ServiceType::Signalling));
    assert_eq!(orch.access_category(), Some(AccessCategory::MO_SMS));
    assert!(drive_sms(&mut orch, at(3)).is_empty(), "one is under way");
    service_accept(&mut orch);
    let outs = drive_sms(&mut orch, at(4));
    assert_eq!(container(&orch, &outs)[..2], [0x09, 1], "CP-DATA");

    // The next SERVICE REQUEST for other signalling has its own category again.
    orch.on_nas_signalling_connection_released();
    orch.start_service_request(ServiceType::Signalling, None);
    assert_eq!(orch.access_category(), Some(AccessCategory::MO_SIGNALLING));
}

/// Access barring of SMS holds the message back, that of signalling does not.
#[test]
fn a_message_while_access_is_barred() {
    for (category, goes) in [
        (AccessCategory::MO_SMS, false),
        (AccessCategory::MO_SIGNALLING, true),
    ] {
        let mut orch = registered(true);
        orch.on_nas_signalling_connection_released();
        orch.on_access_barred(AccessCategories::only(category), category);
        send(&mut orch);
        assert_eq!(!drive_sms(&mut orch, at(1)).is_empty(), goes, "{category}");
        orch.on_access_barring_alleviated(AccessCategories::ALL);
        assert_eq!(drive_sms(&mut orch, at(2)).is_empty(), goes, "{category}");
    }
}

/// RRC gets the message after the connection has ended: it goes again on the next one, and no
/// 5GSM procedure takes it for its own.
#[test]
fn a_message_that_rrc_could_not_send() {
    let mut orch = registered(true);
    let mut sm = SmOrchestrator::new();
    send(&mut orch);
    let outs = drive_sms(&mut orch, at(1));
    let first = container(&orch, &outs);
    let pdu = first_sent_pdu(&outs).to_vec();
    orch.on_nas_signalling_connection_released();
    let outs = uplink_not_sent(&mut orch, &mut sm, &pdu);
    assert_eq!(
        first_sent_pdu(&outs)[9],
        u8::from(MmMessageType::ServiceRequest)
    );
    assert!(!sm.has_held_retransmission());
    service_accept(&mut orch);
    let outs = drive_sms(&mut orch, at(2));
    assert_eq!(container(&orch, &outs), first);
}

/// A REGISTRATION ACCEPT without "SMS over NAS allowed" ends what has not gone out. What the
/// user forces stays, and a message that is on its way ends as usual.
#[test]
fn messages_that_wait_when_sms_is_taken_away() {
    let failed = State::Failed(Reason::NotAllowed);

    // Nothing went out yet: the first one waits for the connection.
    let mut orch = registered(true);
    orch.on_nas_signalling_connection_released();
    let long = "a".repeat(200);
    let [first, forced, last] = [("a", false), ("b", true), (&long[..], false)]
        .map(|(text, forced)| send_text(&mut orch, text, forced));
    drive_sms(&mut orch, at(1));
    service_accept(&mut orch);
    accept(&mut orch, false, 3);
    let states = [first, forced, last].map(|id| state(&orch, id));
    assert_eq!(states, [failed, State::Sending, failed]);
    let outs = drive_sms(&mut orch, at(2));
    container(&orch, &outs);
    orch.handle_sms_container(&[0x99, 1, 2, 3, 1], None);
    assert_eq!(state(&orch, forced), State::Accepted);
    assert!(drive_sms(&mut orch, at(3)).is_empty());

    // The first message is on its way, the second one waits.
    let mut orch = registered(true);
    let [one, two] = ["a", "b"].map(|text| send_text(&mut orch, text, false));
    assert_eq!(drive_sms(&mut orch, at(1)).len(), 1);
    accept(&mut orch, false, 2);
    assert_eq!(
        [one, two].map(|id| state(&orch, id)),
        [State::Sending, failed]
    );
    let outs = orch.handle_sms_container(&[0x89, 1, 2, 3, 0], None);
    assert_eq!(container(&orch, &outs), [0x09, 4], "CP-ACK and no message");
    assert_eq!(state(&orch, one), State::Accepted);
    assert_eq!(Reason::NotAllowed.to_string(), "not allowed");
}

/// The SMS indication of a CONFIGURATION UPDATE COMMAND (§5.4.4.3) takes SMS away at once. SMS
/// comes back with the registration in which the UE asks for it again, not with the indication.
#[test]
fn sms_is_taken_away_and_given_back_while_registered() {
    let mut orch = registered(true);
    // Neither a command without the indication nor one that changes nothing
    assert!(!update(&mut orch, &[0xd1]) && orch.sms_allowed());
    assert!(!update(&mut orch, &[0xd1, 0xf1]) && orch.sms_allowed());

    let [sent, waits, forced] = [("a", false), ("b", false), ("c", true)]
        .map(|(text, forced)| send_text(&mut orch, text, forced));
    assert_eq!(drive_sms(&mut orch, at(1)).len(), 1);
    assert!(!update(&mut orch, &[0xd1, 0xf0]) && !orch.sms_allowed());
    let failed = State::Failed(Reason::NotAllowed);
    let states = [sent, waits, forced].map(|id| state(&orch, id));
    assert_eq!(states, [State::Sending, failed, State::Sending]);
    let outs = orch.handle_sms_container(&[0x89, 1, 2, 3, 0], None);
    assert_eq!(container(&orch, &outs)[..2], [0x19, 1], "the forced one");
    assert_eq!(state(&orch, sent), State::Accepted);
    orch.handle_sms_container(&[0x99, 1, 2, 3, 1], None);

    assert!(update(&mut orch, &[0xd1, 0xf1]) && !orch.sms_allowed());
    let outs = orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
    let (_, request) = open_registration_request(&orch, first_sent_pdu(&outs));
    assert_eq!(request.update_type, Some(UPDATE_TYPE_SMS_REQUESTED));
    accept(&mut orch, true, 2);
    let id = send_text(&mut orch, "d", false);
    let outs = drive_sms(&mut orch, at(2));
    container(&orch, &outs);
    orch.handle_sms_container(&[0xa9, 1, 2, 3, 2], None);
    assert_eq!(state(&orch, id), State::Accepted);
    assert_eq!(state(&orch, waits), failed, "it does not come back");
}

/// The bits 2 to 4 of the indication are spare. The elements beside it are read as well.
#[test]
fn the_octets_of_the_sms_indication() {
    for (ies, asks) in [
        (&[0xff][..], true),
        (&[0xfe], false),
        (&[0xf1, 0x5e, 1, 0x49], true),
        (&[0x5e, 1, 0xf0, 0xf1], true),
        (&[0x5e, 1, 0xf1], false),
    ] {
        let mut orch = registered(false);
        assert_eq!(update(&mut orch, ies), asks, "{ies:02x?}");
    }
}

/// Who does not use SMS, is not registered, or only for emergency services, does not ask.
#[test]
fn who_does_not_ask_when_sms_is_available() {
    let available = &[0xf1];
    assert!(update(&mut registered(false), available));

    let mut off = establish_security_context_with(ue(false));
    accept(&mut off, false, 1);
    assert!(off.state().is_registered() && !update(&mut off, available));

    let mut emergency = registered(false);
    emergency.registered_for_emergency = true;
    assert!(!update(&mut emergency, available));

    let mut gone = registered(false);
    gone.state
        .switch_mm_state(MmSubState::DeregisteredNormalService);
    assert!(!update(&mut gone, available));
}
