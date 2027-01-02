use super::super::tests::{
    accept_with, establish_security_context_with, first_sent_pdu, open_registration_request,
    protect_downlink, test_identity,
};
use super::*;
use nextgsim_common::config::ImsConfig;

fn ue(enabled: bool) -> MmOrchestrator {
    let config = UeConfig {
        ims: ImsConfig { enabled },
        ..UeConfig::default()
    };
    MmOrchestrator::from_config(test_identity(), &config)
}

/// The usage setting is the only difference that the setting makes, and it is never in the clear
/// (§4.4.6).
#[test]
fn the_usage_setting_is_in_every_registration() {
    let usage_setting = [0x18, 1, 1];
    let initial = |enabled, reg_type| {
        let mut orch = ue(enabled);
        let outs = orch.start_registration(reg_type);
        let full = orch.last_registration_request.clone().expect("a request");
        (first_sent_pdu(&outs).to_vec(), full)
    };
    let update = |enabled| {
        let mut orch = establish_security_context_with(ue(enabled));
        orch.handle_downlink(&protect_downlink(&orch, &accept_with(|_| {}), 1));
        orch.on_nas_signalling_connection_released();
        let outs = orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
        let (cleartext, full) = open_registration_request(&orch, first_sent_pdu(&outs));
        assert_eq!(cleartext.usage_setting, None);
        let mut octets = Vec::new();
        full.encode(&mut octets);
        octets
    };

    let mut requests = vec![(update(true), update(false))];
    for reg_type in [
        RegistrationType::InitialRegistration,
        RegistrationType::EmergencyRegistration,
    ] {
        let (sent, full) = initial(true, reg_type);
        let (sent_without, without) = initial(false, reg_type);
        assert_eq!(sent, sent_without, "the message in the clear");
        requests.push((full, without));
    }
    for (with, without) in requests {
        let at = with.windows(3).position(|w| w == usage_setting);
        let at = at.expect("the usage setting");
        assert_eq!([&with[..at], &with[at + 3..]].concat(), without);
    }
}

/// Each REGISTRATION ACCEPT counts anew, one without the IE as "not supported" (§8.2.7.8).
#[test]
fn whether_the_network_supports_voice() {
    let mut orch = establish_security_context_with(ue(true));
    assert_eq!(orch.ims_voice(), Some(false));
    for (count, support, expected) in [
        (1, Some(vec![0x01]), true),
        (2, None, false),
        (3, Some(vec![0x01, 0x00]), true),
        // Every other bit, voice over non-3GPP access among them
        (4, Some(vec![0xFE, 0xFF]), false),
        (5, Some(vec![0xFF]), true),
    ] {
        let accept = accept_with(|acc| acc.network_feature_support = support.clone());
        orch.handle_downlink(&protect_downlink(&orch, &accept, count));
        assert_eq!(orch.ims_voice(), Some(expected), "{support:?}");
    }
    orch.state
        .switch_mm_state(MmSubState::DeregisteredNormalService);
    assert_eq!(orch.ims_voice(), Some(false), "not registered");

    let mut off = establish_security_context_with(ue(false));
    let accept = accept_with(|acc| acc.network_feature_support = Some(vec![0x01]));
    off.handle_downlink(&protect_downlink(&off, &accept, 1));
    assert!(off.state().is_registered());
    assert_eq!(off.ims_voice(), None);
}
