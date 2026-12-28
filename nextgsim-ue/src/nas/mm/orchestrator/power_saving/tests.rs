use super::super::tests::{
    accept_with, connected_with_accept, establish_security_context, protect_downlink, test_identity,
};
use super::*;
use crate::timer::TimerExpiryEvent;
use nextgsim_common::config::UeConfig;

fn ue(asks: PowerSavingConfig) -> MmOrchestrator {
    let config = UeConfig {
        power_saving: asks,
        ..UeConfig::default()
    };
    MmOrchestrator::from_config(test_identity(), &config)
}

fn all() -> PowerSavingConfig {
    PowerSavingConfig {
        mico: true,
        active_time_secs: Some(61),
        periodic_timer_secs: Some(7200),
        strictly_periodic: true,
        edrx_cycle_ms: Some(81_920),
    }
}

/// The optional part of the full request of `orch`.
fn request(orch: &mut MmOrchestrator, reg_type: RegistrationType) -> Vec<u8> {
    orch.start_registration(reg_type);
    orch.last_registration_request.clone().expect("a request")
}

fn has(message: &[u8], octets: &[u8]) -> bool {
    message.windows(octets.len()).any(|w| w == octets)
}

const MICO: u8 = 0xB2;
const EDRX: [u8; 3] = [0x6E, 1, 0x05];
/// 62 s: 31 times 2 s.
const T3324: [u8; 3] = [0x6A, 1, 0b011_11111];
/// 12 times 10 minutes.
const T3512: [u8; 3] = [0x3B, 1, 0b000_01100];

#[test]
fn the_request_3632() {
    let mut orch = ue(all());
    let full = request(&mut orch, RegistrationType::InitialRegistration);
    let asked = RegistrationRequest::decode(&mut &full[3..]).expect("decodes");
    let mico = asked.mico_indication.expect("MICO indication");
    assert!(mico.strictly_periodic);
    assert!(full.contains(&MICO));
    for ie in [EDRX, T3324, T3512] {
        assert!(has(&full, &ie), "{ie:02x?} in {full:02x?}");
    }

    // None of them is a cleartext IE (TS 24.501 §4.4.6).
    let outs = ue(all()).start_registration(RegistrationType::InitialRegistration);
    let [super::super::MmOutput::SendNasPdu(sent)] = &outs[..] else {
        panic!("{outs:?}");
    };
    let sent = RegistrationRequest::decode(&mut &sent[3..]).expect("decodes");
    assert_eq!(sent.mico_indication, None);
    assert_eq!(sent.requested_extended_drx, None);
    assert_eq!((sent.t3324_value, sent.requested_t3512), (None, None));
}

#[test]
fn what_the_ue_does_not_ask_for_3632() {
    let asked = |orch: &mut MmOrchestrator, reg_type| {
        let full = request(orch, reg_type);
        let asked = RegistrationRequest::decode(&mut &full[3..]).expect("decodes");
        (
            asked.mico_indication.is_some(),
            asked.t3324_value.is_some(),
            asked.requested_t3512.is_some(),
            asked.requested_extended_drx.is_some(),
        )
    };
    let initial = RegistrationType::InitialRegistration;
    let mut orch = ue(PowerSavingConfig::default());
    assert_eq!(asked(&mut orch, initial), (false, false, false, false));
    let emergency = RegistrationType::EmergencyRegistration;
    assert_eq!(
        asked(&mut ue(all()), emergency),
        (false, false, false, false)
    );
    // With an emergency PDU session extended DRX can still be asked for.
    let mut orch = ue(all());
    orch.set_has_emergency_session(true);
    assert_eq!(asked(&mut orch, initial), (false, false, false, true));
}

fn mico(accept: &mut RegistrationAccept, active_time: Option<u8>) {
    accept.mico_indication = Some(IeMicoIndication::default());
    accept.t3324_value = active_time;
}

fn t3324_expires(orch: &mut MmOrchestrator) {
    assert!(orch.timers().t3324.is_running());
    orch.timers.stop(TIMER_T3324, false);
    let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3324, true, 1));
    assert!(outs.is_empty(), "{outs:?}");
}

/// Without an active time the UE sleeps as soon as it is in 5GMM-IDLE mode.
#[test]
fn mico_mode_without_an_active_time_3632() {
    let mut orch = connected_with_accept(|accept| mico(accept, None));
    assert_eq!(orch.paging_monitoring(), PagingMonitoring::Normal);
    assert_eq!(orch.take_paging_monitoring_update(), None);
    orch.on_nas_signalling_connection_released();
    assert!(!orch.timers().t3324.is_running());
    assert_eq!(
        orch.take_paging_monitoring_update(),
        Some(PagingMonitoring::Off)
    );
    assert_eq!(orch.take_paging_monitoring_update(), None, "told once");
    orch.on_rrc_connection_setup();
    assert_eq!(
        orch.take_paging_monitoring_update(),
        Some(PagingMonitoring::Normal)
    );
}

/// T3324 runs in 5GMM-IDLE mode, from its start in each stay.
#[test]
fn the_active_time_3632() {
    let mut orch = connected_with_accept(|accept| mico(accept, Some(0b100_00010)));
    assert!(!orch.timers().t3324.is_running(), "connected");
    for _ in 0..2 {
        orch.on_nas_signalling_connection_released();
        assert_eq!(orch.timers().t3324.interval(), 60);
        assert_eq!(orch.paging_monitoring(), PagingMonitoring::Normal);
        t3324_expires(&mut orch);
        assert_eq!(orch.paging_monitoring(), PagingMonitoring::Off);
        orch.on_rrc_connection_setup();
        assert_eq!(orch.paging_monitoring(), PagingMonitoring::Normal);
    }
    orch.on_nas_signalling_connection_released();
    orch.on_rrc_connection_setup();
    assert!(!orch.timers().t3324.is_running(), "stopped when connected");
}

/// The timer itself, in the tick of the NAS task.
#[test]
fn the_active_time_ends_by_itself_3632() {
    // 0 times 2 s.
    let mut orch = connected_with_accept(|accept| mico(accept, Some(0b011_00000)));
    orch.on_nas_signalling_connection_released();
    assert_eq!(orch.paging_monitoring(), PagingMonitoring::Normal);
    orch.tick();
    assert_eq!(orch.paging_monitoring(), PagingMonitoring::Off);
}

/// It also starts with the strictly periodic registration timer, and does not expire when it is
/// deactivated.
#[test]
fn other_active_times_3632() {
    let mut orch = connected_with_accept(|accept| {
        mico(accept, Some(0b100_00010));
        accept.mico_indication = Some(IeMicoIndication {
            strictly_periodic: true,
            ..Default::default()
        });
    });
    orch.on_nas_signalling_connection_released();
    assert!(orch.timers().t3324.is_running());

    let mut orch = connected_with_accept(|accept| mico(accept, Some(0b111_00000)));
    orch.on_nas_signalling_connection_released();
    orch.tick();
    assert!(!orch.timers().t3324.is_running());
    assert_eq!(orch.paging_monitoring(), PagingMonitoring::Normal);
}

/// "The UE may use MICO mode only if the network has provided the MICO indication IE during the
/// last registration procedure", and the same for extended DRX.
#[test]
fn the_last_registration_counts_3632() {
    let mut orch = connected_with_accept(|accept| {
        mico(accept, Some(0b100_00010));
        accept.negotiated_extended_drx = Some(vec![0x02]);
    });
    let drx = ExtendedDrx::new(2, None);
    assert_eq!(orch.paging_monitoring(), PagingMonitoring::Extended(drx));
    orch.on_nas_signalling_connection_released();
    assert_eq!(orch.paging_monitoring(), PagingMonitoring::Extended(drx));
    t3324_expires(&mut orch);
    assert_eq!(orch.paging_monitoring(), PagingMonitoring::Off);

    orch.on_rrc_connection_setup();
    orch.pending_reg_type = RegistrationType::MobilityRegistrationUpdating;
    let accept = protect_downlink(&orch, &accept_with(|_| {}), 2);
    orch.handle_downlink(&accept);
    orch.on_nas_signalling_connection_released();
    assert!(!orch.timers().t3324.is_running());
    assert_eq!(orch.paging_monitoring(), PagingMonitoring::Normal);

    // An active time without MICO mode means nothing.
    let mut orch = connected_with_accept(|accept| accept.t3324_value = Some(0b100_00010));
    orch.on_nas_signalling_connection_released();
    assert!(!orch.timers().t3324.is_running());
}

/// The octets of nextgcore's AMF: a cycle of 81.92 s with a window of 20.48 s.
#[test]
fn the_accept_in_octets_3632() {
    let mut orch = establish_security_context();
    orch.on_rrc_connection_setup();
    let accept = accept_with(|_| {});
    let ies = [0xB0, 0x6E, 2, 0x05, 0x0F, 0x6A, 1, 0b011_00101];
    let accept = [&accept[..], &ies].concat();
    let accept = protect_downlink(&orch, &accept, 1);
    orch.handle_downlink(&accept);
    orch.on_nas_signalling_connection_released();
    assert_eq!(orch.timers().t3324.interval(), 10);
    let drx = ExtendedDrx::new(5, Some(15));
    assert_eq!(orch.paging_monitoring(), PagingMonitoring::Extended(drx));
    assert_eq!(
        drx.to_string(),
        "cycle 81920 ms, Paging Time Window 20480 ms"
    );
}

/// The UE listens in a state in which it has no normal service: MICO mode is not for it.
#[test]
fn no_sleep_out_of_normal_service_3632() {
    let mut orch = connected_with_accept(|accept| mico(accept, None));
    orch.on_nas_signalling_connection_released();
    for (state, monitoring) in [
        (
            MmSubState::RegisteredLimitedService,
            PagingMonitoring::Normal,
        ),
        (
            MmSubState::RegisteredNonAllowedService,
            PagingMonitoring::Off,
        ),
        (MmSubState::RegisteredNormalService, PagingMonitoring::Off),
    ] {
        orch.state_mut().switch_mm_state(state);
        assert_eq!(orch.paging_monitoring(), monitoring, "{state:?}");
    }
}

#[test]
fn an_emergency_pdu_session_3632() {
    let mut orch = connected_with_accept(|accept| {
        mico(accept, None);
        accept.negotiated_extended_drx = Some(vec![0x02]);
    });
    orch.set_has_emergency_session(true);
    orch.on_nas_signalling_connection_released();
    assert_eq!(orch.paging_monitoring(), PagingMonitoring::Normal);
    // Extended DRX is resumed, MICO mode is not.
    orch.set_has_emergency_session(false);
    let drx = ExtendedDrx::new(2, None);
    assert_eq!(orch.paging_monitoring(), PagingMonitoring::Extended(drx));
}
