//! Crossing network- and UE-requested procedures (#863) and the back-off timer
//! of rejects that are not about congestion (#864).

use super::*;

/// The PTI of the request in `outs`.
fn pti_of(outs: &[SmOutput]) -> u8 {
    unwrap_ul(first_sent_pdu(outs)).1[2]
}

/// The 5GSM message types sent in `outs`.
fn sent_types(outs: &[SmOutput]) -> Vec<u8> {
    outs.iter()
        .filter_map(|o| match o {
            SmOutput::SendNasPdu(pdu) => Some(unwrap_ul(pdu).1[3]),
            _ => None,
        })
        .collect()
}

/// Every procedure timer runs out more often than any request is repeated;
/// returns all that came out.
fn run_out_all_procedures(orch: &mut SmOrchestrator) -> Vec<SmOutput> {
    let mut outs = Vec::new();
    for _ in 0..6 {
        orch.expire_procedure_timers_for_test();
        outs.extend(orch.tick());
    }
    outs
}

const MODIFICATION_COMMAND: u8 = 0xCB;
const MODIFICATION_COMPLETE: u8 = 0xCC;
const RELEASE_COMPLETE: u8 = 0xD4;
const STATUS: u8 = 0xD6;

/// TS 24.501 §6.4.3.5 b): a MODIFICATION COMMAND during the UE's own release is
/// ignored, whatever its PTI, and the release goes on.
#[test]
fn a_modification_command_during_the_ues_release_is_ignored_863() {
    for command_pti in [0, 77] {
        let (mut orch, psi) = established();
        let release_pti = pti_of(&orch.start_release(psi));
        let cmd = vec![
            0x2E,
            psi,
            command_pti,
            MODIFICATION_COMMAND,
            0x2A,
            0x06,
            0x06,
            0x01,
            0x2C,
            0x06,
            0x00,
            0x64,
        ];
        assert_eq!(deliver(&mut orch, cmd, psi), vec![], "PTI {command_pti}");
        assert_eq!(orch.session(psi).unwrap().state, PsState::InactivePending);
        assert!(orch.pt.get(release_pti).unwrap().is_pending(), "T3582 runs");

        // The network then answers the release
        let outs = deliver(&mut orch, vec![0x2E, psi, release_pti, 0xD3, 36], psi);
        assert_eq!(sent_types(&outs), vec![RELEASE_COMPLETE]);
        assert!(orch.session(psi).is_none());
        assert!(orch.pt.pending_ptis().is_empty());
    }
}

/// §6.4.3.5 c): a RELEASE COMMAND with PTI 0 during the UE's own release ends
/// that release. With #39 the new session gets the same PSI, and it is still
/// there after the time in which T3582 would have run out five times.
#[test]
fn a_new_session_survives_the_old_release_863() {
    let (mut orch, psi) = established();
    let release_pti = pti_of(&orch.start_release(psi));
    let outs = deliver(&mut orch, vec![0x2E, psi, 0, 0xD3, 39], psi);
    assert_eq!(sent_types(&outs)[0], RELEASE_COMPLETE);
    let (new_psi, new_pti) = one_request(&outs);
    assert_eq!(new_psi, psi, "the PSI is used again");
    deliver(&mut orch, conformant_accept_bytes(psi, new_pti), psi);
    assert_eq!(orch.session(psi).unwrap().state, PsState::Active);

    assert_eq!(run_out_all_procedures(&mut orch), vec![]);
    assert_eq!(orch.session(psi).unwrap().state, PsState::Active);

    // A late answer to the old release does not touch it either
    let outs = deliver(&mut orch, vec![0x2E, psi, release_pti, 0xD2, 43], psi);
    assert_eq!(sent_types(&outs), vec![STATUS]);
    assert_eq!(orch.session(psi).unwrap().state, PsState::Active);
}

/// §6.4.2.5 c): a RELEASE COMMAND during the UE's modification ends the
/// modification, also when its retransmission was held for a connection. The
/// same for a command the UE cannot decode (§7.5.3 c)).
#[test]
fn a_release_command_ends_the_ues_modification_863() {
    for body in [&[36u8][..], &[]] {
        let (mut orch, psi) = established();
        orch.start_modification(psi);
        orch.expire_procedure_timers_for_test();
        assert!(orch.tick_with_connection(false).is_empty());
        assert!(orch.has_held_retransmission());

        let mut cmd = vec![0x2E, psi, 0, 0xD3];
        cmd.extend_from_slice(body);
        let outs = deliver(&mut orch, cmd, psi);
        assert_eq!(sent_types(&outs), vec![RELEASE_COMPLETE], "{body:?}");
        assert!(outs.contains(&SmOutput::SessionReleased { psi }));
        assert!(orch.session(psi).is_none());
        assert!(!orch.has_held_retransmission(), "{body:?}");
        assert!(orch.held_retransmissions.is_empty());
        assert!(orch.pending.is_empty());
        assert_eq!(run_out_all_procedures(&mut orch), vec![], "{body:?}");
    }
}

/// §6.3.2.6 b): a MODIFICATION COMMAND with PTI 0 during the UE's modification
/// ends the UE's and is carried out. Another session's procedure goes on.
#[test]
fn a_network_modification_ends_the_ues_863() {
    let (mut orch, psi) = established();
    let mut ims = test_params();
    ims.dnn = Some("ims".to_string());
    let (other_psi, other_pti) = one_request(&orch.start_establishment(ims));
    let pti = pti_of(&orch.start_modification(psi));

    let outs = deliver(&mut orch, vec![0x2E, psi, 0, MODIFICATION_COMMAND], psi);
    assert_eq!(sent_types(&outs), vec![MODIFICATION_COMPLETE]);
    assert!(
        !outs.contains(&SmOutput::SessionModified { psi }),
        "the UE's own request was not granted: {outs:?}"
    );
    assert_eq!(orch.session(psi).unwrap().state, PsState::Active);
    assert!(!orch.pt.get(pti).unwrap().is_pending(), "T3581 stopped");

    assert_eq!(orch.pt.pending_ptis(), vec![other_pti]);
    assert_eq!(
        orch.session(other_psi).unwrap().state,
        PsState::ActivePending
    );
    // The UE can ask again
    assert!(!orch.start_modification(psi).is_empty());
}

/// The UE's release takes over from its own modification: only the release is
/// repeated, and T3581 does not make the session ACTIVE again.
#[test]
fn the_ues_release_ends_its_modification_863() {
    let (mut orch, psi) = established();
    let mod_pti = pti_of(&orch.start_modification(psi));
    let rel_pti = pti_of(&orch.start_release(psi));
    assert_ne!(mod_pti, rel_pti);
    assert_eq!(orch.pt.pending_ptis(), vec![rel_pti]);
    assert_eq!(orch.session(psi).unwrap().state, PsState::InactivePending);
}

/// §6.4.1.6 c) iii): a RELEASE COMMAND for the PSI of a session the UE is
/// setting up is ignored, and the establishment goes on.
#[test]
fn a_release_command_during_the_establishment_is_ignored_863() {
    let (mut orch, psi, pti) = started_establishment();
    assert_eq!(
        deliver(&mut orch, vec![0x2E, psi, 0, 0xD3, 36], psi),
        vec![]
    );
    assert_eq!(orch.session(psi).unwrap().state, PsState::ActivePending);
    deliver(&mut orch, conformant_accept_bytes(psi, pti), psi);
    assert_eq!(orch.session(psi).unwrap().state, PsState::Active);
}

/// §6.4.1.4.3 a): #27 bars the DNN on every slice and #29 the [DNN, S-NSSAI]
/// for the time in the reject. A configured session is asked for again when it
/// is over, not before.
#[test]
fn a_27_or_29_with_a_time_waits_for_it_864() {
    for (cause, other_slice_barred) in [
        (SmCause::MissingOrUnknownDnn, true),
        (SmCause::UserAuthenticationFailed, false),
    ] {
        let (mut orch, ids) = configured(&[test_params()]);
        let (psi, pti) = ids[0];
        let outs = deliver(
            &mut orch,
            reject_bytes(psi, pti, cause, Some(two_s(30))),
            psi,
        );
        assert_eq!(
            outs,
            vec![SmOutput::SessionEstablishmentFailed { psi, cause }]
        );
        assert_eq!(
            orch.backoff_remaining(Some(&[0x01]), Some("internet")),
            Some(60),
            "{cause:?}"
        );
        assert_eq!(
            orch.is_backed_off(Some(&[0x02]), Some("internet")),
            other_slice_barred,
            "{cause:?}"
        );
        assert!(!orch.is_backed_off(Some(&[0x01]), Some("ims")), "{cause:?}");
        // Neither a command nor the queue gets a request out
        assert!(orch.start_establishment(test_params()).is_empty());
        elapse_retry_waits(&mut orch);
        assert!(orch.retry_wanted_sessions().is_empty(), "{cause:?}");

        expire_backoffs(&mut orch);
        one_request(&orch.retry_wanted_sessions());
    }
}

/// §6.4.1.4.3 c): zero bars nothing. A configured session is asked for again
/// after the UE's own wait.
#[test]
fn a_27_or_29_with_zero_bars_nothing_864() {
    for cause in [
        SmCause::MissingOrUnknownDnn,
        SmCause::UserAuthenticationFailed,
    ] {
        let (mut orch, ids) = configured(&[test_params()]);
        let (psi, pti) = ids[0];
        deliver(
            &mut orch,
            reject_bytes(psi, pti, cause, Some(BACKOFF_ZERO)),
            psi,
        );
        assert!(!orch.is_backed_off(Some(&[0x01]), Some("internet")));
        assert_eq!(
            queued_wait(&orch, &test_params()),
            u64::from(SM_RETRY_BASE_SECS),
            "{cause:?}"
        );
        elapse_retry_waits(&mut orch);
        one_request(&orch.retry_wanted_sessions());
    }
}

/// §6.4.1.4.3 b): "deactivated" bars until the UE is switched off. A command
/// for another session of the same [DNN, S-NSSAI] does not lift it.
#[test]
fn a_27_or_29_deactivated_bars_for_good_864() {
    for cause in [
        SmCause::MissingOrUnknownDnn,
        SmCause::UserAuthenticationFailed,
    ] {
        let mut second = test_params();
        second.session_type = PduSessionTypeValue::Ipv6;
        let (mut orch, ids) = configured(&[test_params(), second]);
        let [(up, up_pti), (psi, pti)] = ids[..] else {
            panic!("two requests: {ids:?}");
        };
        deliver(&mut orch, conformant_accept_bytes(up, up_pti), up);
        deliver(
            &mut orch,
            reject_bytes(psi, pti, cause, Some(BACKOFF_DEACTIVATED)),
            psi,
        );
        expire_backoffs(&mut orch);
        deliver(&mut orch, vec![0x2E, up, 0, MODIFICATION_COMMAND], up);
        elapse_retry_waits(&mut orch);
        assert!(orch.is_backed_off(Some(&[0x01]), Some("internet")));
        assert!(orch.retry_wanted_sessions().is_empty(), "{cause:?}");
    }
}

/// #1038, §5.5.2.3.2: "re-registration required" stops the running back-off timers, for
/// congestion control and not. The configured session is asked for again after the
/// registration. A deactivated timer does not run, and goes on to bar.
#[test]
fn a_re_registration_stops_the_running_backoffs_1038() {
    for cause in [
        SmCause::InsufficientResources,
        SmCause::InsufficientResourcesForSliceAndDnn,
        SmCause::InsufficientResourcesForSlice,
        SmCause::MissingOrUnknownDnn,
        SmCause::UserAuthenticationFailed,
    ] {
        for (value, runs) in [(two_s(30), true), (BACKOFF_DEACTIVATED, false)] {
            let (mut orch, ids) = configured(&[test_params()]);
            let (psi, pti) = ids[0];
            deliver(&mut orch, reject_bytes(psi, pti, cause, Some(value)), psi);
            orch.release_all_locally();
            assert!(orch.is_backed_off(Some(&[0x01]), Some("internet")));
            assert!(orch.establish_default_sessions(&[test_params()]).is_empty());

            orch.stop_running_backoffs();
            let barred = orch.is_backed_off(Some(&[0x01]), Some("internet"));
            assert_eq!(barred, !runs, "{cause:?}");
            let outs = orch.establish_default_sessions(&[test_params()]);
            if runs {
                one_request(&outs);
            } else {
                assert!(outs.is_empty(), "{cause:?}");
            }
        }
    }
}

/// §6.4.1.4.3: without a Back-off timer value #8, #27, #32, #33 and #70 use the
/// SM Retry Timer. #29 starts nothing, and is not asked for again.
#[test]
fn a_reject_without_a_time_864() {
    for (cause, waits) in [
        (SmCause::OperatorDeterminedBarring, true),
        (SmCause::MissingOrUnknownDnn, true),
        (SmCause::ServiceOptionNotSupported, true),
        (SmCause::RequestedServiceOptionNotSubscribed, true),
        (SmCause::MissingOrUnknownDnnInSlice, true),
        (SmCause::UserAuthenticationFailed, false),
    ] {
        let (mut orch, ids) = configured(&[test_params()]);
        let (psi, pti) = ids[0];
        deliver(&mut orch, reject_bytes(psi, pti, cause, None), psi);
        assert_eq!(
            orch.backoff_remaining(Some(&[0x01]), Some("internet")),
            waits.then_some(SM_RETRY_TIMER_DEFAULT_SECS),
            "{cause:?}"
        );
        assert_eq!(orch.has_pending_retry(), waits, "{cause:?}");
    }
}

/// The causes with rules of their own do not use this timer, even with a value.
#[test]
fn causes_with_their_own_rules_ignore_the_time_864() {
    for cause in [
        SmCause::UnknownPduSessionType,
        SmCause::ReactivationRequested,
        SmCause::OutOfLadnServiceArea,
        SmCause::PduSessionTypeIpv6OnlyAllowed,
        SmCause::PduSessionDoesNotExist,
        SmCause::PduSessionTypeUnstructuredOnlyAllowed,
        SmCause::PduSessionTypeEthernetOnlyAllowed,
        SmCause::NotSupportedSscMode,
    ] {
        let (mut orch, psi, pti) = started_establishment();
        deliver(
            &mut orch,
            reject_bytes(psi, pti, cause, Some(two_s(30))),
            psi,
        );
        assert!(orch.backoff.is_empty(), "{cause:?}");
    }
}

/// The timer is for one procedure (§6.4.1.4.3, §6.4.2.4.3): a refused
/// establishment does not bar a modification of the same [DNN, S-NSSAI], and a
/// refused modification does not bar an establishment.
#[test]
fn the_timer_bars_only_the_refused_procedure_864() {
    let (mut orch, up) = established();
    let (psi, pti) = one_request(&orch.start_establishment(test_params()));
    deliver(
        &mut orch,
        reject_bytes(psi, pti, SmCause::UserAuthenticationFailed, Some(two_s(30))),
        psi,
    );
    assert!(orch.start_establishment(test_params()).is_empty());
    let mod_pti = pti_of(&orch.start_modification(up));

    let (mut fresh, up2) = established();
    let fresh_pti = pti_of(&fresh.start_modification(up2));
    deliver(
        &mut fresh,
        vec![0x2E, up2, fresh_pti, 0xCA, 31, 0x37, 0x01, two_s(30)],
        up2,
    );
    assert_eq!(fresh.session(up2).unwrap().state, PsState::Active);
    assert!(fresh.start_modification(up2).is_empty(), "barred");
    one_request(&fresh.start_establishment(test_params()));

    // Congestion (#26) bars both
    deliver(
        &mut orch,
        vec![0x2E, up, mod_pti, 0xCA, 26, 0x37, 0x01, two_s(30)],
        up,
    );
    assert!(orch.start_modification(up).is_empty());
}

/// §6.4.2.4.3: the causes about the requested QoS ignore the value.
#[test]
fn a_modification_refused_for_its_qos_can_be_repeated_864() {
    for cause in [44, 45, 46, 59, 83, 84] {
        let (mut orch, psi) = established();
        let pti = pti_of(&orch.start_modification(psi));
        deliver(
            &mut orch,
            vec![0x2E, psi, pti, 0xCA, cause, 0x37, 0x01, two_s(30)],
            psi,
        );
        assert!(orch.backoff.is_empty(), "#{cause}");
        assert!(!orch.start_modification(psi).is_empty(), "#{cause}");
    }
}
