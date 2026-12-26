use super::super::tests::{
    build_registration_accept_pdu, build_registration_reject_pdu,
    connected_without_user_plane_with_sr_in_flight, establish_security_context,
    network_deregistration_610, plain_service_reject, protect_downlink, reject_service_request,
    state_file_config, test_identity,
};
use super::super::USIM_INVALID_EVENTS_MAX;
use super::*;
use crate::nas::mm::persistence::UeStateSnapshot;
use crate::nas::mm::{DeregistrationCause, UpdateStatus};
use crate::timer::{TimerExpiryEvent, TIMER_T3247, TIMER_T3502};
use nextgsim_nas::ies::ie1::{DeRegistrationAccessType, ReRegistrationRequired};
use nextgsim_nas::ies::RegistrationType;

const NID: &str = "00000000001";
const SELF_ASSIGNED_NID: &str = "10000000001";
const TAI: [u8; 6] = [0x99, 0xF9, 0x07, 0x00, 0x00, 0x02];

fn registering(nid: Option<&str>) -> MmOrchestrator {
    let mut orch = MmOrchestrator::new(test_identity());
    orch.identity.snpn_nid = nid.map(str::to_string);
    orch.serving_tai = Some(TAI);
    orch.start_registration(RegistrationType::InitialRegistration);
    assert!(orch.timers().t3510.is_running());
    orch
}

fn requesting_service(nid: Option<&str>) -> MmOrchestrator {
    let mut orch = connected_without_user_plane_with_sr_in_flight();
    orch.identity.snpn_nid = nid.map(str::to_string);
    orch.serving_tai = Some(TAI);
    orch
}

/// A reject without integrity protection. `MmCause` does not have each of the causes.
fn reject(orch: &mut MmOrchestrator, raw_cause: u8, service: bool) -> Vec<MmOutput> {
    let mut pdu = if service {
        plain_service_reject(MmCause::IllegalUe)
    } else {
        build_registration_reject_pdu(MmCause::IllegalUe, None)
    };
    pdu[3] = raw_cause;
    if service {
        orch.handle_service_reject(&pdu, false)
    } else {
        orch.handle_downlink(&pdu)
    }
}

fn t3247_expires(orch: &mut MmOrchestrator) -> Vec<MmOutput> {
    orch.timers.t3247.stop(true);
    orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3247, true, 1))
}

fn registers(orch: &mut MmOrchestrator, reg_type: RegistrationType) -> bool {
    let outs = orch.start_registration(reg_type);
    outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_)))
}

/// #1034, TS 24.501 §5.3.20.2, §5.3.20.3: the causes that start T3247 in a PLMN and in an
/// SNPN, its values there, and those that count against the SNPN.
#[test]
fn an_unprotected_reject_starts_t3247_as_the_network_type_says_1034() {
    let long = Some(30..=60);
    let short = Some(15..=30);
    for (cause, plmn, snpn) in [
        (3, long.clone(), long.clone()),
        (6, long.clone(), long.clone()),
        (7, long.clone(), long.clone()),
        (11, long.clone(), None),
        (12, long.clone(), long.clone()),
        (13, long.clone(), long.clone()),
        (15, long.clone(), long.clone()),
        (22, None, None),
        (27, long.clone(), long.clone()),
        (31, long.clone(), None),
        (36, long.clone(), short.clone()),
        (62, long.clone(), None),
        (72, long.clone(), long.clone()),
        (73, long.clone(), None),
        (74, None, short),
        (75, None, long.clone()),
        (80, long, None),
    ] {
        for (nid, want) in [(None, &plmn), (Some(NID), &snpn)] {
            for service in [false, true] {
                // The value is random: enough draws to see one out of the range
                for _ in 0..10 {
                    let what = format!("#{cause}, NID {nid:?}, service {service}");
                    let mut orch = if service {
                        requesting_service(nid)
                    } else {
                        registering(nid)
                    };
                    reject(&mut orch, cause, service);
                    let t3247 = &orch.timers().t3247;
                    assert_eq!(t3247.is_running(), want.is_some(), "{what}");
                    if let Some(minutes) = want {
                        let secs = minutes.start() * 60 - 5..=minutes.end() * 60;
                        assert!(secs.contains(&t3247.remaining()), "{what}");
                    }
                    let counts = nid.is_some() && matches!(cause, 27 | 36 | 74 | 75);
                    assert_eq!(orch.snpn.attempts, u8::from(counts), "{what}");
                    let event = matches!(cause, 3 | 6 | 7);
                    assert_eq!(orch.usim_invalid_events, u8::from(event), "{what}");
                }
            }
        }
    }
}

/// #74 and #75 forbid the SNPN: the UE registers there for emergency services only. It
/// registered again at once before #1034.
#[test]
fn the_ue_does_not_register_in_a_forbidden_snpn_1034() {
    for cause in [74, 75] {
        let mut orch = registering(Some(NID));
        let outs = reject(&mut orch, cause, false);
        assert!(outs.contains(&MmOutput::PlmnSearchNeeded), "#{cause}");
        assert!(
            !registers(&mut orch, RegistrationType::InitialRegistration),
            "#{cause}"
        );
        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3502, true, 1));
        assert!(outs.is_empty(), "#{cause}: {outs:?}");
        assert!(
            registers(&mut orch, RegistrationType::EmergencyRegistration),
            "#{cause}"
        );
    }
}

/// §5.3.20.3, "Upon expiry of timer T3247": what rejects without integrity protection did
/// ends, while the attempt counter is below its maximum. A protected reject sets it there.
#[test]
fn t3247_ends_what_unprotected_rejects_of_the_snpn_did_1034() {
    for cause in [27, 74, 75] {
        let mut orch = registering(Some(NID));
        for attempt in 1..=SNPN_ATTEMPTS_MAX {
            let what = format!("#{cause}, reject {attempt}");
            reject(&mut orch, cause, false);
            assert_eq!(orch.snpn.attempts, attempt, "{what}");
            assert!(
                !registers(&mut orch, RegistrationType::InitialRegistration),
                "{what}"
            );
            let outs = t3247_expires(&mut orch);
            let ends = attempt < SNPN_ATTEMPTS_MAX;
            if cause == 27 {
                // LIMITED-SERVICE: the registration starts here
                let sent = outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_)));
                assert_eq!(sent, ends, "{what}: {outs:?}");
            } else {
                assert_eq!(outs.contains(&MmOutput::PlmnSearchNeeded), ends, "{what}");
                assert_eq!(
                    registers(&mut orch, RegistrationType::InitialRegistration),
                    ends,
                    "{what}"
                );
            }
        }
    }
    for cause in [
        MmCause::N1ModeNotAllowed,
        MmCause::TemporarilyNotAuthorizedForSnpn,
        MmCause::PermanentlyNotAuthorizedForSnpn,
    ] {
        for service in [false, true] {
            let mut orch = if service {
                requesting_service(Some(NID))
            } else {
                registering(Some(NID))
            };
            if service {
                reject_service_request(&mut orch, cause, None, 2);
            } else {
                orch.handle_registration_reject(&build_registration_reject_pdu(cause, None), true);
            }
            assert_eq!(orch.snpn.attempts, SNPN_ATTEMPTS_MAX, "{cause:?} {service}");
            let outs = t3247_expires(&mut orch);
            assert!(outs.is_empty(), "{cause:?} {service}: {outs:?}");
            assert!(
                !registers(&mut orch, RegistrationType::InitialRegistration),
                "{cause:?} {service}"
            );
        }
    }
}

/// TS 23.122 §4.9.3.0: an SNPN that a protected #74 forbade is allowed again after 60
/// minutes, one that #75 forbade is not.
#[test]
fn a_temporarily_forbidden_snpn_is_allowed_again_1034() {
    for (cause, ends) in [
        (MmCause::TemporarilyNotAuthorizedForSnpn, true),
        (MmCause::PermanentlyNotAuthorizedForSnpn, false),
    ] {
        let mut orch = registering(Some(NID));
        orch.handle_registration_reject(&build_registration_reject_pdu(cause, None), true);
        assert!(!orch.tick().contains(&MmOutput::PlmnSearchNeeded));
        let early = Instant::now() + Duration::from_secs(59 * 60);
        assert!(orch.end_snpn_temporarily_forbidden(early).is_empty());
        assert!(orch.snpn.forbidden(), "{cause:?}");

        if let Some(until) = &mut orch.snpn.forbidden_until {
            *until = Instant::now();
        }
        let outs = orch.tick();
        assert_eq!(outs.contains(&MmOutput::PlmnSearchNeeded), ends);
        assert_eq!(
            registers(&mut orch, RegistrationType::InitialRegistration),
            ends,
            "{cause:?}"
        );
    }
}

/// No SNPN selection when the time is over for a UE that got emergency services meanwhile, or
/// for an SNPN that is also permanently forbidden.
#[test]
fn the_end_of_the_time_moves_only_a_searching_ue_1034() {
    for permanently in [false, true] {
        let mut orch = registering(Some(NID));
        orch.forbid_snpn(false, true);
        if permanently {
            orch.forbid_snpn(true, true);
            orch.state
                .switch_mm_state(MmSubState::DeregisteredPlmnSearch);
        } else {
            orch.state
                .switch_mm_state(MmSubState::RegisteredNormalService);
        }
        let late = Instant::now() + Duration::from_secs(61 * 60);
        let outs = orch.end_snpn_temporarily_forbidden(late);
        assert!(outs.is_empty(), "{permanently}: {outs:?}");
        assert!(!orch.snpn.temporarily_forbidden);
        assert_eq!(orch.snpn.forbidden(), permanently);
    }
}

/// The counters are of one entry of the "list of subscriber data": kept over a restart, not
/// used for another network, and erased when the USIM is removed.
#[test]
fn the_counters_are_of_one_snpn_1034() {
    let (config, path) = state_file_config("snpn-counters");
    let identity = |nid: Option<&str>| {
        let mut identity = test_identity();
        identity.snpn_nid = nid.map(str::to_string);
        identity
    };
    for cause in [74, 27] {
        let mut orch = MmOrchestrator::from_config(identity(Some(NID)), &config);
        orch.snpn = SnpnAccess::default();
        orch.serving_tai = Some(TAI);
        orch.usim_invalid_events = 2;
        orch.start_registration(RegistrationType::InitialRegistration);
        reject(&mut orch, cause, false);
        for (nid, want) in [
            (Some(NID), (2, 1)),
            (Some("00000000002"), (0, 0)),
            (None, (0, 0)),
        ] {
            let other = MmOrchestrator::from_config(identity(nid), &config);
            let counters = (other.usim_invalid_events, other.snpn.attempts);
            assert_eq!(counters, want, "#{cause}, NID {nid:?}");
        }
    }
    let counted = UeStateSnapshot {
        snpn_attempts: 1,
        ..UeStateSnapshot::default()
    };
    assert!(!counted.is_empty());

    let mut orch = registering(Some(NID));
    reject(&mut orch, 74, false);
    orch.start_deregistration_for(DeregistrationCause::UsimRemoval);
    assert_eq!(orch.snpn.attempts, 0);
    assert!(!orch.snpn.forbidden());
    std::fs::remove_file(&path).unwrap();
}

/// §5.5.1.2.4: a REGISTRATION ACCEPT resets both counters. Not one for emergency services: a
/// UE with an invalid USIM or in a forbidden SNPN gets it too.
#[test]
fn a_registration_accept_resets_the_counters_1034() {
    for (reg_type, want) in [
        (RegistrationType::InitialRegistration, (0, 0)),
        (RegistrationType::MobilityRegistrationUpdating, (0, 0)),
        (
            RegistrationType::EmergencyRegistration,
            (USIM_INVALID_EVENTS_MAX, 3),
        ),
    ] {
        let mut orch = establish_security_context();
        orch.identity.snpn_nid = Some(NID.to_string());
        orch.usim_invalid_events = USIM_INVALID_EVENTS_MAX;
        orch.snpn.attempts = 3;
        orch.pending_reg_type = reg_type;
        let accept = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&accept);
        assert!(orch.state().is_registered(), "{reg_type:?}");
        let counters = (orch.usim_invalid_events, orch.snpn.attempts);
        assert_eq!(counters, want, "{reg_type:?}");
    }
}

fn deregistered_by_the_network(
    nid: Option<&str>,
    cause: Option<MmCause>,
    rereg: ReRegistrationRequired,
    leaving: bool,
) -> (MmOrchestrator, Vec<MmOutput>) {
    let mut orch = establish_security_context();
    let accept = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
    orch.handle_downlink(&accept);
    orch.identity.snpn_nid = nid.map(str::to_string);
    orch.registration_attempt_counter = 2;
    if leaving {
        orch.start_deregistration(false);
    }
    let mut request = network_deregistration_610(DeRegistrationAccessType::ThreeGppAccess, rereg);
    if let Some(cause) = cause {
        request.extend([0x58, cause as u8]);
    }
    let request = protect_downlink(&orch, &request, 2);
    let outs = orch.handle_downlink(&request);
    (orch, outs)
}

/// §5.5.2.3.2, §5.5.2.3.4 b): #11 in a PLMN, #74 in an SNPN and #75 in an SNPN with a globally
/// unique identity end the access to the network. Elsewhere each is handled as no cause.
#[test]
fn a_deregistration_cause_counts_only_in_its_kind_of_network_1034() {
    let networks = [None, Some(NID), Some(SELF_ASSIGNED_NID)];
    for (cause, fits) in [
        (None, [false; 3]),
        (Some(MmCause::PlmnNotAllowed), [true, false, false]),
        (
            Some(MmCause::TemporarilyNotAuthorizedForSnpn),
            [false, true, true],
        ),
        (
            Some(MmCause::PermanentlyNotAuthorizedForSnpn),
            [false, true, false],
        ),
    ] {
        for (nid, fits) in networks.into_iter().zip(fits) {
            let what = format!("{cause:?}, NID {nid:?}");
            let forbidden = |orch: &MmOrchestrator| {
                [
                    !orch.forbidden_plmns().is_empty(),
                    orch.snpn.temporarily_forbidden,
                    orch.snpn.permanently_forbidden,
                ]
            };
            let want = [
                fits && cause == Some(MmCause::PlmnNotAllowed),
                fits && cause == Some(MmCause::TemporarilyNotAuthorizedForSnpn),
                fits && cause == Some(MmCause::PermanentlyNotAuthorizedForSnpn),
            ];
            let not_required = ReRegistrationRequired::NotRequired;
            let (orch, outs) = deregistered_by_the_network(nid, cause, not_required, false);
            assert_eq!(forbidden(&orch), want, "{what}");
            let status = if fits {
                UpdateStatus::RoamingNotAllowed
            } else {
                UpdateStatus::NotUpdated
            };
            assert_eq!(orch.state().update_status(), status, "{what}");
            let substate = if fits {
                MmSubState::DeregisteredPlmnSearch
            } else {
                MmSubState::DeregisteredAttemptingRegistration
            };
            assert_eq!(orch.state().mm_substate(), substate, "{what}");
            assert!(orch.stored_guti().is_none(), "{what}");
            assert_eq!(outs.contains(&MmOutput::PlmnSearchNeeded), fits, "{what}");
            let attempts = if fits { 0 } else { 2 };
            assert_eq!(orch.registration_attempt_counter(), attempts, "{what}");
            assert_eq!(
                orch.snpn.forbidden_until.is_some(),
                orch.snpn.temporarily_forbidden,
                "{what}"
            );

            // The UE was leaving: it searches for no other network
            let (orch, outs) = deregistered_by_the_network(nid, cause, not_required, true);
            assert_eq!(forbidden(&orch), want, "{what}");
            assert!(!outs.contains(&MmOutput::PlmnSearchNeeded), "{what}");

            // "re-registration required": the cause has no effect
            let required = ReRegistrationRequired::Required;
            let (orch, outs) = deregistered_by_the_network(nid, cause, required, false);
            assert_eq!(forbidden(&orch), [false; 3], "{what}");
            assert!(!outs.contains(&MmOutput::PlmnSearchNeeded), "{what}");
        }
    }
}
