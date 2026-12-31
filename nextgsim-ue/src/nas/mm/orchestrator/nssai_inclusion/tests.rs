use nextgsim_nas::ies::ie1::NssaiInclusionMode::{A, B, C, D};

use super::super::tests::{
    accept_with, connected_with_accept, protect_downlink, state_file_config, test_identity,
};
use super::*;
use crate::nas::mm::{ConfigUpdateProcedure, ConfigurationUpdateCommand};
use RegistrationType::{
    EmergencyRegistration, InitialRegistration, MobilityRegistrationUpdating,
    PeriodicRegistrationUpdating, SnpnOnboardingRegistration,
};

const HOME: [u8; 6] = [0x99, 0xF9, 0x07, 0, 0, 1];
const OTHER: [u8; 6] = [0x99, 0xF9, 0x08, 0, 0, 1];

/// The network configures SST 1 and 3, allows SST 1 and 7, and gives a 5G-GUTI.
fn slices(accept: &mut RegistrationAccept) {
    accept.configured_nssai = Some(vec![1, 1, 1, 3]);
    accept.allowed_nssai = Some(vec![1, 1, 1, 7]);
    let guti = vec![0xF2, 0x99, 0xF9, 0x07, 1, 0, 0x40, 0xDE, 0xAD, 0xBE, 0xEF];
    accept.guti = Some(Ie5gsMobileIdentity::new(MobileIdentityType::Guti, guti));
}

/// A UE in 5GMM-IDLE mode that got the accept of `with` in the home network.
fn idle(with: impl FnOnce(&mut RegistrationAccept)) -> MmOrchestrator {
    let mut orch = connected_with_accept(|accept| {
        slices(accept);
        with(accept);
    });
    orch.on_nas_signalling_connection_released();
    orch.set_serving_tai(HOME);
    assert!(orch.state().is_idle());
    orch
}

fn given(orch: &MmOrchestrator) -> Vec<u8> {
    let nssai = orch.nssai_for_lower_layers();
    nssai.iter().map(|slice| slice.sst).collect()
}

/// What the lower layers get with a registration request of `kind`.
fn registers(orch: &mut MmOrchestrator, kind: RegistrationType) -> Vec<u8> {
    let outs = orch.start_registration(kind);
    assert!(outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))));
    given(orch)
}

/// Table 4.6.2.3.1, the rows of the REGISTRATION REQUEST, and its NOTE 2.
#[test]
fn the_mode_decides_what_goes_with_a_registration_request_1103() {
    let (requested, allowed, none) = (vec![1, 3], vec![1, 7], vec![]);
    for (mode, update, periodic) in [
        (Some(A), &requested, &allowed),
        (Some(B), &requested, &allowed),
        (Some(C), &requested, &none),
        (Some(D), &none, &none),
        (None, &none, &none),
    ] {
        for (kind, wanted) in [
            (InitialRegistration, update),
            (MobilityRegistrationUpdating, update),
            (PeriodicRegistrationUpdating, periodic),
            (EmergencyRegistration, &none),
            (SnpnOnboardingRegistration, &none),
        ] {
            let mut orch = idle(|accept| accept.nssai_inclusion_mode = mode);
            assert_eq!(&registers(&mut orch, kind), wanted, "{mode:?} {kind:?}");
        }
    }
}

/// The rows of the SERVICE REQUEST, with NOTE 1 and NOTE 2. Sessions 5 and 6 share a slice,
/// session 7 has another one.
#[test]
fn the_mode_decides_what_goes_with_a_service_request_1103() {
    use ServiceType::{Data, EmergencyServices, EmergencyServicesFallback, Signalling};
    let ask = |mode, service, psis: &[u8], released: bool| {
        let mut orch = idle(|accept| accept.nssai_inclusion_mode = Some(mode));
        orch.on_session_slice(5, Some(&[9]));
        orch.on_session_slice(6, Some(&[9]));
        orch.on_session_slice(7, Some(&[2, 0, 0, 7]));
        if released {
            orch.on_session_slice(7, None);
        }
        let status = psis.iter().map(|&psi| uplink_data_status_bit(psi)).sum();
        let outs = orch.start_service_request(service, Some(status).filter(|s| *s != 0));
        assert!(outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))));
        orch.nssai_for_lower_layers()
    };
    let (nine, two) = (SNssai::new(9), SNssai::with_sd(2, [0, 0, 7]));
    let allowed = vec![SNssai::new(1), SNssai::new(7)];
    assert_eq!(ask(A, Data, &[5], false), allowed);
    assert_eq!(ask(A, Signalling, &[], false), allowed);
    assert_eq!(ask(B, Data, &[5, 6], false), [nine]);
    assert_eq!(ask(B, Data, &[5, 7], false), [nine, two]);
    assert_eq!(ask(B, Data, &[7], false), [two]);
    assert_eq!(ask(B, Data, &[7], true), [], "released");
    assert_eq!(ask(B, Signalling, &[], false), []);
    assert_eq!(ask(C, Data, &[5], false), []);
    assert_eq!(ask(D, Data, &[5], false), []);
    for service in [EmergencyServices, EmergencyServicesFallback] {
        assert_eq!(ask(A, service, &[], false), [], "{service:?}");
        assert_eq!(ask(B, service, &[5], false), [], "{service:?}");
    }
}

/// The requested NSSAI is the one of the request: without a rejected S-NSSAI, and from the
/// default configured NSSAI after an update of it, not the one of the file. None at all goes
/// when no slice is left.
#[test]
fn the_requested_nssai_is_the_one_of_the_registration_1103() {
    let mut orch = idle(|accept| {
        accept.nssai_inclusion_mode = Some(A);
        accept.rejected_nssai = Some(vec![0x10, 3]);
    });
    assert_eq!(registers(&mut orch, InitialRegistration), [1]);
    let requested = orch.requested_nssai_for_registration();
    assert_eq!(requested, Some(vec![1, 1]), "as in the request");

    let without_configured = || {
        idle(|accept| {
            accept.nssai_inclusion_mode = Some(A);
            accept.configured_nssai = None;
        })
    };
    let mut orch = without_configured();
    assert_eq!(registers(&mut orch, InitialRegistration), [1], "the file");
    let mut orch = without_configured();
    let mut home = orch.stored_home_network();
    home.default_configured_nssai = Some(vec![1, 1, 1, 2]);
    orch.restore_home_network(home);
    assert_eq!(registers(&mut orch, InitialRegistration), [1, 2]);

    let mut orch = idle(|accept| {
        accept.nssai_inclusion_mode = Some(A);
        accept.rejected_nssai = Some(vec![0x10, 1, 0x10, 3]);
    });
    assert_eq!(registers(&mut orch, InitialRegistration), [0u8; 0]);
}

/// Without a mode of the network: none on the first registration (a UE new to the network), and
/// after an accept the mode C only in the home PLMN of a UE that is configured for it.
#[test]
fn the_mode_that_the_home_network_configures_1103() {
    let mut new = MmOrchestrator::new(test_identity());
    new.inclusion.home_default_is_c = true;
    assert_eq!(registers(&mut new, InitialRegistration), [0u8; 0]);

    let accepted = |tai, default_is_c, mode| {
        let mut orch = connected_with_accept(slices);
        orch.inclusion.home_default_is_c = default_is_c;
        orch.set_serving_tai(tai);
        let accept = accept_with(|accept| {
            slices(accept);
            accept.nssai_inclusion_mode = mode;
        });
        orch.handle_downlink(&protect_downlink(&orch, &accept, 2));
        orch.on_nas_signalling_connection_released();
        registers(&mut orch, InitialRegistration)
    };
    assert_eq!(accepted(HOME, true, None), [1, 3]);
    assert_eq!(accepted(HOME, false, None), [0u8; 0]);
    assert_eq!(accepted(OTHER, true, None), [0u8; 0], "a visited PLMN");
    assert_eq!(accepted(HOME, true, Some(D)), [0u8; 0], "the AMF decides");
}

/// An accept without the IE keeps the mode of the network. Another network does not have it,
/// except an equivalent PLMN in the registration area.
#[test]
fn a_mode_is_of_its_network_1103() {
    let mut orch = connected_with_accept(|accept| {
        slices(accept);
        accept.nssai_inclusion_mode = Some(A);
    });
    orch.handle_downlink(&protect_downlink(&orch, &accept_with(slices), 2));
    assert_eq!(orch.inclusion_mode(), A, "kept");
    orch.set_serving_tai(OTHER);
    assert_eq!(orch.inclusion_mode(), D, "another PLMN");

    let both = vec![0x41, 0x99, 0xF9, 0x07, 0, 0, 1, 0x99, 0xF9, 0x08, 0, 0, 1];
    let home = vec![0x00, 0x99, 0xF9, 0x07, 0, 0, 1];
    let equivalent = Some(OTHER[..3].to_vec());
    for (tai_list, equivalent, wanted) in [
        (&both, equivalent.clone(), B),
        (&both, None, D),
        (&home, equivalent, D),
    ] {
        let mut orch = connected_with_accept(|accept| {
            accept.nssai_inclusion_mode = Some(B);
            accept.tai_list = Some(tai_list.clone());
            accept.equivalent_plmns = equivalent.clone();
        });
        orch.set_serving_tai(OTHER);
        assert_eq!(orch.inclusion_mode(), wanted, "{tai_list:?} {equivalent:?}");
    }

    orch.set_serving_tai(HOME);
    orch.identity.snpn_nid = Some("7AB01234567".into());
    assert_eq!(orch.inclusion_mode(), D, "an SNPN with the same PLMN ID");
}

/// A change of the subscribed slices deletes the modes of the other networks (§5.4.4.3).
#[test]
fn a_change_of_the_slices_deletes_the_modes_of_other_networks_1103() {
    let mut orch = idle(|_| {});
    orch.store_inclusion_mode(Some(A));
    orch.set_serving_tai(OTHER);
    orch.store_inclusion_mode(Some(B));
    let command = ConfigurationUpdateCommand::decode(&mut &[0xD1, 0x91][..]).expect("decodes");
    orch.apply_config_update(&ConfigUpdateProcedure::process_command(&command));
    assert_eq!(orch.inclusion_mode(), B, "the current one");
    orch.set_serving_tai(HOME);
    assert_eq!(orch.inclusion_mode(), D);
}

/// The oldest mode goes when there are too many, and a new one of a network replaces its old.
#[test]
fn the_modes_keep_to_their_limit_1103() {
    let mut orch = idle(|_| {});
    for plmn in (0u8..=16).chain([16]) {
        orch.set_serving_tai([0x99, 0xF9, plmn, 0, 0, 1]);
        orch.store_inclusion_mode(Some(A));
    }
    let plmns: Vec<u8> = orch.inclusion.stored.iter().map(|m| m.plmn[2]).collect();
    assert_eq!(plmns, (1..=16).collect::<Vec<u8>>());
}

/// The mode is in the state file (Annex C.1): a UE that starts again names its slices with its
/// first request, also after its registration is deleted.
#[test]
fn the_mode_stays_over_a_restart_1103() {
    let (config, path) = state_file_config("inclusion");
    for deletes in [false, true] {
        let mut orch = idle(|accept| accept.nssai_inclusion_mode = Some(C));
        orch.state_file = Some(path.clone());
        orch.persist_state();
        if deletes {
            orch.delete_registration_context();
        }
        let mut again = MmOrchestrator::from_config(test_identity(), &config);
        assert_eq!(registers(&mut again, InitialRegistration), [1, 3]);
    }
    let _ = std::fs::remove_dir_all(path.parent().expect("its directory"));
}

/// Nothing goes with a message on a connection that is up.
#[test]
fn no_nssai_on_a_connection_that_is_up_1103() {
    let mut orch = connected_with_accept(|accept| accept.nssai_inclusion_mode = Some(A));
    orch.start_registration(MobilityRegistrationUpdating);
    assert!(orch.nssai_for_lower_layers().is_empty());
}
