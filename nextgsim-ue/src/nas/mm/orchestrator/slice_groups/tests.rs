//! The slice groups as nextgcore's AMF sends them.

use super::super::tests::{build_registration_accept_pdu, test_identity};
use super::*;
use crate::nas::mm::config_update::{ConfigUpdateProcedure, ConfigurationUpdateCommand};
use nextgsim_common::config::UeConfig;
use nextgsim_nas::ies::RegistrationType;
use nextgsim_nas::messages::mm::RegistrationRequest;

const S1: (u8, Option<[u8; 3]>) = (1, None);
const S2: (u8, Option<[u8; 3]>) = (2, Some([0xAA, 0xBB, 0xCC]));

/// Configured NSSAI: S1 and S2.
const CONFIGURED: [u8; 9] = [0x31, 7, 1, 1, 4, 2, 0xAA, 0xBB, 0xCC];
/// Group 7 with S1 and priority 3.
const GROUP_7: [u8; 6] = [5, 7, 2, 1, 1, 3];
/// Group 8 with S1, S2 and S3 and priority 255, valid in TAC 1 of 999/70.
const GROUP_8: [u8; 21] = [
    20, 8, 9, 1, 1, 4, 2, 0xAA, 0xBB, 0xCC, 1, 3, 0xFF, 7, 0, 0x99, 0xF9, 0x07, 0, 0, 1,
];

fn ue(slice_groups: bool) -> MmOrchestrator {
    let config = UeConfig {
        slice_groups,
        ..UeConfig::default()
    };
    MmOrchestrator::from_config(test_identity(), &config)
}

fn nsag(iei: u8, groups: &[&[u8]]) -> Vec<u8> {
    let value = groups.concat();
    [&[iei, 0, value.len() as u8], &value[..]].concat()
}

/// A CONFIGURATION UPDATE COMMAND with `ies`.
fn command(orch: &mut MmOrchestrator, ies: &[&[u8]]) {
    let ies = ies.concat();
    let command = ConfigurationUpdateCommand::decode(&mut &ies[..]).expect("a command");
    orch.apply_config_update(&ConfigUpdateProcedure::process_command(&command));
}

fn ids(orch: &MmOrchestrator) -> Vec<u8> {
    orch.slice_groups().iter().map(|group| group.id).collect()
}

/// The capability: LPP, RACS and NSAG (octet 7, bit 6), or without NSAG.
#[test]
fn the_ue_says_that_it_supports_slice_groups() {
    for (supported, expected) in [
        (true, &[0x10, 5, 0x04, 0x80, 0, 0, 0x20][..]),
        (false, &[0x10, 2, 0x04, 0x80]),
    ] {
        let mut orch = ue(supported);
        orch.start_registration(RegistrationType::InitialRegistration);
        let full = orch.last_registration_request.clone().expect("a request");
        let request = RegistrationRequest::decode(&mut &full[3..]).expect("decodes");
        assert_eq!(request.five_gmm_capability.as_deref(), Some(&expected[2..]));
        let has_it = full.windows(expected.len()).any(|w| w == expected);
        assert!(has_it, "{full:02X?}");
    }
}

/// From the REGISTRATION ACCEPT, then other ones by commands, and none any more.
#[test]
fn the_ue_holds_the_groups_that_it_got_last() {
    let mut orch = ue(true);
    let accept = build_registration_accept_pdu(true);
    let accept = [&accept[..], &nsag(0x7C, &[&GROUP_7])].concat();
    orch.handle_registration_accept(&accept);
    let seven = SliceGroup {
        id: 7,
        slices: vec![S1],
        priority: 3,
        tai_list: None,
    };
    assert_eq!(orch.slice_groups(), [seven]);

    // S3 is not configured.
    let both = nsag(0x73, &[&GROUP_7, &GROUP_8]);
    command(&mut orch, &[&[0xD1], &CONFIGURED, &both]);
    let [_, eight] = orch.slice_groups() else {
        panic!("{:?}", orch.slice_groups());
    };
    assert_eq!((eight.id, eight.priority), (8, 255));
    assert_eq!(eight.slices, [S1, S2]);
    assert_eq!(eight.tai_list.as_deref(), Some(&GROUP_8[14..]));
    assert_eq!(eight.to_string(), "8 with priority 255 for 1 2-aabbcc");

    command(&mut orch, &[&[0xD1]]);
    assert_eq!(ids(&orch), [7, 8], "a command about something else");
    command(&mut orch, &[&[0xD1], &nsag(0x73, &[&GROUP_8])]);
    assert_eq!(ids(&orch), [8], "a new list replaces the old one");
    command(&mut orch, &[&[0xD1], &CONFIGURED]);
    assert!(orch.slice_groups().is_empty(), "configured slices alone");
}

/// Groups are kept over a malformed list, count in their network only, and are not stored
/// when the UE does not support them. An unknown IE before them is skipped by its length.
#[test]
fn the_ue_ignores_what_it_cannot_use() {
    let mut orch = ue(true);
    let good = nsag(0x73, &[&GROUP_7]);
    let unknown = [0x7E, 0, 3, 0x73, 0, 0];
    command(&mut orch, &[&unknown, &good]);
    assert_eq!(ids(&orch), [7]);
    for bad in [
        &[][..],
        &[5, 9, 2, 1, 1],
        &[2, 9, 0],
        &[3, 9, 0, 1],
        &[5, 9, 2, 2, 1, 1],
        &[7, 9, 4, 1, 1, 4, 2, 3],
        &[4, 9, 2, 1, 1],
        &[7, 9, 2, 1, 1, 1, 2, 0],
        &[&GROUP_8[..], &[9]].concat(),
    ] {
        command(&mut orch, &[&nsag(0x73, &[bad])]);
        assert_eq!(ids(&orch), [7], "{bad:?}");
    }
    let unconfigured = [5, 9, 2, 1, 3, 1];
    command(&mut orch, &[&nsag(0x73, &[&unconfigured, &GROUP_7])]);
    assert_eq!(ids(&orch), [7], "no slice of 9 is configured");

    let many: Vec<[u8; 6]> = (0..40).map(|id| [5, id, 2, 1, 1, 3]).collect();
    let many: Vec<&[u8]> = many.iter().map(|group| &group[..]).collect();
    command(&mut orch, &[&nsag(0x73, &many)]);
    assert_eq!(ids(&orch), Vec::from_iter(0..32));

    orch.identity.snpn_nid = Some("00000000001".to_string());
    assert!(orch.slice_groups().is_empty(), "another network");

    let mut orch = ue(false);
    command(&mut orch, &[&good]);
    assert!(orch.slice_groups().is_empty());
}
