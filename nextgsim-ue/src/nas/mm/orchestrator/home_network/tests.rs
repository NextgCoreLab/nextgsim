use super::super::tests::{
    accept_with, connected_with_accept, establish_security_context, first_sent_pdu, open_uplink,
    protect_downlink, state_file_config, test_identity,
};
use super::super::RrcConnectionEvent;
use super::*;
use crate::nas::mm::persistence::UeStateSnapshot;
use crate::rrc::cell_selection::Plmn;
use nextgsim_nas::messages::mm::{DlNasTransport, RegistrationComplete, UlNasTransport};

const SOR: PayloadContainerType = PayloadContainerType::SorTransparentContainer;
const UPU: PayloadContainerType = PayloadContainerType::UeParametersUpdateTransparentContainer;
/// 001/01 and 262/01
const PLMN_A: [u8; 3] = [0x00, 0xF1, 0x10];
const PLMN_B: [u8; 3] = [0x62, 0xF2, 0x10];
/// SST 2, and SST 1 with SD 010203
const NEW_NSSAI: [u8; 7] = [0x01, 0x02, 0x04, 0x01, 0x01, 0x02, 0x03];

fn kausf(orch: &MmOrchestrator) -> [u8; 32] {
    *orch.sec.keys().kausf().expect("K_AUSF")
}

/// A container as the AUSF builds it.
fn container(header: u8, mac: [u8; 16], counter: u16, data: &[u8]) -> Vec<u8> {
    let mut out = vec![header];
    out.extend(mac);
    out.extend(counter.to_be_bytes());
    out.extend(data);
    out
}

fn sor(orch: &MmOrchestrator, header: u8, counter: u16, data: &[u8]) -> Vec<u8> {
    let mac = sor_mac_iausf(&kausf(orch), header, counter, data);
    container(header, mac, counter, data)
}

fn upu(orch: &MmOrchestrator, header: u8, counter: u16, data: &[u8]) -> Vec<u8> {
    let mac = upu_mac_iausf(&kausf(orch), data, counter);
    container(header, mac, counter, data)
}

/// Any access technology, NG-RAN
fn list(plmns: &[[u8; 3]]) -> Vec<u8> {
    plmns
        .iter()
        .flat_map(|p| [p[0], p[1], p[2], 0x08, 0x00])
        .collect()
}

fn set(set_type: u8, data: &[u8]) -> Vec<u8> {
    let mut out = vec![set_type];
    out.extend((data.len() as u16).to_be_bytes());
    out.extend(data);
    out
}

/// A DL NAS TRANSPORT with `payload`, in the protection of the UE's context.
fn deliver(orch: &mut MmOrchestrator, kind: PayloadContainerType, payload: &[u8]) -> Vec<MmOutput> {
    let mut plain = Vec::new();
    DlNasTransport::new(kind, payload.to_vec()).encode(&mut plain);
    let sqn = orch.sec.downlink_count().sqn.wrapping_add(1);
    let pdu = protect_downlink(orch, &plain, sqn);
    orch.handle_downlink(&pdu)
}

/// The container of the UL NAS TRANSPORT in `outs`.
fn answer(orch: &MmOrchestrator, outs: &[MmOutput]) -> Option<(PayloadContainerType, Vec<u8>)> {
    outs.iter().find_map(|out| match out {
        MmOutput::SendNasPdu(pdu) => {
            let plain = open_uplink(orch, pdu);
            let ul = UlNasTransport::decode(&mut &plain[3..]).expect("UL NAS TRANSPORT");
            Some((ul.payload_container_type, ul.payload_container))
        }
        _ => None,
    })
}

fn search(outs: &[MmOutput]) -> Option<(bool, bool)> {
    outs.iter().find_map(|out| match out {
        MmOutput::SteeringOfRoaming {
            failed,
            in_registration,
        } => Some((*failed, *in_registration)),
        _ => None,
    })
}

fn registered() -> MmOrchestrator {
    let mut orch = connected_with_accept(|_| {});
    orch.set_configured_operator_plmns(vec![PLMN_B, [0x02, 0xF8, 0x10]]);
    orch
}

/// #867: a list with a good MAC replaces the highest entries of the operator list,
/// takes its PLMNs off the forbidden list and is acknowledged when asked.
#[test]
fn a_steering_list_is_used_and_acknowledged_867() {
    for ack in [true, false] {
        let mut orch = registered();
        orch.forbidden_plmns = vec![PLMN_A, [0x02, 0xF8, 0x20]];
        let header = if ack { 0x0E } else { 0x06 };
        let payload = sor(&orch, header, 1, &list(&[PLMN_A]));
        let outs = deliver(&mut orch, SOR, &payload);
        assert_eq!(orch.operator_plmns(), [PLMN_A, [0x02, 0xF8, 0x10]]);
        assert_eq!(orch.forbidden_plmns, [[0x02, 0xF8, 0x20]]);
        assert!(outs.iter().any(|o| matches!(
            o,
            MmOutput::OperatorPlmnsUpdated(l) if l[..] == *orch.operator_plmns()
        )));
        assert_eq!(search(&outs), Some((false, false)));
        let mut expected = vec![0x01];
        expected.extend(sor_mac_iue(&kausf(&orch), 1));
        assert_eq!(answer(&orch, &outs), ack.then_some((SOR, expected)));
    }
}

/// What the NAS task does with the outputs that are for the selector.
fn pass_on(outs: &[MmOutput], selector: &mut PlmnSelector) {
    for out in outs {
        match out {
            MmOutput::OperatorPlmnsUpdated(plmns) => {
                selector.set_operator_preferred(plmns.iter().map(plmn_from_bcd).collect());
            }
            MmOutput::SteeringCheckPassed => selector.on_steering_check_passed(),
            MmOutput::SteeringOfRoaming {
                failed,
                in_registration,
            } => selector.on_steering_of_roaming(*failed, *in_registration),
            _ => {}
        }
    }
}

/// #867: refused on A before and registered on B, the UE goes to A when a steering list
/// names it. Both the orchestrator and the selector had A as forbidden.
#[test]
fn a_steering_list_moves_the_ue_to_a_plmn_that_was_forbidden_867() {
    let [a, b] = [PLMN_A, PLMN_B].map(|p| plmn_from_bcd(&p));
    let mut orch = registered();
    orch.forbidden_plmns = vec![PLMN_A];
    let mut selector = PlmnSelector::new(Plmn::new(310, 410, true));
    selector.set_forbidden(vec![a]);
    selector.set_available_plmns(vec![a, b]);
    selector.set_operator_preferred(vec![b]);
    selector.set_registered_plmn(Some(b));

    let payload = sor(&orch, 0x0E, 1, &list(&[PLMN_A]));
    let outs = deliver(&mut orch, SOR, &payload);
    pass_on(&outs, &mut selector);
    assert!(!orch.plmn_search_due(&mut selector), "connected");
    orch.on_rrc_connection_event(RrcConnectionEvent::Released);
    assert!(orch.plmn_search_due(&mut selector));
    selector.set_registered_plmn(None);
    assert_eq!(selector.select(&[a, b]), Some(a));
}

/// #867: a PLMN that no steering list names stays forbidden.
#[test]
fn a_steering_list_does_not_free_another_forbidden_plmn_867() {
    let [a, b] = [PLMN_A, PLMN_B].map(|p| plmn_from_bcd(&p));
    let mut orch = registered();
    orch.forbidden_plmns = vec![PLMN_A];
    let mut selector = PlmnSelector::new(Plmn::new(310, 410, true));
    selector.set_available_plmns(vec![a, b]);
    selector.set_operator_preferred(vec![a, b]);
    selector.set_registered_plmn(Some(b));
    let payload = sor(&orch, 0x0E, 1, &list(&[PLMN_B]));
    let outs = deliver(&mut orch, SOR, &payload);
    pass_on(&outs, &mut selector);
    selector.set_operator_preferred(vec![a, b]);
    orch.on_rrc_connection_event(RrcConnectionEvent::Released);
    assert!(!orch.plmn_search_due(&mut selector));
}

/// #867: at switch-off and USIM removal the PLMNs of failed checks are forgotten; the
/// steered list goes with the USIM only.
#[test]
fn steering_ends_with_the_usim_867() {
    let [a, b] = [PLMN_A, PLMN_B].map(|p| plmn_from_bcd(&p));
    for (cause, forgotten, steered) in [
        (DeregistrationCause::UsimRemoval, true, false),
        (DeregistrationCause::SwitchOff, true, true),
        (DeregistrationCause::Disable5g, false, true),
    ] {
        let mut orch = registered();
        let mut selector = PlmnSelector::new(Plmn::new(310, 410, true));
        selector.set_available_plmns(vec![a, b]);
        selector.set_registered_plmn(Some(b));
        let payload = sor(&orch, 0x0E, 1, &list(&[PLMN_A]));
        pass_on(&deliver(&mut orch, SOR, &payload), &mut selector);
        assert!(selector.take_steering_search(true));
        selector.on_steering_of_roaming(true, true);
        assert!(selector.take_steering_search(true));

        orch.start_deregistration_for(cause);
        orch.end_steering_of_roaming(cause, &mut selector);
        assert_eq!(orch.operator_plmns().contains(&PLMN_A), steered, "{cause}");
        selector.on_steering_of_roaming(true, true);
        assert_eq!(selector.take_steering_search(true), forgotten, "{cause}");
    }
}

/// #867: "no change" is acknowledged and changes nothing.
#[test]
fn no_change_is_acknowledged_867() {
    // List type 1 as in NOTE 5 of table 9.11.3.51.1, and 0
    for header in [0x0C, 0x08] {
        let mut orch = registered();
        let before = orch.operator_plmns().to_vec();
        let payload = sor(&orch, header, 1, &[]);
        let outs = deliver(&mut orch, SOR, &payload);
        assert!(answer(&orch, &outs).is_some());
        assert_eq!(search(&outs), None);
        assert!(outs.contains(&MmOutput::SteeringCheckPassed));
        assert_eq!(orch.operator_plmns(), before);
    }
}

/// #867: a wrong MAC, a counter that is not higher, zero or an octet changed after
/// protection: nothing is used or acknowledged, and the UE looks for another PLMN.
#[test]
fn a_steering_container_that_fails_the_check_is_discarded_867() {
    let mut orch = registered();
    let payload = sor(&orch, 0x0E, 5, &list(&[PLMN_A]));
    deliver(&mut orch, SOR, &payload);
    let before = orch.operator_plmns().to_vec();

    let new = list(&[[0x02, 0xF8, 0x30]]);
    let mut wrong_mac = sor(&orch, 0x0E, 6, &new);
    wrong_mac[1] ^= 1;
    let mut other_header = sor(&orch, 0x06, 6, &new);
    other_header[0] = 0x0E;
    let bad = [
        wrong_mac,
        other_header,
        sor(&orch, 0x0E, 5, &new),
        sor(&orch, 0x0E, 4, &new),
        sor(&orch, 0x0E, 0, &new),
        vec![0x0E; 18],
        Vec::new(),
    ];
    for payload in bad {
        let outs = deliver(&mut orch, SOR, &payload);
        assert_eq!(answer(&orch, &outs), None, "{payload:02x?}");
        assert_eq!(search(&outs), Some((true, false)));
        assert!(!outs.contains(&MmOutput::SteeringCheckPassed));
        assert_eq!(orch.operator_plmns(), before);
    }
    // The failed one with counter 6 has not used it up.
    let payload = sor(&orch, 0x0E, 6, &new);
    let outs = deliver(&mut orch, SOR, &payload);
    assert!(answer(&orch, &outs).is_some());
}

/// #867: what the UE cannot use, it does not acknowledge.
#[test]
fn an_unusable_steering_container_is_not_acknowledged_867() {
    let broken = [
        // A secured packet for the USIM
        (0x0A, vec![1, 2, 3]),
        // Not a multiple of 5 octets, 17 entries, a digit that is none
        (0x0E, vec![0; 6]),
        (0x0E, list(&[PLMN_A; 17])),
        (0x0E, list(&[[0xA0, 0xF1, 0x10]])),
        // A length past the end
        (0x1E, vec![5, 0x00, 0xF1]),
    ];
    for (header, data) in broken {
        let mut orch = registered();
        let before = orch.operator_plmns().to_vec();
        let payload = sor(&orch, header, 1, &data);
        let outs = deliver(&mut orch, SOR, &payload);
        assert_eq!(answer(&orch, &outs), None, "{header:#04x} {data:02x?}");
        assert_eq!(orch.operator_plmns(), before);
    }
}

/// #867: the additional parameters behind a list are left alone, and entries of
/// another access technology are not for this UE.
#[test]
fn a_steering_list_is_parsed_867() {
    let mut data = vec![5];
    data.extend(list(&[PLMN_A]));
    data.extend([0x01, 0x02, 0xAA]);
    assert_eq!(
        Steering::parse(0x16, &data),
        Some(Steering::Plmns(vec![(PLMN_A, true)]))
    );
    let entries = [
        (vec![0x00, 0x00], true),
        (vec![0x04, 0x00], true),
        (vec![0x40, 0x00], false),
    ];
    for (technology, ng_ran) in entries {
        let data = [PLMN_A.to_vec(), technology].concat();
        assert_eq!(
            Steering::parse(0x06, &data),
            Some(Steering::Plmns(vec![(PLMN_A, ng_ran)]))
        );
    }
    assert_eq!(
        Steering::parse(0x06, &list(&[PLMN_A; 16])),
        Some(Steering::Plmns(vec![(PLMN_A, true); 16]))
    );
}

/// #867: in a REGISTRATION ACCEPT the acknowledgement goes in the REGISTRATION
/// COMPLETE; without a good check the UE completes without one.
#[test]
fn a_registration_accept_steers_roaming_867() {
    for good in [true, false] {
        let mut orch = establish_security_context();
        orch.on_rrc_connection_setup();
        let mut payload = sor(&orch, 0x0E, 1, &list(&[PLMN_A]));
        if !good {
            payload[5] ^= 0x10;
        }
        let accept = accept_with(|acc| acc.sor_transparent_container = Some(payload));
        let pdu = protect_downlink(&orch, &accept, 1);
        let outs = orch.handle_downlink(&pdu);
        assert!(orch.state().is_registered());
        let plain = open_uplink(&orch, first_sent_pdu(&outs));
        let complete = RegistrationComplete::decode(&mut &plain[3..]).unwrap();
        assert_eq!(complete.sor_transparent_container.is_some(), good);
        assert_eq!(search(&outs), Some((!good, true)));
        assert_eq!(orch.operator_plmns().contains(&PLMN_A), good);
    }
}

/// #867: a new default configured NSSAI is used in the next registration and
/// acknowledged, with the header of the protected header set.
#[test]
fn a_parameters_update_sets_the_default_configured_nssai_867() {
    for protected_header in [false, true] {
        let mut orch = registered();
        let mut data = set(2, &NEW_NSSAI);
        let header = if protected_header {
            data.extend(set(5, &[0x02]));
            0x00
        } else {
            0x02
        };
        let payload = upu(&orch, header, 1, &data);
        let outs = deliver(&mut orch, UPU, &payload);
        assert_eq!(orch.configured_nssai(), Some(&NEW_NSSAI[..]));
        let mut expected = vec![0x03];
        expected.extend(upu_mac_iue(&kausf(&orch), 1));
        assert_eq!(answer(&orch, &outs), Some((UPU, expected)));
    }
}

/// #867: the UE registers again after the release when the network asks for it, or when
/// the allowed NSSAI has an S-NSSAI that the new default does not have.
#[test]
fn a_parameters_update_registers_again_when_idle_867() {
    // SST 1 is the allowed one.
    let cases: [(u8, &[u8], bool); 4] = [
        (0x04, &[0x01, 0x01], true),
        (0x00, &[0x01, 0x01], false),
        (0x00, &NEW_NSSAI, true),
        (0x02, &[0x01, 0x01], false),
    ];
    for (header, nssai, again) in cases {
        let mut orch = registered();
        let payload = upu(&orch, header, 1, &set(2, nssai));
        deliver(&mut orch, UPU, &payload);
        assert_eq!(
            orch.mobility_registration_on_release, again,
            "{header:#04x} {nssai:02x?}"
        );
    }
}

/// #867: a wrong MAC, an old counter or a malformed list changes nothing.
#[test]
fn a_parameters_update_that_is_not_good_is_discarded_867() {
    let mut orch = registered();
    let before = orch.configured_nssai().map(<[u8]>::to_vec);
    let good = set(2, &NEW_NSSAI);
    let mut wrong_mac = upu(&orch, 0x02, 1, &good);
    wrong_mac[16] ^= 1;
    let too_long = [&[2, 0, 9][..], &NEW_NSSAI].concat();
    let bad = [
        wrong_mac,
        upu(&orch, 0x02, 0, &good),
        upu(&orch, 0x02, 1, &too_long),
        // The counter 1 is used.
        upu(&orch, 0x02, 1, &good),
        upu(&orch, 0x02, 2, &set(2, &[])),
        vec![0x02; 18],
    ];
    for payload in bad {
        let outs = deliver(&mut orch, UPU, &payload);
        assert_eq!(answer(&orch, &outs), None, "{payload:02x?}");
        assert_eq!(orch.configured_nssai(), before.as_deref());
    }
}

/// #867: a secured packet needs a USIM that acknowledges it, and a data set that the
/// UE does not know is skipped.
#[test]
fn a_routing_indicator_for_the_usim_is_not_acknowledged_867() {
    let mut orch = registered();
    let payload = upu(&orch, 0x06, 1, &set(1, &[1, 2, 3]));
    let outs = deliver(&mut orch, UPU, &payload);
    assert_eq!(answer(&orch, &outs), None);
    assert!(!orch.mobility_registration_on_release);

    let data = [set(9, &[1]), set(3, &[0x00])].concat();
    let payload = upu(&orch, 0x02, 2, &data);
    let outs = deliver(&mut orch, UPU, &payload);
    assert!(answer(&orch, &outs).is_some());
    assert!(orch.disaster_roaming_disabled());
    let payload = upu(&orch, 0x00, 3, &set(3, &[0x01]));
    deliver(&mut orch, UPU, &payload);
    assert!(!orch.disaster_roaming_disabled());
}

/// #867, TS 33.501 §6.14.2.3: the counters go with the K_AUSF and stay over a restart;
/// the parameters stay also when the registration is deleted.
#[test]
fn the_state_file_keeps_what_the_home_network_sent_867() {
    let (config, path) = state_file_config("home-network");
    let mut orch = registered();
    orch.state_file = Some(path.clone());
    let steering = sor(&orch, 0x0E, 7, &list(&[PLMN_A]));
    deliver(&mut orch, SOR, &steering);
    let update = upu(&orch, 0x02, 9, &set(2, &NEW_NSSAI));
    deliver(&mut orch, UPU, &update);

    let mut again = MmOrchestrator::from_config(test_identity(), &config);
    assert_eq!(again.operator_plmns(), orch.operator_plmns());
    assert_eq!(again.configured_nssai(), Some(&NEW_NSSAI[..]));
    let (ack, _) = again.apply_steering_of_roaming(&steering, false);
    assert_eq!(ack, None, "a replay after the restart");
    assert_eq!(again.stored_home_network().upu_counter, 9);

    again.home_network.kausf = Some([1; 32]);
    let stored = again.stored_home_network();
    assert_eq!((stored.sor_counter, stored.upu_counter), (0, 0));
    assert!(again
        .apply_steering_of_roaming(&steering, false)
        .0
        .is_some());

    let home = orch.stored_home_network();
    UeStateSnapshot::delete_registration(&path, &orch.identity.supi, [0; 6], &[], &[], &home)
        .unwrap();
    let deleted = MmOrchestrator::from_config(test_identity(), &config);
    assert_eq!(deleted.operator_plmns(), orch.operator_plmns());
    let stored = deleted.stored_home_network();
    assert_eq!((stored.sor_counter, stored.upu_counter), (0, 0));
    assert_eq!(
        stored.default_configured_nssai.as_deref(),
        Some(&NEW_NSSAI[..])
    );
    UeStateSnapshot::remove(&path).unwrap();
}
