//! Tests of the Mobility Restriction List (TS 38.413 §9.3.1.85, #1022).

use super::*;
use nextgsim_common::config::HandoverNeighbourConfig;
use nextgsim_common::Plmn;
use nextgsim_ngap::codec::encode_aper;
use nextgsim_ngap::procedures::handover::{
    build_handover_request, decode_handover_failure, decode_source_to_target_container,
};
use nextgsim_ngap::procedures::mobility_restriction::{
    build_mobility_restriction_list, ForbiddenArea,
};

/// The PLMN of the default configuration
const HOME: [u8; 3] = [0x00, 0xf0, 0x00];
const EQUIVALENT: Plmn = Plmn {
    mcc: 1,
    mnc: 1,
    long_mnc: false,
};

fn no_restrictions() -> MobilityRestrictions {
    MobilityRestrictions {
        serving_plmn: HOME,
        serving_nid: None,
        equivalent_plmns: Vec::new(),
        nr_restricted_plmns: Vec::new(),
        forbidden_areas: Vec::new(),
    }
}

fn forbids(tac: u8) -> MobilityRestrictions {
    MobilityRestrictions {
        forbidden_areas: vec![ForbiddenArea {
            plmn_identity: HOME,
            tacs: vec![[0, 0, tac]],
        }],
        ..no_restrictions()
    }
}

/// `message` with the list behind its other IEs.
fn with_list(mut message: Vec<u8>, list: &MobilityRestrictions) -> Vec<u8> {
    let value = encode_aper(&build_mobility_restriction_list(list)).expect("list");
    message[6] += 1;
    message.extend([0, 0x24, 0x40, value.len() as u8]);
    message.extend(value);
    message[3] = u8::try_from(message.len() - 4).expect("short");
    assert!(message[3] < 128);
    message
}

fn stored(gnb: &Gnb) -> Option<MobilityRestrictions> {
    let ctx = gnb.task.find_ue_context(1).expect("UE");
    ctx.mobility_restrictions.clone()
}

/// A gNB with the UE 1, which has the PDU session 5.
async fn gnb_with_ue() -> (Gnb, u8) {
    let mut gnb = Gnb::new(&[(1, 0)]);
    let ran = gnb.ue(1, 1, Some(7)).await;
    gnb.add_session(1, 5);
    (gnb, ran)
}

/// §8.3.1.2: INITIAL CONTEXT SETUP REQUEST sets the list, and without one no restriction
/// applies. §8.6.2.2: DOWNLINK NAS TRANSPORT replaces it, and without one leaves it.
#[tokio::test]
async fn the_list_of_the_amf_is_stored_and_replaced() {
    let (mut gnb, ran) = gnb_with_ue().await;
    let first = MobilityRestrictions {
        serving_nid: Some(0x7AB_0123_4567),
        equivalent_plmns: vec![EQUIVALENT.to_ran_octets()],
        nr_restricted_plmns: vec![EQUIVALENT.to_ran_octets()],
        ..forbids(3)
    };
    let steps = [
        (
            with_list(initial_context_setup(7, ran), &first),
            Some(first.clone()),
        ),
        (downlink_nas(7, ran), Some(first)),
        (
            with_list(downlink_nas(7, ran), &forbids(4)),
            Some(forbids(4)),
        ),
        (initial_context_setup(7, ran), None),
    ];
    for (i, (message, expected)) in steps.into_iter().enumerate() {
        gnb.receive(1, 1, &message).await;
        assert_eq!(stored(&gnb), expected, "step {i}");
    }
}

/// The target of a handover stores the list of the HANDOVER REQUEST.
#[tokio::test]
async fn the_target_of_a_handover_stores_the_list() {
    for list in [None, Some(forbids(3))] {
        let mut gnb = Gnb::new(&[(1, 0)]);
        gnb.receive(1, 1, &handover_request(list.clone())).await;
        assert_eq!(gnb.sent_procedures(), [(SUCCESSFUL, 13)]);
        let ctx = gnb.task.ue_contexts.values().next().expect("UE");
        assert_eq!(ctx.mobility_restrictions, list);
    }
}

fn handover_request(list: Option<MobilityRestrictions>) -> Vec<u8> {
    let mut params = super::super::tests::handover_request_params(
        &[5],
        Some(HandoverSecurityContext {
            next_hop_chaining_count: 2,
            next_hop_nh: [0xA5; 32],
        }),
    );
    params.mobility_restrictions = list;
    encode_ngap_pdu(&build_handover_request(&params).expect("request")).expect("encode")
}

/// §8.4.2.4: a serving PLMN or SNPN that this cell does not have.
#[tokio::test]
async fn a_handover_request_for_another_network_fails() {
    let nid = 0x7AB_0123_4567;
    let plmn = MobilityRestrictions {
        serving_plmn: EQUIVALENT.to_ran_octets(),
        equivalent_plmns: vec![HOME],
        ..no_restrictions()
    };
    let snpn = |nid| MobilityRestrictions {
        serving_nid: Some(nid),
        ..no_restrictions()
    };
    let not_allowed = Some(RadioNetworkCause::HoTargetNotAllowed);
    let npn = Some(RadioNetworkCause::Other(49));
    for (cell_nid, list, cause) in [
        (None, plmn, not_allowed),
        (None, snpn(nid), npn),
        (Some("7ab01234567"), snpn(nid + 1), npn),
        (Some("7ab01234567"), snpn(nid), None),
        (Some("7ab01234567"), no_restrictions(), None),
    ] {
        let mut gnb = Gnb::new(&[(1, 0)]);
        std::sync::Arc::make_mut(&mut gnb.task.task_base.config).snpn_config =
            cell_nid.map(|nid| nextgsim_common::config::SnpnConfig {
                nid: nid.to_string(),
            });
        gnb.receive(1, 1, &handover_request(Some(list.clone())))
            .await;
        let sent = gnb.sent();
        assert_eq!(sent.len(), 1, "{list:?}");
        let refused = decode_handover_failure(&sent[0].2)
            .ok()
            .map(|failure| failure.cause);
        assert_eq!(
            refused,
            cause.map(NgSetupFailureCause::RadioNetwork),
            "{list:?}"
        );
        assert_eq!(gnb.task.ue_contexts.is_empty(), cause.is_some(), "{list:?}");
    }
}

/// No HANDOVER REQUIRED to a forbidden tracking area, with NR restricted, or to a PLMN
/// that is not allowed. The target is in the tracking area 1.
#[tokio::test]
async fn no_handover_is_started_to_a_target_that_the_list_forbids() {
    let nr_restricted = MobilityRestrictions {
        nr_restricted_plmns: vec![HOME],
        ..no_restrictions()
    };
    let other_plmn = MobilityRestrictions {
        serving_plmn: EQUIVALENT.to_ran_octets(),
        ..no_restrictions()
    };
    for (list, allowed) in [
        (None, true),
        (Some(no_restrictions()), true),
        (Some(forbids(2)), true),
        (Some(forbids(1)), false),
        (Some(nr_restricted), false),
        (Some(other_plmn), false),
    ] {
        let (mut gnb, _) = gnb_with_ue().await;
        gnb.task.use_mobility_restrictions(1, list.clone());
        gnb.start_handover(1).await;
        assert_eq!(
            gnb.sent_procedures().len(),
            usize::from(allowed),
            "{list:?}"
        );
        assert_eq!(gnb.pending(PREPARATION), allowed, "{list:?}");
    }
}

/// A neighbour of another PLMN is a target when that is an equivalent one, and the
/// HANDOVER REQUIRED names its PLMN.
#[tokio::test]
async fn an_equivalent_plmn_is_a_target() {
    for (equivalent_plmns, allowed) in [
        (vec![EQUIVALENT.to_ran_octets()], true),
        (Vec::new(), false),
    ] {
        let (mut gnb, _) = gnb_with_ue().await;
        let list = MobilityRestrictions {
            equivalent_plmns,
            ..no_restrictions()
        };
        gnb.task.use_mobility_restrictions(1, Some(list));
        let handover = HandoverInitiation {
            ue_id: 1,
            target_gnb_id: 2,
            target_cell_identity: 0x20,
            target_tac: 1,
            target_plmn: Some(EQUIVALENT),
            time_in_source_cell_s: 10,
            ue_nr_capability: None,
            trigger: HandoverTrigger::default(),
        };
        gnb.task.handle_initiate_handover(handover).await;
        let sent = gnb.sent();
        assert_eq!(sent.len(), usize::from(allowed));
        for (_, _, pdu) in sent {
            let required = decode_handover_required(&pdu).expect("HANDOVER REQUIRED");
            let selected_tai = [&EQUIVALENT.to_ran_octets()[..], &[0, 0, 1]].concat();
            assert!(pdu.windows(6).any(|octets| octets == selected_tai));
            let container =
                decode_source_to_target_container(&required.source_to_target_transparent_container)
                    .expect("container");
            assert_eq!(
                container.target_cell.plmn_identity,
                EQUIVALENT.to_ran_octets()
            );
            assert_eq!(container.visited_cells[0].plmn_identity, HOME);
        }
    }
}

/// The forbidden neighbours that RRC was told since the last call.
fn told_neighbours(gnb: &mut Gnb) -> Vec<Vec<u64>> {
    let mut told = Vec::new();
    while let Ok(msg) = gnb.rrc.try_recv() {
        if let TaskMessage::Message(RrcMessage::ForbiddenNeighbours { cells, .. }) = msg {
            told.push(cells);
        }
    }
    told
}

/// Neighbours in the tracking areas 1 and 2, one of [`EQUIVALENT`] in 3, and the ARP 8 as
/// that of emergency services.
fn configure_neighbours(gnb: &mut Gnb) {
    let neighbour = |nci, tac, plmn| HandoverNeighbourConfig {
        nci,
        tac,
        plmn,
        gnb_id_length: None,
        position: None,
    };
    let config = std::sync::Arc::make_mut(&mut gnb.task.task_base.config);
    config.emergency_arp_priority_level = Some(8);
    config.handover_neighbours = vec![
        neighbour(0x20, 1, None),
        neighbour(0x30, 2, None),
        neighbour(0x40, 3, Some(EQUIVALENT)),
    ];
}

/// The target of a handover admits a flow with the ARP of emergency services.
#[tokio::test]
async fn an_emergency_flow_of_a_handover_lifts_the_restrictions() {
    let mut gnb = Gnb::new(&[(1, 0)]);
    configure_neighbours(&mut gnb);
    gnb.receive(1, 1, &handover_request(Some(forbids(1)))).await;
    let told = told_neighbours(&mut gnb);
    assert_eq!(told, [vec![0x20, 0x40], Vec::new()]);
}

/// RRC learns which neighbours it must leave out, whenever they change. While the UE has
/// a flow with the ARP of emergency services there is none (§8.3.1.2).
#[tokio::test]
async fn rrc_is_told_the_forbidden_neighbours() {
    let (mut gnb, ran) = gnb_with_ue().await;
    configure_neighbours(&mut gnb);
    let request = with_list(initial_context_setup(7, ran), &forbids(1));
    gnb.receive(1, 1, &request).await;
    assert_eq!(told_neighbours(&mut gnb), [vec![0x20, 0x40]]);
    let same = with_list(downlink_nas(7, ran), &forbids(1));
    gnb.receive(1, 1, &same).await;
    assert!(told_neighbours(&mut gnb).is_empty());

    // The flow of the set up session has the ARP 8
    gnb.receive(1, 1, &session_setup(7, ran, &[6])).await;
    assert_eq!(told_neighbours(&mut gnb), [Vec::<u64>::new()]);
    gnb.receive(1, 1, &session_release(7, ran, 6)).await;
    assert_eq!(told_neighbours(&mut gnb), [vec![0x20, 0x40]]);

    gnb.receive(1, 1, &session_setup(7, ran, &[6])).await;
    gnb.sent();
    gnb.start_handover(1).await;
    assert_eq!(gnb.sent_procedures(), [(INITIATING, 12)]);
}

/// Without a configured ARP no flow lifts the restrictions.
#[tokio::test]
async fn no_flow_lifts_the_restrictions_by_default() {
    let (mut gnb, ran) = gnb_with_ue().await;
    gnb.receive(1, 1, &session_setup(7, ran, &[6])).await;
    // Nor one without a known ARP
    let ctx = gnb.task.find_ue_context_mut(1).expect("UE");
    let session = ctx.pdu_sessions.get_mut(&5).expect("session");
    session.qos_flows.push(QosFlow::new(1, None));
    gnb.task.use_mobility_restrictions(1, Some(forbids(1)));
    gnb.sent();
    gnb.start_handover(1).await;
    assert!(gnb.sent().is_empty());
}
