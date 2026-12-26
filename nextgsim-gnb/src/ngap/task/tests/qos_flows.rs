//! The QoS flows of a PDU session over its life (#869, #952, #953), the UE-AMBR (#891),
//! and the sessions that the GTP task lost (#888).

use super::*;
use nextgsim_ngap::codec::generated::*;
use nextgsim_ngap::procedures::transfer::{
    decode_setup_request_transfer, encode_setup_request_transfer, QosFlowSetupInfo,
};
use nextgsim_rrc::codec::{decode_rrc, CellGroupConfig, RadioBearerConfig};
use nextgsim_rrc::procedures::rrc_reconfiguration::{
    decode_rrc_reconfiguration, lcid_for_drb, read_drb_specs,
};
use tokio::sync::mpsc::Receiver;

pub(super) type Queue<T> = Receiver<TaskMessage<T>>;

pub(super) const UE: i32 = 61;

/// A session item for `psi` with the flows (QFI, 5QI).
pub(super) fn setup(psi: u8, flows: &[(u8, u16)]) -> PduSessionResourceSetupItem {
    let mut item = setup_item_with_policy(psi, None);
    let mut data = decode_setup_request_transfer(&item.transfer).expect("transfer");
    data.qos_flows = flows
        .iter()
        .map(|&(qfi, five_qi)| QosFlowSetupInfo {
            qfi,
            five_qi: Some(five_qi),
            ..data.qos_flows[0].clone()
        })
        .collect();
    item.transfer = encode_setup_request_transfer(&data).expect("transfer");
    item
}

/// A non-GBR flow with the ARP that [`setup`] and [`modify`] give.
fn flow(qfi: u8, five_qi: u16) -> QosFlow {
    QosFlow {
        arp_priority_level: Some(8),
        ..QosFlow::new(qfi, Some(five_qi))
    }
}

/// Gives UE [`UE`] the PDU session 3 with `flows`.
async fn set_up(task: &mut NgapTask, flows: &[(u8, u16)]) {
    let gnb_ip = "10.0.0.1".parse().expect("address");
    task.setup_one_pdu_session(UE, &setup(3, flows), gnb_ip)
        .await
        .expect("set up");
}

/// Modifies the session 3: `flows` with their 5QI or without QoS parameters.
async fn modify(task: &mut NgapTask, flows: &[(u8, Option<u8>)], release: &[u8]) {
    let qfis: Vec<u8> = flows.iter().map(|f| f.0).collect();
    let mut transfer: PDUSessionResourceModifyRequestTransfer =
        nextgsim_ngap::codec::decode_aper(&modify_transfer_701(&qfis, release)).expect("decode");
    for ie in &mut transfer.protocol_i_es.0 {
        use PDUSessionResourceModifyRequestTransferProtocolIEs_EntryValue as Ie;
        let Ie::Id_QosFlowAddOrModifyRequestList(list) = &mut ie.value else {
            continue;
        };
        for (item, (_, five_qi)) in list.0.iter_mut().zip(flows) {
            match (five_qi, &mut item.qos_flow_level_qos_parameters) {
                (None, params) => *params = None,
                (Some(n), Some(params)) => {
                    let QosCharacteristics::NonDynamic5QI(d) = &mut params.qos_characteristics
                    else {
                        panic!("a 5QI")
                    };
                    d.five_qi.0 = *n;
                }
                (Some(_), None) => panic!("parameters"),
            }
        }
    }
    let ran_ue_ngap_id = task.find_ue_context(UE).expect("UE").ran_ue_ngap_id as u32;
    let request = PduSessionResourceModifyRequestData {
        amf_ue_ngap_id: 4242,
        ran_ue_ngap_id,
        pdu_session_resource_modify_list: vec![
            nextgsim_ngap::procedures::pdu_session_resource::PduSessionResourceModifyRequestItem {
                pdu_session_id: 3,
                nas_pdu: None,
                transfer: nextgsim_ngap::codec::encode_aper(&transfer).expect("encode"),
            },
        ],
    };
    task.handle_pdu_session_resource_modify(1, 1, request).await;
}

pub(super) fn messages<T>(queue: &mut Queue<T>) -> Vec<T> {
    let mut out = Vec::new();
    while let Ok(TaskMessage::Message(msg)) = queue.try_recv() {
        out.push(msg);
    }
    out
}

/// The RRCReconfigurations that went to the RRC task.
pub(super) fn reconfigurations(rrc: &mut Queue<RrcMessage>) -> Vec<Vec<u8>> {
    messages(rrc)
        .into_iter()
        .filter_map(|msg| match msg {
            RrcMessage::RrcReconfiguration { pdu, .. } => Some(pdu.data().to_vec()),
            _ => None,
        })
        .collect()
}

/// The QFIs on each DRB of a reconfiguration, with whether it brings an RLC bearer.
fn drbs(pdu: &[u8]) -> Vec<(u8, Vec<u8>, bool)> {
    let data = decode_rrc_reconfiguration(pdu).expect("decode");
    let bearers: RadioBearerConfig =
        decode_rrc(&data.radio_bearer_config.expect("DRBs")).expect("decode");
    let cells: Option<CellGroupConfig> = data
        .master_cell_group
        .map(|cells| decode_rrc(&cells).expect("decode"));
    read_drb_specs(&bearers, 3)
        .into_iter()
        .map(|s| {
            let rlc = cells.as_ref().and_then(|c| lcid_for_drb(c, s.drb_id));
            (s.drb_id, s.qfis, rlc.is_some())
        })
        .collect()
}

/// What the GTP task was told of the flows, by the last session message.
fn told_flows(gtp: &mut Queue<GtpMessage>) -> (Option<u8>, Vec<QosFlow>) {
    messages(gtp)
        .into_iter()
        .filter_map(|msg| match msg {
            GtpMessage::SessionCreate { resource, .. }
            | GtpMessage::SessionModify { resource, .. } => {
                Some((resource.qfi, resource.qos_flows))
            }
            _ => None,
        })
        .next_back()
        .expect("a session message")
}

/// #952: a GBR flow that a modify adds gets the session's GBR DRB, which is set up
/// with the same reconfiguration, and the GTP task gets its 5QI. A flow that a modify
/// names without QoS parameters stays where it is. The release of the session
/// releases the DRB too. Without `sdap-dataplane` the session has its one DRB.
#[tokio::test]
async fn a_gbr_flow_that_a_modify_adds_gets_the_gbr_drb_952() {
    let (mut task, mut rrc, mut gtp, mut rls) = task_with_live_receivers(UE).await;
    key_ue(&mut task, UE, 2, 2);
    set_up(&mut task, &[(1, 9)]).await;
    let setup = reconfigurations(&mut rrc);
    assert_eq!(drbs(&setup[0]), vec![(3, vec![1], true)]);
    messages(&mut rls);

    modify(&mut task, &[(2, Some(1))], &[]).await;
    let sent = reconfigurations(&mut rrc);
    assert_eq!(sent.len(), 1);
    let all = if cfg!(feature = "sdap-dataplane") {
        assert_eq!(drbs(&sent[0]), vec![(19, vec![2], true)]);
        let registered = messages(&mut rls).into_iter().any(|msg| {
            matches!(msg, crate::tasks::RlsMessage::RegisterSessionDrbs { psi: 3, drb_ids, .. }
                if drb_ids == vec![19])
        });
        assert!(registered, "the RLS task knows the DRB's session");
        vec![3, 19]
    } else {
        assert_eq!(drbs(&sent[0]), vec![(3, vec![1, 2], false)]);
        vec![3]
    };
    assert_eq!(told_flows(&mut gtp), (Some(1), vec![flow(2, 1)]));

    modify(&mut task, &[(2, None)], &[]).await;
    assert!(reconfigurations(&mut rrc).is_empty(), "nothing to change");
    assert_eq!(told_flows(&mut gtp).1, vec![flow(2, 1)]);

    let session = &task.find_ue_context(UE).expect("UE").pdu_sessions[&3];
    let ids: Vec<u8> = session.drbs.iter().map(|d| d.0).collect();
    assert_eq!(ids, all, "what a release releases");
}

/// #952: a flow whose 5QI a modify changes to a GBR one moves to the GBR DRB, and
/// back again without a second setup of it.
#[cfg(feature = "sdap-dataplane")]
#[tokio::test]
async fn a_flow_moves_with_its_5qi_952() {
    let (mut task, mut rrc, _gtp, _rls) = task_with_live_receivers(UE).await;
    key_ue(&mut task, UE, 2, 2);
    set_up(&mut task, &[(1, 9), (2, 9)]).await;
    messages(&mut rrc);
    modify(&mut task, &[(2, Some(82))], &[]).await;
    let sent = reconfigurations(&mut rrc);
    assert_eq!(
        drbs(&sent[0]),
        vec![(3, vec![1], false), (19, vec![2], true)]
    );
    modify(&mut task, &[(2, Some(8))], &[]).await;
    let sent = reconfigurations(&mut rrc);
    assert_eq!(
        drbs(&sent[0]),
        vec![(3, vec![1, 2], false), (19, vec![], false)]
    );
}

/// #952, TS 33.501 §6.6: a GBR DRB is protected like the default one, with its own
/// BEARER, whether the setup or a modify brings it, and gets the keys of a re-key.
#[cfg(all(feature = "sdap-dataplane", feature = "up-security"))]
#[tokio::test]
async fn every_drb_of_a_session_gets_its_keys_952() {
    /// The DRB, BEARER and integrity protection of each binding.
    fn keyed(rls: &mut Queue<crate::tasks::RlsMessage>) -> Vec<(i32, u8, bool)> {
        messages(rls)
            .into_iter()
            .filter_map(|msg| match msg {
                crate::tasks::RlsMessage::InstallDrbSecurity {
                    drb_id, security, ..
                } => {
                    let s = security.expect("keys");
                    Some((drb_id, s.bearer, s.security.integrity_protected()))
                }
                _ => None,
            })
            .collect()
    }
    use nextgsim_ngap::procedures::transfer::UpProtectionPolicy::Required;
    for by_modify in [false, true] {
        let (mut task, _rrc, _gtp, mut rls) = task_with_live_receivers(UE).await;
        key_ue(&mut task, UE, 2, 2);
        let flows: &[(u8, u16)] = if by_modify {
            &[(1, 9)]
        } else {
            &[(1, 9), (2, 1)]
        };
        let mut item = setup(3, flows);
        let mut data = decode_setup_request_transfer(&item.transfer).expect("transfer");
        data.security_indication = Some(policy(Required, Required));
        item.transfer = encode_setup_request_transfer(&data).expect("transfer");
        let gnb_ip = "10.0.0.1".parse().expect("address");
        task.setup_one_pdu_session(UE, &item, gnb_ip)
            .await
            .expect("set up");
        if by_modify {
            assert_eq!(keyed(&mut rls), vec![(3, 2, true)]);
            modify(&mut task, &[(2, Some(1))], &[]).await;
            assert_eq!(keyed(&mut rls), vec![(19, 18, true)], "the new DRB alone");
        } else {
            assert_eq!(keyed(&mut rls), vec![(3, 2, true), (19, 18, true)]);
        }
        task.rekey_as_context(UE, [0x5a; 32], false).await;
        assert_eq!(keyed(&mut rls), vec![(3, 2, true), (19, 18, true)]);
    }
}

/// #1022: a modify gives a flow another ARP, which can be that of emergency services.
/// [`modify`] states the ARP 8.
#[tokio::test]
async fn a_modify_gives_a_flow_another_arp_1022() {
    let (mut task, mut rrc, _gtp, _rls) = task_with_live_receivers(UE).await;
    key_ue(&mut task, UE, 2, 2);
    let config = std::sync::Arc::make_mut(&mut task.task_base.config);
    config.emergency_arp_priority_level = Some(8);
    config.handover_neighbours = vec![nextgsim_common::config::HandoverNeighbourConfig {
        nci: 0x20,
        tac: 1,
        plmn: None,
        gnb_id_length: None,
        position: None,
    }];
    let list = MobilityRestrictions {
        serving_plmn: [0x21, 0x43, 0x65],
        serving_nid: None,
        equivalent_plmns: Vec::new(),
        nr_restricted_plmns: Vec::new(),
        forbidden_areas: Vec::new(),
    };
    let mut item = setup(3, &[(1, 9)]);
    let mut data = decode_setup_request_transfer(&item.transfer).expect("transfer");
    data.qos_flows[0].arp_priority_level = 9;
    item.transfer = encode_setup_request_transfer(&data).expect("transfer");
    task.use_mobility_restrictions(UE, Some(list));
    let gnb_ip = "10.0.0.1".parse().expect("address");
    task.setup_one_pdu_session(UE, &item, gnb_ip)
        .await
        .expect("set up");
    modify(&mut task, &[(1, Some(9))], &[]).await;
    let mut told = Vec::new();
    while let Ok(msg) = rrc.try_recv() {
        if let TaskMessage::Message(RrcMessage::ForbiddenNeighbours { cells, .. }) = msg {
            told.push(cells);
        }
    }
    assert_eq!(told, [vec![0x20], Vec::new()]);
}

/// #869: a modify leaves the default flow, whatever flows it names, until it releases
/// that flow. Then the session's first flow is the default one.
#[tokio::test]
async fn a_modify_leaves_the_default_flow_869() {
    let (mut task, _rrc, mut gtp, _rls) = task_with_live_receivers(UE).await;
    key_ue(&mut task, UE, 2, 2);
    set_up(&mut task, &[(1, 9)]).await;
    modify(&mut task, &[(2, Some(1)), (3, Some(9))], &[]).await;
    assert_eq!(told_flows(&mut gtp).0, Some(1));
    modify(&mut task, &[], &[3]).await;
    assert_eq!(told_flows(&mut gtp).0, Some(1));
    modify(&mut task, &[(4, Some(9))], &[1]).await;
    assert_eq!(told_flows(&mut gtp).0, Some(2));
    let session = &task.find_ue_context(UE).expect("UE").pdu_sessions[&3];
    assert_eq!(session.qfi, Some(2));
    assert_eq!(session.qos_flows, vec![flow(2, 1), flow(4, 9)]);
}

fn with_sctp() -> (
    NgapTask,
    Queue<GtpMessage>,
    Queue<RrcMessage>,
    Queue<SctpMessage>,
) {
    let (base, _app, _ngap, rrc, gtp, _rls, sctp) =
        GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
    let mut task = NgapTask::new(base);
    task.create_amf_context(1);
    let amf = task.find_amf_context_mut(1).expect("AMF");
    amf.on_association_up(100, 8, 8);
    amf.state = AmfState::Ready;
    (task, gtp, rrc, sctp)
}

async fn with_ue() -> (
    NgapTask,
    Queue<GtpMessage>,
    Queue<RrcMessage>,
    Queue<SctpMessage>,
) {
    let (mut task, gtp, rrc, sctp) = with_sctp();
    task.create_ue_context(UE, 1).await.expect("UE");
    task.find_ue_context_mut(UE).expect("UE").amf_ue_ngap_id = Some(4242);
    key_ue(&mut task, UE, 2, 2);
    (task, gtp, rrc, sctp)
}

/// #953: a PATH SWITCH REQUEST names every QoS flow that the session has then, with
/// the changes of a modify.
#[tokio::test]
async fn a_path_switch_request_names_every_flow_953() {
    use nextgsim_ngap::procedures::path_switch::decode_path_switch_request;
    let (mut task, _gtp, _rrc, mut sctp) = with_ue().await;
    set_up(&mut task, &[(1, 9), (2, 1), (3, 8)]).await;
    modify(&mut task, &[(4, Some(9))], &[2]).await;
    messages(&mut sctp);
    // Not without the security capabilities of the UE, which the AMF checks (#898)
    task.send_path_switch_request(UE, 4242).await;
    assert!(messages(&mut sctp).is_empty());
    let caps = nextgsim_ngap::procedures::initial_context_setup::UeSecurityCapabilitiesValue {
        nr_encryption_algorithms: 0x2000,
        nr_integrity_algorithms: 0x2000,
        eutra_encryption_algorithms: Some(0x8000),
        eutra_integrity_algorithms: None,
    };
    let ctx = task.find_ue_context_mut(UE).expect("UE");
    ctx.ue_security_capabilities = Some(caps);
    task.send_path_switch_request(UE, 4242).await;
    let bytes = next_ngap_pdu(&mut sctp);
    let request = decode_path_switch_request(&bytes).expect("a PATH SWITCH REQUEST");
    let caps = request.ue_security_capabilities;
    assert_eq!((caps.nr_encryption, caps.nr_integrity), (0x2000, 0x2000));
    assert_eq!((caps.eutra_encryption, caps.eutra_integrity), (0x8000, 0));
    assert_eq!(request.sessions[0].accepted_qfis, vec![1, 3, 4]);
}

/// #888: a session that the GTP task lost is released in the UE context, at the UE and
/// in the GTP task, and reported; the UE's other session stays. A session that the
/// AMF released before is only reported.
#[tokio::test]
async fn a_lost_session_is_released_everywhere_888() {
    use nextgsim_ngap::procedures::pdu_session_resource_notify::decode_pdu_session_resource_notify;
    let (mut task, mut gtp, mut rrc, mut sctp) = with_ue().await;
    set_up(&mut task, &[(1, 9), (2, 1)]).await;
    let gnb_ip = "10.0.0.1".parse().expect("address");
    task.setup_one_pdu_session(UE, &setup(4, &[(1, 9)]), gnb_ip)
        .await
        .expect("set up");
    let lost: Vec<u8> = task.find_ue_context(UE).expect("UE").pdu_sessions[&3]
        .drbs
        .iter()
        .map(|d| d.0)
        .collect();
    for round in 0..2 {
        messages(&mut gtp);
        messages(&mut rrc);
        messages(&mut sctp);
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        let notify = NgapMessage::PduSessionResourceNotify {
            ue_id: UE,
            released_sessions: vec![(3, NotifyCause::TransportResourceUnavailable)],
            notified_sessions: Vec::new(),
        };
        tx.send(TaskMessage::Message(notify)).await.expect("queued");
        tx.send(TaskMessage::Shutdown).await.expect("queued");
        task.run(rx).await;

        let sessions = &task.find_ue_context(UE).expect("UE").pdu_sessions;
        assert_eq!(sessions.keys().copied().collect::<Vec<u8>>(), vec![4]);
        let released: Vec<Vec<u8>> = reconfigurations(&mut rrc)
            .iter()
            .map(|pdu| {
                let data = decode_rrc_reconfiguration(pdu).expect("decode");
                let bearers: RadioBearerConfig =
                    decode_rrc(&data.radio_bearer_config.expect("DRBs")).expect("decode");
                let list = bearers.drb_to_release_list.expect("a release");
                list.0.iter().map(|d| d.0).collect()
            })
            .collect();
        let gtp_released = messages(&mut gtp)
            .iter()
            .filter(|m| matches!(m, GtpMessage::SessionRelease { ue_id: UE, psi: 3 }))
            .count();
        if round == 0 {
            assert_eq!(released, vec![lost.clone()]);
            assert_eq!(gtp_released, 1);
        } else {
            assert!(released.is_empty() && gtp_released == 0, "nothing left");
        }
        let notify = decode_pdu_session_resource_notify(&next_ngap_pdu(&mut sctp));
        let notify = notify.expect("a PDU SESSION RESOURCE NOTIFY");
        assert_eq!(notify.released_sessions[0].pdu_session_id, 3);
    }
}

/// The UE-AMBRs that the GTP task was told.
fn told_ambrs(gtp: &mut Queue<GtpMessage>) -> Vec<(u64, u64)> {
    messages(gtp)
        .into_iter()
        .filter_map(|msg| match msg {
            GtpMessage::UeContextUpdate { update, .. } => update.ue_ambr.map(|a| (a.dl, a.ul)),
            _ => None,
        })
        .collect()
}

/// #891: the UE-AMBR of each message that can carry one reaches the GTP task, and a
/// message without one tells nothing. The Session-AMBR goes with the session.
#[tokio::test]
async fn the_ue_ambr_reaches_the_gtp_task_from_every_message_891() {
    let ambr = |dl, ul| Some(UeAggregateMaxBitRate { dl, ul });
    let (mut task, mut gtp, _rrc, _sctp) = with_ue().await;
    messages(&mut gtp);
    let ran_ue_ngap_id = task.find_ue_context(UE).expect("UE").ran_ue_ngap_id as u32;

    // DOWNLINK NAS TRANSPORT
    for rate in [ambr(1000, 100), None] {
        let nas = DownlinkNasTransportData {
            mobility_restrictions: None,
            ue_aggregate_max_bit_rate: rate.clone(),
            amf_ue_ngap_id: 4242,
            ran_ue_ngap_id,
            nas_pdu: vec![0x7e, 0],
            old_amf: None,
            ran_paging_priority: None,
            index_to_rfsp: None,
            allowed_nssai: None,
            ue_radio_capability: None,
            ue_radio_capability_id: None,
            ue_capability_info_requested: false,
        };
        task.handle_downlink_nas_transport(1, 1, nas).await;
        let expected: Vec<(u64, u64)> = rate.iter().map(|r| (r.dl, r.ul)).collect();
        assert_eq!(told_ambrs(&mut gtp), expected);
    }

    // INITIAL CONTEXT SETUP REQUEST
    let mut request = racs_ics(ran_ue_ngap_id, None, None);
    request.ue_aggregate_max_bit_rate = ambr(1500, 150);
    task.handle_initial_context_setup_request(1, 1, request)
        .await;
    assert!(told_ambrs(&mut gtp).contains(&(1500, 150)));

    // UE CONTEXT MODIFICATION REQUEST
    let amf_ue_ngap_id = task.find_ue_context(UE).expect("UE").amf_ue_ngap_id;
    let amf_ue_ngap_id = amf_ue_ngap_id.expect("AMF ID") as u64;
    let request = UeContextModificationRequestData {
        new_amf_ue_ngap_id: None,
        new_guami: None,
        amf_ue_ngap_id,
        ran_ue_ngap_id,
        ue_aggregate_max_bit_rate: ambr(2000, 200),
        ue_security_capabilities: None,
        security_key: None,
        ue_radio_capability_id: None,
    };
    task.handle_ue_context_modification_request(1, 1, request)
        .await;
    assert_eq!(told_ambrs(&mut gtp), vec![(2000, 200)]);

    // PDU SESSION RESOURCE SETUP REQUEST
    let request = PduSessionResourceSetupRequestData {
        ue_aggregate_max_bit_rate: ambr(3000, 300),
        amf_ue_ngap_id: 4242,
        ran_ue_ngap_id,
        nas_pdu: None,
        pdu_session_resource_setup_list: vec![setup(3, &[(1, 9)])],
    };
    task.handle_pdu_session_resource_setup(1, 1, request).await;
    let told = messages(&mut gtp);
    assert!(told.iter().any(|msg| matches!(msg,
        GtpMessage::UeContextUpdate { update, .. }
            if update.ue_ambr == Some(BitRates { dl: 3000, ul: 300 }))));
    assert!(told.iter().any(|msg| matches!(msg,
        GtpMessage::SessionCreate { resource, .. }
            if resource.session_ambr == Some(BitRates { dl: 1_000_000, ul: 1_000_000 }))));

    // HANDOVER REQUEST
    let (mut task, mut gtp, _rrc, _sctp) = with_sctp();
    let security = HandoverSecurityContext {
        next_hop_chaining_count: 1,
        next_hop_nh: [0x5a; 32],
    };
    let mut request = nextgsim_ngap::procedures::handover::parse_handover_request(
        &handover_request(&[5], Some(security)),
    )
    .expect("parse");
    request.ue_aggregate_max_bit_rate = ambr(4000, 400);
    task.handle_handover_request(1, 1, request).await;
    assert!(told_ambrs(&mut gtp).contains(&(4000, 400)));
}
