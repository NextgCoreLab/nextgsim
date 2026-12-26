//! Data forwarding and RAN status transfer in an N2 handover (#901): what NGAP says to the
//! AMF, and what it has the GTP and RRC tasks do.

use super::qos_flows::Queue;
use super::*;
use nextgsim_ngap::codec::generated::{
    HandoverRequestAcknowledgeTransfer, UPTransportLayerInformation,
};
use nextgsim_ngap::procedures::handover::{
    decode_handover_request_acknowledge, decode_handover_required, parse_handover_request,
    PduSessionResourceHandoverItem,
};
use nextgsim_ngap::procedures::ran_status_transfer::{
    decode_uplink_ran_status_transfer, encode_downlink_ran_status_transfer, PdcpCount,
};
use nextgsim_ngap::procedures::transfer::{
    decode_handover_ack_transfer, encode_handover_command_transfer, encode_setup_request_transfer,
};

const UE: i32 = 31;

fn gtp_messages(gtp: &mut Queue<GtpMessage>) -> Vec<GtpMessage> {
    std::iter::from_fn(|| gtp.try_recv().ok())
        .filter_map(|message| match message {
            TaskMessage::Message(message) => Some(message),
            TaskMessage::Shutdown => None,
        })
        .collect()
}

fn forwarding() -> DlForwarding {
    DlForwarding {
        tunnel: GtpTunnelInfo {
            address: "10.45.0.1".parse().unwrap(),
            teid: 0xF1,
        },
        qfis: vec![9],
    }
}

fn session(psi: u8, qos_flows: Vec<QosFlow>) -> NgapPduSession {
    NgapPduSession {
        qos_flows,
        psi,
        qfi: Some(9),
        uplink_teid: 1,
        downlink_teid: 2,
        upf_address: "10.45.0.1".parse().unwrap(),
        up_security_policy: UpSecurityPolicy::locally_configured_default(),
        up_security: DrbSecurityDecision::default(),
        drbs: Vec::new(),
        drb_specs: Vec::new(),
    }
}

/// The forwarding that a target grants for the sessions 5 and 6, each with the flow of
/// its number, after a source has proposed `proposed`. Also the tunnels that its GTP task
/// hears of.
async fn granted(
    proposed: Vec<(u8, Vec<u8>)>,
    not_possible: bool,
) -> (Vec<(u8, Option<DlForwarding>)>, Vec<(u8, u32)>) {
    let (mut task, _rrc, mut gtp, mut sctp) = task_with_sctp(1).await;
    let security = HandoverSecurityContext {
        next_hop_chaining_count: 1,
        next_hop_nh: [0xA5; 32],
    };
    let mut request = parse_handover_request(&handover_request(&[5, 6], Some(security))).unwrap();
    let cell = |nr_cell_identity| HandoverNrCgiValue {
        plmn_identity: [0x09, 0xF1, 0x07],
        nr_cell_identity,
    };
    request.source_to_target_transparent_container =
        encode_source_to_target_container(&SourceToTargetContainerParams {
            rrc_container: vec![0],
            target_cell: cell(0x10),
            source_cell: cell(0x20),
            time_in_source_cell_s: 5,
            dl_forwarding_proposed: proposed,
        })
        .unwrap();
    for item in &mut request.pdu_sessions {
        let mut transfer = decode_setup_request_transfer(&item.transfer).unwrap();
        transfer.data_forwarding_not_possible = not_possible;
        item.transfer = encode_setup_request_transfer(&transfer).unwrap();
    }
    task.handle_handover_request(1, 8, request).await;

    let answer = drain_sctp(&mut sctp)
        .iter()
        .find_map(|bytes| decode_handover_request_acknowledge(bytes).ok())
        .expect("a HANDOVER REQUEST ACKNOWLEDGE");
    let mut sessions = Vec::new();
    for item in &answer.pdu_session_resource_admitted_list {
        let bytes = &item.handover_request_ack_transfer;
        let transfer: HandoverRequestAcknowledgeTransfer =
            nextgsim_ngap::codec::decode_aper(bytes).unwrap();
        // "Accepted" and the tunnel go together.
        assert_eq!(
            transfer
                .qos_flow_setup_response_list
                .0
                .iter()
                .any(|flow| flow.data_forwarding_accepted.is_some()),
            matches!(
                transfer.dl_forwarding_up_tnl_information,
                Some(UPTransportLayerInformation::GTPTunnel(_))
            )
        );
        let data = decode_handover_ack_transfer(bytes).unwrap();
        if let Some(forwarding) = &data.dl_forwarding {
            assert_eq!(forwarding.tunnel.address, data.dl_tunnel.address);
            assert_ne!(forwarding.tunnel.teid, data.dl_tunnel.teid);
        }
        sessions.push((item.pdu_session_id, data.dl_forwarding));
    }
    let mut tunnels = Vec::new();
    let mut created = Vec::new();
    for message in gtp_messages(&mut gtp) {
        match message {
            GtpMessage::SessionCreate { resource, .. } => created.push(resource.psi as u8),
            GtpMessage::AcceptForwarding { psi, teid, .. } => {
                assert!(created.contains(&psi), "after the session itself");
                tunnels.push((psi, teid));
            }
            _ => {}
        }
    }
    (sessions, tunnels)
}

/// The target offers a tunnel for the admitted flows that the source proposes.
#[tokio::test]
async fn the_target_offers_a_tunnel_for_what_is_proposed_901() {
    let (sessions, tunnels) = granted(vec![(5, vec![5, 7]), (6, vec![7])], false).await;
    let forwarding = sessions[0].1.as_ref().expect("a tunnel for the session 5");
    assert_eq!(forwarding.qfis, [5], "7 is no flow of the request");
    assert_eq!(sessions[1], (6, None), "no admitted flow is proposed");
    assert_eq!(tunnels, [(5, forwarding.tunnel.teid)]);
}

/// The two cases without forwarding: a source of before #901 proposes nothing, and an SMF
/// with the indirect forwarding off says that it is not possible. The answer does not say
/// "accepted" for any flow.
#[tokio::test]
async fn the_target_accepts_no_forwarding_that_cannot_be_901() {
    let all = vec![(5, vec![5]), (6, vec![6])];
    for (proposed, not_possible) in [(Vec::new(), false), (all, true)] {
        let (sessions, tunnels) = granted(proposed, not_possible).await;
        assert_eq!(sessions, [(5, None), (6, None)]);
        assert!(tunnels.is_empty());
    }
}

/// The source proposes all flows of all sessions in the HANDOVER REQUIRED.
#[tokio::test]
async fn the_source_proposes_its_flows_901() {
    let (mut task, _rrc, _gtp, mut sctp) = task_with_sctp(UE).await;
    let ctx = task.find_ue_context_mut(UE).unwrap();
    ctx.add_pdu_session(session(5, Vec::new()));
    let flows = vec![QosFlow::new(1, Some(9)), QosFlow::new(2, Some(1))];
    ctx.add_pdu_session(session(6, flows));
    let initiation = HandoverInitiation {
        ue_id: UE,
        target_gnb_id: 2,
        target_tac: 1,
        target_plmn: None,
        target_cell_identity: 0x20,
        ue_nr_capability: None,
        time_in_source_cell_s: 1,
        trigger: Default::default(),
    };
    assert!(task.initiate_handover(initiation).await);
    let required = drain_sctp(&mut sctp)
        .iter()
        .find_map(|bytes| decode_handover_required(bytes).ok())
        .expect("a HANDOVER REQUIRED");
    let container =
        decode_source_to_target_container(&required.source_to_target_transparent_container)
            .unwrap();
    let mut proposed = container.dl_forwarding_proposed;
    proposed.sort();
    assert_eq!(proposed, [(5, vec![9]), (6, vec![1, 2])]);
}

/// A source that has sent a HANDOVER REQUIRED for the sessions 5 and 6.
struct Source {
    task: NgapTask,
    rrc: Queue<crate::tasks::RrcMessage>,
    gtp: Queue<GtpMessage>,
    sctp: Queue<SctpMessage>,
    ran_ue_ngap_id: u32,
}

impl Source {
    async fn new() -> Self {
        let (mut task, rrc, gtp, sctp) = task_with_sctp(UE).await;
        let ctx = task.find_ue_context_mut(UE).unwrap();
        ctx.add_pdu_session(session(5, Vec::new()));
        ctx.add_pdu_session(session(6, Vec::new()));
        let ran_ue_ngap_id = ctx.ran_ue_ngap_id as u32;
        task.guard_timers.start(
            Instant::now(),
            Duration::from_secs(10),
            GuardTimer::HandoverPreparation { ue_id: UE },
        );
        Self {
            task,
            rrc,
            gtp,
            sctp,
            ran_ue_ngap_id,
        }
    }

    fn command(&self, container: Vec<u8>, transfers: [Vec<u8>; 2]) -> HandoverCommandData {
        HandoverCommandData {
            amf_ue_ngap_id: 7777,
            ran_ue_ngap_id: self.ran_ue_ngap_id,
            handover_type: HandoverTypeValue::Intra5gs,
            target_to_source_transparent_container: container,
            pdu_session_resource_handover_list: Some(
                [5, 6]
                    .into_iter()
                    .zip(transfers)
                    .map(|(pdu_session_id, handover_command_transfer)| {
                        PduSessionResourceHandoverItem {
                            pdu_session_id,
                            handover_command_transfer,
                        }
                    })
                    .collect(),
            ),
            pdu_session_resource_to_release_list: None,
        }
    }
}

/// The downlink goes to the target before the UE is told to leave, for the session with
/// a tunnel. A transfer that cannot be read counts as none.
#[tokio::test]
async fn the_source_forwards_before_the_ue_leaves_901() {
    for other in [encode_handover_command_transfer(None).unwrap(), Vec::new()] {
        let mut source = Source::new().await;
        let with = encode_handover_command_transfer(Some(&forwarding())).unwrap();
        let command = source.command(executable_container(), [with, other]);
        let mut gtp = source.gtp;
        let mut rrc = source.rrc;
        let gtp_task = async {
            loop {
                match gtp.recv().await.expect("a message") {
                    TaskMessage::Message(GtpMessage::StartForwarding {
                        ue_id,
                        sessions,
                        started,
                    }) => {
                        assert_eq!((ue_id, sessions), (UE, vec![(5, forwarding())]));
                        tokio::task::yield_now().await;
                        assert!(rrc.try_recv().is_err(), "the UE is told after the answer");
                        started.send(()).unwrap();
                        return;
                    }
                    _ => continue,
                }
            }
        };
        let both =
            async { tokio::join!(source.task.handle_handover_command(1, 0, command), gtp_task) };
        tokio::time::timeout(Duration::from_secs(5), both)
            .await
            .expect("in time");
        assert!(rrc.try_recv().is_ok(), "the command for the UE");
    }
}

/// With the indirect forwarding off in the SMF, or with a target of before #901, which
/// says "accepted" but gives no address, no transfer has a tunnel: the GTP task hears
/// nothing, and the handover goes on. The same for a command that cannot be executed.
#[tokio::test]
async fn the_source_forwards_nothing_without_a_tunnel_901() {
    let none = || encode_handover_command_transfer(None).unwrap();
    let with = encode_handover_command_transfer(Some(&forwarding())).unwrap();
    for (container, transfers, goes_on) in [
        (executable_container(), [none(), none()], true),
        (Vec::new(), [with, none()], false),
    ] {
        let mut source = Source::new().await;
        let command = source.command(container, transfers);
        source.task.handle_handover_command(1, 0, command).await;
        let started = gtp_messages(&mut source.gtp)
            .iter()
            .any(|m| matches!(m, GtpMessage::StartForwarding { .. }));
        assert!(!started);
        assert_eq!(source.rrc.try_recv().is_ok(), goes_on);
    }
}

/// The forwarding ends if RRC does not take the command, or if the UE comes back.
#[tokio::test]
async fn the_forwarding_ends_if_the_ue_stays_901() {
    for returns in [false, true] {
        let source = Source::new().await;
        let with = encode_handover_command_transfer(Some(&forwarding())).unwrap();
        let command = source.command(executable_container(), [with, Vec::new()]);
        let Source {
            mut task,
            rrc,
            mut gtp,
            ..
        } = source;
        let _rrc = returns.then_some(rrc);
        let gtp_task = tokio::spawn(async move {
            let mut stopped = 0;
            while let Some(TaskMessage::Message(message)) = gtp.recv().await {
                match message {
                    GtpMessage::StartForwarding { started, .. } => started.send(()).unwrap(),
                    GtpMessage::StopForwarding { ue_id: UE } => stopped += 1,
                    _ => {}
                }
            }
            stopped
        });
        task.handle_handover_command(1, 0, command).await;
        if returns {
            task.handle_ue_reestablished(UE).await;
        }
        drop(task);
        let stopped = tokio::time::timeout(Duration::from_secs(5), gtp_task).await;
        assert_eq!(stopped.expect("in time").unwrap(), 1, "returns: {returns}");
    }
}

/// TS 38.413 §8.4.6: the status goes to the AMF after the command, and only then.
#[tokio::test]
async fn the_source_sends_the_ran_status_901() {
    let status = DrbStatus {
        drb_id: 1,
        uplink: PdcpCount::Sn12(2),
        downlink: PdcpCount::Sn12(3),
    };
    let mut source = Source::new().await;
    drain_sctp(&mut source.sctp);
    source.task.handle_drbs_frozen(UE, vec![status]).await;
    source.task.handle_drbs_frozen(UE + 1, vec![status]).await;
    assert!(drain_sctp(&mut source.sctp).is_empty(), "no handover");

    let command = source.command(executable_container(), [Vec::new(), Vec::new()]);
    source.task.handle_handover_command(1, 0, command).await;
    source.task.handle_drbs_frozen(UE, vec![status]).await;
    let sent = drain_sctp(&mut source.sctp);
    let transfer = decode_uplink_ran_status_transfer(sent.last().expect("a message")).unwrap();
    assert_eq!(
        transfer,
        RanStatusTransfer {
            amf_ue_ngap_id: 7777,
            ran_ue_ngap_id: source.ran_ue_ngap_id,
            drbs: vec![status],
        }
    );
}

/// TS 38.413 §8.4.7.2, §8.4.7.3: the target takes the status without an answer, for a UE
/// that it knows and for one that it does not.
#[tokio::test]
async fn the_target_takes_the_ran_status_901() {
    let (mut task, _rrc, _gtp, mut sctp) = task_with_sctp(UE).await;
    drain_sctp(&mut sctp);
    let known = task.find_ue_context(UE).unwrap().ran_ue_ngap_id as u32;
    for (amf_ue_ngap_id, ran_ue_ngap_id) in [(7777, known), (7777, known + 9), (1, known)] {
        let pdu = encode_downlink_ran_status_transfer(&RanStatusTransfer {
            amf_ue_ngap_id,
            ran_ue_ngap_id,
            drbs: vec![DrbStatus {
                drb_id: 1,
                uplink: PdcpCount::Sn18(2),
                downlink: PdcpCount::Sn18(3),
            }],
        })
        .unwrap();
        task.handle_ngap_pdu(1, 0, OctetString::from_slice(&pdu))
            .await;
        assert!(drain_sctp(&mut sctp).is_empty(), "no ERROR INDICATION");
    }
    assert!(task.find_ue_context(UE).is_some());
}

/// The GTP task hears of the UE before the AMF does, which has the path switched.
#[tokio::test]
async fn the_target_gives_the_held_packets_when_the_ue_comes_901() {
    let (mut task, _rrc, mut gtp, mut sctp) = task_with_sctp(UE).await;
    gtp_messages(&mut gtp);
    task.handle_handover_access_completed(UE).await;
    assert!(gtp_messages(&mut gtp)
        .iter()
        .any(|m| matches!(m, GtpMessage::HandoverArrived { ue_id: UE })));
    assert!(!drain_sctp(&mut sctp).is_empty(), "a HANDOVER NOTIFY");
}
