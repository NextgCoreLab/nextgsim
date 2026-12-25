//! The QoS flow of an uplink packet (#870), its DSCP (#890), the UE-AMBR (#891), and
//! the sessions of a user plane path that fails (#888, #889).

use super::*;
use crate::tasks::BitRates;

/// UE 1 with PSI 1, whose uplink goes to exactly `upf` and which has `flows`; the
/// first one is the default flow.
fn session(task: &mut GtpTask, upf: SocketAddr, flows: &[QosFlow]) {
    let gnb = SocketAddr::new(task.task_base.config.gtp_ip, GTP_U_PORT);
    let mut session = PduSession::new(
        1,
        1,
        GtpTunnel::new(0x1000, upf),
        GtpTunnel::new(0x2000, gnb),
    );
    if let Some(flow) = flows.first() {
        session = session.with_qfi(flow.qfi);
    }
    task.tunnel_manager.create_session(session).expect("tunnel");
    task.qos.install_session(1, 1, flows, None);
}

/// The QFI and the T-PDU of every G-PDU that has reached the UPF.
async fn received(upf: &UdpSocket) -> Vec<(u8, Vec<u8>)> {
    let mut out = Vec::new();
    let mut buf = [0u8; 2048];
    let wait = std::time::Duration::from_millis(100);
    while let Ok(got) = tokio::time::timeout(wait, upf.recv_from(&mut buf)).await {
        let (len, _) = got.expect("recv");
        let gpdu = GtpHeader::decode(&buf[..len]).expect("GTP-U");
        assert_eq!(gpdu.message_type, GtpMessageType::GPdu);
        let qfi = gpdu.pdu_session_info().expect("a container").qfi;
        out.push((qfi, gpdu.payload.to_vec()));
    }
    out
}

fn tos(task: &GtpTask) -> u32 {
    let socket = task.udp_socket.as_ref().expect("socket");
    socket2::SockRef::from(&**socket).tos().expect("IP_TOS")
}

/// #870: the PDU Session Container names the flow of the packet's SDAP header, the
/// default flow when there was none, and a packet of a flow that the session does not
/// have is dropped.
#[tokio::test]
async fn an_uplink_packet_goes_on_its_own_qos_flow_870() {
    let (mut task, upf, addr) = task_with_sockets().await;
    task.loopback_mode = false;
    session(
        &mut task,
        addr,
        &[QosFlow::new(1, Some(9)), QosFlow::new(5, Some(1))],
    );
    for qfi in [Some(5), None, Some(7), Some(1)] {
        let sdu = vec![qfi.unwrap_or(0xff); 4];
        task.handle_uplink_data(1, 1, qfi, sdu).await;
    }
    assert_eq!(
        received(&upf).await,
        vec![(5, vec![5; 4]), (1, vec![0xff; 4]), (1, vec![1; 4])]
    );
    assert_eq!(task.uplink_without_flow_drops, 1);
}

/// #870, #509: the QoS monitoring response rides on a packet of the monitored flow,
/// not on one of another flow.
#[tokio::test]
async fn a_monitoring_response_waits_for_a_packet_of_its_flow_870() {
    let (mut task, _upf, addr) = task_with_sockets().await;
    task.loopback_mode = false;
    task.qos_monitoring.insert(
        (1, 1),
        HashMap::from([(
            5,
            MonitoredQosFlow {
                request: QosMonitoringRequest::Ul,
                pending: Some(PendingQmp {
                    t1: 1,
                    t2: 2,
                    due: tokio::time::Instant::now(),
                }),
            },
        )]),
    );
    session(
        &mut task,
        addr,
        &[QosFlow::new(1, Some(9)), QosFlow::new(5, Some(1))],
    );
    let waits = |task: &GtpTask| task.qos_monitoring[&(1, 1)][&5].pending.is_some();
    task.handle_uplink_data(1, 1, None, vec![0; 4]).await;
    assert!(waits(&task), "a packet of flow 1");
    task.handle_uplink_data(1, 1, Some(5), vec![0; 4]).await;
    assert!(!waits(&task), "a packet of flow 5");
}

/// #890: an uplink packet carries the DSCP of its flow's 5QI, and an Echo Request the
/// one of no flow.
#[tokio::test]
async fn an_uplink_packet_has_the_dscp_of_its_flow_890() {
    let (mut task, _upf, addr) = task_with_sockets().await;
    task.loopback_mode = false;
    task.qos = QosState::new(BTreeMap::from([(9, 8)]));
    session(
        &mut task,
        addr,
        &[QosFlow::new(1, Some(9)), QosFlow::new(5, Some(1))],
    );
    assert_eq!(tos(&task), 0);
    for (qfi, dscp) in [(5, 46), (1, 8), (5, 46)] {
        task.handle_uplink_data(1, 1, Some(qfi), vec![0; 4]).await;
        assert_eq!(tos(&task), dscp << 2, "QFI {qfi}");
    }
    task.run_echo_supervision_period().await;
    assert_eq!(tos(&task), 0, "an Echo Request");
    assert!(!task.marking_failed.load(Ordering::Relaxed));
}

/// #890: the Traffic Class of an IPv6 socket is set too.
#[tokio::test]
async fn an_ipv6_socket_is_marked_890() {
    let Ok(socket) = UdpSocket::bind("[::1]:0").await else {
        return; // A host without IPv6
    };
    mark_socket(&socket, 46).expect("mark");
    let class = socket2::SockRef::from(&socket).tclass_v6();
    assert_eq!(class.expect("IPV6_TCLASS"), 46 << 2);
}

/// #891: both directions are held to the UE-AMBR, for the non-GBR flows alone, once
/// the NGAP task has told it.
#[tokio::test]
async fn both_directions_are_held_to_the_ue_ambr_891() {
    let (base, _app, _ngap, _rrc, _gtp, mut rls, _sctp) = GnbTaskBase::new(test_config(), 512);
    let mut task = GtpTask::with_loopback(base, false);
    let socket = UdpSocket::bind("127.0.0.1:0").await.expect("bind");
    task.udp_socket = Some(Arc::new(socket));
    let upf = UdpSocket::bind("127.0.0.1:0").await.expect("bind");
    let addr = upf.local_addr().expect("address");
    session(
        &mut task,
        addr,
        &[QosFlow::new(1, Some(9)), QosFlow::new(5, Some(1))],
    );
    task.handle_ue_context_update(
        1,
        GtpUeContextUpdate {
            ue_id: 1,
            amf_ue_ngap_id: None,
            ue_ambr: Some(BitRates { dl: 8, ul: 8 }),
        },
    );

    // 70 packets of 1000 octets on each flow; the limit lets a burst of 65535 through.
    let mut up = Vec::new();
    for round in 0..70 {
        if round % 20 == 0 {
            // The socket's buffer does not hold all of them.
            up.extend(received(&upf).await);
        }
        for qfi in [1, 5] {
            task.handle_uplink_data(1, 1, Some(qfi), vec![0; 1000])
                .await;
            let gpdu = GtpHeader::g_pdu(0x2000, Bytes::from(vec![0u8; 1000]))
                .with_pdu_session_info(PduSessionInfo::downlink(qfi));
            task.handle_downlink_gpdu(&gpdu, addr).await;
        }
    }
    up.extend(received(&upf).await);
    let count = |qfi| up.iter().filter(|(q, _)| *q == qfi).count();
    assert_eq!((count(1), count(5)), (65, 70), "uplink");
    let mut down = 0;
    while let Ok(msg) = rls.try_recv() {
        down += usize::from(matches!(
            msg,
            TaskMessage::Message(RlsMessage::DownlinkData { .. })
        ));
    }
    assert_eq!(down, 65 + 70, "downlink");
}

/// #889, TS 23.527 §5.4.2: the sessions on a path that fails are released and
/// reported, one Notify per UE; and a new session on the path that is still dead is
/// found out again.
#[tokio::test]
async fn a_path_failure_releases_and_reports_its_sessions_889() {
    let (mut task, mut ngap, _) = task_with_ngap_channel().await;
    let upf = UdpSocket::bind("127.0.0.1:0").await.expect("bind");
    let addr = upf.local_addr().expect("address");
    let healthy = GtpTunnel::new(0x9000, "192.0.2.1:2152".parse().expect("address"));
    let gnb = SocketAddr::new(task.task_base.config.gtp_ip, GTP_U_PORT);
    let periods = test_config().gtpu_echo_max_misses + 1;
    for round in 0..2 {
        session(&mut task, addr, &[QosFlow::new(1, Some(9))]);
        if round == 0 {
            // A session of the same UE on a UPF that is supervised by nobody here.
            let other = PduSession::new(1, 2, healthy.clone(), GtpTunnel::new(0x3000, gnb));
            task.tunnel_manager.create_session(other).expect("tunnel");
        }
        for period in 1..=periods {
            // Only the path under test: the other one is not answered either.
            task.path_supervisor.forget(&healthy.address);
            assert!(task.tunnel_manager.has_session(1, 1), "period {period}");
            task.run_echo_supervision_period().await;
        }
        assert!(!task.tunnel_manager.has_session(1, 1), "round {round}");
        assert!(task.tunnel_manager.has_session(1, 2), "on another path");
        assert!(task.qos.may_be_flow(1, 1, 7), "its flow set is forgotten");
        assert_eq!(
            drain_notifies(&mut ngap),
            vec![(1, vec![(1, NotifyCause::TransportResourceUnavailable)])]
        );
        assert!(task.path_supervisor.is_alive(&addr), "not known any more");
    }
}

/// #889: the reports of many UEs' lost sessions go out at a bounded rate, in order.
/// One is not sent when its UE is gone, or its session was set up again.
#[tokio::test]
async fn many_lost_sessions_are_reported_at_a_bounded_rate_889() {
    let (mut task, mut ngap, addr) = task_with_ngap_channel().await;
    let first = NOTIFIES_PER_PERIOD as u32;
    let lost: Vec<(u32, u8)> = (1..=first + 4).map(|ue| (ue, 1)).collect();
    task.report_released_sessions(lost, "a test");
    let ues = |n: Vec<(i32, Vec<(u8, NotifyCause)>)>| n.iter().map(|x| x.0).collect::<Vec<_>>();
    let first = first as i32;
    assert_eq!(
        ues(drain_notifies(&mut ngap)),
        (1..=first).collect::<Vec<_>>()
    );

    task.handle_ue_context_release(first + 1);
    let again = first + 2;
    let update = GtpUeContextUpdate {
        ue_id: again,
        amf_ue_ngap_id: None,
        ue_ambr: None,
    };
    task.handle_ue_context_update(again, update);
    task.handle_session_create(
        again,
        PduSessionResource {
            psi: 1,
            qfi: Some(1),
            qos_flows: Vec::new(),
            session_ambr: None,
            qos_monitoring: Vec::new(),
            qos_flows_to_release: Vec::new(),
            uplink_teid: 1,
            downlink_teid: 2,
            upf_address: addr.ip(),
        },
    );
    assert!(
        drain_notifies(&mut ngap).is_empty(),
        "the period is not over"
    );
    task.start_notify_period();
    assert_eq!(ues(drain_notifies(&mut ngap)), vec![first + 3, first + 4]);
    assert_eq!(task.notify_budget, NOTIFIES_PER_PERIOD - 2);
}

/// #889: the running task sends what the first period left over.
#[tokio::test]
async fn the_running_task_sends_the_reports_that_wait_889() {
    let (mut task, mut ngap, _) = task_with_ngap_channel().await;
    let all = NOTIFIES_PER_PERIOD as u32 + 3;
    task.report_released_sessions((1..=all).map(|ue| (ue, 1)).collect(), "a test");
    let (_tx, rx) = mpsc::channel(1);
    let running = tokio::spawn(async move { task.run(rx).await });
    for ue in 1..=all as i32 {
        let next = tokio::time::timeout(std::time::Duration::from_secs(5), ngap.recv());
        match next.await.expect("in time") {
            Some(TaskMessage::Message(NgapMessage::PduSessionResourceNotify { ue_id, .. })) => {
                assert_eq!(ue_id, ue)
            }
            other => panic!("{other:?}"),
        }
    }
    running.abort();
}
