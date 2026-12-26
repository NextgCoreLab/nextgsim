//! The downlink data forwarding of an N2 handover (#901), at the source and the target.

use super::*;
use std::time::Duration;

const FLOW: u8 = 9;
/// The forwarding tunnel from the source to the UPF, and the one from the UPF to the target
const TO_UPF: u32 = 0xF1;
const TO_TARGET: u32 = 0xF2;

type RlsQueue = mpsc::Receiver<TaskMessage<RlsMessage>>;

/// A gNB with UE 1 and its PDU session 1, whose downlink TEID is 0x2000. `queue` is the
/// size of the RLS task's queue.
async fn gnb(queue: usize) -> (GtpTask, RlsQueue) {
    let (task_base, _, _, _, _, rls_rx, _) = GnbTaskBase::new(test_config(), queue);
    let mut task = GtpTask::new(task_base);
    task.udp_socket = Some(Arc::new(UdpSocket::bind("127.0.0.1:0").await.unwrap()));
    let session = PduSession::new(
        1,
        1,
        GtpTunnel::new(0x1000, "127.0.0.1:2152".parse().unwrap()),
        GtpTunnel::new(0x2000, "127.0.0.1:2152".parse().unwrap()),
    )
    .with_qfi(FLOW);
    task.tunnel_manager.create_session(session).unwrap();
    let flows = [QosFlow::new(FLOW, Some(9)), QosFlow::new(1, Some(9))];
    task.qos.install_session(1, 1, &flows, None);
    (task, rls_rx)
}

/// The UPF's end of N3.
struct Upf {
    socket: UdpSocket,
    address: SocketAddr,
}

impl Upf {
    async fn new() -> Self {
        let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let address = socket.local_addr().unwrap();
        Self { socket, address }
    }

    async fn send(&self, to: &mut GtpTask, message: GtpHeader) {
        to.handle_udp_receive(&message.encode(), self.address).await;
    }

    /// The messages that came in on the forwarding tunnel.
    async fn forwarded(&self) -> Vec<GtpHeader> {
        let mut messages = Vec::new();
        let mut buf = [0u8; 2048];
        let wait = Duration::from_millis(100);
        while let Ok(got) = tokio::time::timeout(wait, self.socket.recv_from(&mut buf)).await {
            let message = GtpHeader::decode(&buf[..got.unwrap().0]).unwrap();
            assert_eq!(message.teid, TO_UPF);
            messages.push(message);
        }
        messages
    }

    /// Passes what came on the forwarding tunnel on to the target.
    async fn relay(&self, target: &mut GtpTask) {
        for mut message in self.forwarded().await {
            message.teid = TO_TARGET;
            self.send(target, message).await;
        }
    }
}

/// Packet number `n` of the downlink stream.
fn packet(teid: u32, qfi: u8, n: u8) -> GtpHeader {
    let mut ip = vec![0u8; 21];
    ip[0] = 0x45;
    ip[20] = n;
    GtpHeader::g_pdu(teid, Bytes::from(ip)).with_pdu_session_info(PduSessionInfo::downlink(qfi))
}

fn end_marker(teid: u32) -> GtpHeader {
    GtpHeader::new(GtpMessageType::EndMarker, teid, Bytes::new())
}

/// The numbers of the packets that the RLS task has got.
fn delivered(rls: &mut RlsQueue) -> Vec<u8> {
    let mut numbers = Vec::new();
    while let Ok(TaskMessage::Message(message)) = rls.try_recv() {
        if let RlsMessage::DownlinkData { pdu, .. } = message {
            numbers.push(*pdu.data().last().unwrap());
        }
    }
    numbers
}

fn now() -> tokio::time::Instant {
    tokio::time::Instant::now()
}

/// The case of the issue: a numbered downlink stream over a handover, with no gap and in
/// order.
#[tokio::test]
async fn no_downlink_packet_is_lost_in_a_handover_901() {
    let upf = Upf::new().await;
    let (mut source, mut old_cell) = gnb(64).await;
    let (mut target, mut new_cell) = gnb(64).await;
    target.forwarding.accept(1, 1, TO_TARGET);

    for n in 0..3 {
        upf.send(&mut source, packet(0x2000, FLOW, n)).await;
    }
    assert_eq!(delivered(&mut old_cell), [0, 1, 2]);
    let tunnel = GtpTunnel::new(TO_UPF, upf.address);
    source.forwarding.start(1, 1, tunnel, vec![FLOW]);
    for n in 3..6 {
        upf.send(&mut source, packet(0x2000, FLOW, n)).await;
    }
    upf.relay(&mut target).await;
    assert!(
        delivered(&mut new_cell).is_empty(),
        "the UE is not here yet"
    );
    target.forwarding.ue_arrived(1, now());
    target.deliver_held();
    assert_eq!(delivered(&mut new_cell), [3, 4, 5]);

    // The path is switched, and the new one is the faster of the two.
    upf.send(&mut source, packet(0x2000, FLOW, 6)).await;
    upf.send(&mut source, end_marker(0x2000)).await;
    for n in 7..10 {
        upf.send(&mut target, packet(0x2000, FLOW, n)).await;
    }
    assert!(delivered(&mut new_cell).is_empty(), "6 is still missing");
    upf.relay(&mut target).await;
    upf.send(&mut target, packet(0x2000, FLOW, 10)).await;
    assert_eq!(delivered(&mut new_cell), [6, 7, 8, 9, 10]);
    assert!(delivered(&mut old_cell).is_empty());
    for gnb in [&source, &target] {
        assert_eq!(gnb.task_base.user_plane_drops.downlink(), 0);
    }
}

/// Only the flows of the Handover Command Transfer are forwarded, with the container of
/// the UPF but without what is only for this gNB.
#[tokio::test]
async fn what_the_source_forwards_901() {
    let upf = Upf::new().await;
    let (mut source, mut rls) = gnb(64).await;
    let tunnel = GtpTunnel::new(TO_UPF, upf.address);
    source.forwarding.start(1, 1, tunnel, vec![FLOW]);

    upf.send(&mut source, packet(0x2000, 1, 1)).await;
    assert_eq!(delivered(&mut rls), [1], "a flow that stays");
    let marked = PduSessionInfo::downlink(FLOW)
        .with_rqi(true)
        .with_paging_policy(5);
    let monitored = marked.clone().with_dl_sending_time_stamp(77);
    for payload in [&b"data"[..], b""] {
        let message = GtpHeader::g_pdu(0x2000, Bytes::copy_from_slice(payload))
            .with_pdu_session_info(monitored.clone());
        upf.send(&mut source, message).await;
    }
    // Without a container it is a packet of the default flow.
    upf.send(
        &mut source,
        GtpHeader::g_pdu(0x2000, Bytes::from_static(b"bare")),
    )
    .await;
    upf.send(&mut source, end_marker(0x2000)).await;
    upf.send(&mut source, end_marker(0x2001)).await;

    let sent = upf.forwarded().await;
    let plain = PduSessionInfo::downlink(FLOW);
    assert_eq!(sent.len(), 3, "{sent:?}");
    assert_eq!(sent[0].payload.as_ref(), b"data");
    assert_eq!(sent[0].pdu_session_info(), Some(&marked));
    assert_eq!(sent[1].payload.as_ref(), b"bare");
    assert_eq!(sent[1].pdu_session_info(), Some(&plain));
    assert_eq!(sent[2].message_type, GtpMessageType::EndMarker);
    assert!(delivered(&mut rls).is_empty());

    // The UE has come back.
    source.forwarding.stop(1);
    upf.send(&mut source, packet(0x2000, FLOW, 2)).await;
    upf.send(&mut source, end_marker(0x2000)).await;
    assert_eq!(delivered(&mut rls), [2]);
    assert!(upf.forwarded().await.is_empty());
}

/// An SMF that forwards nothing leaves the Handover Command Transfer empty, as does one
/// that hears of no tunnel from a target of before #901: nothing changes at the source.
/// At a target that offers no tunnel the packets of the new path do not wait.
#[tokio::test]
async fn without_a_tunnel_nothing_is_forwarded_and_nothing_waits_901() {
    let upf = Upf::new().await;
    let (mut either, mut rls) = gnb(64).await;
    either.start_forwarding(1, Vec::new());
    either.forwarding.ue_arrived(1, now());
    upf.send(&mut either, end_marker(0x2000)).await;
    upf.send(&mut either, packet(0x2000, FLOW, 1)).await;
    assert_eq!(delivered(&mut rls), [1]);
    assert!(upf.forwarded().await.is_empty());
}

/// TS 29.281 §7.3.1: the receiver of the forwarding tunnel does not know it. The PDU
/// session is not touched.
#[tokio::test]
async fn an_error_indication_ends_the_forwarding_901() {
    let upf = Upf::new().await;
    let (mut source, mut rls) = gnb(64).await;
    let tunnel = GtpTunnel::new(TO_UPF, upf.address);
    source.forwarding.start(1, 1, tunnel, vec![FLOW]);
    let unknown = GtpHeader::error_indication(TO_UPF, upf.address.ip());
    upf.send(&mut source, unknown).await;
    upf.send(&mut source, packet(0x2000, FLOW, 1)).await;
    assert!(upf.forwarded().await.is_empty());
    assert_eq!(delivered(&mut rls), [1]);
    assert_eq!(source.tunnel_manager.session_count(), 1);
}

/// The TEID of the forwarding tunnel is valid until the session goes, so that a late
/// packet does not make the UPF hear of an unknown one.
#[tokio::test]
async fn the_forwarding_tunnel_lasts_as_long_as_the_session_901() {
    let upf = Upf::new().await;
    let (mut target, mut rls) = gnb(64).await;
    target.forwarding.accept(1, 1, TO_TARGET);
    target.forwarding.ue_arrived(1, now());
    upf.send(&mut target, end_marker(TO_TARGET)).await;
    upf.send(&mut target, packet(TO_TARGET, FLOW, 1)).await;
    assert_eq!(delivered(&mut rls), [1]);
    target.handle_session_release(1, 1);
    assert_eq!(target.forwarding.session_of(TO_TARGET), None);
    upf.send(&mut target, packet(TO_TARGET, FLOW, 2)).await;
    assert!(delivered(&mut rls).is_empty());
}

/// The running task: many packets wait, the queue of the RLS task has room for one, and
/// the End Marker is lost. All packets come, in order.
#[tokio::test]
async fn the_running_target_gives_all_that_waited_901() {
    let (mut target, mut rls) = gnb(1).await;
    let drops = target.task_base.user_plane_drops.clone();
    let address = target.udp_socket.as_ref().unwrap().local_addr().unwrap();
    let (to_target, rx) = mpsc::channel(8);
    let accept = GtpMessage::AcceptForwarding {
        ue_id: 1,
        psi: 1,
        teid: TO_TARGET,
    };
    to_target.send(TaskMessage::Message(accept)).await.unwrap();
    let running = tokio::spawn(async move { target.run(rx).await });
    // The accepted tunnel is known before the first packet is sent.
    while to_target.capacity() < 8 {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let upf = Upf::new().await;
    for n in 0..20 {
        // The packets of the new path come before those that the source forwards.
        let (teid, n) = if n < 10 {
            (0x2000, n + 10)
        } else {
            (TO_TARGET, n - 10)
        };
        let message = packet(teid, FLOW, n).encode();
        upf.socket.send_to(&message, address).await.unwrap();
    }
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(rls.try_recv().is_err(), "the UE is not here yet");
    let arrived = GtpMessage::HandoverArrived { ue_id: 1 };
    to_target.send(TaskMessage::Message(arrived)).await.unwrap();
    for n in 0..20 {
        let next = tokio::time::timeout(Duration::from_secs(5), rls.recv()).await;
        match next.expect("in time") {
            Some(TaskMessage::Message(RlsMessage::DownlinkData { pdu, .. })) => {
                assert_eq!(*pdu.data().last().unwrap(), n);
            }
            other => panic!("{other:?}"),
        }
    }
    assert_eq!(drops.downlink(), 0);
    running.abort();
}

/// The forwarding starts before NGAP has the answer, on the GTP-U port of the address.
#[tokio::test]
async fn the_running_source_answers_that_it_forwards_901() {
    let (mut source, _rls) = gnb(8).await;
    let sessions = vec![(
        1,
        DlForwarding {
            tunnel: nextgsim_ngap::procedures::transfer::GtpTunnelInfo {
                address: "192.0.2.1".parse().unwrap(),
                teid: TO_UPF,
            },
            qfis: vec![FLOW],
        },
    )];
    source.start_forwarding(1, sessions.clone());
    let tunnel = source.forwarding.tunnel_for(1, 1, FLOW).unwrap();
    assert_eq!(tunnel.address, "192.0.2.1:2152".parse().unwrap());
    assert_eq!(tunnel.teid, TO_UPF);

    let (to_source, rx) = mpsc::channel(8);
    let running = tokio::spawn(async move { source.run(rx).await });
    let (started, answer) = tokio::sync::oneshot::channel();
    let start = GtpMessage::StartForwarding {
        ue_id: 1,
        sessions,
        started,
    };
    to_source.send(TaskMessage::Message(start)).await.unwrap();
    tokio::time::timeout(Duration::from_secs(5), answer)
        .await
        .expect("in time")
        .expect("an answer");
    running.abort();
}
