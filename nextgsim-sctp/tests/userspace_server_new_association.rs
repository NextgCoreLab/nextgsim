//! The userspace [`SctpServer`] serves an association as soon as it starts. RFC 9260 §5.1 lets a
//! peer put DATA into the packet of its COOKIE ECHO; that packet is what starts the
//! association, so nothing else may come to make the server look at it. A peer that restarts
//! at the same address (§5.2.4 A) ends its old association before the new one starts.

mod common;

use std::{net::SocketAddr, time::Duration};

use common::{chunk, chunks, packet, u32_at};
use nextgsim_sctp::{SctpServer, SctpServerConfig, ServerEvent};
use tokio::{net::UdpSocket, sync::mpsc, time::timeout};

const PORTS: (u16, u16) = (5000, 5000);
const INIT: u8 = 1;
const INIT_ACK: u8 = 2;
const COOKIE_ECHO: u8 = 10;
const COOKIE_ACK: u8 = 11;

/// The value of the first chunk `kind` the server sends to `socket`.
async fn await_chunk(socket: &UdpSocket, kind: u8) -> Vec<u8> {
    let mut buf = vec![0u8; 65536];
    timeout(Duration::from_secs(5), async {
        loop {
            let n = socket.recv(&mut buf).await.expect("receive");
            if let Some((_, value)) = chunks(&buf[..n]).into_iter().find(|(k, _)| *k == kind) {
                return value;
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("no chunk of type {kind} within 5 s"))
}

/// Set up an association with the Initiate Tag `tag`, `message` in the packet of the
/// COOKIE ECHO, and wait for the COOKIE ACK.
async fn start_with_data(socket: &UdpSocket, tag: u32, message: &[u8]) {
    let tsn = tag.wrapping_mul(3);
    let mut init = Vec::new();
    init.extend_from_slice(&tag.to_be_bytes());
    init.extend_from_slice(&65536u32.to_be_bytes());
    init.extend_from_slice(&[0, 2, 0, 2]);
    init.extend_from_slice(&tsn.to_be_bytes());
    let init = packet(PORTS, 0, &[chunk(INIT, &init)]);
    socket.send(&init).await.expect("send the INIT");

    let ack = await_chunk(socket, INIT_ACK).await;
    // The parameters follow 16 octets of fixed fields; the State Cookie is type 7.
    let mut at = 16;
    let cookie = loop {
        let len = usize::from(u16::from_be_bytes([ack[at + 2], ack[at + 3]]));
        if ack[at..at + 2] == [0, 7] {
            break ack[at + 4..at + len].to_vec();
        }
        at += len.next_multiple_of(4);
    };

    // Stream 0, Stream Sequence Number 0, PPID 60 (NGAP).
    let mut data = tsn.to_be_bytes().to_vec();
    data.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 60]);
    data.extend_from_slice(message);
    let both = [chunk(COOKIE_ECHO, &cookie), chunk(0, &data)];
    let both = packet(PORTS, u32_at(&ack, 0), &both);
    socket.send(&both).await.expect("send the COOKIE ECHO");
    await_chunk(socket, COOKIE_ACK).await;
}

/// A server that reports its events, and a socket connected to it. The server does nothing
/// but wait for packets, for longer than the tests take.
async fn server_and_peer() -> (UdpSocket, mpsc::UnboundedReceiver<ServerEvent>) {
    let local: SocketAddr = "127.0.0.1:0".parse().expect("address");
    let mut server = SctpServer::bind(local, SctpServerConfig::default())
        .await
        .expect("bind the server");
    let (tx, rx) = mpsc::unbounded_channel();
    server.set_event_sender(tx);
    let socket = UdpSocket::bind(local).await.expect("bind the peer");
    socket.connect(server.local_addr()).await.expect("connect");
    tokio::spawn(async move { while server.recv(Duration::from_secs(60)).await.is_ok() {} });
    (socket, rx)
}

/// The next event, in short.
async fn next(events: &mut mpsc::UnboundedReceiver<ServerEvent>) -> String {
    match timeout(Duration::from_secs(5), events.recv()).await {
        Ok(Some(ServerEvent::NewAssociation { association_id, .. })) => {
            format!("{association_id} new")
        }
        Ok(Some(ServerEvent::AssociationClosed {
            association_id,
            reason,
        })) => format!("{association_id} closed: {reason}"),
        Ok(Some(ServerEvent::DataReceived {
            association_id,
            message,
        })) => format!(
            "{association_id} data: {}",
            String::from_utf8_lossy(&message.data)
        ),
        Ok(None) => "the server is gone".to_string(),
        Err(_) => "nothing within 5 s".to_string(),
    }
}

#[tokio::test]
async fn data_in_the_packet_of_the_cookie_echo_is_delivered() {
    let (socket, mut events) = server_and_peer().await;
    start_with_data(&socket, 0x1111_1111, b"early").await;
    assert_eq!(next(&mut events).await, "1 new");
    assert_eq!(next(&mut events).await, "1 data: early");
}

#[tokio::test]
async fn a_restart_closes_the_old_association_before_the_new_one_is_reported() {
    let (socket, mut events) = server_and_peer().await;
    start_with_data(&socket, 0x1111_1111, b"before").await;
    start_with_data(&socket, 0x2222_2222, b"after").await;
    // And once more: the first restart leaves nothing behind that the second one would meet.
    start_with_data(&socket, 0x3333_3333, b"again").await;
    for expected in [
        "1 new",
        "1 data: before",
        "1 closed: restarted by the peer",
        "2 new",
        "2 data: after",
        "2 closed: restarted by the peer",
        "3 new",
        "3 data: again",
    ] {
        assert_eq!(next(&mut events).await, expected);
    }
}
