//! A peer may take back a chunk that it reported in a gap block (RFC 9260 §6.2.1): only the
//! cumulative TSN says that it keeps a chunk. The gNB's association has to send the chunk
//! again; without that the peer waits for it and the association makes no progress.

mod common;

use std::time::Duration;

use common::{chunk, chunks, packet, u32_at};
use nextgsim_sctp::{SctpAssociation, SctpConfig, SctpServer, SctpServerConfig};
use tokio::{net::UdpSocket, sync::oneshot, time::timeout};

const DATA: u8 = 0;
const SACK: u8 = 3;

/// The value of a SACK: cumulative TSN, window, gap blocks.
fn sack(cumulative: u32, blocks: &[(u16, u16)]) -> Vec<u8> {
    let mut value = cumulative.to_be_bytes().to_vec();
    value.extend_from_slice(&50_000u32.to_be_bytes());
    let count = u16::try_from(blocks.len()).expect("few blocks");
    value.extend_from_slice(&count.to_be_bytes());
    value.extend_from_slice(&[0, 0]);
    for (from, to) in blocks {
        value.extend_from_slice(&from.to_be_bytes());
        value.extend_from_slice(&to.to_be_bytes());
    }
    value
}

/// Carry the handshake between the client and `server`, then answer the client's DATA in the
/// server's place. Of the first three chunks the first is lost and the others are reported;
/// then the third is taken back. From there on every answer is true. `done` gets the third
/// chunk as it was sent first and as it was sent again.
async fn take_back(
    socket: UdpSocket,
    server: std::net::SocketAddr,
    done: oneshot::Sender<(Vec<u8>, Vec<u8>)>,
) {
    let mut client = None;
    let mut client_tag = 0;
    let mut sent: Vec<Vec<u8>> = Vec::new();
    // How many of the three chunks the peer has without a hole before them.
    let mut kept = 0u32;
    let mut buf = vec![0u8; 65536];
    loop {
        let Ok((n, from)) = socket.recv_from(&mut buf).await else {
            return;
        };
        let raw = &buf[..n];
        if from == server {
            client_tag = u32_at(raw, 4);
            let _ = socket.send_to(raw, client.expect("a client")).await;
            continue;
        }
        client = Some(from);
        let data: Vec<Vec<u8>> = chunks(raw)
            .into_iter()
            .filter_map(|(kind, value)| (kind == DATA).then_some(value))
            .collect();
        if data.is_empty() {
            let _ = socket.send_to(raw, server).await;
            continue;
        }
        let ports = (
            u16::from_be_bytes([raw[2], raw[3]]),
            u16::from_be_bytes([raw[0], raw[1]]),
        );
        let mut answers = Vec::new();
        for value in data {
            if sent.len() < 3 {
                if !sent.contains(&value) {
                    sent.push(value);
                }
                if sent.len() == 3 {
                    let before = u32_at(&sent[0], 0).wrapping_sub(1);
                    answers.push(sack(before, &[(2, 3)]));
                    answers.push(sack(before, &[(2, 2)]));
                }
                continue;
            }
            let first = u32_at(&sent[0], 0);
            match u32_at(&value, 0).wrapping_sub(first) {
                // The second chunk is still there.
                0 if kept == 0 => kept = 2,
                2 if kept == 2 => {
                    let _ = done.send((sent.swap_remove(2), value));
                    return;
                }
                _ => {}
            }
            let blocks: &[(u16, u16)] = if kept == 0 { &[(2, 2)] } else { &[] };
            answers.push(sack(first.wrapping_add(kept).wrapping_sub(1), blocks));
        }
        for answer in answers {
            let answer = packet(ports, client_tag, &[chunk(SACK, &answer)]);
            let _ = socket.send_to(&answer, from).await;
        }
    }
}

#[tokio::test]
async fn a_chunk_that_the_peer_takes_back_is_sent_again() {
    let local = "127.0.0.1:0".parse().expect("address");
    let mut server = SctpServer::bind(local, SctpServerConfig::default())
        .await
        .expect("bind the server");
    let server_addr = server.local_addr();
    tokio::spawn(async move { while server.recv(Duration::from_millis(10)).await.is_ok() {} });

    let relay = UdpSocket::bind(local).await.expect("bind the relay");
    let relay_addr = relay.local_addr().expect("address");
    let (tx, mut rx) = oneshot::channel();
    tokio::spawn(take_back(relay, server_addr, tx));

    let config = SctpConfig {
        rto_initial_ms: 300,
        rto_min_ms: 300,
        rto_max_ms: 400,
        ..SctpConfig::default()
    };
    let connected = SctpAssociation::connect(relay_addr, config);
    let mut assoc = timeout(Duration::from_secs(5), connected)
        .await
        .expect("handshake within 5 s")
        .expect("connect");
    for message in [&b"one"[..], b"two", b"three"] {
        assoc.send(0, message).await.expect("send");
    }

    let sent_again = timeout(Duration::from_secs(15), async {
        loop {
            if let Ok(chunks) = rx.try_recv() {
                return chunks;
            }
            assoc.poll().await.expect("poll");
            assert!(!assoc.is_closed(), "the association is lost");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    });
    let (first, again) = sent_again.await.expect("sent again within 15 s");
    assert!(first.ends_with(b"three"), "{first:?}");
    // The same TSN, stream, sequence number, PPID and data.
    assert_eq!(first, again);
}
