//! A peer that answers the handshake with an ABORT refuses the association: `connect` returns
//! an error at once, not an association that is closed already.

use std::time::Duration;

use nextgsim_sctp::{SctpAssociation, SctpConfig, SctpError};
use tokio::{net::UdpSocket, time::timeout};

/// CRC32c (Castagnoli, reflected), as RFC 9260 Appendix A computes it.
fn crc32c(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0x82F6_3B78
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// The ABORT that answers the INIT in `packet` (RFC 9260 §5.1): ports swapped, the INIT's
/// Initiate Tag as Verification Tag, and the cause "Out of Resource" (§3.3.10.4).
fn abort_for_init(packet: &[u8]) -> Vec<u8> {
    assert_eq!(packet[12], 1, "an INIT comes first");
    let mut out = Vec::with_capacity(20);
    out.extend_from_slice(&packet[2..4]);
    out.extend_from_slice(&packet[0..2]);
    out.extend_from_slice(&packet[16..20]);
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&[6, 0, 0, 8, 0, 4, 0, 4]);
    let crc = crc32c(&out);
    out[8..12].copy_from_slice(&crc.to_le_bytes());
    out
}

#[tokio::test]
async fn an_abort_in_the_handshake_fails_the_connect_at_once() {
    let peer = UdpSocket::bind("127.0.0.1:0").await.expect("bind");
    let addr = peer.local_addr().expect("address");
    tokio::spawn(async move {
        let mut buf = vec![0u8; 2048];
        while let Ok((n, from)) = peer.recv_from(&mut buf).await {
            let _ = peer.send_to(&abort_for_init(&buf[..n]), from).await;
        }
    });
    let connected = SctpAssociation::connect(addr, SctpConfig::default());
    match timeout(Duration::from_secs(2), connected).await {
        Ok(Err(SctpError::ConnectionFailed(reason))) => assert_eq!(reason, "aborted by peer"),
        Ok(Err(other)) => panic!("another error: {other}"),
        Ok(Ok(_)) => panic!("connected to a peer that refused"),
        Err(_) => panic!("still waiting after 2 s"),
    }
}
