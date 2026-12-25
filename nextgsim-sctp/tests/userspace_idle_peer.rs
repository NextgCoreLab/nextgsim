//! An idle association (RFC 9260 §8.1, §8.3): the client probes its peer with HEARTBEATs, and a
//! peer that stops answering is lost although no data waits for an acknowledgement (#914).

use std::time::{Duration, Instant};

use nextgsim_sctp::{SctpAssociation, SctpConfig, SctpServer, SctpServerConfig};
use tokio::time::timeout;

fn config() -> SctpConfig {
    SctpConfig {
        rto_initial_ms: 100,
        rto_min_ms: 100,
        rto_max_ms: 200,
        heartbeat_interval: Duration::from_millis(100),
        max_association_retrans: 2,
        ..SctpConfig::default()
    }
}

/// Run `assoc` until it closes or `limit` passes; returns the time it took. Fails if a message
/// is received.
async fn run_idle(assoc: &mut SctpAssociation, limit: Duration) -> Option<Duration> {
    let start = Instant::now();
    timeout(limit, async {
        while !assoc.is_closed() {
            assoc.ready().await;
            assoc.service().await.expect("service");
            let message = assoc.try_recv().expect("try_recv");
            assert!(message.is_none(), "a HEARTBEAT is not a message");
        }
    })
    .await
    .ok()
    .map(|()| start.elapsed())
}

#[tokio::test]
async fn an_idle_peer_is_kept_while_it_answers_and_lost_when_it_does_not() {
    let mut server = SctpServer::bind(
        "127.0.0.1:0".parse().expect("addr"),
        SctpServerConfig::default(),
    )
    .await
    .expect("bind");
    let addr = server.local_addr();
    // Its socket outlives the task, so the peer is silent and its port is not closed.
    let _socket = server.socket();
    let peer = tokio::spawn(async move {
        loop {
            let _ = server.recv(Duration::from_millis(10)).await;
        }
    });
    let mut assoc = timeout(
        Duration::from_secs(5),
        SctpAssociation::connect(addr, config()),
    )
    .await
    .expect("handshake within 5 s")
    .expect("connect");

    // The loss below takes 1.6 s at most.
    let answered = run_idle(&mut assoc, Duration::from_secs(4)).await;
    assert_eq!(answered, None, "a peer that answers is kept");

    peer.abort();
    let _ = peer.await;
    let took = run_idle(&mut assoc, Duration::from_secs(10))
        .await
        .expect("a silent peer is lost");
    // Three HEARTBEATs go unanswered, each for the interval (100 ms) and half to one and a half
    // times the RTO (100 ms, then 200 ms); before them the wait for the first runs on.
    assert!(
        took >= Duration::from_millis(450) && took < Duration::from_secs(3),
        "{took:?}"
    );
    assert!(assoc.send(0, b"x").await.is_err());
}
