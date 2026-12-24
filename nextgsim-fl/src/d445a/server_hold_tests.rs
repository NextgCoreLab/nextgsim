//! Demo D445D (nextgsim#481) against the real AF: ue3 holds its update of round
//! 2, and what the AF makes of a release, and of a connection that does not last.

use super::*;
use crate::d445a::client::run_session_with;
use crate::d445a::FrameReader;
use crate::d445d::{HoldEnd, HoldGate};

/// The round ue3 holds.
const HELD: u32 = 2;
const PAUSE: Duration = Duration::from_millis(400);

/// What ue3 does with the held update.
#[derive(Clone, Copy, PartialEq)]
enum Held {
    /// Sends it on its connection, as the demo does.
    Send,
    /// Closes the connection, joins again and sends it there.
    Resend,
    /// Closes the connection, joins again and forgets it.
    Drop,
}

/// Three rounds with ue1, ue2 and a ue3 that treats round 2 as `held` says.
/// The report, and how often ue3 joined.
async fn play(held: Held, deadline_ms: u32) -> (RunReport, usize) {
    let nef = StubNef::start().await;
    let extra = format!("rounds: 3\nround_deadline_ms: {deadline_ms}");
    let cfg = yaml(&nef.api_root, MODE_T8_EXCLUSION, &extra);
    let run = start(cfg, MODE_T8_EXCLUSION, Knobs::default()).await;
    let (af, mut seen) = (run.fl, run.progress.resubscribe());
    let hs = [
        member(1, 3, af, MODE_T8_EXCLUSION, false),
        member(2, 3, af, MODE_T8_EXCLUSION, false),
        tokio::spawn(ue3(af, held)),
    ];
    let report = finish(run).await;
    let mut joins = 0;
    while let Ok(p) = seen.try_recv() {
        joins += usize::from(matches!(p, Progress::Joined(m) if m == "ue3"));
    }
    for h in hs {
        h.abort();
    }
    (report, joins)
}

async fn ue3(af: SocketAddr, held: Held) {
    let t = Trainer::new(ClientParams::demo(3, 480, 3));
    if held == Held::Send {
        let gate = Arc::new(HoldGate::new());
        let g = gate.clone();
        tokio::spawn(async move {
            while g.held() != Some(HELD) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            tokio::time::sleep(PAUSE).await;
            g.release(HELD).unwrap();
        });
        let before_send = |round| {
            let gate = gate.clone();
            async move {
                if round == HELD {
                    let end = gate.hold(round, PAUSE * 20, || true, || {}).await;
                    assert_eq!(end, HoldEnd::Released);
                }
            }
        };
        let stream = connect(3, af).await;
        let idle = Duration::from_secs(60);
        run_session_with(stream, &t, idle, || None, before_send, |_| {}).await;
        return;
    }
    let hello = frame::encode(&Frame::Hello { label: label(3) }).unwrap();
    let mut s = connect(3, af).await;
    s.write_all(&hello).await.unwrap();
    let mut reader = FrameReader::default();
    while let Ok(Some((Frame::GlobalModel { round, weights }, _))) = reader.next(&mut s).await {
        let bytes = t.encode(&t.update(round, &weights, false)).unwrap();
        if round != HELD {
            s.write_all(&bytes).await.unwrap();
            continue;
        }
        drop(s);
        s = connect(3, af).await;
        reader = FrameReader::default();
        s.write_all(&hello).await.unwrap();
        // The AF ignores an update on a connection it has not admitted yet.
        tokio::time::sleep(PAUSE).await;
        if held == Held::Resend {
            s.write_all(&bytes).await.unwrap();
        }
    }
}

fn updates(r: &RunReport) -> Vec<usize> {
    r.arms[0].rounds.iter().map(|r| r.updates.len()).collect()
}

/// The success signal: the held round closes with all three updates on the one
/// connection, and the model is the one of a run without a hold, bit for bit.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_held_and_released_update_closes_its_round_with_three() {
    if !loopback_peers_or_skip("a_held_and_released_update_closes_its_round_with_three") {
        return;
    }
    let (r, joins) = play(Held::Send, 20_000).await;
    assert_eq!((updates(&r), joins), (vec![3, 3, 3], 1));
    let arm = &r.arms[0];
    assert!(arm.rounds.iter().all(|r| r.stragglers.is_empty()));
    let ms = arm.rounds[1].dur_ms;
    assert!(ms >= PAUSE.as_millis() as u64, "round 2 took {ms} ms");
    assert!(arm.oracle_bit_identical && r.exclusions.is_empty());

    let nef = StubNef::start().await;
    let cfg = yaml(&nef.api_root, MODE_T8_EXCLUSION, "rounds: 3");
    let run = start(cfg, MODE_T8_EXCLUSION, Knobs::default()).await;
    let hs = [1, 2, 3].map(|m| member(m, 3, run.fl, MODE_T8_EXCLUSION, false));
    let plain = finish(run).await;
    let bits =
        |r: &RunReport| -> Vec<u32> { r.arms[0].model.iter().map(|w| w.to_bits()).collect() };
    assert_eq!(bits(&r), bits(&plain));
    for h in hs {
        h.abort();
    }
}

/// Revert: ue3's connection does not last, but the update is sent again. The
/// round still closes with three, so only the second join tells.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_resent_update_hides_a_lost_connection_from_the_round_but_not_the_joins() {
    if !loopback_peers_or_skip(
        "a_resent_update_hides_a_lost_connection_from_the_round_but_not_the_joins",
    ) {
        return;
    }
    let (r, joins) = play(Held::Resend, 20_000).await;
    assert_eq!((updates(&r), joins), (vec![3, 3, 3], 2));
}

/// Revert: the update is lost with the connection. The round waits to its
/// deadline and closes with two.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_update_lost_with_its_connection_makes_ue3_a_straggler() {
    if !loopback_peers_or_skip("an_update_lost_with_its_connection_makes_ue3_a_straggler") {
        return;
    }
    let (r, joins) = play(Held::Drop, 2_000).await;
    assert_eq!((updates(&r), joins), (vec![3, 2, 3], 2));
    assert_eq!(r.arms[0].rounds[1].stragglers, vec!["ue3"]);
}
