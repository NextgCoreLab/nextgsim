//! Demo D445D (nextgsim#481): a federated-learning round survives an N2
//! handover. **Non-normative**: a test control on top of [`crate::d445a`].
//!
//! The UE's FL client can hold back its update of one round until it is told to
//! send it, so that a handover (TS 23.502 §4.9.1.3) is sure to fall between the
//! global model and the update of an open round. Nothing else in the client or
//! the AF changes: the update is computed before the hold, and it leaves on the
//! same TCP connection afterwards.
//!
//! Off by default, behind the `demo-d445d-fl-handover` cargo feature and the
//! `demo.d445d-fl-handover` config block, which needs `d445a-fl-t8` active too.

use std::sync::Mutex;
use std::time::Duration;

use tokio::sync::oneshot;
use tokio::time::Instant;

/// The demo key, as written under `demo:`.
pub const KEY: &str = "d445d-fl-handover";
/// The UE moves to the other gNB while its update is held.
pub const MODE_HANDOVER: &str = "handover";
/// The same hold with the UE standing still: the baseline.
pub const MODE_NO_HANDOVER: &str = "no-handover";
/// No hold: rounds run one after another while the UE moves.
pub const MODE_ROLLING: &str = "rolling";
/// The modes.
pub const MODES: &[&str] = &[MODE_HANDOVER, MODE_NO_HANDOVER, MODE_ROLLING];

/// The last round that can be held: the AF runs no more rounds than this.
pub const MAX_ROUND: u32 = 1000;
/// The longest hold that can be configured, in seconds.
pub const MAX_HOLD_S: u64 = 600;
/// How often a hold looks whether the mode still asks for it.
const MODE_POLL: Duration = Duration::from_millis(200);

/// Whether an update may be held in `mode`; `None` is the demo switched off.
pub fn holds_in(mode: Option<&str>) -> bool {
    matches!(mode, Some(MODE_HANDOVER | MODE_NO_HANDOVER))
}

/// Refuse a hold that could never happen, or never end.
pub fn validate_hold(round: u32, timeout_s: u64) -> Result<(), String> {
    if !(1..=MAX_ROUND).contains(&round) {
        return Err(format!(
            "fl.hold_submit_round {round} must be in 1..={MAX_ROUND}"
        ));
    }
    if !(1..=MAX_HOLD_S).contains(&timeout_s) {
        return Err(format!(
            "fl.hold_timeout_s {timeout_s} must be in 1..={MAX_HOLD_S}"
        ));
    }
    Ok(())
}

/// Why a hold ended. The update is sent in every case.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoldEnd {
    /// [`HoldGate::release`] named the held round.
    Released,
    /// Nobody released it within the limit.
    TimedOut,
    /// The mode no longer holds updates.
    ModeOff,
}

/// Why a release did nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotReleased {
    /// No update is held: not yet, or not any more.
    NothingHeld,
    /// This other round is held, and still is.
    OtherRound(u32),
}

/// Where the FL client waits with an update, and where the release arrives.
///
/// A release counts only while the round it names is held. One that comes
/// earlier is not remembered.
#[derive(Debug, Default)]
pub struct HoldGate {
    held: Mutex<Option<(u32, oneshot::Sender<()>)>>,
}

impl HoldGate {
    /// A gate holding nothing.
    pub const fn new() -> Self {
        Self {
            held: Mutex::new(None),
        }
    }

    fn slot(&self) -> std::sync::MutexGuard<'_, Option<(u32, oneshot::Sender<()>)>> {
        // The slot is one plain value: a panic elsewhere cannot leave it half set.
        self.held
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The round held now.
    pub fn held(&self) -> Option<u32> {
        // A waiter that was dropped (its session ended) holds nothing.
        self.slot()
            .as_ref()
            .filter(|(_, tx)| !tx.is_closed())
            .map(|(round, _)| *round)
    }

    /// Wait until `round` is released, `limit` has passed, or `still` is false.
    /// `on_held` runs once a release can take effect.
    pub async fn hold(
        &self,
        round: u32,
        limit: Duration,
        still: impl Fn() -> bool,
        on_held: impl FnOnce(),
    ) -> HoldEnd {
        let (tx, mut rx) = oneshot::channel();
        *self.slot() = Some((round, tx));
        on_held();
        let deadline = Instant::now() + limit;
        let end = loop {
            if !still() {
                break HoldEnd::ModeOff;
            }
            let look = deadline.min(Instant::now() + MODE_POLL);
            tokio::select! {
                biased;
                _ = &mut rx => return HoldEnd::Released,
                () = tokio::time::sleep_until(look) => {}
            }
            if Instant::now() >= deadline {
                break HoldEnd::TimedOut;
            }
        };
        // A release that took the slot since the last look was told it worked.
        match self.slot().take() {
            Some(_) => end,
            None => HoldEnd::Released,
        }
    }

    /// Release `round`, if it is the one held.
    pub fn release(&self, round: u32) -> Result<(), NotReleased> {
        let mut slot = self.slot();
        match slot.take() {
            Some((held, tx)) if held != round && !tx.is_closed() => {
                *slot = Some((held, tx));
                Err(NotReleased::OtherRound(held))
            }
            Some((held, tx)) if held == round => tx.send(()).map_err(|()| NotReleased::NothingHeld),
            _ => Err(NotReleased::NothingHeld),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    const LONG: Duration = Duration::from_secs(60);

    /// Start holding `round`, and return once it is held.
    async fn held(
        gate: &Arc<HoldGate>,
        round: u32,
        limit: Duration,
        still: Arc<AtomicBool>,
    ) -> tokio::task::JoinHandle<HoldEnd> {
        let (tx, rx) = oneshot::channel();
        let g = gate.clone();
        let task = tokio::spawn(async move {
            g.hold(
                round,
                limit,
                || still.load(Ordering::SeqCst),
                || tx.send(()).unwrap(),
            )
            .await
        });
        rx.await.unwrap();
        task
    }

    fn yes() -> Arc<AtomicBool> {
        Arc::new(AtomicBool::new(true))
    }

    #[tokio::test(start_paused = true)]
    async fn a_release_of_the_held_round_ends_the_hold_at_once() {
        let gate = Arc::new(HoldGate::new());
        let t0 = Instant::now();
        let h = held(&gate, 4, LONG, yes()).await;
        assert_eq!(gate.held(), Some(4));
        assert_eq!(gate.release(4), Ok(()));
        assert_eq!(h.await.unwrap(), HoldEnd::Released);
        assert_eq!(t0.elapsed(), Duration::ZERO);
        assert_eq!(gate.held(), None);
    }

    /// A release before the hold is refused and not remembered: the hold still
    /// lasts to its limit.
    #[tokio::test(start_paused = true)]
    async fn a_release_before_the_hold_changes_nothing() {
        let gate = Arc::new(HoldGate::new());
        assert_eq!(gate.release(4), Err(NotReleased::NothingHeld));
        let t0 = Instant::now();
        let h = held(&gate, 4, LONG, yes()).await;
        assert_eq!(h.await.unwrap(), HoldEnd::TimedOut);
        assert_eq!(t0.elapsed(), LONG);
    }

    /// The second release is refused, and does not carry over to a later hold.
    #[tokio::test(start_paused = true)]
    async fn a_second_release_changes_nothing() {
        let gate = Arc::new(HoldGate::new());
        let h = held(&gate, 4, LONG, yes()).await;
        assert_eq!(gate.release(4), Ok(()));
        assert_eq!(gate.release(4), Err(NotReleased::NothingHeld));
        assert_eq!(h.await.unwrap(), HoldEnd::Released);
        assert_eq!(gate.release(4), Err(NotReleased::NothingHeld));
        let h = held(&gate, 4, LONG, yes()).await;
        assert_eq!(h.await.unwrap(), HoldEnd::TimedOut);
    }

    #[tokio::test(start_paused = true)]
    async fn a_release_of_another_round_changes_nothing() {
        let gate = Arc::new(HoldGate::new());
        let h = held(&gate, 4, LONG, yes()).await;
        for other in [3, 5, 0] {
            assert_eq!(gate.release(other), Err(NotReleased::OtherRound(4)));
            assert_eq!(gate.held(), Some(4));
        }
        tokio::time::sleep(LONG / 2).await;
        assert!(!h.is_finished());
        assert_eq!(gate.release(4), Ok(()));
        assert_eq!(h.await.unwrap(), HoldEnd::Released);
    }

    /// Switched to a mode without a hold, the update goes within one look.
    #[tokio::test(start_paused = true)]
    async fn the_hold_ends_when_the_mode_no_longer_asks_for_it() {
        let gate = Arc::new(HoldGate::new());
        let on = yes();
        let h = held(&gate, 4, LONG, on.clone()).await;
        tokio::time::sleep(Duration::from_secs(5)).await;
        assert!(!h.is_finished());
        on.store(false, Ordering::SeqCst);
        let t0 = Instant::now();
        assert_eq!(h.await.unwrap(), HoldEnd::ModeOff);
        assert!(t0.elapsed() <= MODE_POLL, "{:?}", t0.elapsed());
        assert_eq!(gate.release(4), Err(NotReleased::NothingHeld));
    }

    /// A session that ends in the middle of a hold leaves nothing to release.
    #[tokio::test(start_paused = true)]
    async fn a_dropped_hold_holds_nothing() {
        let gate = Arc::new(HoldGate::new());
        let h = held(&gate, 4, LONG, yes()).await;
        h.abort();
        assert!(h.await.unwrap_err().is_cancelled());
        assert_eq!(gate.held(), None);
        for round in [4, 5] {
            assert_eq!(gate.release(round), Err(NotReleased::NothingHeld));
        }
    }

    /// The client over a pipe: a round that is not held is answered at once; the
    /// held one is answered after the release, with the same bytes.
    #[tokio::test(start_paused = true)]
    async fn the_client_sends_a_held_update_unchanged_after_the_release() {
        use crate::d445a::client::{run_session_with, ClientParams, SessionEnd, Trainer};
        use crate::d445a::FrameReader;
        use crate::frame::{self, Frame};
        use tokio::io::AsyncWriteExt;

        let gate = Arc::new(HoldGate::new());
        let g = gate.clone();
        let (ue, af) = tokio::io::duplex(1 << 16);
        let client = tokio::spawn(async move {
            let t = Trainer::new(ClientParams::demo(3, 480, 3));
            let before_send = |round| {
                let g = g.clone();
                async move {
                    if round == 2 {
                        g.hold(round, LONG, || true, || {}).await;
                    }
                }
            };
            run_session_with(ue, &t, LONG * 9, || None, before_send, |_| {}).await
        });
        let (mut rd, mut wr) = tokio::io::split(af);
        let mut reader = FrameReader::default();
        assert!(matches!(
            reader.next(&mut rd).await.unwrap().unwrap().0,
            Frame::Hello { .. }
        ));
        let t = Trainer::new(ClientParams::demo(3, 480, 3));
        let weights = vec![0.25; crate::mlp::PARAMS];
        for round in 1..=3 {
            let t0 = Instant::now();
            let model = Frame::GlobalModel {
                round,
                weights: weights.clone(),
            };
            wr.write_all(&frame::encode(&model).unwrap()).await.unwrap();
            if round == 2 {
                let early = tokio::time::timeout(LONG / 2, reader.next(&mut rd)).await;
                assert!(early.is_err(), "sent before the release");
                assert_eq!(gate.release(2), Ok(()));
            }
            let (_, raw) = reader.next(&mut rd).await.unwrap().unwrap();
            let want = if round == 2 { LONG / 2 } else { Duration::ZERO };
            assert_eq!(t0.elapsed(), want, "round {round}");
            assert_eq!(raw, t.encode(&t.update(round, &weights, false)).unwrap());
        }
        drop((rd, wr));
        assert!(matches!(client.await.unwrap(), SessionEnd::Closed));
    }

    #[test]
    fn only_the_two_holding_modes_hold() {
        assert!(holds_in(Some("handover")) && holds_in(Some("no-handover")));
        assert!(!holds_in(Some("rolling")) && !holds_in(None));
        assert_eq!(MODES, ["handover", "no-handover", "rolling"]);
    }

    #[test]
    fn a_hold_that_cannot_happen_or_end_is_refused() {
        for (round, s) in [(1, 1), (4, 75), (MAX_ROUND, MAX_HOLD_S)] {
            assert_eq!(validate_hold(round, s), Ok(()));
        }
        for round in [0, MAX_ROUND + 1] {
            let e = validate_hold(round, 75).unwrap_err();
            assert!(e.contains("hold_submit_round"), "{e}");
        }
        for s in [0, MAX_HOLD_S + 1] {
            let e = validate_hold(4, s).unwrap_err();
            assert!(e.contains("hold_timeout_s"), "{e}");
        }
    }
}
