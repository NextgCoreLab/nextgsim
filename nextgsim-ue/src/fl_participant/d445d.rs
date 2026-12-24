//! Demo D445D (nextgsim#481): the FL client holds its update of one round, so
//! that an N2 handover falls inside the round. **Non-normative**, a test control
//! on top of demo D445A's client ([`super::d445a`]).
//!
//! - `fl.hold_submit_round: 4` holds the update of round 4 in the modes
//!   `handover` and `no-handover`; `fl.hold_timeout_s` bounds the hold.
//! - `nr-cli <ue> fl-release 4` sends it. A release for a round that is not held
//!   changes nothing and says so.
//! - `nr-cli <ue> demo d445d-fl-handover set mode=rolling` ends a hold too: that
//!   mode has none. The kill switch (`demo.enabled: false`) is read at start-up;
//!   with it off no FL client runs at all.

use std::time::Duration;

use nextgsim_common::config::FlClientConfig;
use nextgsim_demo::demo_log;
use nextgsim_fl::d445a::{KEY as D445A_KEY, MODE_T8_EXCLUSION};
use nextgsim_fl::d445d::{holds_in, validate_hold, HoldEnd, HoldGate, NotReleased, KEY};

/// The hold of this process's one FL client.
static GATE: HoldGate = HoldGate::new();

/// Refuse a hold without this demo, or one that cannot happen or end; and this
/// demo beside a D445A mode it was not made for.
pub(super) fn check_hold(config: &FlClientConfig) -> Result<(), String> {
    check_hold_with(
        config,
        nextgsim_demo::active_mode(KEY).as_deref(),
        nextgsim_demo::active_mode(D445A_KEY).as_deref(),
    )
}

fn check_hold_with(
    config: &FlClientConfig,
    mode: Option<&str>,
    d445a: Option<&str>,
) -> Result<(), String> {
    if mode.is_some() && d445a != Some(MODE_T8_EXCLUSION) {
        return Err(format!(
            "demo {KEY} needs {D445A_KEY} in mode {MODE_T8_EXCLUSION}, not {}",
            d445a.unwrap_or("off")
        ));
    }
    let Some(round) = config.hold_submit_round else {
        return Ok(());
    };
    if mode.is_none() {
        return Err(format!(
            "fl.hold_submit_round needs demo {KEY} to be enabled"
        ));
    }
    validate_hold(round, config.hold_timeout_s)
}

/// Hold the update of `round` if the config names it and the mode holds.
pub(super) async fn before_send(config: &FlClientConfig, round: u32) {
    hold_with(&GATE, config, round, || {
        holds_in(nextgsim_demo::active_mode(KEY).as_deref())
    })
    .await;
}

async fn hold_with(
    gate: &HoldGate,
    config: &FlClientConfig,
    round: u32,
    holds: impl Fn() -> bool,
) -> Option<HoldEnd> {
    if config.hold_submit_round != Some(round) || !holds() {
        return None;
    }
    let s = config.hold_timeout_s;
    let end = gate
        .hold(round, Duration::from_secs(s), holds, || {
            demo_log!(info, KEY, "round={round} update held for up to {s} s");
        })
        .await;
    match end {
        HoldEnd::Released => demo_log!(info, KEY, "round={round} hold released (nr-cli)"),
        HoldEnd::TimedOut => demo_log!(
            warn,
            KEY,
            "round={round} hold timed out after {s} s; sending"
        ),
        HoldEnd::ModeOff => demo_log!(
            warn,
            KEY,
            "round={round} hold ended: the mode holds no update; sending"
        ),
    }
    Some(end)
}

/// Answer `fl-release <round>` while the demo is active; `None` for any other
/// command, and for this one without the demo.
pub fn route_cli(command: &str) -> Option<String> {
    route_cli_with(nextgsim_demo::active_mode(KEY).is_some(), &GATE, command)
}

fn route_cli_with(active: bool, gate: &HoldGate, command: &str) -> Option<String> {
    let mut words = command.split_whitespace();
    if !active || !words.next()?.eq_ignore_ascii_case("fl-release") {
        return None;
    }
    let p = nextgsim_demo::prefix(KEY);
    let round = match (words.next().map(str::parse::<u32>), words.next()) {
        (Some(Ok(round)), None) => round,
        _ => return Some(format!("{p} usage: fl-release <round>")),
    };
    Some(match gate.release(round) {
        Ok(()) => format!("{p} round={round} released"),
        Err(NotReleased::NothingHeld) => format!("{p} round={round} not released: nothing held"),
        Err(NotReleased::OtherRound(held)) => {
            format!("{p} round={round} not released: round={held} is held")
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    fn config(extra: &str) -> FlClientConfig {
        serde_yaml::from_str(&format!("server: 10.46.0.10:7480\nmember: 3\n{extra}")).unwrap()
    }

    #[test]
    fn a_hold_needs_the_demo_and_the_demo_needs_t8_exclusion() {
        let none = config("");
        assert_eq!((none.hold_submit_round, none.hold_timeout_s), (None, 75));
        let hold = config("hold_submit_round: 4\n");
        let t8 = Some("t8-exclusion");
        // Without the demo: no hold is fine, a hold is refused by name.
        assert_eq!(check_hold_with(&none, None, t8), Ok(()));
        let e = check_hold_with(&hold, None, t8).unwrap_err();
        assert!(e.contains("d445d-fl-handover to be enabled"), "{e}");
        for mode in ["handover", "no-handover", "rolling"] {
            assert_eq!(check_hold_with(&none, Some(mode), t8), Ok(()));
            assert_eq!(check_hold_with(&hold, Some(mode), t8), Ok(()));
            for other in [Some("poisoned-ue"), None] {
                let e = check_hold_with(&none, Some(mode), other).unwrap_err();
                assert!(e.contains("needs d445a-fl-t8 in mode t8-exclusion"), "{e}");
            }
        }
        for bad in ["hold_submit_round: 0\n", "hold_submit_round: 1001\n"] {
            assert!(check_hold_with(&config(bad), Some("handover"), t8).is_err());
        }
        let endless = config("hold_submit_round: 4\nhold_timeout_s: 0\n");
        assert!(check_hold_with(&endless, Some("handover"), t8).is_err());
    }

    /// Only the configured round is held, and only while the mode holds.
    #[tokio::test]
    async fn another_round_or_mode_is_not_held() {
        let gate = HoldGate::new();
        let c = config("hold_submit_round: 4\nhold_timeout_s: 1\n");
        assert_eq!(hold_with(&gate, &c, 3, || true).await, None);
        assert_eq!(hold_with(&gate, &c, 4, || false).await, None);
        assert_eq!(hold_with(&gate, &config(""), 4, || true).await, None);
        assert_eq!(
            hold_with(&gate, &c, 4, || true).await,
            Some(HoldEnd::TimedOut)
        );
    }

    /// The CLI words against a live hold: before it, for another round, for the
    /// held one, and again.
    #[tokio::test]
    async fn fl_release_sends_only_the_held_round_and_only_once() {
        let gate = Arc::new(HoldGate::new());
        let cli = |c: &str| route_cli_with(true, &gate, c).unwrap();
        assert!(cli("fl-release 4").ends_with("round=4 not released: nothing held"));
        let g = gate.clone();
        let h = tokio::spawn(async move {
            hold_with(&g, &config("hold_submit_round: 4\n"), 4, || true).await
        });
        while gate.held().is_none() {
            tokio::task::yield_now().await;
        }
        for bad in [
            "fl-release",
            "fl-release x",
            "fl-release 4 5",
            "fl-release -4",
        ] {
            assert!(cli(bad).ends_with("usage: fl-release <round>"), "{bad}");
        }
        assert!(cli("fl-release 5").ends_with("round=5 not released: round=4 is held"));
        assert_eq!(gate.held(), Some(4));
        assert!(cli("FL-RELEASE 4").ends_with("round=4 released"));
        assert!(cli("fl-release 4").ends_with("round=4 not released: nothing held"));
        assert_eq!(h.await.unwrap(), Some(HoldEnd::Released));
    }

    #[tokio::test]
    async fn a_mode_switch_ends_the_hold() {
        let on = Arc::new(AtomicBool::new(true));
        let o = on.clone();
        let h = tokio::spawn(async move {
            let gate = HoldGate::new();
            hold_with(&gate, &config("hold_submit_round: 4\n"), 4, || {
                o.load(Ordering::SeqCst)
            })
            .await
        });
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(!h.is_finished());
        on.store(false, Ordering::SeqCst);
        assert_eq!(h.await.unwrap(), Some(HoldEnd::ModeOff));
    }

    /// Without the demo the word is left to the UE's own command parser.
    #[test]
    fn the_word_is_answered_only_while_the_demo_is_active() {
        let gate = HoldGate::new();
        assert_eq!(route_cli("fl-release 4"), None);
        assert_eq!(route_cli_with(false, &gate, "fl-release 4"), None);
        for other in ["fl-status", "status", ""] {
            assert_eq!(route_cli_with(true, &gate, other), None);
        }
    }
}
