//! Demo D443B (nextgsim#472): the EEC's Act 2. **Non-normative.**
//!
//! When demo D443B is active (it needs D443A active too) and the UE's
//! `eec:` block has a `notify:` block, the SHE client task installs one
//! [`Session`] per process. D443A's `she-offload job` then runs each job
//! through it ([`nextgsim_she::d443b::session`]):
//!
//! - `lifecycle`, `lifecycle-sub`: the first job subscribes to EAS
//!   availability changes (with the receiver open) and selects once, keeping
//!   the EEC registration; jobs then go to the cached EAS, and the
//!   notifications move it. If the subscription cannot be made, the job
//!   takes D443A's path, with one WARN.
//! - `control`: D443A's per-job path; a switch to it (`nr-cli <ue> demo
//!   d443b-eas-lifecycle set mode=control`) closes the receiver and deletes
//!   the subscription.
//! - `nr-cli <ue> she-lifecycle status|metrics`: the session's state and
//!   counters (Prometheus text).
//!
//! With the demo off (no block, a kill switch off, or a build without the
//! feature) no session exists: jobs are D443A's and `she-lifecycle` is an
//! unknown command as before.

use std::sync::{Arc, Mutex};

use nextgsim_common::config::EecClientConfig;
use nextgsim_demo::demo_log;
use nextgsim_she::d443b::session::{self, Session};
use nextgsim_she::d443b::KEY;

static SESSION: Mutex<Option<Arc<Session>>> = Mutex::new(None);

/// Serialises the tests that touch [`SESSION`].
#[cfg(test)]
pub(crate) static TEST_LOCK: Mutex<()> = Mutex::new(());

/// Install the session if demo D443B is active and `config` has a
/// `notify:` block. A UE without the demo is unchanged.
pub fn start(config: Option<&EecClientConfig>) {
    let _ = install(nextgsim_demo::active_mode(KEY).is_some(), config);
}

/// The installed session, if any.
pub fn session() -> Option<Arc<Session>> {
    SESSION.lock().ok().and_then(|s| s.clone())
}

/// [`start`] with the demo state given: whether a session was installed.
fn install(active: bool, config: Option<&EecClientConfig>) -> bool {
    if !active {
        return false;
    }
    let Some(config) = config else {
        demo_log!(
            warn,
            KEY,
            "demo enabled but the UE config has no eec block: no Act 2 session"
        );
        return false;
    };
    let Some(notify) = config.notify.clone() else {
        demo_log!(
            warn,
            KEY,
            "demo enabled but eec has no notify block: no subscription, jobs as D443A's"
        );
        return false;
    };
    if let Err(e) = session::validate(&notify) {
        demo_log!(error, KEY, "eec.notify refused: {e}; no Act 2 session");
        return false;
    }
    let Ok(mut slot) = SESSION.lock() else {
        return false;
    };
    if slot.is_some() {
        return false; // another UE instance of this process runs it
    }
    demo_log!(
        info,
        KEY,
        "EEC {} Act 2: receiver {} (advertised {}), sources {:?}, liveness {} s",
        config.eec_id,
        notify.listen,
        notify.advertise.as_deref().unwrap_or("as bound"),
        notify.ees_sources,
        notify.liveness_s
    );
    let mode: session::ModeFn = Arc::new(|| nextgsim_demo::active_mode(KEY));
    *slot = Some(Arc::new(Session::new(config.clone(), notify, mode)));
    true
}

/// Answer `she-lifecycle ...` when the demo is active; `None` otherwise
/// (and for any other command), so the UE parses it as before.
pub fn route_cli(command: &str) -> Option<String> {
    route_cli_with(nextgsim_demo::active_mode(KEY).is_some(), command)
}

fn route_cli_with(active: bool, command: &str) -> Option<String> {
    let mut words = command.split_whitespace();
    if !words.next()?.eq_ignore_ascii_case("she-lifecycle") || !active {
        return None;
    }
    let p = nextgsim_demo::prefix(KEY);
    let args: Vec<String> = words.map(str::to_ascii_lowercase).collect();
    let Some(s) = session() else {
        return Some(format!(
            "{p} no Act 2 session in this UE (needs demo {KEY} and d443a-edge-budget enabled, \
             she_enabled and an eec block with notify)"
        ));
    };
    Some(
        match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
            ["status"] => format!(
                "{p} mode={} {}",
                nextgsim_demo::active_mode(KEY).as_deref().unwrap_or("-"),
                s.status()
            ),
            ["metrics"] => s.metrics(),
            _ => format!("{p} usage: she-lifecycle status | she-lifecycle metrics"),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(notify: bool) -> EecClientConfig {
        let n = if notify {
            "notify: {listen: \"127.0.0.1:0\", ees_sources: [\"127.0.0.1\"]}\n"
        } else {
            ""
        };
        serde_yaml::from_str(&format!(
            "ees: \"http://127.0.0.1:9\"\neec_id: eec-472\neass: [eas-local]\n{n}"
        ))
        .unwrap()
    }

    fn reset() -> std::sync::MutexGuard<'static, ()> {
        let g = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *SESSION
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        g
    }

    /// Demo off: no session, `she-lifecycle` is not this module's, and the
    /// production gates read the process's (absent) demo state.
    #[test]
    fn with_the_demo_off_there_is_no_session_472() {
        let _g = reset();
        assert!(!install(false, Some(&cfg(true))));
        start(Some(&cfg(true)));
        assert!(session().is_none());
        assert_eq!(route_cli_with(false, "she-lifecycle status"), None);
        assert_eq!(route_cli("she-lifecycle status"), None);
        assert_eq!(route_cli_with(true, "she-offload status"), None);
        assert_eq!(route_cli_with(true, "status"), None);
    }

    /// Demo on without a (usable) notify block: no session, and the command
    /// says why. With one: one session per process, and status/metrics.
    #[test]
    fn with_the_demo_on_a_notify_block_installs_one_session_472() {
        let _g = reset();
        assert!(!install(true, None));
        assert!(!install(true, Some(&cfg(false))));
        let mut bad = cfg(true);
        bad.notify.as_mut().unwrap().ees_sources.clear();
        assert!(!install(true, Some(&bad)));
        let out = route_cli_with(true, "she-lifecycle status").unwrap();
        assert!(
            out.starts_with("[demo:d443b-eas-lifecycle] no Act 2 session"),
            "{out}"
        );
        assert!(install(true, Some(&cfg(true))));
        assert!(!install(true, Some(&cfg(true))), "one per process");
        let st = route_cli_with(true, "she-lifecycle STATUS").unwrap();
        assert!(
            st.starts_with(
                "[demo:d443b-eas-lifecycle] mode=- subscription=- state=none \
                            receiver=closed current=-"
            ),
            "{st}"
        );
        let m = route_cli_with(true, "she-lifecycle metrics").unwrap();
        assert!(m.contains("nextgsim_d443b_subscription_up 0\n"), "{m}");
        let u = route_cli_with(true, "she-lifecycle frob").unwrap();
        assert!(u.contains("usage: she-lifecycle"), "{u}");
        *SESSION.lock().unwrap() = None;
    }
}
