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
//! - `nr-cli <ue> she-lifecycle act1 [trig=on|off] [supp-feat=<hex>]`:
//!   Act 1, with the `eec.act1` block: an EAS discovery that lets the EES
//!   instantiate `eec.act1.eas_id` (by request; by a subscription in
//!   `lifecycle-sub`; without `easIntTrigSup` in `control`), then one D443A
//!   job on the EAS discovered ([`nextgsim_she::d443b::act1`]). It holds
//!   D443A's jobs flag while it runs.
//! - `nr-cli <ue> she-lifecycle status|metrics`: the session's state and
//!   counters (Prometheus text).
//!
//! With the demo off (no block, a kill switch off, or a build without the
//! feature) no session exists: jobs are D443A's and `she-lifecycle` is an
//! unknown command as before.

use std::sync::{Arc, Mutex};

use nextgsim_common::config::EecClientConfig;
use nextgsim_demo::demo_log;
use nextgsim_she::d443b::act1::{self, Ask, Reason};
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
    let mut config = config.clone();
    if let Some(a) = &config.act1 {
        match act1::validate(a) {
            Ok(()) => demo_log!(
                info,
                KEY,
                "EEC {} Act 1: ac={} eas={} reqComp={} wait_ms={} bodies={}",
                config.eec_id,
                a.ac_id,
                a.eas_id,
                a.req_comp,
                a.wait_ms,
                a.bodies_dir
                    .as_deref()
                    .map_or_else(|| "-".to_string(), |d| d.display().to_string())
            ),
            Err(e) => {
                demo_log!(error, KEY, "eec.act1 refused: {e}; no Act 1");
                config.act1 = None;
            }
        }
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
    *slot = Some(Arc::new(Session::new(config, notify, mode)));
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
            ["act1", ref rest @ ..] => start_act1(&s, rest),
            _ => format!(
                "{p} usage: she-lifecycle status | she-lifecycle metrics | {}",
                act1::USAGE
            ),
        },
    )
}

/// `she-lifecycle act1 ...`: check, take D443A's jobs flag and the Act 1
/// slot, and run Act 1 in a task; the answer says which `req=` it is.
fn start_act1(s: &Arc<Session>, args: &[&str]) -> String {
    let p = nextgsim_demo::prefix(KEY);
    let Some(a) = s.act1_config().cloned() else {
        return format!("{p} no eec.act1 block: no Act 1");
    };
    let mode = nextgsim_demo::active_mode(KEY).unwrap_or_default();
    let ask = match act1::ask(&mode, args) {
        Ok(ask) => ask,
        Err(e) => return format!("{p} {e}"),
    };
    let ex = match super::d443a::begin_exclusive() {
        Ok(ex) => ex,
        Err(e) => return format!("{p} {e}"),
    };
    let r = match s.begin_act1() {
        Ok(r) => r,
        Err(r) => return format!("{p} act1 req={r} is running"),
    };
    tokio::spawn(run_act1(s.clone(), ex, a, ask, r));
    format!("{p} act1 req={r} started (mode={mode})")
}

/// Act 1 run `r`, then its job on the EAS discovered (none when nothing
/// was).
async fn run_act1(
    s: Arc<Session>,
    ex: super::d443a::Exclusive,
    a: nextgsim_common::config::EecAct1Config,
    ask: Ask,
    r: u32,
) {
    let sbi = match ex.sbi().await {
        Ok(sbi) => sbi,
        Err(e) => {
            demo_log!(warn, KEY, "SHE: discovery req={r}: no EEC client ({e})");
            s.act1_failed(&a, &ask, r, Reason::Error);
            return;
        }
    };
    let answer = s.discover(&sbi, &a, &ask, r).await;
    if let Some(to) = answer.target() {
        let job = ex.next_job();
        let outcome = act1::run_job(ex.config(), &a, to, job).await;
        // The JOB line's mode is D443A's, as every job's.
        let mode =
            nextgsim_demo::active_mode(nextgsim_she::d443a::KEY).unwrap_or_else(|| "-".into());
        ex.record(job, &outcome, &mode);
    }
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
        assert!(u.contains(act1::USAGE), "{u}");
        *SESSION.lock().unwrap() = None;
    }

    fn with_act1(wait_ms: u64) -> EecClientConfig {
        let mut c = cfg(true);
        c.act1 = Some(
            serde_yaml::from_str(&format!(
                "ac_id: ac-ar\neas_id: eas-ar\nwait_ms: {wait_ms}\n"
            ))
            .unwrap(),
        );
        c
    }

    /// `she-lifecycle act1`: needs the `act1` block (an invalid one is
    /// dropped at install, the session kept), parses its overrides, and
    /// needs D443A's client.
    #[test]
    fn act1_needs_its_block_and_the_eec_client_472() {
        let _a = super::super::d443a::TEST_LOCK.blocking_lock();
        let _g = reset();
        super::super::d443a::set_client_for_test(None);
        assert!(install(true, Some(&cfg(true))));
        let out = route_cli_with(true, "she-lifecycle act1").unwrap();
        assert!(out.ends_with(" no eec.act1 block: no Act 1"), "{out}");
        *SESSION.lock().unwrap() = None;
        assert!(install(true, Some(&with_act1(999))), "Act 2 still runs");
        let out = route_cli_with(true, "she-lifecycle act1").unwrap();
        assert!(out.ends_with(" no eec.act1 block: no Act 1"), "{out}");
        *SESSION.lock().unwrap() = None;
        assert!(install(true, Some(&with_act1(1_000))));
        let bad = route_cli_with(true, "she-lifecycle act1 trig=maybe").unwrap();
        assert!(bad.contains(act1::USAGE), "{bad}");
        let out = route_cli_with(true, "she-lifecycle act1").unwrap();
        assert!(out.ends_with(" no EEC client in this UE"), "{out}");
        *SESSION.lock().unwrap() = None;
    }

    /// Act 1 holds D443A's jobs flag while it runs (no `she-offload job`,
    /// no second Act 1), releases it after, and runs no job when nothing
    /// was discovered (here: an EES that does not answer), so the job
    /// counter is untouched.
    #[test]
    fn act1_holds_the_jobs_flag_and_runs_no_job_without_an_eas_472() {
        let _a = super::super::d443a::TEST_LOCK.blocking_lock();
        let _g = reset();
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(holds_the_jobs_flag());
    }

    async fn holds_the_jobs_flag() {
        let c = with_act1(1_000);
        assert!(install(true, Some(&c)));
        assert!(super::super::d443a::set_client_for_test(Some(&c)));
        let out = route_cli_with(true, "she-lifecycle act1").unwrap();
        assert!(out.contains(" act1 req=1 started (mode="), "{out}");
        let s = session().unwrap();
        let again = route_cli_with(true, "she-lifecycle act1").unwrap();
        assert!(
            again.ends_with(" jobs are running; try again when they finish"),
            "{again}"
        );
        assert!(super::super::d443a::begin_exclusive().is_err());
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
        while !s.status().contains(" act1=idle ") {
            assert!(tokio::time::Instant::now() < deadline, "{}", s.status());
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(s.status().ends_with(" last_act1=error"), "{}", s.status());
        let ex = super::super::d443a::begin_exclusive().expect("released");
        assert_eq!(ex.next_job(), 1, "no job number was taken");
        drop(ex);
        let out = route_cli_with(true, "she-lifecycle act1").unwrap();
        assert!(out.contains(" act1 req=2 started"), "{out}");
        while !s.status().contains(" act1=idle ") {
            assert!(tokio::time::Instant::now() < deadline, "{}", s.status());
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        *SESSION.lock().unwrap() = None;
        super::super::d443a::set_client_for_test(None);
    }
}
