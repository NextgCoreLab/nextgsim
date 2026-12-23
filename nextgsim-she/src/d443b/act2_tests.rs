//! nextgsim#472 P3a (demo d443b-eas-lifecycle): the UE's Act 2 against a
//! stub eesd over h2c and real loopback sockets.
//!
//! Two EASes share the job port on two addresses: eas-regional on
//! 127.0.0.1, eas-local-2 on ::1, so each job's EAS is known from which
//! listener counted it.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use nextgsim_common::config::EecClientConfig;
use nextgsim_sbi_client::SbiClient;
use serde_json::{json, Value};

use super::notify::{self, Event, Status};
use super::session::{Session, CONTROL};
use super::state::{Action, Lifecycle};
use crate::d443a::eel::Selected;
use crate::d443a::stub_ees::{deliver, EecReply, Seen, StubEes};
use crate::d443a::{eec, ees_client, job, EECREG_PATH};

const REGIONAL: &str = "eas-regional";
const LOCAL2: &str = "eas-local-2";

// ---- the wire --------------------------------------------------------------

fn cfg(ees: &str, token_file: Option<&std::path::Path>) -> EecClientConfig {
    let tf = token_file.map_or_else(String::new, |p| {
        format!(", token_file: \"{}\"", p.display())
    });
    serde_yaml::from_str(&format!(
        "ees: \"{ees}\"\neec_id: eec-472\neass: [{REGIONAL}, {LOCAL2}]\ndeadline_ms: 1000\n\
         notify: {{listen: \"127.0.0.1:0\", ees_sources: [\"127.0.0.1\"]{tf}}}\n"
    ))
    .unwrap()
}

/// TS 24.558 `EASDiscoverySubscription`: `eecId`, `easEventType`
/// `EAS_AVAILABILITY_CHANGE`, `easDiscoveryFilter.acChars[].acProf.acId`
/// (the `ACCharacteristics` shape eesd requires since nextgcore#2417), and
/// `notificationDestination`; `ueId` only when configured. The `notify:`
/// block defaults (`liveness_s` 10) and refuses unknown keys.
#[test]
fn the_subscription_body_is_the_ts24558_shape_472() {
    let mut c = cfg("http://172.23.0.31:7777", None);
    assert_eq!(c.notify.as_ref().unwrap().liveness_s, 10);
    assert_eq!(
        notify::subscription_body(&c, "http://10.0.0.5:9472/d443b/notify/t"),
        json!({
            "eecId": "eec-472",
            "easEventType": "EAS_AVAILABILITY_CHANGE",
            "easDiscoveryFilter": {"acChars": [{"acProf": {"acId": "ac-d443a"}}]},
            "notificationDestination": "http://10.0.0.5:9472/d443b/notify/t",
        })
    );
    c.ue_id = Some("msisdn-1".into());
    assert_eq!(notify::subscription_body(&c, "d")["ueId"], "msisdn-1");
    assert!(serde_yaml::from_str::<EecClientConfig>(
        "ees: \"http://x:1\"\neec_id: e\neass: [a]\nnotify: {listen: \"127.0.0.1:1\", \
         ees_sources: [x], bogus: 1}\n"
    )
    .is_err());
    // A D443A config (no notify block) serialises as before.
    let plain: EecClientConfig =
        serde_yaml::from_str("ees: \"http://x:1\"\neec_id: e\neass: [a]\n").unwrap();
    assert!(!serde_json::to_string(&plain).unwrap().contains("notify"));
}

#[test]
fn the_notify_block_is_validated_472() {
    let good = cfg("http://x:1", None).notify.unwrap();
    assert!(super::session::validate(&good).is_ok());
    for bad in [
        nextgsim_common::config::EecNotifyConfig {
            ees_sources: vec![],
            ..good.clone()
        },
        nextgsim_common::config::EecNotifyConfig {
            ees_sources: vec![" ".into()],
            ..good.clone()
        },
        nextgsim_common::config::EecNotifyConfig {
            advertise: Some("ue/x:1".into()),
            ..good.clone()
        },
        nextgsim_common::config::EecNotifyConfig {
            liveness_s: 0,
            ..good.clone()
        },
    ] {
        assert!(super::session::validate(&bad).is_err(), "{bad:?}");
    }
}

fn notification(sub_id: &str, eas: Value) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "subId": sub_id,
        "eventType": "EAS_AVAILABILITY_CHANGE",
        "discoveredEas": [{"eas": eas}],
    }))
    .unwrap()
}

fn local2_prof(status: Option<&str>) -> Value {
    let mut p = json!({
        "easId": LOCAL2,
        "endPt": {"ipv6Addrs": ["::1"]},
        "svcKpi": {"maxRespTime": 8, "avlComp": 100},
        "acIds": ["ac-d443a"],
    });
    if let Some(s) = status {
        p["statusVal"] = json!(s);
    }
    p
}

/// TS 24.558 `EasDiscoveryNotification` as eesd sends it: the profile as
/// registered (no `statusVal`: ENABLED, flagged as the interpretation) or
/// `DISABLED`. The estimate is `maxRespTime + ceil(reqComp / avlComp)`:
/// eas-local-2 is 8 + 1 = 9. Other shapes are refused.
#[test]
fn notifications_parse_with_the_estimate_and_bad_ones_are_refused_472() {
    let n = notify::parse_notification(&notification("s1", local2_prof(None)), 100).unwrap();
    assert_eq!(n.sub_id, "s1");
    assert_eq!(
        n.events,
        vec![Event {
            eas_id: LOCAL2.into(),
            status: Status::Enabled,
            status_absent: true,
            ip: Some(IpAddr::V6(Ipv6Addr::LOCALHOST)),
            estimate_ms: Some(9),
        }]
    );
    let n = notify::parse_notification(&notification("s1", local2_prof(Some("DISABLED"))), 100)
        .unwrap();
    assert_eq!(
        (&n.events[0].status, n.events[0].status_absent),
        (&Status::Disabled, false)
    );
    let n =
        notify::parse_notification(&notification("s1", local2_prof(Some("ENABLED"))), 100).unwrap();
    assert!(!n.events[0].status_absent);
    // A string KPI (TS 24.558 carries some as strings), and no estimate
    // without avlComp.
    let mut p = local2_prof(None);
    p["svcKpi"] = json!({"maxRespTime": "8", "avlComp": "50"});
    let n = notify::parse_notification(&notification("s1", p), 100).unwrap();
    assert_eq!(n.events[0].estimate_ms, Some(10));
    let mut p = local2_prof(None);
    p["svcKpi"] = json!({"maxRespTime": 8});
    let n = notify::parse_notification(&notification("s1", p), 100).unwrap();
    assert_eq!(n.events[0].estimate_ms, None);
    for (bad, why) in [
        (b"not json".to_vec(), "not JSON"),
        (
            serde_json::to_vec(&json!({"eventType": "EAS_AVAILABILITY_CHANGE",
                "discoveredEas": [{"eas": local2_prof(None)}]}))
            .unwrap(),
            "no subId",
        ),
        (
            serde_json::to_vec(
                &json!({"subId": "s1", "eventType": "EAS_DYNAMIC_INFO_CHANGE",
                "discoveredEas": [{"eas": local2_prof(None)}]}),
            )
            .unwrap(),
            "not subscribed",
        ),
        (
            serde_json::to_vec(
                &json!({"subId": "s1", "eventType": "EAS_AVAILABILITY_CHANGE",
                "discoveredEas": []}),
            )
            .unwrap(),
            "no discoveredEas",
        ),
    ] {
        let e = notify::parse_notification(&bad, 100).unwrap_err();
        assert!(e.contains(why), "{e}");
    }
}

/// The receiver's line, with wire values escaped so a sender cannot split
/// or forge a line.
#[test]
fn the_notify_line_names_sub_seq_eas_and_status_472() {
    let ev = Event {
        eas_id: LOCAL2.into(),
        status: Status::Enabled,
        status_absent: true,
        ip: None,
        estimate_ms: None,
    };
    assert_eq!(
        notify::notify_line("4f2a", "seq=7", &ev),
        "SHE: discovery notify subId=4f2a seq=7 eas=eas-local-2 status=ENABLED"
    );
    let ev = Event {
        eas_id: "x\nSHE: switch".into(),
        status: Status::Other("ODD VAL".into()),
        ..ev
    };
    assert_eq!(
        notify::notify_line("s", "seq=-", &ev),
        "SHE: discovery notify subId=s seq=- eas=\"x\\nSHE: switch\" status=\"ODD VAL\""
    );
}

// ---- the re-rank -----------------------------------------------------------

fn selected(eas_id: &str, ms: u32) -> Selected {
    Selected {
        eas_id: eas_id.into(),
        ip: Some(IpAddr::V4(Ipv4Addr::LOCALHOST)),
        achievable_latency_ms: Some(ms),
        budget_src: Some("upf-n3+upf-n6".into()),
    }
}

fn enabled(eas_id: &str, est: Option<u32>) -> Event {
    Event {
        eas_id: eas_id.into(),
        status: Status::Enabled,
        status_absent: false,
        ip: Some(IpAddr::V6(Ipv6Addr::LOCALHOST)),
        estimate_ms: est,
    }
}

/// eas-local-2 (9) against eas-regional (13): a 4 ms margin, one switch; a
/// repeat switches nothing. A tie or no estimate keeps the current EAS.
#[test]
fn the_rerank_switches_once_on_a_strictly_better_eas_472() {
    let mut l = Lifecycle::default();
    assert_eq!(l.on_selected(&selected(REGIONAL, 13)), None);
    assert_eq!(l.on_event(&enabled("eas-tie", Some(13))), Action::None);
    assert_eq!(l.on_event(&enabled("eas-blind", None)), Action::None);
    assert_eq!(l.current().unwrap().eas_id, REGIONAL);
    assert_eq!(
        l.on_event(&enabled(LOCAL2, Some(9))),
        Action::Switch {
            from: REGIONAL.into(),
            to: LOCAL2.into()
        }
    );
    let cur = l.current().unwrap();
    assert_eq!(
        (cur.eas_id.as_str(), cur.latency_ms, cur.src.as_deref()),
        (LOCAL2, Some(9), Some("notify"))
    );
    assert_eq!(l.on_event(&enabled(LOCAL2, Some(9))), Action::None);
    // The current EAS notified with a better estimate than its own: no
    // switch to itself.
    let mut l2 = Lifecycle::default();
    l2.on_selected(&selected(REGIONAL, 13));
    assert_eq!(l2.on_event(&enabled(REGIONAL, Some(5))), Action::None);
    assert_eq!(l2.current().unwrap().latency_ms, Some(13));
    // Nothing selected yet: a notification is only remembered.
    let mut l = Lifecycle::default();
    assert_eq!(l.on_event(&enabled(LOCAL2, Some(9))), Action::None);
    assert!(l.current().is_none());
    // ... and a later selection is re-ranked against it.
    assert_eq!(
        l.on_selected(&selected(REGIONAL, 13)),
        Some((REGIONAL.into(), LOCAL2.into()))
    );
    assert_eq!(l.current().unwrap().eas_id, LOCAL2);
}

/// DISABLED for the current EAS asks for a re-selection; for another one it
/// only forgets it, so a later selection is not re-ranked to it.
#[test]
fn disabled_reselects_only_for_the_current_eas_472() {
    let mut l = Lifecycle::default();
    l.on_selected(&selected(REGIONAL, 13));
    l.on_event(&enabled(LOCAL2, Some(9)));
    let mut gone = enabled(LOCAL2, None);
    gone.status = Status::Disabled;
    assert_eq!(
        l.on_event(&gone),
        Action::Reselect {
            from: LOCAL2.into()
        }
    );
    assert_eq!(l.on_selected(&selected(REGIONAL, 13)), None);
    assert_eq!(l.current().unwrap().eas_id, REGIONAL);
    let mut other = enabled("eas-cloud", None);
    other.status = Status::Disabled;
    assert_eq!(l.on_event(&other), Action::None);
    let mut odd = enabled(REGIONAL, None);
    odd.status = Status::Other("STARTING".into());
    assert_eq!(l.on_event(&odd), Action::None);
}

/// An EAS that left jobs unanswered is no candidate for the re-selection that
/// follows, though its estimate beats the EES's choice; notified again, it is.
#[test]
fn an_unanswering_eas_is_no_candidate_until_notified_again_472() {
    let mut l = Lifecycle::default();
    l.on_selected(&selected(REGIONAL, 13));
    l.on_event(&enabled(LOCAL2, Some(9)));
    l.on_unanswered(LOCAL2);
    assert_eq!(l.on_selected(&selected("eas-local", 11)), None);
    assert_eq!(l.current().unwrap().eas_id, "eas-local");
    assert_eq!(
        l.on_event(&enabled(LOCAL2, Some(9))),
        Action::Switch {
            from: "eas-local".into(),
            to: LOCAL2.into()
        }
    );
}

// ---- the session -----------------------------------------------------------

/// A UDP job port free on both 127.0.0.1 and ::1, with eas-regional's
/// listener on the first and eas-local-2's on the second.
async fn two_eases() -> (u16, Arc<job::JobStats>, Arc<job::JobStats>) {
    for _ in 0..50 {
        let v4 = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let port = v4.local_addr().unwrap().port();
        let Ok(v6) = tokio::net::UdpSocket::bind(("::1", port)).await else {
            continue;
        };
        let serve = |sock, id: &str| {
            let stats = Arc::new(job::JobStats::default());
            tokio::spawn(job::serve(
                sock,
                id.to_string(),
                Arc::new(AtomicU32::new(100)),
                stats.clone(),
            ));
            stats
        };
        return (port, serve(v4, REGIONAL), serve(v6, LOCAL2));
    }
    panic!("no UDP port free on both 127.0.0.1 and ::1");
}

fn regional_prof() -> Value {
    json!({
        "easId": REGIONAL,
        "endPt": {"ipv4Addrs": ["127.0.0.1"]},
        "svcKpi": {"maxRespTime": 13, "avlComp": 100},
        "acIds": ["ac-d443a"],
    })
}

struct Rig {
    ees: StubEes,
    cfg: EecClientConfig,
    session: Arc<Session>,
    client: Arc<SbiClient>,
    mode: Arc<Mutex<Option<String>>>,
    regional: Arc<job::JobStats>,
    local2: Arc<job::JobStats>,
    token_file: std::path::PathBuf,
}

impl Rig {
    async fn new(tag: &str) -> Self {
        Self::with(tag, |_| {}).await
    }

    async fn with(tag: &str, f: impl FnOnce(&mut EecClientConfig)) -> Self {
        let ees = StubEes::start().await;
        let (port, regional, local2) = two_eases().await;
        ees.put_eas(regional_prof());
        ees.set_reply(EecReply::Select(vec![(REGIONAL.into(), 13)]));
        let token_file =
            std::env::temp_dir().join(format!("d443b-token-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_file(&token_file);
        let mut cfg = cfg(&ees.api_root, Some(&token_file));
        cfg.job_port = port;
        f(&mut cfg);
        let mode = Arc::new(Mutex::new(Some("lifecycle".to_string())));
        let m = mode.clone();
        let session = Arc::new(
            Session::new(
                cfg.clone(),
                cfg.notify.clone().unwrap(),
                Arc::new(move || m.lock().unwrap().clone()),
            )
            .with_periods(Duration::from_millis(50), Duration::from_secs(3600)),
        );
        let client = Arc::new(
            ees_client(None, None, Duration::from_secs(2))
                .await
                .unwrap(),
        );
        Self {
            ees,
            cfg,
            session,
            client,
            mode,
            regional,
            local2,
            token_file,
        }
    }

    fn set_mode(&self, m: Option<&str>) {
        *self.mode.lock().unwrap() = m.map(str::to_string);
    }

    async fn job(&self, n: u32) -> eec::Outcome {
        self.session.job(&self.client, n).await
    }

    async fn notify(&self, seq: u64, eas: Value) -> Option<u16> {
        let dest = self.session.destination().expect("receiver open");
        let sub = self.session.sub_id().unwrap();
        deliver(&dest, Some(seq), &notification(&sub, eas)).await
    }

    async fn until(&self, what: &str, f: impl Fn(&Session) -> bool) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while !f(&self.session) {
            assert!(
                tokio::time::Instant::now() < deadline,
                "{what}: {}",
                self.session.status()
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    fn current(&self) -> Option<String> {
        self.session.current().map(|c| c.eas_id)
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.token_file);
    }
}

fn paths(seen: &[Seen]) -> Vec<String> {
    seen.iter()
        .map(|s| format!("{} {}", s.method, s.path))
        .collect()
}

/// Act 2 end to end: the first job subscribes, **then** registers and keeps
/// the registration, and runs on eas-regional. eas-local-2's ENABLED is
/// counted (logged) before its 204, switches the next job to it, and a
/// repeat switches nothing. The token is in a 0600 file and only there.
#[tokio::test]
async fn act2_subscribes_keeps_the_selection_and_switches_on_notify_472() {
    let r = Rig::new("act2").await;
    let out = r.job(1).await;
    assert!(
        matches!(&out, eec::Outcome::Offloaded { eas_id, predicted_ms: Some(13), .. } if eas_id == REGIONAL),
        "{out:?}"
    );
    assert_eq!(r.regional.executed.load(Ordering::Relaxed), 1);
    let seen = paths(&r.ees.seen());
    assert_eq!(
        seen,
        vec![
            "POST /eees-easdiscovery/v1/subscriptions".to_string(),
            format!("POST {EECREG_PATH}"),
        ],
        "subscribe first, then register and keep it"
    );
    assert_eq!(r.ees.eec_count(), 1, "the registration is kept");
    let subs = r.ees.subs();
    assert_eq!(subs.len(), 1);
    let (sub_id, stored) = subs.into_iter().next().unwrap();
    assert_eq!(r.session.sub_id().as_deref(), Some(sub_id.as_str()));
    let dest = r.session.destination().unwrap();
    let bound = r.session.bound().unwrap();
    assert!(
        dest.starts_with(&format!("http://{bound}/d443b/notify/")),
        "{dest}"
    );
    let mut want = notify::subscription_body(&r.cfg, &dest);
    want["subscriptionId"] = json!(sub_id);
    assert_eq!(stored, want);
    // The token: the last path segment, in the 0600 file, nowhere else.
    let token = dest.rsplit('/').next().unwrap();
    assert_eq!(token.len(), 32);
    assert_eq!(
        std::fs::read_to_string(&r.token_file).unwrap(),
        format!("{token}\n")
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&r.token_file)
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600);
    }
    assert!(!r.session.status().contains(token));
    assert!(!r.session.metrics().contains(token));
    assert!(!format!("{:?}", r.session).contains(token));

    assert_eq!(r.notify(7, local2_prof(None)).await, Some(204));
    // Counted (and logged) before the 204.
    assert!(
        r.session.status().contains(" enabled=1 "),
        "{}",
        r.session.status()
    );
    r.until("switch to eas-local-2", |s| {
        s.current().is_some_and(|c| c.eas_id == LOCAL2)
    })
    .await;
    assert_eq!(r.notify(7, local2_prof(None)).await, Some(204), "a retry");
    assert_eq!(r.notify(8, local2_prof(Some("ENABLED"))).await, Some(204));
    r.until("all three counted", |s| s.status().contains(" enabled=3 "))
        .await;
    let out = r.job(2).await;
    assert!(
        matches!(&out, eec::Outcome::Offloaded { eas_id, predicted_ms: Some(9), budget_src: Some(src), .. }
            if eas_id == LOCAL2 && src == "notify"),
        "{out:?}"
    );
    assert_eq!(r.local2.executed.load(Ordering::Relaxed), 1);
    assert_eq!(r.regional.executed.load(Ordering::Relaxed), 1);
    let st = r.session.status();
    assert!(
        st.contains("current=eas-local-2 predicted=9 src=notify") && st.contains(" switches=1 "),
        "{st}"
    );
    assert_eq!(
        paths(&r.ees.seen()).len(),
        2,
        "jobs on the cached selection ask the EES nothing"
    );
    let m = r.session.metrics();
    assert!(
        m.contains("nextgsim_d443b_notifications_total{status=\"ENABLED\"} 3\n")
            && m.contains("nextgsim_d443b_switches_total 1\n")
            && m.contains("nextgsim_d443b_subscription_up 1\n")
            && m.contains("nextgsim_d443b_receiver_open 1\n"),
        "{m}"
    );
}

/// DISABLED for the current EAS re-selects by PUT on the kept registration;
/// when eesd lost it (a restart: 404 `SUBSCRIPTION_NOT_FOUND`), it is
/// re-POSTed. A liveness PUT on a lost subscription re-POSTs it too.
#[tokio::test]
async fn disabled_reselects_by_put_and_lost_resources_are_reposted_472() {
    let r = Rig::new("disabled").await;
    r.job(1).await;
    assert_eq!(r.notify(1, local2_prof(None)).await, Some(204));
    r.until("switch", |s| {
        s.current().is_some_and(|c| c.eas_id == LOCAL2)
    })
    .await;
    assert_eq!(r.notify(2, local2_prof(Some("DISABLED"))).await, Some(204));
    r.until("back to eas-regional", |s| {
        s.current().is_some_and(|c| c.eas_id == REGIONAL)
    })
    .await;
    let seen = paths(&r.ees.seen());
    let reg = seen
        .iter()
        .find(|p| p.starts_with(&format!("PUT {EECREG_PATH}/")))
        .expect("a PUT re-selection");
    assert_eq!(seen.iter().filter(|p| p.starts_with("POST ")).count(), 2);
    // The liveness PUT carries the subscription body again.
    r.session.refresh(&r.client).await;
    let put = r
        .ees
        .seen()
        .into_iter()
        .rfind(|s| s.method == "PUT" && s.path.contains("easdiscovery"))
        .unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&put.body).unwrap(),
        notify::subscription_body(&r.cfg, &r.session.destination().unwrap())
    );
    // An eesd restart: both resources are gone.
    let old_sub = r.session.sub_id().unwrap();
    r.ees.restart();
    r.ees.put_eas(regional_prof());
    // The current EAS's DISABLED (delivered before the restart's effects
    // reach the UE) re-selects: PUT 404, then a new registration.
    let mut gone = regional_prof();
    gone["statusVal"] = json!("DISABLED");
    assert_eq!(r.notify(3, gone).await, Some(204));
    r.until("re-registered", |_| r.ees.eec_count() == 1).await;
    r.until("selected again", |s| {
        s.current().is_some_and(|c| c.eas_id == REGIONAL)
    })
    .await;
    let seen = paths(&r.ees.seen());
    let n = seen.len();
    assert_eq!(
        &seen[n - 2],
        reg,
        "the kept registration's PUT, answered 404"
    );
    assert_eq!(seen[n - 1], format!("POST {EECREG_PATH}"));
    r.session.refresh(&r.client).await;
    let new_sub = r.session.sub_id().unwrap();
    assert_ne!(new_sub, old_sub);
    assert_eq!(r.ees.subs().len(), 1);
    assert!(r.session.status().contains(" resubscribes=1 "));
    // The notifications now carry the new subId; the old one is refused.
    assert_eq!(r.notify(4, local2_prof(None)).await, Some(204));
    let dest = r.session.destination().unwrap();
    assert_eq!(
        deliver(&dest, Some(5), &notification(&old_sub, local2_prof(None))).await,
        Some(400)
    );
}

/// A subscription that cannot be made: one WARN, and the job takes D443A's
/// path (select, delete) with no receiver left open; the next job tries
/// again and subscribes once eesd accepts.
#[tokio::test]
async fn a_failed_subscription_falls_back_to_the_d443a_path_472() {
    let r = Rig::new("fallback").await;
    r.ees.sub_reply(Some(500));
    let out = r.job(1).await;
    assert!(
        matches!(&out, eec::Outcome::Offloaded { eas_id, .. } if eas_id == REGIONAL),
        "{out:?}"
    );
    assert!(!r.session.is_open(), "no receiver without a subscription");
    assert!(!r.token_file.exists(), "nor its token");
    assert_eq!(r.ees.eec_count(), 0, "D443A deletes the registration");
    let seen = paths(&r.ees.seen());
    assert_eq!(seen[0], "POST /eees-easdiscovery/v1/subscriptions");
    assert_eq!(seen[1], format!("POST {EECREG_PATH}"));
    assert!(seen[2].starts_with(&format!("DELETE {EECREG_PATH}/")));
    r.job(2).await;
    assert!(r.session.status().contains(" fallbacks=2"));
    r.ees.sub_reply(None);
    r.job(3).await;
    assert!(r.session.sub_id().is_some() && r.session.is_open());
    assert_eq!(r.ees.eec_count(), 1);
}

/// `control` (or the demo off) closes the session: subscription and kept
/// registration deleted, token and its file gone, receiver closed; jobs
/// are D443A's. The watch does the same within a tick of a runtime switch.
#[tokio::test]
async fn control_closes_the_receiver_and_deletes_what_eesd_holds_472() {
    let r = Rig::new("control").await;
    r.job(1).await;
    let dest = r.session.destination().unwrap();
    let bound = r.session.bound().unwrap();
    r.set_mode(Some(CONTROL));
    let out = r.job(2).await;
    assert!(matches!(out, eec::Outcome::Offloaded { .. }), "{out:?}");
    assert!(!r.session.is_open() && r.session.sub_id().is_none());
    assert!(r.ees.subs().is_empty());
    assert_eq!(r.ees.eec_count(), 0);
    assert!(!r.token_file.exists());
    assert!(
        tokio::net::TcpStream::connect(bound).await.is_err(),
        "the receiver no longer listens"
    );
    assert_eq!(deliver(&dest, Some(1), b"{}").await, None);
    // Back to lifecycle, then a runtime switch to control: the watch closes.
    r.set_mode(Some("lifecycle"));
    r.job(3).await;
    assert!(r.session.is_open());
    r.set_mode(Some(CONTROL));
    r.until("closed by the watch", |s| {
        !s.is_open() && s.sub_id().is_none()
    })
    .await;
    r.until("subscription deleted", |_| r.ees.subs().is_empty())
        .await;
    // The demo switched off entirely: the same.
    r.set_mode(Some("lifecycle"));
    r.job(4).await;
    r.set_mode(None);
    r.until("closed, demo off", |s| !s.is_open()).await;
}

/// The receiver refuses what is not this subscription's: an unlisted source
/// (403), an unknown token (404), another event type or a malformed body
/// (400), an oversize body (413). None changes the selection.
#[tokio::test]
async fn hostile_notifications_are_refused_472() {
    let r = Rig::new("hostile").await;
    r.job(1).await;
    let dest = r.session.destination().unwrap();
    let sub = r.session.sub_id().unwrap();
    let base = dest.rsplit_once('/').unwrap().0;
    assert_eq!(
        deliver(
            &format!("{base}/{}", "0".repeat(32)),
            Some(1),
            &notification(&sub, local2_prof(None))
        )
        .await,
        Some(404)
    );
    let other = serde_json::to_vec(
        &json!({"subId": sub, "eventType": "EAS_DYNAMIC_INFO_CHANGE",
        "discoveredEas": [{"eas": local2_prof(None)}]}),
    )
    .unwrap();
    assert_eq!(deliver(&dest, Some(2), &other).await, Some(400));
    assert_eq!(deliver(&dest, Some(3), b"{").await, Some(400));
    let big = vec![b' '; notify::MAX_NOTIFY_BODY + 1];
    assert_eq!(deliver(&dest, Some(4), &big).await, Some(413));
    assert_eq!(r.current().as_deref(), Some(REGIONAL));
    assert!(r.session.status().contains(" notifications=0 "));

    // A receiver whose allow-list names another EES: 403.
    let ees = StubEes::start().await;
    ees.put_eas(regional_prof());
    ees.set_reply(EecReply::Select(vec![(REGIONAL.into(), 13)]));
    let mut c = cfg(&ees.api_root, None);
    c.job_port = r.cfg.job_port;
    let mut n = c.notify.clone().unwrap();
    n.ees_sources = vec!["192.0.2.1".into()];
    let s = Arc::new(Session::new(
        c,
        n,
        Arc::new(|| Some("lifecycle".to_string())),
    ));
    s.job(&r.client, 1).await;
    let sub = s.sub_id().unwrap();
    assert_eq!(
        deliver(
            &s.destination().unwrap(),
            Some(1),
            &notification(&sub, local2_prof(None))
        )
        .await,
        Some(403)
    );
    s.close(&r.client, "test").await;
}

/// A name in `ees_sources` (a headless Service) is resolved: `localhost`
/// lets the loopback EES deliver.
#[tokio::test]
async fn a_source_name_is_resolved_472() {
    let ees = StubEes::start().await;
    let (port, _, _) = two_eases().await;
    ees.put_eas(regional_prof());
    ees.set_reply(EecReply::Select(vec![(REGIONAL.into(), 13)]));
    let mut c = cfg(&ees.api_root, None);
    c.job_port = port;
    let mut n = c.notify.clone().unwrap();
    n.ees_sources = vec!["localhost".into()];
    let s = Arc::new(Session::new(
        c,
        n,
        Arc::new(|| Some("lifecycle".to_string())),
    ));
    let client = Arc::new(
        ees_client(None, None, Duration::from_secs(2))
            .await
            .unwrap(),
    );
    s.job(&client, 1).await;
    let sub = s.sub_id().unwrap();
    assert_eq!(
        deliver(
            &s.destination().unwrap(),
            Some(1),
            &notification(&sub, local2_prof(None))
        )
        .await,
        Some(204)
    );
    s.close(&client, "test").await;
}

/// **Demo off is D443A, byte for byte.** With the session in `control` or
/// with the demo off, a job sends exactly what main's `eec::offload` sends
/// (method, path, content type, body) and logs the same `JOB` line: the
/// golden values below are main's D443A job against this stub.
#[tokio::test]
async fn with_the_demo_off_a_job_is_main_s_d443a_job_472() {
    const GOLDEN_BODY: &str = "{\"acProfs\":[{\"acId\":\"ac-d443a\",\"eass\":[\
        {\"easId\":\"eas-regional\",\"minimumReqSvcKPIs\":{\"reqComp\":\"100\"}},\
        {\"easId\":\"eas-local-2\",\"minimumReqSvcKPIs\":{\"reqComp\":\"100\"}}]}],\
        \"easSelReqInd\":true,\"eecId\":\"eec-472\"}";
    let golden = |seen: &[Seen]| {
        let got: Vec<(String, String, Option<String>, String)> = seen
            .iter()
            .map(|s| {
                (
                    s.method.clone(),
                    s.path.clone(),
                    s.content_type.clone(),
                    String::from_utf8(s.body.clone()).unwrap(),
                )
            })
            .collect();
        assert_eq!(
            got,
            vec![
                (
                    "POST".to_string(),
                    EECREG_PATH.to_string(),
                    Some("application/json".to_string()),
                    GOLDEN_BODY.to_string()
                ),
                (
                    "DELETE".to_string(),
                    format!("{EECREG_PATH}/eec-reg-2"),
                    None,
                    String::new()
                ),
            ]
        );
    };
    let masked = |line: String| {
        let (a, b) = line.split_once(" rtt=").unwrap();
        format!("{a} rtt=R{}", &b[b.find(' ').unwrap()..])
    };
    let want_line =
        "JOB job=1 eas=eas-regional rtt=R predicted=13 src=upf-n3+upf-n6 deadline=1000 \
         mode=static result=ok";

    // main's path, called directly.
    let r = Rig::new("golden-main").await;
    let out = eec::offload(&r.client, &r.cfg, 1).await;
    golden(&r.ees.seen());
    assert_eq!(masked(out.line(1, 1000, "static")), want_line);
    drop(r);
    // The session with the demo off, and in control.
    for (tag, mode) in [("golden-off", None), ("golden-control", Some(CONTROL))] {
        let r = Rig::new(tag).await;
        r.set_mode(mode);
        let out = r.job(1).await;
        golden(&r.ees.seen());
        assert_eq!(masked(out.line(1, 1000, "static")), want_line, "{tag}");
        assert!(!r.session.is_open() && !r.token_file.exists(), "{tag}");
        let st = r.session.status();
        assert!(st.contains(" fallbacks=0 "), "{tag}: {st}");
    }
}

/// Two unanswered jobs in a row on the current EAS (a killed replica)
/// re-select it; one does not.
#[tokio::test]
async fn two_unanswered_jobs_reselect_472() {
    let r = Rig::with("misses", |c| {
        c.job_port = 9; // nothing serves it
        c.job_timeout_ms = 100;
    })
    .await;
    let puts = |r: &Rig| {
        paths(&r.ees.seen())
            .iter()
            .filter(|p| p.starts_with(&format!("PUT {EECREG_PATH}/")))
            .count()
    };
    let out = r.job(1).await;
    assert!(matches!(out, eec::Outcome::NoAnswer { .. }), "{out:?}");
    assert_eq!(puts(&r), 0, "one miss is not enough");
    r.job(2).await;
    assert_eq!(puts(&r), 1, "two misses re-select");
    r.job(3).await;
    assert_eq!(puts(&r), 1, "the count starts again");
    r.session.close(&r.client, "test").await;
}

/// A notified EAS that goes away without a DISABLED notification (the EES
/// never reported it, or the report was lost): two jobs go unanswered, then
/// jobs fall back to the EES's selection and stay there, although the gone
/// EAS's advertised estimate (9) beats it (13).
#[tokio::test]
async fn a_gone_eas_nobody_reported_is_left_after_two_misses_472() {
    let r = Rig::with("gone", |c| c.job_timeout_ms = 200).await;
    r.job(1).await;
    // eas-local-2, notified at an address where nothing answers.
    let mut gone = local2_prof(None);
    gone["endPt"] = json!({"ipv4Addrs": ["192.0.2.1"]});
    assert_eq!(r.notify(1, gone).await, Some(204));
    r.until("switched", |s| {
        s.current().is_some_and(|c| c.eas_id == LOCAL2)
    })
    .await;
    for n in [2, 3] {
        let out = r.job(n).await;
        assert!(
            matches!(&out, eec::Outcome::NoAnswer { eas_id, .. } if eas_id == LOCAL2),
            "{out:?}"
        );
    }
    for n in [4, 5, 6] {
        let out = r.job(n).await;
        assert!(
            matches!(&out, eec::Outcome::Offloaded { eas_id, .. } if eas_id == REGIONAL),
            "job {n}: {out:?}"
        );
    }
    let st = r.session.status();
    assert!(
        st.contains(" disabled=0 ") && st.contains(" reselects=1 "),
        "{st}"
    );
    r.session.close(&r.client, "test").await;
}
