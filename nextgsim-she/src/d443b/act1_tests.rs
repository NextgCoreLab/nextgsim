//! nextgsim#472 P3b (demo d443b-eas-lifecycle): the UE's Act 1 against a
//! stub eesd over h2c and real loopback sockets: the wire, the lines, the
//! body files, the subscription's token, and the label dispatch beside
//! Act 2.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU32;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use nextgsim_common::config::{EecAct1Config, EecClientConfig};
use nextgsim_sbi_client::{SbiClient, SbiError};
use serde_json::{json, Value};

use super::act1::{self, Answer, Ask, BodyError, Reason, Via};
use super::notify;
use super::session::{Session, CONTROL, LIFECYCLE_SUB};
use crate::d443a::eel::Selected;
use crate::d443a::stub_ees::{deliver, DiscReply, EecReply, Seen, StubEes};
use crate::d443a::{eec, ees_client, job};

const AR: &str = "eas-ar";
const REGIONAL: &str = "eas-regional";

fn act1_cfg(bodies: Option<&Path>, wait_ms: u64) -> EecAct1Config {
    EecAct1Config {
        ac_id: "ac-ar".into(),
        eas_id: AR.into(),
        req_comp: 100,
        wait_ms,
        bodies_dir: bodies.map(Path::to_path_buf),
    }
}

fn cfg(ees: &str, token_file: &Path, bodies: Option<&Path>, wait_ms: u64) -> EecClientConfig {
    let mut c: EecClientConfig = serde_yaml::from_str(&format!(
        "ees: \"{ees}\"\neec_id: eec-472\neass: [{REGIONAL}]\ndeadline_ms: 1000\n\
         notify: {{listen: \"127.0.0.1:0\", ees_sources: [\"127.0.0.1\"], token_file: \"{}\"}}\n",
        token_file.display()
    ))
    .unwrap();
    c.act1 = Some(act1_cfg(bodies, wait_ms));
    c
}

fn ask(via: Via) -> Ask {
    Ask {
        via,
        trig: true,
        supp_feat: "8".into(),
    }
}

/// eas-ar, with KPIs that would beat eas-regional in Act 2's re-rank
/// (1 + 1 < 13), so an Act 1 notification reaching it would switch.
fn ar_prof() -> Value {
    json!({"easId": AR, "endPt": {"ipv4Addrs": ["127.0.0.1"]}, "acIds": ["ac-ar"],
           "svcKpi": {"maxRespTime": 1, "avlComp": 100}})
}

fn infos(status: &str) -> Value {
    json!({ AR: {"easId": AR, "status": status} })
}

fn found_body() -> Value {
    json!({"discoveredEas": [{"eas": ar_prof()}], "easInstInfos": infos("INSTANTIATED"),
           "suppFeat": "8"})
}

fn act1_note(sub_id: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "subId": sub_id, "eventType": notify::EAS_AVAILABILITY_CHANGE,
        "discoveredEas": [{"eas": ar_prof()}], "easInstInfos": infos("INSTANTIATED"),
    }))
    .unwrap()
}

fn tmp(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("d443b-act1-{}-{tag}", std::process::id()))
}

// ---- the wire and the lines -------------------------------------------------

/// TS 24.558 `EasDiscoveryReq` and `EASDiscoverySubscription` as the plan
/// gives them: the AC naming the EAS with its `reqComp` (a string),
/// `suppFeat` `"8"` (EdgeApp_2), `easIntTrigSup: true`; in `control` (or
/// `trig=off`) the member is absent, not false; `ueId` when configured.
#[test]
fn the_act1_bodies_are_the_plan_s_472() {
    let mut c = cfg(
        "http://127.0.0.1:9",
        Path::new("/nonexistent"),
        None,
        15_000,
    );
    let a = c.act1.clone().unwrap();
    let filter = json!({"acChars": [{"acProf": {"acId": "ac-ar",
        "eass": [{"easId": AR, "minimumReqSvcKPIs": {"reqComp": "100"}}]}}]});
    let lifecycle = act1::ask("lifecycle", &[]).unwrap();
    assert_eq!(
        act1::request_body(&c, &a, &lifecycle),
        json!({"requestorId": {"eecId": "eec-472"}, "easDiscoveryFilter": filter, "suppFeat": "8",
               "easIntTrigSup": true})
    );
    let control = act1::ask(CONTROL, &[]).unwrap();
    assert_eq!(
        act1::request_body(&c, &a, &control),
        json!({"requestorId": {"eecId": "eec-472"}, "easDiscoveryFilter": filter, "suppFeat": "8"})
    );
    let off = act1::ask("lifecycle", &["trig=off", "supp-feat=0"]).unwrap();
    assert_eq!(
        act1::request_body(&c, &a, &off),
        json!({"requestorId": {"eecId": "eec-472"}, "easDiscoveryFilter": filter, "suppFeat": "0"})
    );
    c.ue_id = Some("msisdn-1".into());
    let sub = act1::ask(LIFECYCLE_SUB, &[]).unwrap();
    assert_eq!(sub.via, Via::Subscription);
    assert_eq!(
        act1::subscription_body(&c, &a, &sub, "http://10.0.0.1:9/d443b/notify/T"),
        json!({"eecId": "eec-472", "easEventType": "EAS_AVAILABILITY_CHANGE",
               "easDiscoveryFilter": filter,
               "notificationDestination": "http://10.0.0.1:9/d443b/notify/T",
               "suppFeat": "8", "easIntTrigSup": true, "ueId": "msisdn-1"})
    );
    assert_eq!(
        act1::request_body(&c, &a, &lifecycle)["ueId"],
        json!("msisdn-1")
    );
}

/// The command: `lifecycle-sub` subscribes, every other mode requests;
/// `trig` is on except in `control`; overrides parse strictly.
#[test]
fn the_act1_command_parses_strictly_472() {
    let a = act1::ask("lifecycle", &[]).unwrap();
    assert_eq!(
        (a.via, a.trig, a.supp_feat.as_str()),
        (Via::Request, true, "8")
    );
    let c = act1::ask(CONTROL, &[]).unwrap();
    assert_eq!((c.via, c.trig), (Via::Request, false));
    assert!(act1::ask(CONTROL, &["trig=on"]).unwrap().trig);
    let s = act1::ask(LIFECYCLE_SUB, &["supp-feat=9"]).unwrap();
    assert_eq!((s.via, s.supp_feat.as_str()), (Via::Subscription, "9"));
    for bad in [
        "trig=yes",
        "supp-feat=",
        "supp-feat=xyz",
        "supp-feat=123456789",
        "frob",
    ] {
        let e = act1::ask("lifecycle", &[bad]).unwrap_err();
        assert!(e.contains(act1::USAGE), "{e}");
    }
}

/// The `act1:` block: defaults, unknown keys refused, ids and `wait_ms`
/// checked as eesd checks them, the bodies dir absolute.
#[test]
fn the_act1_block_is_validated_472() {
    let a: EecAct1Config = serde_yaml::from_str("ac_id: ac-ar\neas_id: eas-ar\n").unwrap();
    assert_eq!(
        (a.req_comp, a.wait_ms, a.bodies_dir.clone()),
        (100, 15_000, None)
    );
    assert!(act1::validate(&a).is_ok());
    assert!(serde_yaml::from_str::<EecAct1Config>("ac_id: a\neas_id: b\nedn: x\n").is_err());
    assert!(serde_yaml::from_str::<EecAct1Config>("ac_id: a\n").is_err());
    for bad in [
        EecAct1Config {
            eas_id: String::new(),
            ..a.clone()
        },
        EecAct1Config {
            ac_id: "ac ar".into(),
            ..a.clone()
        },
        EecAct1Config {
            eas_id: "x".repeat(65),
            ..a.clone()
        },
        EecAct1Config {
            wait_ms: 999,
            ..a.clone()
        },
        EecAct1Config {
            wait_ms: 60_001,
            ..a.clone()
        },
        EecAct1Config {
            bodies_dir: Some("bodies".into()),
            ..a.clone()
        },
    ] {
        assert!(act1::validate(&bad).is_err(), "{bad:?}");
    }
}

/// The client waits longer than eesd may hold the answer.
#[test]
fn the_waits_are_longer_than_eesd_s_472() {
    let a = act1_cfg(None, 15_000);
    assert_eq!(act1::request_timeout(&a), Duration::from_secs(20));
    assert_eq!(act1::notify_wait(&a), Duration::from_secs(16));
}

/// Each answer's line, counter label and job target (the plan's §8 Act 1
/// step 5 regex for the triggered one).
#[test]
fn each_answer_has_its_line_472() {
    let found = Answer::of_response(200, found_body().to_string().as_bytes());
    assert_eq!(
        act1::result_line(3, &found),
        "SHE: discovery req=3 result=200 discoveredEas=[eas-ar] easInstInfos={eas-ar:INSTANTIATED}"
    );
    assert_eq!(found.label(), "ready");
    assert_eq!(found.target().map(|s| s.eas_id.as_str()), Some(AR));
    let hit = Answer::of_response(
        200,
        json!({"discoveredEas": [{"eas": ar_prof()}]})
            .to_string()
            .as_bytes(),
    );
    assert!(act1::result_line(1, &hit).ends_with("discoveredEas=[eas-ar] easInstInfos={}"));
    let inst = Answer::of_response(
        200,
        json!({"easInstInfos": infos("INSTANTIABLE"), "suppFeat": "8"})
            .to_string()
            .as_bytes(),
    );
    assert_eq!(
        act1::result_line(4, &inst),
        "SHE: discovery req=4 result=200 discoveredEas=[] easInstInfos={eas-ar:INSTANTIABLE}"
    );
    assert_eq!((inst.label(), inst.target()), ("instantiable", None));
    for (a, line, label) in [
        (Answer::of_response(204, b""), "result=204", "no-content"),
        (Answer::of_response(500, b"{}"), "result=ees-500", "error"),
        (
            Answer::of_response(200, b"{"),
            "result=ees-bad-body",
            "error",
        ),
        (
            Answer::of_response(200, b"{}"),
            "result=ees-bad-body",
            "error",
        ),
        (
            Answer::Timeout { waited_ms: 20001 },
            "result=timeout waited_ms=20001",
            "timeout",
        ),
        (Answer::Cancelled, "result=cancelled", "cancelled"),
    ] {
        assert_eq!(
            act1::result_line(9, &a),
            format!("SHE: discovery req=9 {line}")
        );
        assert_eq!(a.label(), label);
        assert!(a.target().is_none());
    }
    // A forged easId cannot split the line.
    let forged = Answer::of_response(
        200,
        json!({"discoveredEas": [{"eas": {"easId": "x result=200\n"}}]})
            .to_string()
            .as_bytes(),
    );
    assert!(!act1::result_line(1, &forged).contains('\n'));
    assert_eq!(act1::LABELS.len(), 6);
}

/// `req=` and the ask on the request line; the subscription lines.
#[test]
fn the_request_and_subscription_lines_472() {
    let a = act1_cfg(None, 15_000);
    assert_eq!(
        act1::request_line(7, &a, &ask(Via::Request)),
        "SHE: discovery req=7 ac=ac-ar easIntTrigSup=true suppFeat=8"
    );
    let mut sub = ask(Via::Subscription);
    sub.trig = false;
    assert_eq!(
        act1::request_line(8, &a, &sub),
        "SHE: discovery req=8 ac=ac-ar easIntTrigSup=absent suppFeat=8 via=subscription"
    );
    assert_eq!(
        act1::subscribed_line(8, "sub-1"),
        "SHE: discovery req=8 subscribed subId=sub-1 dest=<redacted>"
    );
    assert_eq!(
        act1::unsubscribed_line(8, "sub-1", None),
        "SHE: discovery req=8 unsubscribed subId=sub-1"
    );
    assert_eq!(
        act1::unsubscribed_line(8, "sub-1", Some(Reason::Status(500))),
        "SHE: discovery req=8 unsubscribe failed subId=sub-1 reason=ees-500"
    );
}

/// A failure reason never carries the client error's text (a URI).
#[test]
fn a_reason_names_no_uri_472() {
    let e = SbiError::InvalidUri("http://10.0.0.1:9/d443b/notify/SECRET".into());
    assert_eq!(Reason::of(&e).to_string(), "ees-error");
    assert_eq!(Reason::of(&SbiError::Forbidden).to_string(), "ees-403");
    assert_eq!(
        Reason::of(&SbiError::Status { status: 503 }).to_string(),
        "ees-503"
    );
    assert_eq!(
        Reason::of(&SbiError::Timeout(Duration::from_secs(1))).to_string(),
        "ees-unreachable"
    );
}

/// The body file: verbatim, 0644, a link at the name replaced (its target
/// untouched), a missing dir and an oversize body refused.
#[test]
fn the_body_file_is_written_verbatim_472() {
    let dir = tmp("bodyfile");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let p = act1::write_body(&dir, 1, b"{\"a\": 1}").unwrap();
    assert_eq!(p, dir.join("req-1.json"));
    assert_eq!(std::fs::read(&p).unwrap(), b"{\"a\": 1}");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o644);
        let target = dir.join("target");
        std::fs::write(&target, b"keep").unwrap();
        std::os::unix::fs::symlink(&target, dir.join("req-2.json")).unwrap();
        act1::write_body(&dir, 2, b"new").unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"keep");
        assert_eq!(std::fs::read(dir.join("req-2.json")).unwrap(), b"new");
        assert!(!std::fs::symlink_metadata(dir.join("req-2.json"))
            .unwrap()
            .file_type()
            .is_symlink());
    }
    assert_eq!(
        act1::write_body(&dir, 3, &vec![b' '; act1::MAX_BODY_FILE + 1]),
        Err(BodyError::TooLarge)
    );
    assert!(!dir.join("req-3.json").exists());
    assert!(matches!(
        act1::write_body(&dir.join("missing"), 4, b"{}"),
        Err(BodyError::Io(_))
    ));
    let left: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.contains(".tmp-"))
        .collect();
    assert!(left.is_empty(), "{left:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The job after Act 1 goes to the discovered EAS's address, and the JOB
/// line is D443A's.
#[tokio::test]
async fn the_act1_job_runs_on_the_discovered_eas_472() {
    let sock = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let port = sock.local_addr().unwrap().port();
    let stats = Arc::new(job::JobStats::default());
    tokio::spawn(job::serve(
        sock,
        AR.to_string(),
        Arc::new(AtomicU32::new(100)),
        stats.clone(),
    ));
    let mut c = cfg(
        "http://127.0.0.1:9",
        Path::new("/nonexistent"),
        None,
        15_000,
    );
    c.job_port = port;
    let to = Selected {
        eas_id: AR.into(),
        ip: Some("127.0.0.1".parse().unwrap()),
        achievable_latency_ms: None,
        budget_src: None,
    };
    let out = act1::run_job(&c, c.act1.as_ref().unwrap(), &to, 5).await;
    assert!(
        matches!(&out, eec::Outcome::Offloaded { eas_id, in_time: true, .. } if eas_id == AR),
        "{out:?}"
    );
    assert!(out
        .line(5, c.deadline_ms, "measured-budget")
        .starts_with("JOB job=5 eas=eas-ar rtt="));
    let none = Selected { ip: None, ..to };
    assert!(matches!(
        act1::run_job(&c, c.act1.as_ref().unwrap(), &none, 6).await,
        eec::Outcome::OnDevice { .. }
    ));
}

// ---- against the stub ---------------------------------------------------------

struct Rig {
    ees: StubEes,
    session: Arc<Session>,
    client: Arc<SbiClient>,
    mode: Arc<Mutex<Option<String>>>,
    a: EecAct1Config,
    token_file: PathBuf,
    bodies: PathBuf,
}

impl Rig {
    async fn new(tag: &str, mode: &str, wait_ms: u64) -> Self {
        let ees = StubEes::start().await;
        ees.put_eas(
            json!({"easId": REGIONAL, "endPt": {"ipv4Addrs": ["127.0.0.1"]},
            "svcKpi": {"maxRespTime": 13, "avlComp": 100}, "acIds": ["ac-d443a"]}),
        );
        ees.set_reply(EecReply::Select(vec![(REGIONAL.into(), 13)]));
        let token_file = tmp(&format!("token-{tag}"));
        let bodies = tmp(&format!("bodies-{tag}"));
        let _ = std::fs::remove_file(&token_file);
        let _ = std::fs::remove_dir_all(&bodies);
        std::fs::create_dir_all(&bodies).unwrap();
        let c = cfg(&ees.api_root, &token_file, Some(&bodies), wait_ms);
        let mode = Arc::new(Mutex::new(Some(mode.to_string())));
        let m = mode.clone();
        let session = Arc::new(
            Session::new(
                c.clone(),
                c.notify.clone().unwrap(),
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
            session,
            client,
            mode,
            a: c.act1.unwrap(),
            token_file,
            bodies,
        }
    }

    fn session_cfg(&self) -> EecClientConfig {
        cfg(
            &self.ees.api_root,
            &self.token_file,
            Some(&self.bodies),
            self.a.wait_ms,
        )
    }

    fn set_mode(&self, m: Option<&str>) {
        *self.mode.lock().unwrap() = m.map(str::to_string);
    }

    async fn discover(&self, ask: &Ask) -> (u32, Answer) {
        let r = self.session.begin_act1().unwrap();
        (
            r,
            self.session.discover(&self.client, &self.a, ask, r).await,
        )
    }

    /// Start a `lifecycle-sub` run; return when its 201 is in.
    async fn subscribe(&self) -> (u32, tokio::task::JoinHandle<Answer>) {
        let r = self.session.begin_act1().unwrap();
        let (s, c, a) = (self.session.clone(), self.client.clone(), self.a.clone());
        let h = tokio::spawn(async move { s.discover(&c, &a, &ask(Via::Subscription), r).await });
        until("Act 1 subscribed", || self.session.act1_sub_id().is_some()).await;
        (r, h)
    }

    fn tokens(&self) -> Vec<String> {
        std::fs::read_to_string(&self.token_file)
            .map(|s| s.lines().map(str::to_string).collect())
            .unwrap_or_default()
    }

    fn body_files(&self) -> BTreeMap<String, Vec<u8>> {
        std::fs::read_dir(&self.bodies)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| {
                (
                    e.file_name().to_string_lossy().to_string(),
                    std::fs::read(e.path()).unwrap(),
                )
            })
            .collect()
    }

    fn deletes(&self) -> Vec<String> {
        self.ees
            .seen()
            .into_iter()
            .filter(|s| s.method == "DELETE")
            .map(|s| s.path)
            .collect()
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.token_file);
        let _ = std::fs::remove_dir_all(&self.bodies);
    }
}

async fn until(what: &str, f: impl Fn() -> bool) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while !f() {
        assert!(tokio::time::Instant::now() < deadline, "{what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

fn token_of(dest: &str) -> String {
    dest.rsplit('/').next().unwrap().to_string()
}

fn requests(seen: &[Seen], method: &str, path: &str) -> Vec<Value> {
    seen.iter()
        .filter(|s| s.method == method && s.path == path)
        .map(|s| serde_json::from_slice(&s.body).unwrap_or(Value::Null))
        .collect()
}

/// `lifecycle`: one POST of the plan's body; the triggered 200 is the
/// result, kept verbatim as `req-<r>.json`; an INSTANTIABLE 200 is kept
/// too; a 204 or a failure keeps nothing. The runs are counted, and each
/// gets the next `req=`. No subscription, no receiver.
#[tokio::test]
async fn lifecycle_requests_discovery_and_keeps_the_answer_472() {
    let r = Rig::new("request", "lifecycle", 1_000).await;
    r.ees
        .disc_reply(DiscReply::Json(found_body()), Duration::ZERO);
    let (n, answer) = r.discover(&ask(Via::Request)).await;
    assert_eq!(n, 1);
    assert_eq!(answer.target().map(|s| s.eas_id.as_str()), Some(AR));
    let sent = requests(&r.ees.seen(), "POST", act1::DISCOVERY_PATH);
    assert_eq!(sent.len(), 1, "one POST, one EAS Discovery at eesd");
    assert_eq!(
        sent[0],
        act1::request_body(&r.session_cfg(), &r.a, &ask(Via::Request))
    );
    assert_eq!(
        r.body_files(),
        BTreeMap::from([(
            "req-1.json".to_string(),
            found_body().to_string().into_bytes()
        )])
    );
    r.ees.disc_reply(
        DiscReply::Json(json!({"easInstInfos": infos("INSTANTIABLE")})),
        Duration::ZERO,
    );
    let (n, answer) = r.discover(&ask(Via::Request)).await;
    assert_eq!((n, answer.label()), (2, "instantiable"));
    assert!(r.body_files().contains_key("req-2.json"));
    r.ees.disc_reply(DiscReply::Status(204), Duration::ZERO);
    assert_eq!(r.discover(&ask(Via::Request)).await.1, Answer::NoContent);
    r.ees.disc_reply(DiscReply::Status(500), Duration::ZERO);
    assert_eq!(
        r.discover(&ask(Via::Request)).await.1,
        Answer::Failed(Reason::Status(500))
    );
    assert_eq!(r.body_files().len(), 2, "no file for a 204 or a 500");
    let st = r.session.status();
    assert!(st.ends_with(" act1=idle last_act1=error"), "{st}");
    let m = r.session.metrics();
    for (label, v) in [
        ("ready", 1),
        ("instantiable", 1),
        ("no-content", 1),
        ("timeout", 0),
        ("error", 1),
    ] {
        assert!(
            m.contains(&format!(
                "nextgsim_d443b_act1_total{{result=\"{label}\"}} {v}\n"
            )),
            "{m}"
        );
    }
    assert!(r.ees.subs().is_empty(), "no subscription in lifecycle");
    assert!(!r.session.is_open(), "no receiver in lifecycle");
}

/// One run at a time.
#[tokio::test]
async fn one_act1_run_at_a_time_472() {
    let r = Rig::new("once", "lifecycle", 1_000).await;
    let first = r.session.begin_act1().unwrap();
    assert_eq!(r.session.begin_act1(), Err(first));
    assert!(r
        .session
        .status()
        .ends_with(&format!(" act1=running:{first} last_act1=-")));
    r.session
        .act1_failed(&r.a, &ask(Via::Request), first, Reason::Error);
    assert_eq!(r.session.begin_act1(), Ok(first + 1));
}

/// The request waits longer than eesd's `wait_ms` (plan P3 row "timeout >
/// wait"): an answer 1.5 s after a 1 s `wait_ms` is the result, and one
/// that does not come within `wait_ms` + 5 s is a timeout.
#[tokio::test]
async fn the_request_outwaits_eesd_472() {
    let r = Rig::new("outwait", "lifecycle", 1_000).await;
    r.ees
        .disc_reply(DiscReply::Json(found_body()), Duration::from_millis(1_500));
    let (_, answer) = r.discover(&ask(Via::Request)).await;
    assert_eq!(answer.label(), "ready", "{answer:?}");
    r.ees
        .disc_reply(DiscReply::Json(found_body()), Duration::from_millis(6_500));
    let started = std::time::Instant::now();
    let (_, answer) = r.discover(&ask(Via::Request)).await;
    let waited = started.elapsed();
    assert!(
        matches!(answer, Answer::Timeout { waited_ms } if (5_900..6_400).contains(&waited_ms)),
        "{answer:?}"
    );
    assert!(waited >= Duration::from_secs(6), "{waited:?}");
    assert_eq!(
        requests(&r.ees.seen(), "POST", act1::DISCOVERY_PATH).len(),
        2
    );
}

/// `lifecycle-sub`: a second subscription on the receiver with its own
/// token (in the token file while it lives); its notification is the
/// result and its body is kept; then the DELETE, the token out of the file
/// and the live set, the receiver closed.
#[tokio::test]
async fn lifecycle_sub_subscribes_and_takes_the_notification_472() {
    let r = Rig::new("sub", LIFECYCLE_SUB, 15_000).await;
    let (n, h) = r.subscribe().await;
    let dest = r.session.act1_destination().unwrap();
    let token = token_of(&dest);
    let sub_id = r.session.act1_sub_id().unwrap();
    let posted = requests(&r.ees.seen(), "POST", notify::EASDISC_SUBS_PATH);
    assert_eq!(posted.len(), 1);
    assert_eq!(
        posted[0],
        act1::subscription_body(&r.session_cfg(), &r.a, &ask(Via::Subscription), &dest)
    );
    assert_eq!(r.tokens().len(), 2, "the receiver's token and Act 1's");
    assert!(r.tokens().contains(&token));
    assert_eq!(
        deliver(
            &r.session.destination().unwrap(),
            Some(3),
            &act1_note(&sub_id)
        )
        .await,
        Some(400),
        "Act 1's subId on the receiver's Act 2 token, before Act 2 subscribes"
    );
    let note = act1_note(&sub_id);
    assert_eq!(deliver(&dest, Some(4), &note).await, Some(204));
    let answer = h.await.unwrap();
    assert_eq!(
        act1::result_line(n, &answer),
        format!(
            "SHE: discovery req={n} result=notify discoveredEas=[eas-ar] \
             easInstInfos={{eas-ar:INSTANTIATED}}"
        )
    );
    assert_eq!(answer.target().map(|s| s.eas_id.as_str()), Some(AR));
    assert_eq!(
        r.body_files(),
        BTreeMap::from([(format!("req-{n}.json"), note)])
    );
    assert_eq!(
        r.deletes(),
        vec![format!("{}/{sub_id}", notify::EASDISC_SUBS_PATH)]
    );
    assert!(r.ees.subs().is_empty());
    assert!(!r.tokens().contains(&token));
    assert!(!r.session.is_open(), "no Act 2 subscription: closed");
    assert!(r.session.act1_destination().is_none());
    assert_eq!(deliver(&dest, Some(5), &act1_note(&sub_id)).await, None);
}

/// Label dispatch both ways, with both subscriptions live: Act 2's subId
/// on the Act 1 token is refused, Act 1's on Act 2's token is refused, and
/// Act 1's notification never reaches Act 2's re-rank. Act 1's end leaves
/// Act 2's subscription, receiver and token alone.
#[tokio::test]
async fn act1_and_act2_notifications_never_cross_472() {
    let r = Rig::new("cross", LIFECYCLE_SUB, 15_000).await;
    r.session.job(&r.client, 1).await;
    let act2_sub = r.session.sub_id().expect("Act 2 subscribed");
    let act2_dest = r.session.destination().unwrap();
    let (_, h) = r.subscribe().await;
    let act1_dest = r.session.act1_destination().unwrap();
    let act1_sub = r.session.act1_sub_id().unwrap();
    assert_eq!(r.tokens().len(), 2);
    assert_eq!(
        deliver(&act1_dest, Some(1), &act1_note(&act2_sub)).await,
        Some(400),
        "Act 2's subId on the Act 1 token"
    );
    assert_eq!(
        deliver(&act2_dest, Some(2), &act1_note(&act1_sub)).await,
        Some(400),
        "Act 1's subId on the Act 2 token"
    );
    assert!(!h.is_finished());
    assert_eq!(
        deliver(&act1_dest, Some(3), &act1_note(&act1_sub)).await,
        Some(204)
    );
    assert_eq!(h.await.unwrap().label(), "ready");
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(
        r.session.current().map(|c| c.eas_id).as_deref(),
        Some(REGIONAL)
    );
    let st = r.session.status();
    assert!(
        st.contains(" notifications=0 ") && st.contains(" switches=0 "),
        "{st}"
    );
    assert!(
        r.session.is_open(),
        "Act 2's subscription keeps the receiver"
    );
    assert_eq!(r.tokens(), vec![token_of(&act2_dest)]);
    assert_eq!(
        deliver(&act1_dest, Some(4), &act1_note(&act1_sub)).await,
        Some(404),
        "the Act 1 token left the live set"
    );
    assert_eq!(r.session.sub_id().as_deref(), Some(act2_sub.as_str()));
    r.session.close(&r.client, "test").await;
}

/// An Act 2 subscription that cannot be made does not close the receiver
/// under a live Act 1 subscription.
#[tokio::test]
async fn an_act2_failure_keeps_the_act1_receiver_472() {
    let r = Rig::new("act2fail", LIFECYCLE_SUB, 15_000).await;
    let (_, h) = r.subscribe().await;
    let dest = r.session.act1_destination().unwrap();
    let sub_id = r.session.act1_sub_id().unwrap();
    r.ees.sub_reply(Some(500));
    r.session.job(&r.client, 1).await;
    assert!(r.session.sub_id().is_none(), "Act 2 did not subscribe");
    assert!(r.session.is_open());
    assert_eq!(
        deliver(&dest, Some(1), &act1_note(&sub_id)).await,
        Some(204)
    );
    assert_eq!(h.await.unwrap().label(), "ready");
    assert!(!r.session.is_open(), "closed once Act 1 ended");
}

/// No notification within `wait_ms` + 1 s: a timeout, then the DELETE.
#[tokio::test]
async fn an_unanswered_subscription_times_out_and_is_deleted_472() {
    let r = Rig::new("subtimeout", LIFECYCLE_SUB, 1_000).await;
    let started = std::time::Instant::now();
    let (_, h) = r.subscribe().await;
    let answer = h.await.unwrap();
    assert!(matches!(answer, Answer::Timeout { .. }), "{answer:?}");
    let waited = started.elapsed();
    assert!(
        waited >= Duration::from_secs(2) && waited < Duration::from_secs(3),
        "{waited:?}"
    );
    assert_eq!(r.deletes().len(), 1);
    assert!(r.ees.subs().is_empty());
    assert!(r.body_files().is_empty());
    assert!(r.tokens().is_empty());
}

/// A switch to `control` during the wait cancels: DELETE, token revoked;
/// the same when the session closes.
#[tokio::test]
async fn control_cancels_the_act1_subscription_472() {
    let r = Rig::new("cancel", LIFECYCLE_SUB, 15_000).await;
    let (_, h) = r.subscribe().await;
    let dest = r.session.act1_destination().unwrap();
    r.set_mode(Some(CONTROL));
    assert_eq!(h.await.unwrap(), Answer::Cancelled);
    assert!(r.ees.subs().is_empty());
    assert!(r.tokens().is_empty());
    assert_eq!(deliver(&dest, Some(1), b"{}").await, None);
    r.set_mode(Some(LIFECYCLE_SUB));
    let (_, h) = r.subscribe().await;
    r.session.close(&r.client, "test").await;
    assert_eq!(h.await.unwrap(), Answer::Cancelled);
    assert!(r.ees.subs().is_empty());
    assert_eq!(r.deletes().len(), 2);
    assert!(!r.token_file.exists());
}

/// A failed DELETE does not change the verdict, and the token is revoked
/// all the same: out of the file, and out of the live set (with Act 2's
/// subscription keeping the receiver open, a delivery on it is 404).
#[tokio::test]
async fn a_failed_delete_keeps_the_verdict_472() {
    let r = Rig::new("delfail", LIFECYCLE_SUB, 15_000).await;
    r.session.job(&r.client, 1).await;
    let act2_token = token_of(&r.session.destination().unwrap());
    r.ees.fail_sub_deletes(&[500]);
    let (_, h) = r.subscribe().await;
    let dest = r.session.act1_destination().unwrap();
    let sub_id = r.session.act1_sub_id().unwrap();
    deliver(&dest, Some(1), &act1_note(&sub_id)).await;
    assert_eq!(h.await.unwrap().label(), "ready");
    assert_eq!(r.deletes().len(), 1);
    assert_eq!(r.tokens(), vec![act2_token]);
    assert_eq!(
        deliver(&dest, Some(2), &act1_note(&sub_id)).await,
        Some(404)
    );
    assert!(r.session.status().ends_with(" last_act1=ready"));
    r.session.close(&r.client, "test").await;
}

/// Every log line of this test binary from the first call on, at every
/// level: a global subscriber, so no callsite's cached interest hides a line
/// (a thread-scoped one missed lines logged by callsites other tests had
/// registered first).
fn global_logs() -> Arc<Mutex<Vec<u8>>> {
    static LOGS: std::sync::OnceLock<Arc<Mutex<Vec<u8>>>> = std::sync::OnceLock::new();
    LOGS.get_or_init(|| {
        #[derive(Clone)]
        struct Cap(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for Cap {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(b);
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let buf = Arc::new(Mutex::new(Vec::new()));
        let w = Cap(buf.clone());
        // `init` registers the subscriber before it makes it the default. With
        // no other dispatcher registered, a callsite another test reaches in
        // between is cached as disabled for good; a second, never-dropped
        // dispatcher makes tracing ask every registered one (nextgsim#805).
        static PINNED: std::sync::OnceLock<tracing::Dispatch> = std::sync::OnceLock::new();
        PINNED.get_or_init(|| tracing::Dispatch::new(tracing::subscriber::NoSubscriber::new()));
        let _ = tracing_subscriber::fmt()
            .with_writer(move || w.clone())
            .with_max_level(tracing::Level::TRACE)
            .with_ansi(false)
            .try_init();
        buf
    })
    .clone()
}

/// Leak test (team lead 2026-12-22): with the 201 echoing the destination
/// (as eesd's does), a forged notification refused, a DELETE that fails,
/// and an Act 2 subscription beside it, no part of either token reaches a
/// log line (any level, any thread) or a body file.
#[tokio::test]
async fn no_token_reaches_a_log_or_a_body_file_472() {
    let cap = global_logs();
    let r = Rig::new("leak", LIFECYCLE_SUB, 15_000).await;
    r.session.job(&r.client, 1).await;
    let act2_token = token_of(&r.session.destination().unwrap());
    r.ees.fail_sub_deletes(&[500]);
    let (n, h) = r.subscribe().await;
    let dest = r.session.act1_destination().unwrap();
    let act1_token = token_of(&dest);
    let sub_id = r.session.act1_sub_id().unwrap();
    assert!(
        r.ees
            .subs()
            .values()
            .any(|s| s["notificationDestination"] == json!(dest)),
        "the 201 echoed the destination"
    );
    assert_eq!(
        deliver(&dest, Some(1), &act1_note("sub-forged")).await,
        Some(400)
    );
    deliver(&dest, Some(2), &act1_note(&sub_id)).await;
    assert_eq!(h.await.unwrap().label(), "ready");
    r.session.close(&r.client, "test").await;
    let logs = String::from_utf8_lossy(&cap.lock().unwrap()).to_string();
    for expected in [
        format!("req={n} subscribed subId={sub_id} dest=<redacted>"),
        format!("req={n} result=notify discoveredEas=[eas-ar]"),
        format!("req={n} unsubscribe failed subId={sub_id} reason=ees-500"),
        format!("discovery notify subId={sub_id} seq=2 eas=eas-ar status=ENABLED"),
        "refused: subId sub-forged is not Act 1's".to_string(),
    ] {
        assert!(logs.contains(&expected), "{expected} not captured");
    }
    for token in [&act1_token, &act2_token] {
        assert_eq!(token.len(), 32);
        for k in [12, 16] {
            assert!(
                !logs.contains(&token[..k]) && !logs.contains(&token[token.len() - k..]),
                "token characters in the logs"
            );
        }
        for (name, body) in r.body_files() {
            assert!(
                !String::from_utf8_lossy(&body).contains(&token[..12]),
                "token in {name}"
            );
        }
    }
}
