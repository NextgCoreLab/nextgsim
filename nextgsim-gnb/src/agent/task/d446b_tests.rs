//! D446B through the Agent task (nextgsim#484): the tick, the spawned POST
//! against an in-process h2c stand-in for pcfd, the result coming back as an
//! `ActuationResult`, and its routing by owner.

use std::net::Ipv4Addr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use bytes::{Bytes, BytesMut};
use nextgsim_common::config::{
    AgentRuleConfig, AgentRuleKind, GnbConfig, PolicyAuthorizationConfig,
};
use nextgsim_sbi_client::SbiClient;
use tokio::net::TcpListener;

use super::*;
use crate::agent::d446b::{af_request_json, client_config, APP_SESSIONS_PATH};
use crate::tasks::DEFAULT_CHANNEL_CAPACITY;

#[derive(Debug, Clone)]
struct Seen {
    method: String,
    path: String,
    auth: Option<String>,
    body: Bytes,
}

/// What the stand-in answers request `n` (from 0) with: a status and a JSON
/// body, or `None` to accept the request and never answer.
type Reply = Arc<dyn Fn(usize) -> Option<(u16, String)> + Send + Sync>;

struct Pcf {
    base: String,
    seen: Arc<StdMutex<Vec<Seen>>>,
}

impl Pcf {
    async fn start(reply: impl Fn(usize) -> Option<(u16, String)> + Send + Sync + 'static) -> Self {
        Self::start_delayed(Duration::ZERO, reply).await
    }

    /// Answers each request `delay` after it arrived.
    async fn start_delayed(
        delay: Duration,
        reply: impl Fn(usize) -> Option<(u16, String)> + Send + Sync + 'static,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(StdMutex::new(Vec::new()));
        let reply: Reply = Arc::new(reply);
        let seen2 = seen.clone();
        tokio::spawn(async move {
            while let Ok((sock, _)) = listener.accept().await {
                let (reply, seen) = (reply.clone(), seen2.clone());
                tokio::spawn(async move {
                    let Ok(mut conn) = h2::server::handshake(sock).await else {
                        return;
                    };
                    while let Some(Ok((req, mut respond))) = conn.accept().await {
                        let (reply, seen) = (reply.clone(), seen.clone());
                        tokio::spawn(async move {
                            let (parts, mut body) = req.into_parts();
                            let mut buf = BytesMut::new();
                            while let Some(Ok(c)) = body.data().await {
                                let _ = body.flow_control().release_capacity(c.len());
                                buf.extend_from_slice(&c);
                            }
                            let n = {
                                let mut seen = seen.lock().unwrap();
                                seen.push(Seen {
                                    method: parts.method.to_string(),
                                    path: parts.uri.path().to_string(),
                                    auth: parts
                                        .headers
                                        .get("authorization")
                                        .and_then(|v| v.to_str().ok())
                                        .map(str::to_string),
                                    body: buf.freeze(),
                                });
                                seen.len() - 1
                            };
                            tokio::time::sleep(delay).await;
                            let Some((status, body)) = reply(n) else {
                                // Accepted, never answered: hold the stream.
                                std::future::pending::<()>().await;
                                drop(respond);
                                return;
                            };
                            let mut resp = http::Response::builder()
                                .status(status)
                                .header("content-type", "application/json");
                            if status == 201 {
                                resp = resp.header("location", format!("{APP_SESSIONS_PATH}/42"));
                            }
                            if let Ok(mut send) =
                                respond.send_response(resp.body(()).unwrap(), false)
                            {
                                let _ = send.send_data(Bytes::from(body), true);
                            }
                        });
                    }
                });
            }
        });
        Self { base, seen }
    }

    fn seen(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }
}

fn rule(id: &str, kind: AgentRuleKind, mbr: Option<&str>) -> AgentRuleConfig {
    AgentRuleConfig {
        id: id.into(),
        kind,
        cell: 0x10,
        priority: None,
        load_threshold_ues: 1,
        grace_s: 20,
        handback_hold_s: 60,
        peers: vec![],
        mar_bw_dl: mbr.map(str::to_string),
    }
}

fn pa(pcf_uri: &str) -> PolicyAuthorizationConfig {
    PolicyAuthorizationConfig {
        pcf_uri: pcf_uri.into(),
        ue_ipv4: Ipv4Addr::new(10, 45, 0, 2),
        flow_description: "permit out 17 from 10.45.0.1 to 10.45.0.2".into(),
        notif_uri: "http://10.33.0.10:9/af-notify".into(),
    }
}

fn config(pcf_uri: &str) -> GnbConfig {
    GnbConfig {
        agents: vec![
            rule("premium-1", AgentRuleKind::PremiumQos, Some("100 Mbps")),
            rule("fair-1", AgentRuleKind::FairShare, Some("1 Mbps")),
        ],
        policy_authorization: Some(pa(pcf_uri)),
        ..GnbConfig::default()
    }
}

fn arbitrated() -> Option<String> {
    Some("arbitrated".to_string())
}
fn no_agents() -> Option<String> {
    Some("no-agents".to_string())
}
fn off() -> Option<String> {
    None
}

/// The production client configuration, with a test's timeout.
fn client(timeout: Duration) -> SbiClient {
    SbiClient::new(client_config(timeout))
}

const TICK: Duration = Duration::from_millis(150);

fn observation(served: &[i32]) -> AgentMessage {
    AgentMessage::CellObservation {
        cell_id: 0,
        connected_ues: served.len() as u32,
        throughput_mbps: None,
        served_ue_ids: served.to_vec(),
    }
}

/// Runs the Agent task on its own 6G channel (where a POST's result comes
/// back), feeds it one cell observation per entry of `ticks`, then stops it.
async fn run(
    config: GnbConfig,
    mode: fn() -> Option<String>,
    timeout: Duration,
    ticks: &[&[i32]],
) -> AgentTask {
    let (mut task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
        GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
    let rx = task_base.init_6g_tasks(DEFAULT_CHANNEL_CAPACITY).agent_rx;
    let tx = task_base.sixg.as_ref().unwrap().agent_tx.clone();
    let mut task = AgentTask::new(task_base).with_d446b(mode, client(timeout), Duration::ZERO);
    let handle = tokio::spawn(async move {
        task.run(rx).await;
        task
    });
    for served in ticks {
        tx.send(observation(served)).await.unwrap();
        tokio::time::sleep(TICK).await;
    }
    tx.shutdown().await.unwrap();
    handle.await.unwrap()
}

#[cfg(feature = "demo-d446a-agent-conflict")]
fn events(task: &AgentTask) -> Vec<(String, String)> {
    task.audit()
        .into_iter()
        .map(|r| (r.event, r.agent))
        .collect()
}

fn count(task: &AgentTask, event: &str) -> usize {
    task.audit().iter().filter(|r| r.event == event).count()
}

/// A 201: one POST of the create pcfd installs, to the collection, carrying no
/// Authorization header (a trusted AF), and the result comes back to D446B.
#[tokio::test]
async fn a_201_is_one_post_without_a_token_and_succeeds() {
    let pcf = Pcf::start(|_| Some((201, "{}".into()))).await;
    let task = run(
        config(&pcf.base),
        arbitrated,
        Duration::from_secs(5),
        &[&[1], &[1], &[1]],
    )
    .await;
    let seen = pcf.seen();
    assert_eq!(seen.len(), 1, "{seen:?}");
    assert_eq!(
        (seen[0].method.as_str(), seen[0].path.as_str()),
        ("POST", APP_SESSIONS_PATH)
    );
    assert_eq!(seen[0].auth, None, "no token");
    let body: serde_json::Value = serde_json::from_slice(&seen[0].body).unwrap();
    assert_eq!(body, af_request_json(&pa(&pcf.base), "1 Mbps"));
    let last = task.audit().last().cloned().unwrap();
    assert_eq!(
        (last.event.as_str(), last.agent.as_str()),
        ("ActuationSucceeded", "fair-1")
    );
    assert!(
        last.detail.ends_with("201 Created, appSessionId=42"),
        "{}",
        last.detail
    );
    assert_eq!(count(&task, "Executed"), 1);
}

/// pcfd's 500 PDU_SESSION_NOT_AVAILABLE: nothing bound, so the same request
/// goes again at later ticks, three POSTs in all, then none.
#[tokio::test]
async fn session_not_available_is_posted_three_times_then_never() {
    let pcf = Pcf::start(|_| {
        Some((
            500,
            r#"{"status":500,"cause":"PDU_SESSION_NOT_AVAILABLE"}"#.into(),
        ))
    })
    .await;
    let ticks: &[&[i32]] = &[&[1i32] as &[i32]; 6];
    let task = run(config(&pcf.base), arbitrated, Duration::from_secs(5), ticks).await;
    let seen = pcf.seen();
    assert_eq!(seen.len(), 3, "{seen:?}");
    assert!(
        seen.windows(2).all(|w| w[0].body == w[1].body),
        "the same request"
    );
    assert_eq!(count(&task, "ActuationFailed"), 3);
    let last = task.audit().last().cloned().unwrap();
    assert!(
        last.detail.ends_with("attempts exhausted"),
        "{}",
        last.detail
    );
}

/// A 500 without that cause may have been acted on: one POST, final, unknown.
#[tokio::test]
async fn a_500_without_the_cause_is_one_post_and_unknown() {
    let pcf = Pcf::start(|_| Some((500, String::new()))).await;
    let ticks: &[&[i32]] = &[&[1i32] as &[i32]; 4];
    let task = run(config(&pcf.base), arbitrated, Duration::from_secs(5), ticks).await;
    assert_eq!(pcf.seen().len(), 1);
    let last = task.audit().last().cloned().unwrap();
    assert_eq!(last.event, "ActuationUnknown");
    assert!(
        last.detail.ends_with("unknown: 500 (no cause)"),
        "{}",
        last.detail
    );
}

/// A PCF that takes the request and never answers: the client's timeout ends
/// it, unknown, and it is not sent again (it may have taken effect).
#[tokio::test]
async fn an_answer_that_never_comes_is_one_post_and_unknown() {
    let pcf = Pcf::start(|_| None).await;
    let ticks: &[&[i32]] = &[&[1i32] as &[i32]; 5];
    let task = run(
        config(&pcf.base),
        arbitrated,
        Duration::from_millis(300),
        ticks,
    )
    .await;
    assert_eq!(pcf.seen().len(), 1);
    let last = task.audit().last().cloned().unwrap();
    assert_eq!(last.event, "ActuationUnknown");
    assert!(
        last.detail.ends_with("unknown: no answer within 300ms"),
        "{}",
        last.detail
    );
}

/// A PCF that is not there: nothing was sent, so it is tried again, three
/// attempts in all.
#[tokio::test]
async fn an_unreachable_pcf_is_retried() {
    let closed = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        format!("http://{}", l.local_addr().unwrap())
    };
    let ticks: &[&[i32]] = &[&[1i32] as &[i32]; 5];
    let task = run(config(&closed), arbitrated, Duration::from_secs(2), ticks).await;
    let failed: Vec<String> = task
        .audit()
        .into_iter()
        .filter(|r| r.event == "ActuationFailed")
        .map(|r| r.detail)
        .collect();
    assert_eq!(failed.len(), 3, "{failed:?}");
    assert!(failed.iter().all(|d| d.contains("failed: ")), "{failed:?}");
}

/// No UE served: no contest and no POST.
#[tokio::test]
async fn no_ue_served_is_no_post() {
    let pcf = Pcf::start(|_| Some((201, "{}".into()))).await;
    let task = run(
        config(&pcf.base),
        arbitrated,
        Duration::from_secs(5),
        &[&[], &[], &[]],
    )
    .await;
    assert!(pcf.seen().is_empty());
    assert!(task.audit().is_empty());
}

/// The demo off, or in `no-agents`: no agent registered, nothing audited,
/// nothing sent.
#[tokio::test]
async fn off_and_no_agents_register_nobody_and_post_nothing() {
    for mode in [off as fn() -> Option<String>, no_agents] {
        let pcf = Pcf::start(|_| Some((201, "{}".into()))).await;
        let task = run(
            config(&pcf.base),
            mode,
            Duration::from_secs(5),
            &[&[1], &[1]],
        )
        .await;
        assert!(pcf.seen().is_empty());
        assert!(task.audit().is_empty());
        assert_eq!(task.coordinator().agent_count(), 0);
    }
}

static SWITCHED: AtomicBool = AtomicBool::new(false);
fn switched() -> Option<String> {
    if SWITCHED.load(Ordering::SeqCst) {
        arbitrated()
    } else {
        no_agents()
    }
}

/// `nr-cli ... demo d446b-agent-mbr set mode=arbitrated` at runtime: the next
/// tick runs the contest and POSTs.
#[tokio::test]
async fn a_runtime_switch_to_arbitrated_acts_at_the_next_tick() {
    let pcf = Pcf::start(|_| Some((201, "{}".into()))).await;
    let (mut task_base, ..) = GnbTaskBase::new(config(&pcf.base), DEFAULT_CHANNEL_CAPACITY);
    let rx = task_base.init_6g_tasks(DEFAULT_CHANNEL_CAPACITY).agent_rx;
    let tx = task_base.sixg.as_ref().unwrap().agent_tx.clone();
    let mut task = AgentTask::new(task_base).with_d446b(
        switched,
        client(Duration::from_secs(5)),
        Duration::ZERO,
    );
    let handle = tokio::spawn(async move {
        task.run(rx).await;
        task
    });
    for _ in 0..2 {
        tx.send(observation(&[1])).await.unwrap();
        tokio::time::sleep(TICK).await;
    }
    assert!(pcf.seen().is_empty(), "no-agents");
    SWITCHED.store(true, Ordering::SeqCst);
    tx.send(observation(&[1])).await.unwrap();
    tokio::time::sleep(TICK).await;
    tx.shutdown().await.unwrap();
    let task = handle.await.unwrap();
    assert_eq!(pcf.seen().len(), 1);
    assert_eq!(count(&task, "ActuationSucceeded"), 1);
}

/// Starts the Agent task on its own 6G channel with D446B in `mode` and a
/// retry backoff of `backoff`; returns the sender and the running task.
async fn start_task(
    config: GnbConfig,
    mode: fn() -> Option<String>,
    backoff: Duration,
) -> (
    crate::tasks::TaskHandle<AgentMessage>,
    tokio::task::JoinHandle<AgentTask>,
) {
    let (mut task_base, ..) = GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
    let rx = task_base.init_6g_tasks(DEFAULT_CHANNEL_CAPACITY).agent_rx;
    let tx = task_base.sixg.as_ref().unwrap().agent_tx.clone();
    let mut task =
        AgentTask::new(task_base).with_d446b(mode, client(Duration::from_secs(5)), backoff);
    let handle = tokio::spawn(async move {
        task.run(rx).await;
        task
    });
    (tx, handle)
}

static AWAY_IN_BACKOFF: AtomicBool = AtomicBool::new(false);
fn away_in_backoff() -> Option<String> {
    if AWAY_IN_BACKOFF.load(Ordering::SeqCst) {
        off()
    } else {
        arbitrated()
    }
}

/// The mode leaves `arbitrated` (here the demo goes off) while a retry waits
/// out its backoff: the retry is cancelled and no further POST goes out, not
/// even after the mode comes back.
#[tokio::test]
async fn a_switch_off_during_the_backoff_sends_no_further_post() {
    let pcf = Pcf::start(|_| {
        Some((
            500,
            r#"{"status":500,"cause":"PDU_SESSION_NOT_AVAILABLE"}"#.into(),
        ))
    })
    .await;
    let (tx, handle) = start_task(
        config(&pcf.base),
        away_in_backoff,
        Duration::from_millis(400),
    )
    .await;
    tx.send(observation(&[1])).await.unwrap();
    tokio::time::sleep(TICK).await;
    assert_eq!(pcf.seen().len(), 1, "the first POST");
    AWAY_IN_BACKOFF.store(true, Ordering::SeqCst);
    for _ in 0..4 {
        tx.send(observation(&[1])).await.unwrap();
        tokio::time::sleep(TICK).await;
    }
    AWAY_IN_BACKOFF.store(false, Ordering::SeqCst);
    for _ in 0..4 {
        tx.send(observation(&[1])).await.unwrap();
        tokio::time::sleep(TICK).await;
    }
    tx.shutdown().await.unwrap();
    let task = handle.await.unwrap();
    assert_eq!(pcf.seen().len(), 1, "no retry after the switch");
    let last = task.audit().last().cloned().unwrap();
    assert_eq!(
        (last.event.as_str(), last.detail.as_str()),
        ("Cancelled", "retry 2/3 cancelled: mode off")
    );
}

static AWAY_IN_FLIGHT: AtomicBool = AtomicBool::new(false);
fn away_in_flight() -> Option<String> {
    if AWAY_IN_FLIGHT.load(Ordering::SeqCst) {
        no_agents()
    } else {
        arbitrated()
    }
}

/// The mode switches to `no-agents` while the POST is out: it completes, and
/// its 201 is audited `ActuationLate`, not as the demo's success.
#[tokio::test]
async fn a_post_out_at_a_switch_completes_and_is_audited_late() {
    let pcf = Pcf::start_delayed(Duration::from_millis(400), |_| Some((201, "{}".into()))).await;
    let (tx, handle) = start_task(config(&pcf.base), away_in_flight, Duration::ZERO).await;
    tx.send(observation(&[1])).await.unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    AWAY_IN_FLIGHT.store(true, Ordering::SeqCst);
    tokio::time::sleep(Duration::from_millis(700)).await;
    tx.send(observation(&[1])).await.unwrap();
    tokio::time::sleep(TICK).await;
    tx.shutdown().await.unwrap();
    let task = handle.await.unwrap();
    assert_eq!(pcf.seen().len(), 1);
    assert_eq!(count(&task, "ActuationSucceeded"), 0);
    let last = task.audit().last().cloned().unwrap();
    assert_eq!(last.event, "ActuationLate");
    assert!(
        last.detail
            .ends_with("answered in mode no-agents: 201 Created, appSessionId=42"),
        "{}",
        last.detail
    );
}

/// D446A and D446B on one gNB share the audit, and each `ActuationResult`
/// goes to the demo that owns the intent: lb-1's handover result to D446A,
/// the POST's to D446B.
#[cfg(feature = "demo-d446a-agent-conflict")]
#[tokio::test]
async fn with_d446a_each_result_goes_to_its_owner() {
    fn load_balancing() -> Option<String> {
        Some("load-balancing".to_string())
    }
    let pcf = Pcf::start(|_| Some((201, "{}".into()))).await;
    let mut cfg = config(&pcf.base);
    cfg.agents
        .push(rule("lb-1", AgentRuleKind::LoadBalancing, None));
    let (mut task_base, _app_rx, _ngap_rx, mut rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
        GnbTaskBase::new(cfg, DEFAULT_CHANNEL_CAPACITY);
    let rx = task_base.init_6g_tasks(DEFAULT_CHANNEL_CAPACITY).agent_rx;
    let tx = task_base.sixg.as_ref().unwrap().agent_tx.clone();
    let mut task = AgentTask::new(task_base)
        .with_d446a_mode(load_balancing)
        .with_d446b(arbitrated, client(Duration::from_secs(5)), Duration::ZERO);
    let handle = tokio::spawn(async move {
        task.run(rx).await;
        task
    });
    tx.send(observation(&[1])).await.unwrap();
    tokio::time::sleep(TICK).await;
    let Ok(TaskMessage::Message(RrcMessage::AgentHandover { trigger, .. })) = rrc_rx.try_recv()
    else {
        panic!("lb-1's handover must reach RRC");
    };
    tx.send(AgentMessage::ActuationResult {
        intent_id: trigger.agent_intent_id.unwrap(),
        ue_id: 1,
        success: true,
        signalled: true,
        detail: "HANDOVER COMMAND".into(),
    })
    .await
    .unwrap();
    tokio::time::sleep(TICK).await;
    tx.shutdown().await.unwrap();
    let task = handle.await.unwrap();
    assert_eq!(pcf.seen().len(), 1);
    let succeeded: Vec<(String, String)> = events(&task)
        .into_iter()
        .filter(|(e, _)| e.starts_with("Actuation"))
        .collect();
    assert_eq!(succeeded.len(), 2, "{succeeded:?}");
    assert!(succeeded.contains(&("ActuationSucceeded".into(), "lb-1".into())));
    assert!(succeeded.contains(&("ActuationSucceeded".into(), "fair-1".into())));
}
