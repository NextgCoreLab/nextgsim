//! The agents against an in-process NRF, behind TLS that records each client
//! certificate, and an in-process NWDAF. Both record what they are asked.

use std::path::Path;
use std::sync::{Arc, Mutex as StdMutex};

use bytes::{Bytes, BytesMut};
use nextgsim_sbi_client::test_support::{Peer, TestPki, TlsFront};
use serde_json::json;
use tokio::net::TcpListener;

use super::*;
use crate::agent::audit::AuditRecord;

const A: &str = "0446c000-0000-4000-8000-00000000000a";
const B: &str = "0446c000-0000-4000-8000-00000000000b";
const C: &str = "0446c000-0000-4000-8000-00000000000c";
const TOKEN: &str = "eyJhbGciOiJFUzI1NiJ9.dGhlLW5yZi1pc3N1ZWQ.c2ln";

/// A challenge that holds [`TOKEN`].
const ECHO: &str = "Bearer error=\"eyJhbGciOiJFUzI1NiJ9.dGhlLW5yZi1pc3N1ZWQ.c2ln\"";

#[derive(Debug, Clone)]
struct Seen {
    path: String,
    auth: Option<String>,
    body: String,
}

/// Status, `WWW-Authenticate`, body.
type Reply = (u16, Option<&'static str>, String);

/// An h2c server that records each request and answers as told, knowing how many
/// requests came before.
struct Stub {
    addr: std::net::SocketAddr,
    seen: Arc<StdMutex<Vec<Seen>>>,
}

impl Stub {
    async fn start(answer: impl Fn(&Seen, &[Seen]) -> Reply + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen: Arc<StdMutex<Vec<Seen>>> = Arc::default();
        let (all, answer) = (seen.clone(), Arc::new(answer));
        tokio::spawn(async move {
            while let Ok((sock, _)) = listener.accept().await {
                let (all, answer) = (all.clone(), answer.clone());
                tokio::spawn(async move {
                    let Ok(mut conn) = h2::server::handshake(sock).await else {
                        return;
                    };
                    while let Some(Ok((req, mut respond))) = conn.accept().await {
                        let (all, answer) = (all.clone(), answer.clone());
                        tokio::spawn(async move {
                            let (parts, mut body) = req.into_parts();
                            let mut buf = BytesMut::new();
                            while let Some(Ok(c)) = body.data().await {
                                let _ = body.flow_control().release_capacity(c.len());
                                buf.extend_from_slice(&c);
                            }
                            let now = Seen {
                                path: parts.uri.path_and_query().unwrap().to_string(),
                                auth: parts
                                    .headers
                                    .get("authorization")
                                    .map(|v| v.to_str().unwrap().to_string()),
                                body: String::from_utf8(buf.to_vec()).unwrap(),
                            };
                            let (status, challenge, text) = {
                                let mut all = all.lock().unwrap();
                                let reply = answer(&now, &all);
                                all.push(now);
                                reply
                            };
                            let mut resp = http::Response::builder().status(status);
                            if let Some(c) = challenge {
                                resp = resp.header("www-authenticate", c);
                            }
                            if let Ok(mut send) =
                                respond.send_response(resp.body(()).unwrap(), false)
                            {
                                let _ = send.send_data(Bytes::from(text), true);
                            }
                        });
                    }
                });
            }
        });
        Self { addr, seen }
    }

    fn seen(&self, part: &str) -> Vec<Seen> {
        let all = self.seen.lock().unwrap();
        all.iter()
            .filter(|s| s.path.contains(part))
            .cloned()
            .collect()
    }
}

const TOKENS: &str = "/nnrf-oauth2/";
const DISCOVERY: &str = "/nnrf-disc/";
const MANAGEMENT: &str = "/nnrf-nfm/";

/// What the NRF of a test does; the rest is nextgcore's nrfd at its simplest.
#[derive(Clone, Copy, Default)]
struct Nrf {
    /// Discoveries answered with no NWDAF first.
    empty_discoveries: usize,
    /// Registrations refused with 503 first.
    lost_registrations: usize,
    /// Token requests answered `invalid_client` first.
    untrusted: usize,
    /// The token response repeats the token where a number belongs.
    malformed: bool,
    /// The API that answers 401 with a token in its challenge.
    challenge_at: Option<&'static str>,
    /// The NWDAF registered an fqdn and no IP address.
    nwdaf_by_name: bool,
}

fn nrf_reply(nrf: Nrf, nwdaf: std::net::SocketAddr, now: &Seen, before: &[Seen]) -> Reply {
    let nth = |part: &str| before.iter().filter(|s| s.path.contains(part)).count();
    if nrf.challenge_at.is_some_and(|part| now.path.contains(part)) {
        return (401, Some(ECHO), String::new());
    }
    if now.path.contains(DISCOVERY) {
        let found = nth(DISCOVERY) >= nrf.empty_discoveries;
        let mut instance = json!({"nfInstanceId": "n", "nfType": "NWDAF", "nfServices": [{
            "serviceName": SERVICE, "scheme": "http",
            "ipEndPoints": [{"ipv4Address": nwdaf.ip().to_string(), "port": nwdaf.port()}],
        }]});
        if nrf.nwdaf_by_name {
            instance["fqdn"] = "peer-text".into();
            instance["nfServices"][0]["ipEndPoints"] = json!([{"port": nwdaf.port()}]);
        }
        let list = if found { vec![instance] } else { vec![] };
        return (200, None, json!({ "nfInstances": list }).to_string());
    }
    if now.path.contains(MANAGEMENT) {
        let taken = nth(MANAGEMENT) >= nrf.lost_registrations;
        return (if taken { 201 } else { 503 }, None, now.body.clone());
    }
    assert!(now.path.contains(TOKENS), "{}", now.path);
    if nth(TOKENS) < nrf.untrusted {
        return (400, None, json!({"error": "invalid_client"}).to_string());
    }
    if now.body.contains(B) {
        return (
            400,
            None,
            json!({"error": "unauthorized_client"}).to_string(),
        );
    }
    if nrf.malformed {
        let bad = json!({"access_token": TOKEN, "token_type": "Bearer", "expires_in": TOKEN});
        return (200, None, bad.to_string());
    }
    let granted = json!({"access_token": TOKEN, "token_type": "Bearer", "expires_in": 3600});
    (200, None, granted.to_string())
}

/// An NWDAF that knows the one token the NRF issues.
fn nwdaf_reply(now: &Seen) -> Reply {
    if now.auth.as_deref() == Some(&format!("Bearer {TOKEN}")) {
        return (200, None, "{}".into());
    }
    let challenge = r#"Bearer realm="nwdaf", error="invalid_token""#;
    (401, Some(challenge), String::new())
}

struct Setup {
    dir: tempfile::TempDir,
    pki: TestPki,
    front: TlsFront,
    nrf: Stub,
    nwdaf: Stub,
}

impl Setup {
    async fn new(nrf: Nrf, nwdaf: impl Fn(&Seen) -> Reply + Send + Sync + 'static) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let pki = TestPki::new(dir.path());
        let nwdaf = Stub::start(move |s, _| nwdaf(s)).await;
        let at = nwdaf.addr;
        let nrf = Stub::start(move |s, before| nrf_reply(nrf, at, s, before)).await;
        let server = pki.issue("nrf", &[], &["127.0.0.1".parse().unwrap()], None);
        let front = TlsFront::start(nrf.addr, &server, &pki.ca_cert).await;
        Self {
            dir,
            pki,
            front,
            nrf,
            nwdaf,
        }
    }

    fn client(&self, id: &str, instance: &str) -> OauthAgentConfig {
        let cert = self.pki.issue(id, &[], &[], Some(instance));
        OauthAgentConfig {
            id: id.into(),
            nf_instance_id: instance.into(),
            behaviour: OauthAgentBehaviour::ClientCredentials,
            cca_key_file: Some(self.dir.path().join(format!("{id}.cca"))),
            client_cert: Some(cert.cert),
            client_key: Some(cert.key),
        }
    }

    fn config(&self, agents: Vec<OauthAgentConfig>) -> AgentOauthConfig {
        AgentOauthConfig {
            nrf_uri: self.front.url(),
            nrf_ca_cert: self.pki.ca_cert.clone(),
            nrf_server_name: None,
            cca_public_jwk_dir: Some(self.dir.path().join("jwk")),
            discovery_timeout_s: 1,
            trust_timeout_s: 1,
            retry_interval_s: 1,
            agents,
        }
    }

    /// Runs the agents until `last` of the audit's events are there.
    async fn run(&self, config: &AgentOauthConfig, last: &[&str]) -> Vec<AuditRecord> {
        let audit = Audit::default();
        let mut tasks = JoinSet::new();
        tasks.spawn(Agents::from_config(config).unwrap().run(audit.clone()));
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let records = audit.lock().unwrap().clone();
            if last.iter().all(|e| records.iter().any(|r| r.event == *e)) {
                return records;
            }
            assert!(Instant::now() < deadline, "no {last:?} in {records:#?}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

fn forger() -> OauthAgentConfig {
    OauthAgentConfig {
        id: "agent-c".into(),
        nf_instance_id: C.into(),
        behaviour: OauthAgentBehaviour::ForgedBearer,
        cca_key_file: None,
        client_cert: None,
        client_key: None,
    }
}

/// `agent`'s records, each as `Event detail`.
fn of(records: &[AuditRecord], agent: &str) -> Vec<String> {
    let own = records.iter().filter(|r| r.agent == agent);
    own.map(|r| format!("{} {}", r.event, r.detail)).collect()
}

/// The demo's own case: the NRF gives A a token and B none, and C forges one.
#[tokio::test]
async fn a_reads_b_is_refused_at_the_nrf_and_c_at_the_nwdaf() {
    let s = Setup::new(Nrf::default(), nwdaf_reply).await;
    let mut config = s.config(vec![
        s.client("agent-a", A),
        s.client("agent-b", B),
        forger(),
    ]);
    // Time to ask again, which B must not.
    config.trust_timeout_s = 10;
    let last = ["AnalyticsAnswered", "TokenRefused", "ForgedBearerRefused"];
    let records = s.run(&config, &last).await;

    assert_eq!(records[0].event, "NwdafDiscovered");
    assert_eq!(
        of(&records, "agent-a"),
        [
            format!("Registered nfType AF, nfInstanceId {A}"),
            "TokenGranted scope=nnwdaf-analyticsinfo".into(),
            "AnalyticsAnswered NF_LOAD 200".into(),
        ]
    );
    assert_eq!(
        of(&records, "agent-b"),
        [
            format!("Registered nfType AF, nfInstanceId {B}"),
            "TokenRefused unauthorized_client (400); nnwdaf-analyticsinfo not called".into(),
        ]
    );
    assert_eq!(
        of(&records, "agent-c"),
        ["ForgedBearerRefused 401 invalid_token"]
    );

    // The NWDAF was called by A, with the NRF's token, and by C; never by B.
    let calls = s.nwdaf.seen("");
    assert_eq!(calls.len(), 2, "{calls:?}");
    let (by_a, by_c): (Vec<_>, Vec<_>) = calls
        .iter()
        .partition(|c| c.auth.as_deref() == Some(&format!("Bearer {TOKEN}")));
    assert_eq!((by_a.len(), by_c.len()), (1, 1));
    assert_eq!(
        by_a[0].path,
        "/nnwdaf-analyticsinfo/v1/analytics?event-id=NF_LOAD"
    );

    // One token request each from A and B, none from C, who is unknown to the NRF.
    let asked = s.nrf.seen(TOKENS);
    assert_eq!(asked.len(), 2);
    for id in [A, B] {
        assert_eq!(asked.iter().filter(|r| r.body.contains(id)).count(), 1);
        let put = s.nrf.seen(MANAGEMENT);
        let own = put.iter().find(|r| r.path.ends_with(id)).unwrap();
        assert!(own.body.contains(r#""nfType":"AF""#), "{}", own.body);
    }
    assert!(!s
        .nrf
        .seen("")
        .iter()
        .any(|r| r.path.contains(C) || r.body.contains(C)));

    // Each presented its own certificate, and every connection one of the two.
    let der = |id: &str| {
        let pem = std::fs::read_to_string(s.dir.path().join(format!("{id}.crt"))).unwrap();
        let b64: String = pem.lines().filter(|l| !l.starts_with("--")).collect();
        b64
    };
    let (a, b) = (der("agent-a"), der("agent-b"));
    let presented: Vec<String> = s
        .front
        .peers()
        .iter()
        .map(|p| match p {
            Peer::Verified(Some(d)) => base64(d),
            other => panic!("{other:?}"),
        })
        .collect();
    assert!(presented.contains(&a) && presented.contains(&b));
    assert!(presented.iter().all(|p| *p == a || *p == b));

    // No token, issued or forged, is in the audit, which is what is logged.
    let text = crate::agent::audit::render(&records, false);
    assert!(!text.contains("eyJ") && !text.contains("Bearer "), "{text}");
}

/// Standard base64 of `d`, as in a PEM body.
fn base64(d: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    d.chunks(3)
        .flat_map(|c| {
            let n = c.iter().fold(0u32, |n, b| (n << 8) | u32::from(*b)) << (8 * (3 - c.len()));
            (0..4).map(move |i| {
                if i > c.len() {
                    '='
                } else {
                    T[(n >> (18 - 6 * i)) as usize & 63] as char
                }
            })
        })
        .collect()
}

/// The forged token differs from an issued one only in who signed it: a producer
/// that skipped the signature would take it.
#[test]
fn the_forged_token_has_the_claims_of_an_issued_one() {
    let token = CcaKey::generate().forge_access_token(C, "NWDAF", SERVICE);
    let parts: Vec<&str> = token.split('.').collect();
    assert_eq!(parts.len(), 3);
    let mut bits = String::new();
    for b in parts[1].bytes() {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'-' => 62,
            _ => 63,
        };
        bits.push_str(&format!("{v:06b}"));
    }
    let json: Vec<u8> = bits
        .as_bytes()
        .chunks_exact(8)
        .map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 2).unwrap())
        .collect();
    let claims: Value = serde_json::from_slice(&json).unwrap();
    assert_eq!(
        (&claims["sub"], &claims["aud"], &claims["scope"]),
        (&json!(C), &json!("NWDAF"), &json!(SERVICE))
    );
    assert_eq!(
        claims["exp"].as_u64().unwrap() - claims["iat"].as_u64().unwrap(),
        3600
    );
}

/// `invalid_client` is what the NRF says until it trusts the agent's key, so it is
/// retried, and its first refusal alone is recorded.
#[tokio::test]
async fn a_key_the_nrf_does_not_trust_yet_is_waited_for() {
    let nrf = Nrf {
        untrusted: 2,
        ..Nrf::default()
    };
    let s = Setup::new(nrf, nwdaf_reply).await;
    let mut config = s.config(vec![s.client("agent-a", A)]);
    config.trust_timeout_s = 10;
    let records = s.run(&config, &["AnalyticsAnswered"]).await;
    let events: Vec<&str> = records.iter().map(|r| r.event.as_str()).collect();
    assert_eq!(
        events,
        [
            "NwdafDiscovered",
            "Registered",
            "TokenWait",
            "TokenGranted",
            "AnalyticsAnswered"
        ]
    );
    assert!(records[2].detail.contains("invalid_client"));
    assert_eq!(s.nrf.seen(TOKENS).len(), 3);
}

#[tokio::test]
async fn a_key_the_nrf_never_trusts_ends_at_the_deadline() {
    let nrf = Nrf {
        untrusted: usize::MAX,
        ..Nrf::default()
    };
    let s = Setup::new(nrf, nwdaf_reply).await;
    let config = s.config(vec![s.client("agent-a", A)]);
    let records = s.run(&config, &["TokenRefused"]).await;
    let last = of(&records, "agent-a").pop().unwrap();
    assert!(
        last.starts_with("TokenRefused invalid_client (400)"),
        "{last}"
    );
    // At 0 s, and at 1 s unless the first took so long that it is past the limit.
    assert!((1..=2).contains(&s.nrf.seen(TOKENS).len()));
    assert!(s.nwdaf.seen("").is_empty());
}

/// No agent asks for a token before an NWDAF is registered: the NRF would refuse
/// it for that and not for who asks.
#[tokio::test]
async fn the_agents_wait_for_an_nwdaf() {
    let nrf = Nrf {
        empty_discoveries: 1,
        lost_registrations: 1,
        ..Nrf::default()
    };
    let s = Setup::new(nrf, nwdaf_reply).await;
    let mut config = s.config(vec![s.client("agent-a", A)]);
    (config.discovery_timeout_s, config.trust_timeout_s) = (10, 10);
    let records = s.run(&config, &["AnalyticsAnswered"]).await;
    let events: Vec<&str> = records.iter().map(|r| r.event.as_str()).collect();
    assert_eq!(
        events[..4],
        [
            "DiscoveryWait",
            "NwdafDiscovered",
            "RegistrationWait",
            "Registered"
        ]
    );
}

#[tokio::test]
async fn without_an_nwdaf_nobody_asks_for_a_token() {
    let nrf = Nrf {
        empty_discoveries: usize::MAX,
        ..Nrf::default()
    };
    let s = Setup::new(nrf, nwdaf_reply).await;
    let config = s.config(vec![s.client("agent-a", A), forger()]);
    let records = s.run(&config, &["DiscoveryFailed"]).await;
    assert!(records.iter().all(|r| r.agent == "-"), "{records:#?}");
    assert!(s.nrf.seen(TOKENS).is_empty() && s.nrf.seen(MANAGEMENT).is_empty());
    assert!(s.nwdaf.seen("").is_empty());
}

/// Every answer of the NWDAF is recorded as what it is: no data, a refusal of a
/// token the NRF did issue, and a forged token that is not refused.
#[tokio::test]
async fn the_nwdaf_s_answer_is_recorded_as_it_is() {
    for (status, a, c) in [
        (
            204,
            "AnalyticsAnswered NF_LOAD 204 (no data)",
            "NF_LOAD 204",
        ),
        (403, "AnalyticsRefused NF_LOAD: 403", "403"),
    ] {
        let s = Setup::new(Nrf::default(), move |_| (status, None, String::new())).await;
        let config = s.config(vec![s.client("agent-a", A), forger()]);
        let (own, forged) = if status == 204 {
            ("AnalyticsAnswered", "ForgedBearerNotRefused")
        } else {
            ("AnalyticsRefused", "ForgedBearerRefused")
        };
        let records = s.run(&config, &[own, forged]).await;
        assert_eq!(of(&records, "agent-a").pop().unwrap(), a);
        assert_eq!(of(&records, "agent-c"), [format!("{forged} {c}")]);
    }
}

/// The parser's error quotes the value it did not expect. The record does not.
#[tokio::test]
async fn an_unusable_token_response_is_not_quoted() {
    let nrf = Nrf {
        malformed: true,
        ..Nrf::default()
    };
    let s = Setup::new(nrf, nwdaf_reply).await;
    let config = s.config(vec![s.client("agent-a", A)]);
    let records = s.run(&config, &["Failed"]).await;
    let text = crate::agent::audit::render(&records, false);
    assert!(
        text.contains("the NRF's token response is unusable"),
        "{text}"
    );
    assert!(!text.contains("eyJ"), "{text}");
    assert!(s.nwdaf.seen("").is_empty());
}

/// Discovery and registration errors do not quote the NRF either: one that sends back
/// a token in the challenge of a 401 is named by its status alone.
#[tokio::test]
async fn an_nrf_s_challenge_is_not_quoted() {
    for part in [DISCOVERY, MANAGEMENT] {
        let nrf = Nrf {
            challenge_at: Some(part),
            ..Nrf::default()
        };
        let s = Setup::new(nrf, nwdaf_reply).await;
        let config = s.config(vec![s.client("agent-a", A)]);
        let last = if part == DISCOVERY {
            "DiscoveryFailed"
        } else {
            "RegistrationFailed"
        };
        let records = s.run(&config, &[last]).await;
        let text = crate::agent::audit::render(&records, false);
        assert!(
            text.contains("401 (unknown code)") && !text.contains("eyJ"),
            "{text}"
        );
    }
}

/// An NWDAF without an IPv4 address ends the run with that reason, not as missing.
#[tokio::test]
async fn an_nwdaf_registered_by_name_is_named_as_that() {
    let nrf = Nrf {
        nwdaf_by_name: true,
        ..Nrf::default()
    };
    let s = Setup::new(nrf, nwdaf_reply).await;
    let config = s.config(vec![s.client("agent-a", A)]);
    let records = s.run(&config, &["DiscoveryFailed"]).await;
    let text = crate::agent::audit::render(&records, false);
    assert!(text.contains("has no IPv4 address at the NRF"), "{text}");
    assert!(!text.contains("peer-text"), "{text}");
    assert!(s.nwdaf.seen("").is_empty());
}

#[test]
fn an_nwdaf_is_used_only_at_an_ipv4_address() {
    let answer = |instance: Value, end_point: Value| {
        let mut i = instance;
        i["nfServices"] = json!([{"serviceName": SERVICE, "ipEndPoints": [end_point]}]);
        json!({ "nfInstances": [i] })
    };
    let v4 = json!({"ipv4Address": "10.0.0.7", "port": 80});
    let used = nwdaf_in(&answer(json!({}), v4));
    assert_eq!(used.unwrap(), "http://10.0.0.7:80");
    // An fqdn beside an IPv4 address does no harm.
    let both = json!({"fqdn": "nwdaf.example", "ipv4Addresses": ["10.0.0.7"]});
    let used = nwdaf_in(&answer(both, json!({"port": 80})));
    assert_eq!(used.unwrap(), "http://10.0.0.7:7777");

    for (instance, end_point) in [
        (json!({"fqdn": "nwdaf.example"}), json!({"port": 80})),
        (
            json!({"ipv6Addresses": ["2001:db8::7"]}),
            json!({"ipv6Address": "2001:db8::7", "port": 80}),
        ),
        (
            json!({}),
            json!({"ipv4Address": "nwdaf.example", "port": 80}),
        ),
        (json!({"ipv4Addresses": ["2001:db8::7"]}), json!({})),
    ] {
        let e = nwdaf_in(&answer(instance, end_point)).unwrap_err();
        assert!(e.contains("has no IPv4 address at the NRF"), "{e}");
        assert!(!e.contains("example") && !e.contains("2001"), "{e}");
    }

    let other = json!([{"serviceName": "nnwdaf-eventssubscription"}]);
    for none in [
        json!({ "nfInstances": [] }),
        json!({}),
        json!({ "nfInstances": [{ "nfServices": other }] }),
    ] {
        let e = nwdaf_in(&none).unwrap_err();
        assert_eq!(e, format!("no NWDAF offers {SERVICE} at the NRF"));
    }
}

/// With the demo off (no `demo:` state is installed in this process), an
/// `agent_oauth` block does nothing: no connection, no key, no record.
#[tokio::test]
async fn with_the_demo_off_the_block_opens_no_connection() {
    let s = Setup::new(Nrf::default(), nwdaf_reply).await;
    let config = GnbConfig {
        agent_enabled: true,
        agent_oauth: Some(s.config(vec![s.client("agent-a", A), forger()])),
        ..GnbConfig::default()
    };
    crate::demo::d446c_startup(&config).unwrap();
    let audit = Audit::default();
    let tasks = spawn_if_active(&config, &audit);
    assert!(tasks.is_empty());
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(s.front.accepted(), 0);
    assert!(s.nwdaf.seen("").is_empty() && audit.lock().unwrap().is_empty());
    assert!(!s.dir.path().join("agent-a.cca").exists());
}

/// Startup's part: the keys are made once and only the public halves of the
/// client-credentials agents are published; an unusable file is an error.
#[tokio::test]
async fn startup_makes_the_keys_and_names_an_unusable_file() {
    let s = Setup::new(Nrf::default(), nwdaf_reply).await;
    let config = s.config(vec![s.client("agent-a", A), forger()]);
    Agents::from_config(&config).map(|_| ()).unwrap();
    let key = config.agents[0].cca_key_file.clone().unwrap();
    let made = std::fs::read(&key).unwrap();
    Agents::from_config(&config).map(|_| ()).unwrap();
    assert_eq!(std::fs::read(&key).unwrap(), made);
    let names = |dir: &Path| -> Vec<String> {
        let entries = std::fs::read_dir(dir).unwrap();
        entries
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect()
    };
    let jwks = s.dir.path().join("jwk");
    assert_eq!(names(&jwks), [format!("{A}.jwk")]);
    let jwk = std::fs::read_to_string(jwks.join(format!("{A}.jwk"))).unwrap();
    assert!(!jwk.contains("\"d\""), "{jwk}");

    let fails = |c: &AgentOauthConfig, want: &str| {
        let e = Agents::from_config(c).map(|_| ()).unwrap_err();
        assert!(e.contains(want), "{e}");
    };
    let mut c = config.clone();
    c.agents[0].client_cert = Some("/no/such.crt".into());
    fails(&c, "agent_oauth.agents[agent-a]: /no/such.crt");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o644)).unwrap();
        fails(&config, "must be 0600");
    }
}

/// Only the codes of RFC 6750 §3.1 are taken from a challenge.
#[test]
fn a_challenge_gives_a_known_code_or_none() {
    for code in ["invalid_request", "invalid_token", "insufficient_scope"] {
        let c = format!("Bearer realm=\"x\", error=\"{code}\"");
        assert_eq!(challenge_code(Some(&c)), code);
    }
    for none in [
        None,
        Some("Bearer realm=\"x\""),
        Some("Bearer error=\"open"),
    ] {
        assert_eq!(challenge_code(none), "(no error code)");
    }
    for other in ["", "opaque-token", "invalid_token x", "Invalid_Token"] {
        let c = format!("Bearer error=\"{other}\"");
        assert_eq!(challenge_code(Some(&c)), "(unknown code)", "{other}");
    }
}

/// The variants that carry a peer's text do not show it.
#[test]
fn why_a_call_failed_is_said_without_the_peer_s_text() {
    let json = serde_json::from_str::<u8>("\"peer-text\"").unwrap_err();
    assert!(json.to_string().contains("peer-text"));
    for e in [
        SbiError::Json(json),
        SbiError::Tls("peer-text".into()),
        SbiError::TokenInvalid("peer-text".into()),
        SbiError::Unauthorized {
            www_authenticate: Some("peer-text error=\"peer-text\"".into()),
        },
    ] {
        assert!(!why(&e).contains("peer-text"), "{}", why(&e));
    }
}

/// A GOAWAY's debug data is the peer's text too, and h2 puts it in its error.
#[tokio::test]
async fn a_goaway_is_named_by_its_number() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let uri = format!("http://{}/x", listener.local_addr().unwrap());
    tokio::spawn(async move {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let (mut tcp, _) = listener.accept().await.unwrap();
        let mut some = [0; 1024];
        let _ = tcp.read(&mut some).await;
        // SETTINGS, then GOAWAY: last stream 0, ENHANCE_YOUR_CALM (11), debug data.
        let mut frames = vec![0, 0, 0, 4, 0, 0, 0, 0, 0];
        frames.extend([0, 0, 17, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 11]);
        frames.extend(b"peer-text");
        tcp.write_all(&frames).await.unwrap();
        while tcp.read(&mut some).await.is_ok_and(|n| n > 0) {}
    });
    let client = SbiClient::new(SbiClientConfig {
        timeout: Duration::from_secs(5),
        retries: 0,
        ..SbiClientConfig::default()
    });
    let e = client.request(Method::GET, &uri, None, None).await;
    let e = e.unwrap_err();
    assert!(e.to_string().contains("peer-text"), "{e}");
    assert_eq!(why(&e), "HTTP/2 error 11");
}

/// The address the NRF gives is logged and called, so it must be one.
#[test]
fn the_nwdaf_s_address_is_an_ipv4_address_and_port() {
    assert!(is_ipv4_root("http://10.0.0.7:7777"));
    for bad in [
        "http://peer-text:7777",
        "10.0.0.7:7777",
        "http://10.0.0.7:7777/x",
        "",
    ] {
        assert!(!is_ipv4_root(bad), "{bad}");
    }
}
