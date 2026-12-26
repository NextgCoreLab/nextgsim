//! The SEN2 client against an in-process h2c stub standing in for the NRF (NF
//! management, discovery, the token endpoint) and a SenF's `/sen2/v0` routes,
//! and the wire types against nextgcore's sen2/v0 golden fixtures.

use std::collections::VecDeque;
use std::sync::Mutex as StdMutex;

use bytes::{Bytes, BytesMut};
use nextgsim_common::config::Sen2ModelConfig;
use nextgsim_isac::detection::{Detection, DetectionKind};
use serde_json::json;
use tokio::net::TcpListener;

use super::*;
use wire::{WireDetection, MAX_DOPPLER_MPS};

/// nextgcore's sen2/v0 fixtures (`src/bins/nextgcore-senfd/tests/fixtures/
/// sen2-v0/`), vendored byte for byte from NextgCoreLab/nextgcore at
/// fd1908b0 (the sen2/v0 schema, nextgcore#2486): the valid messages a gNB
/// sends or reads, the error bodies it handles, and the polar and Doppler
/// conventions.
fn fixture(name: &str) -> Value {
    let text = match name {
        "setup-request" => include_str!("fixtures/sen2-v0/setup-request.json"),
        "setup-response-idle" => include_str!("fixtures/sen2-v0/setup-response-idle.json"),
        "setup-response-restart-active" => {
            include_str!("fixtures/sen2-v0/setup-response-restart-active.json")
        }
        "report" => include_str!("fixtures/sen2-v0/report.json"),
        "report-poll" => include_str!("fixtures/sen2-v0/report-poll.json"),
        "directive-activate" => include_str!("fixtures/sen2-v0/directive-activate.json"),
        "directive-deactivate" => include_str!("fixtures/sen2-v0/directive-deactivate.json"),
        "directive-params" => include_str!("fixtures/sen2-v0/directive-params.json"),
        "directive-unknown-commands" => {
            include_str!("fixtures/sen2-v0/directive-unknown-commands.json")
        }
        // NextgCoreLab/nextgcore#2500 at 8514b7b5 (sen2/v0 §5.4, open when
        // vendored): re-vendor when it merges.
        "directive-hint" => include_str!("fixtures/sen2-v0/directive-hint.json"),
        "error-409-setup-required" => {
            include_str!("fixtures/sen2-v0/error-409-setup-required.json")
        }
        "error-429-report-rate-exceeded" => {
            include_str!("fixtures/sen2-v0/error-429-report-rate-exceeded.json")
        }
        "error-413-max-json-size-exceeded" => {
            include_str!("fixtures/sen2-v0/error-413-max-json-size-exceeded.json")
        }
        "error-500-insufficient-resources" => {
            include_str!("fixtures/sen2-v0/error-500-insufficient-resources.json")
        }
        "report-after-gap" => include_str!("fixtures/sen2-v0/report-after-gap.json"),
        "conventions/polar-doppler" => {
            include_str!("fixtures/sen2-v0/conventions/polar-doppler.json")
        }
        other => panic!("no fixture {other}"),
    };
    serde_json::from_str(text).unwrap()
}

#[derive(Debug, Clone)]
struct Seen {
    method: String,
    path: String,
    auth: Option<String>,
    body: Bytes,
}

type Handler = Arc<dyn Fn(&Seen, &str) -> (u16, String) + Send + Sync>;

/// One stub on 127.0.0.1:0 answering every request through `handler`, which is
/// also told the stub's own base URI (for the discovery answer).
struct Stub {
    base: String,
    seen: Arc<StdMutex<Vec<Seen>>>,
}

impl Stub {
    async fn start(handler: impl Fn(&Seen, &str) -> (u16, String) + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let seen = Arc::new(StdMutex::new(Vec::new()));
        let handler: Handler = Arc::new(handler);
        let (seen2, base2) = (seen.clone(), base.clone());
        tokio::spawn(async move {
            while let Ok((sock, _)) = listener.accept().await {
                let (handler, seen, base) = (handler.clone(), seen2.clone(), base2.clone());
                tokio::spawn(async move {
                    let Ok(mut conn) = h2::server::handshake(sock).await else {
                        return;
                    };
                    while let Some(Ok((req, mut respond))) = conn.accept().await {
                        let (handler, seen, base) = (handler.clone(), seen.clone(), base.clone());
                        tokio::spawn(async move {
                            let (parts, mut body) = req.into_parts();
                            let mut buf = BytesMut::new();
                            while let Some(Ok(c)) = body.data().await {
                                let _ = body.flow_control().release_capacity(c.len());
                                buf.extend_from_slice(&c);
                            }
                            let s = Seen {
                                method: parts.method.to_string(),
                                path: parts
                                    .uri
                                    .path_and_query()
                                    .map_or_else(String::new, |p| p.as_str().to_string()),
                                auth: parts
                                    .headers
                                    .get("authorization")
                                    .and_then(|v| v.to_str().ok())
                                    .map(str::to_string),
                                body: buf.freeze(),
                            };
                            seen.lock().unwrap().push(s.clone());
                            let (status, body) = handler(&s, &base);
                            let resp = http::Response::builder()
                                .status(status)
                                .header("content-type", "application/json")
                                .body(())
                                .unwrap();
                            if let Ok(mut send) = respond.send_response(resp, false) {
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

    fn on(&self, path: &str) -> Vec<Seen> {
        self.seen().into_iter().filter(|s| s.path == path).collect()
    }

    fn reports(&self) -> Vec<Value> {
        self.on(wire::REPORTS_PATH)
            .iter()
            .map(|s| serde_json::from_slice(&s.body).unwrap())
            .collect()
    }
}

const TOKEN: &str = "tok-sen2";

/// A scripted SenF behind a conformant NRF. Each setup and each report takes
/// the next scripted answer; once a script runs out, the answer is 200 with
/// the last directive's state and period and no commands (setup: IDLE at
/// 500 ms).
#[derive(Clone)]
struct SenF {
    setup: Arc<StdMutex<VecDeque<(u16, Value)>>>,
    reports: Arc<StdMutex<VecDeque<(u16, Value)>>>,
    last: Arc<StdMutex<Value>>,
    token_status: u16,
}

impl SenF {
    fn new() -> Self {
        Self {
            setup: Arc::new(StdMutex::new(VecDeque::new())),
            reports: Arc::new(StdMutex::new(VecDeque::new())),
            last: Arc::new(StdMutex::new(directive("IDLE", 500, json!([])))),
            token_status: 200,
        }
    }

    fn setup_answers(self, a: &[(u16, Value)]) -> Self {
        self.setup.lock().unwrap().extend(a.iter().cloned());
        self
    }

    fn report_answers(self, a: &[(u16, Value)]) -> Self {
        self.reports.lock().unwrap().extend(a.iter().cloned());
        self
    }

    /// `answer`, remembered as the last directive when it is one.
    fn answer(&self, answer: (u16, Value)) -> (u16, String) {
        if answer.0 == 200 && answer.1.get("state").is_some() {
            let mut d = answer.1.clone();
            d["commands"] = json!([]);
            *self.last.lock().unwrap() = d;
        }
        (answer.0, answer.1.to_string())
    }

    fn handler(self) -> impl Fn(&Seen, &str) -> (u16, String) + Send + Sync + 'static {
        move |s, base| {
            if s.path.starts_with("/nnrf-nfm/v1/nf-instances/") {
                (201, "{}".into())
            } else if s.path.starts_with("/nnrf-disc/v1/nf-instances") {
                let (host, port) = base.trim_start_matches("http://").split_once(':').unwrap();
                (
                    200,
                    json!({"nfInstances": [{"nfType": "SENF", "nfServices": [
                        {"serviceName": "nsenf-sensing"},
                        {"serviceName": "sen2", "scheme": "http",
                         "ipEndPoints": [{"ipv4Address": host, "port": port.parse::<u16>().unwrap()}]}]}]})
                    .to_string(),
                )
            } else if s.path == nextgsim_sbi_client::TOKEN_PATH {
                if self.token_status != 200 {
                    return (self.token_status, r#"{"error":"invalid_scope"}"#.into());
                }
                (
                    200,
                    format!(
                        r#"{{"access_token":"{TOKEN}","token_type":"Bearer","expires_in":3600,"scope":"sen2"}}"#
                    ),
                )
            } else if s.path == wire::SETUP_PATH {
                let next = self.setup.lock().unwrap().pop_front();
                self.answer(next.unwrap_or((200, directive("IDLE", 500, json!([])))))
            } else if s.path == wire::REPORTS_PATH {
                let next = self.reports.lock().unwrap().pop_front();
                let last = self.last.lock().unwrap().clone();
                self.answer(next.unwrap_or((200, last)))
            } else {
                (404, String::new())
            }
        }
    }
}

fn directive(state: &str, period: u64, commands: Value) -> Value {
    json!({"state": state, "reportPeriodMs": period, "commands": commands})
}

fn activate() -> (u16, Value) {
    (
        200,
        directive(
            "ACTIVE",
            500,
            json!([{"type": "ACTIVATE", "reportPeriodMs": 500}]),
        ),
    )
}

fn active_setup() -> (u16, Value) {
    (200, directive("ACTIVE", 100, json!([])))
}

fn config(nrf: &str, senf: Option<&str>, key_dir: &std::path::Path) -> GnbConfig {
    GnbConfig {
        nci: 0x10,
        isac_enabled: true,
        sen2: Some(Sen2Config {
            nrf_uri: nrf.to_string(),
            senf_uri: senf.map(str::to_string),
            nf_instance_id: "6b1d7e3c-0000-4000-8000-000000000713".into(),
            nf_address: None,
            sene_id: "gnb-west".into(),
            position_enu_m: [-60.0, 0.0, 10.0],
            sensing_range_m: 90.0,
            model: Sen2ModelConfig {
                pd: 1.0,
                fa_rate: 0.0,
                ..Sen2ModelConfig::default()
            },
            seed: 469,
            cca_key_file: key_dir.join("sen2.key"),
            cca_public_jwk_dir: None,
            link_consent: None,
        }),
        ..GnbConfig::default()
    }
}

/// A drone 40 m up, `x` m east of the origin, flying west at 5 m/s.
fn drone(x: f64) -> ScenePoint {
    ScenePoint {
        position: Vector3::new(x, 20.0, 40.0),
        velocity: Some(Vector3::new(-5.0, 0.0, 0.0)),
    }
}

/// A client against a fresh stub, and the stub. `configured_senf`: the stub is
/// named as the SenF; otherwise it is discovered at the NRF.
async fn client(senf: SenF, configured_senf: bool) -> (Sen2Client, Stub, tempfile::TempDir) {
    let stub = Stub::start(senf.handler()).await;
    let dir = tempfile::tempdir().unwrap();
    let senf_uri = configured_senf.then(|| stub.base.clone());
    let c = Sen2Client::new(&config(&stub.base, senf_uri.as_deref(), dir.path())).unwrap();
    (c, stub, dir)
}

#[derive(Debug)]
struct Deny;

impl SensingPolicy for Deny {
    fn authorize(&self, _: &SensingConsumer, _: &SensingApiRequest) -> PolicyDecision {
        PolicyDecision::Deny {
            reason: "no consent".into(),
        }
    }
}

const FC: f64 = 3.5e9;

fn detection(az_engine_deg: f64, doppler_hz: Option<f64>) -> Detection {
    Detection {
        range_m: 63.21,
        az_deg: az_engine_deg,
        el_deg: 12.4,
        doppler_hz,
        sigma_range_m: 0.5,
        sigma_az_deg: 0.3,
        sigma_el_deg: 0.3,
        sigma_doppler_hz: doppler_hz.map(|_| wire::sigma_mps_to_hz(0.2, FC)),
        kind: DetectionKind::Ghost,
    }
}

// ---- the wire, against the fixtures ----------------------------------------

/// The encoder produces `report.json` member for member: a bearing from the
/// engine's east-based azimuth, a receding-positive `dopplerMps` from the
/// engine's approaching-positive Hz, `sigma.dopplerMps` exactly when there is
/// a Doppler, and no kind.
#[test]
fn the_encoder_produces_the_report_fixture() {
    // report.json: azDeg 47.9 (bearing) is engine 42.1; dopplerMps -4.1 m/s
    // (approaching) is +2 * 4.1 * fc / c Hz.
    let f_hz = 2.0 * 4.1 * FC / 299_792_458.0;
    let first = detection(90.0 - 47.9, Some(f_hz));
    let second = Detection {
        range_m: 81.7,
        el_deg: 2.1,
        ..detection(90.0 - -133.0, None)
    };
    let r = Report::new("gnb-west", 42, 1_797_595_200_000, &[first, second], FC);
    let got = serde_json::to_value(&r).unwrap();
    let want = fixture("report");
    assert_json_near(&got, &want, "");
    // A poll.
    let poll =
        serde_json::to_value(Report::new("gnb-west", 43, 1_797_595_201_000, &[], FC)).unwrap();
    assert_eq!(poll, fixture("report-poll"));
}

/// `got` equals `want` member for member, numbers within 1e-9.
fn assert_json_near(got: &Value, want: &Value, at: &str) {
    match (got, want) {
        (Value::Object(g), Value::Object(w)) => {
            let mut gk: Vec<&String> = g.keys().collect();
            let mut wk: Vec<&String> = w.keys().collect();
            gk.sort();
            wk.sort();
            assert_eq!(gk, wk, "members at {at:?}");
            for k in wk {
                assert_json_near(&g[k], &w[k], &format!("{at}/{k}"));
            }
        }
        (Value::Array(g), Value::Array(w)) => {
            assert_eq!(g.len(), w.len(), "length at {at:?}");
            for (i, (a, b)) in g.iter().zip(w).enumerate() {
                assert_json_near(a, b, &format!("{at}/{i}"));
            }
        }
        (Value::Number(g), Value::Number(w)) => {
            let (g, w) = (g.as_f64().unwrap(), w.as_f64().unwrap());
            assert!((g - w).abs() < 1e-9, "{at}: {g} != {w}");
        }
        (g, w) => assert_eq!(g, w, "at {at:?}"),
    }
}

/// The setup the client sends for the fixture's SenE is `setup-request.json`.
#[test]
fn the_setup_request_is_the_fixture() {
    let dir = tempfile::tempdir().unwrap();
    let c = Sen2Client::new(&config("http://127.0.0.1:1", None, dir.path())).unwrap();
    assert_json_near(
        &serde_json::to_value(c.setup_request()).unwrap(),
        &fixture("setup-request"),
        "",
    );
    // And the fixture parses as the request type (no member the gNB lacks).
    let _: SetupRequest = serde_json::from_value(fixture("setup-request")).unwrap();
    let _: Report = serde_json::from_value(fixture("report")).unwrap();
    // A gap in seq is valid (sen2/v0 §4.1): the client moves seq on for
    // every report posted, answered or not.
    let gap: Report = serde_json::from_value(fixture("report-after-gap")).unwrap();
    assert_eq!(gap.seq, 47);
}

/// sen2/v0 §2's conventions, end to end through the engine and the encoder:
/// for each truth case in `conventions/polar-doppler.json`, a noise-free
/// detection stage at the fixture's SenE position, encoded, gives the
/// expected rangeM, azDeg (the bearing from north, clockwise, -180 not 180),
/// elDeg and dopplerMps (dr/dt, positive receding).
#[test]
fn the_polar_doppler_conventions_hold() {
    let conv = fixture("conventions/polar-doppler");
    let enu = |v: &Value| {
        Vector3::new(
            v["e"].as_f64().unwrap(),
            v["n"].as_f64().unwrap(),
            v["u"].as_f64().unwrap(),
        )
    };
    let sensor = enu(&conv["senePositionEnuM"]);
    let model = DetectionModel {
        sigma_range_m: 0.0,
        sigma_az_deg: 0.0,
        sigma_el_deg: 0.0,
        // Above zero, or the encoder omits the Doppler; 1e-9 Hz is 4e-11 m/s.
        sigma_doppler_hz: 1e-9,
        carrier_hz: FC,
        pd: 1.0,
        fa_rate: 0.0,
        ghost_rate: 0.0,
        ghost_extra_range_m: 0.0,
        max_range_m: 1_000.0,
    };
    let cases = conv["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 6);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let point = ScenePoint {
            position: enu(&case["positionEnuM"]),
            velocity: Some(enu(&case["velocityEnuMps"])),
        };
        let mut stage = DetectionStage::new(model.clone(), 1).unwrap();
        let d = stage.detect(sensor, &[point]);
        assert_eq!(d.len(), 1, "{name}");
        let report = serde_json::to_value(Report::new("g", 0, 0, &d, FC)).unwrap();
        let got = &report["detections"][0];
        let want = &case["expected"];
        for k in ["rangeM", "azDeg", "elDeg", "dopplerMps"] {
            let (g, w) = (got[k].as_f64(), want[k].as_f64().unwrap());
            assert!(
                g.is_some_and(|g| (g - w).abs() < 1e-6),
                "{name}: {k} {g:?}, want {w}"
            );
        }
    }
}

/// Every directive fixture decodes: unknown commands, HINT and unknown members
/// inside a command are ignored.
#[test]
fn the_directive_fixtures_decode() {
    let d: Directive = serde_json::from_value(fixture("setup-response-idle")).unwrap();
    assert_eq!(
        (d.state, d.report_period_ms, d.commands.len()),
        (SeneState::Idle, 1000, 0)
    );
    let d: Directive = serde_json::from_value(fixture("setup-response-restart-active")).unwrap();
    assert_eq!(d.state, SeneState::Active);
    assert_eq!(
        d.commands,
        [Command::Activate {
            report_period_ms: Some(100)
        }]
    );
    let d: Directive = serde_json::from_value(fixture("directive-deactivate")).unwrap();
    assert_eq!(d.state, SeneState::Idle);
    assert_eq!(d.commands, [Command::Deactivate {}]);
    let d: Directive = serde_json::from_value(fixture("directive-params")).unwrap();
    assert_eq!(
        d.commands,
        [Command::Params {
            report_period_ms: Some(200),
            max_detections: Some(16)
        }]
    );
    let d: Directive = serde_json::from_value(fixture("directive-unknown-commands")).unwrap();
    assert_eq!(
        d.commands,
        [
            Command::Hint {
                body: json!({"reservedFor": "nextgsim-451"})
                    .as_object()
                    .unwrap()
                    .clone()
            },
            Command::Unknown,
            Command::Activate {
                report_period_ms: Some(100)
            }
        ]
    );
    let _: Directive = serde_json::from_value(fixture("directive-activate")).unwrap();
    assert!(wire::directive_of(b"").is_err());
    assert!(wire::directive_of(br#"{"state":"SLEEPING","reportPeriodMs":1}"#).is_err());
    let body = fixture("error-409-setup-required").to_string();
    assert_eq!(
        wire::cause_of(body.as_bytes()).as_deref(),
        Some(wire::SETUP_REQUIRED)
    );
    assert_eq!(wire::cause_of(b"not json"), None);
}

/// Bearings: engine east (0) is 90, north (90) is 0, west is -90, south is
/// -180 (the range is [-180, 180)).
#[test]
fn engine_azimuths_become_bearings() {
    assert!((wire::bearing_deg(0.0) - 90.0).abs() < 1e-12);
    assert!(wire::bearing_deg(90.0).abs() < 1e-12);
    assert!((wire::bearing_deg(180.0) + 90.0).abs() < 1e-12);
    assert!((wire::bearing_deg(-180.0) + 90.0).abs() < 1e-12);
    assert!((wire::bearing_deg(-90.0) + 180.0).abs() < 1e-12);
    assert!((wire::bearing_deg(-170.0) + 100.0).abs() < 1e-12);
    for a in [-180.0, -90.5, 0.0, 33.3, 179.99] {
        let b = wire::bearing_deg(a);
        assert!((-180.0..180.0).contains(&b), "{a} -> {b}");
    }
}

/// A Doppler senfd would refuse is omitted with its sigma; the rest of the
/// detection is kept.
#[test]
fn an_out_of_range_doppler_is_omitted() {
    let too_fast = 2.0 * (MAX_DOPPLER_MPS + 1.0) * FC / 299_792_458.0;
    let w = WireDetection::from_detection(3, &detection(10.0, Some(too_fast)), FC);
    assert_eq!((w.doppler_mps, w.sigma.doppler_mps), (None, None));
    assert_eq!(w.detection_id, 3);
    let at_limit = 2.0 * MAX_DOPPLER_MPS * FC / 299_792_458.0;
    let w = WireDetection::from_detection(0, &detection(10.0, Some(at_limit)), FC);
    assert!((w.doppler_mps.unwrap() + MAX_DOPPLER_MPS).abs() < 1e-9);
    let mut zero_sigma = detection(10.0, Some(1.0));
    zero_sigma.sigma_doppler_hz = Some(0.0);
    let w = WireDetection::from_detection(0, &zero_sigma, FC);
    assert_eq!((w.doppler_mps, w.sigma.doppler_mps), (None, None));
    let w = WireDetection::from_detection(0, &detection(10.0, Some(f64::NAN)), FC);
    assert_eq!(w.doppler_mps, None);
    let all = [
        detection(10.0, Some(too_fast)),
        detection(10.0, Some(at_limit)),
        zero_sigma,
        detection(10.0, Some(f64::NAN)),
        detection(10.0, None),
    ];
    assert_eq!(wire::doppler_omitted(&all, FC), 3);
}

/// sen2/v0 §4.2: what the SenE drops (a range beyond sensingRangeM) or trims
/// (a Doppler beyond ±300 m/s) rather than send is counted in `sen2-status`.
/// With Pd 1 and no false alarms or ghosts, each report's two targets are
/// either posted or counted as dropped.
#[tokio::test]
async fn range_drops_and_doppler_omissions_are_counted() {
    let senf = SenF::new().setup_answers(&[active_setup()]);
    let (mut c, stub, _dir) = client(senf, true).await;
    c.step(&[], 0).await;
    // 89.9 m from the sensor at (-60, 0, 10): sigma 0.5 puts it past 90
    // often. And a fast drone (400 m/s radial), in range.
    let edge = ScenePoint {
        position: Vector3::new(29.9, 0.0, 10.0),
        velocity: None,
    };
    let fast = ScenePoint {
        position: Vector3::new(-60.0, 30.0, 10.0),
        velocity: Some(Vector3::new(0.0, 400.0, 0.0)),
    };
    let mut posted = 0;
    for i in 0..40 {
        c.step(&[edge, fast], 100 * (i + 1)).await;
    }
    let mut fast_seen = 0;
    for r in stub.reports() {
        for d in r["detections"].as_array().unwrap() {
            posted += 1;
            assert!(d.get("dopplerMps").is_none() && d["sigma"].get("dopplerMps").is_none());
            if (d["rangeM"].as_f64().unwrap() - 30.0).abs() < 5.0 {
                fast_seen += 1;
            }
        }
    }
    let s = c.status().lock().unwrap().clone();
    assert_eq!(posted + s.dropped_beyond_range, 80, "{s:?}");
    assert!(
        s.dropped_beyond_range > 0,
        "the edge point fell past 90 at least once"
    );
    assert_eq!(s.doppler_omitted, fast_seen);
    assert_eq!(fast_seen, 40);
}

#[test]
fn the_senf_is_found_by_its_sen2_service() {
    let r = json!({"nfInstances": [
        {"nfType": "SENF", "ipv4Addresses": ["10.0.0.1"],
         "nfServices": [{"serviceName": "nsenf-sensing"}]},
        {"nfType": "SENF", "nfServices": [{"serviceName": "sen2", "scheme": "https",
            "ipEndPoints": [{"ipv4Address": "10.0.0.2", "port": 8443}]}]}]});
    assert_eq!(
        senf_from_search_result(&r).as_deref(),
        Some("https://10.0.0.2:8443")
    );
    let r = json!({"nfInstances": [{"ipv4Addresses": ["10.0.0.3"],
        "nfServices": [{"serviceName": "sen2"}]}]});
    assert_eq!(
        senf_from_search_result(&r).as_deref(),
        Some("http://10.0.0.3:7777")
    );
    let r = json!({"nfInstances": [{"ipv4Addresses": ["10.0.0.4"],
        "nfServices": [{"serviceName": "nsenf-sensing"}]}]});
    assert_eq!(senf_from_search_result(&r), None);
    assert_eq!(senf_from_search_result(&json!({})), None);
}

#[test]
fn every_sen2_field_is_validated() {
    let dir = tempfile::tempdir().unwrap();
    let good = config("http://nrf", None, dir.path()).sen2.unwrap();
    assert!(validate_config(&good).is_ok());
    type Mutate = fn(&mut Sen2Config);
    let cases: [(&str, Mutate); 18] = [
        ("sen2.nrf_uri", |c| c.nrf_uri = " ".into()),
        ("sen2.senf_uri", |c| c.senf_uri = Some(String::new())),
        ("sen2.sene_id", |c| c.sene_id = String::new()),
        ("sen2.sene_id", |c| c.sene_id = "a".repeat(65)),
        ("sen2.sene_id", |c| c.sene_id = "gnb west".into()),
        ("sen2.sene_id", |c| c.sene_id = "gnb/west".into()),
        ("sen2.nf_instance_id", |c| c.nf_instance_id = String::new()),
        ("sen2.nf_address", |c| c.nf_address = Some(String::new())),
        ("sen2.nf_address", |c| c.nf_address = Some("gnb".into())),
        ("sen2.position_enu_m", |c| c.position_enu_m[1] = f64::NAN),
        ("sen2.position_enu_m", |c| c.position_enu_m[2] = 100_001.0),
        ("sen2.sensing_range_m", |c| c.sensing_range_m = 0.0),
        ("sen2.sensing_range_m", |c| c.sensing_range_m = 10_001.0),
        ("sen2.model.sigma_range_m", |c| c.model.sigma_range_m = 0.0),
        ("sen2.model.sigma_az_deg", |c| c.model.sigma_az_deg = 91.0),
        ("sen2.model.sigma_el_deg", |c| c.model.sigma_el_deg = -1.0),
        ("sen2.model.sigma_doppler_mps", |c| {
            c.model.sigma_doppler_mps = 101.0
        }),
        ("sen2: pd", |c| c.model.pd = 2.0),
    ];
    for (want, mutate) in cases {
        let mut c = good.clone();
        mutate(&mut c);
        let err = validate_config(&c).expect_err(want);
        assert!(err.starts_with(want), "{want}: {err}");
    }
    let mut edge = good.clone();
    edge.sene_id = format!("{}.-_9", "Z".repeat(60));
    edge.position_enu_m = [100_000.0, -100_000.0, 0.0];
    edge.sensing_range_m = 10_000.0;
    assert!(validate_config(&edge).is_ok());
}

#[test]
fn startup_accepts_no_block_and_ignores_one_with_isac_off() {
    let dir = tempfile::tempdir().unwrap();
    assert!(prepare_startup(&GnbConfig::default()).is_ok());
    let mut off = config("http://nrf", None, dir.path());
    off.isac_enabled = false;
    off.sen2.as_mut().unwrap().sene_id = String::new();
    assert!(prepare_startup(&off).is_ok(), "ignored, so not validated");
    assert!(!dir.path().join("sen2.key").exists(), "and no key made");
    let mut bad = config("http://nrf", None, dir.path());
    bad.sen2.as_mut().unwrap().sensing_range_m = -1.0;
    assert!(prepare_startup(&bad).is_err());
    assert!(prepare_startup(&config("http://nrf", None, dir.path())).is_ok());
    assert!(dir.path().join("sen2.key").exists());
}

#[cfg(unix)]
#[test]
fn a_key_file_others_can_read_is_refused() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let cfg = config("http://nrf", None, dir.path());
    let key = dir.path().join("sen2.key");
    std::fs::write(&key, b"x").unwrap();
    std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o644)).unwrap();
    let err = Sen2Client::new(&cfg).err().expect("refused");
    assert!(err.contains("mode 644"), "{err}");
}

#[test]
fn periods_are_clamped_and_the_cell_id_is_nine_hex_digits() {
    assert_eq!(clamp_period(0), MIN_REPORT_PERIOD_MS);
    assert_eq!(clamp_period(49), 50);
    assert_eq!(clamp_period(200), 200);
    assert_eq!(clamp_period(u64::MAX), MAX_REPORT_PERIOD_MS);
    assert_eq!(nr_cell_id(0x10), "000000010");
    assert_eq!(nr_cell_id(u64::MAX), "FFFFFFFFF");
}

#[test]
fn the_backoff_jitter_adds_at_most_a_quarter() {
    for _ in 0..100 {
        let j = jittered(Duration::from_secs(8));
        assert!(
            j >= Duration::from_secs(8) && j < Duration::from_secs(10),
            "{j:?}"
        );
    }
    assert_eq!(jittered(Duration::from_millis(3)), Duration::from_millis(3));
}

#[test]
fn cli_without_a_client_says_so_and_leaves_other_commands() {
    assert!(route_cli("status").is_none());
    assert!(route_cli("").is_none());
    let err = route_cli("isac-config sideways").unwrap().unwrap_err();
    assert!(err.starts_with("usage:"), "{err}");
    // No client in a unit-test process (HANDLE is set only by `spawn`).
    if HANDLE.get().is_none() {
        assert!(route_cli("sen2-status").unwrap().is_err());
        assert!(route_cli("isac-config enable").unwrap().is_err());
    }
}

// ---- the client against the stub -----------------------------------------

/// Registration, discovery and a token for SENF/sen2, then setup in IDLE; IDLE
/// polls carry nothing until a directive ACTIVATEs; ACTIVE reports carry the
/// scene's detections with the bearer token.
#[tokio::test]
async fn setup_then_idle_then_activate_then_report() {
    let senf = SenF::new().report_answers(&[activate()]);
    let (mut c, stub, _dir) = client(senf, false).await;
    let scene = [drone(0.0)];

    assert_eq!(c.step(&scene, 1000).await, Outcome::SetUp);
    assert_eq!(c.state(), Some(SeneState::Idle));
    assert_eq!(c.period_ms(), 500);
    let seen = stub.seen();
    let reg = seen
        .iter()
        .find(|s| s.method == "PUT")
        .expect("registration");
    assert_eq!(
        serde_json::from_slice::<Value>(&reg.body).unwrap()["nfType"],
        "AF"
    );
    let disc = seen
        .iter()
        .find(|s| s.path.starts_with("/nnrf-disc/"))
        .expect("discovery");
    assert!(
        disc.path.contains("target-nf-type=SENF") && disc.path.contains("service-names=sen2"),
        "{}",
        disc.path
    );
    let form =
        String::from_utf8_lossy(&stub.on(nextgsim_sbi_client::TOKEN_PATH)[0].body).to_string();
    assert!(
        form.contains("scope=sen2") && form.contains("targetNfType=SENF"),
        "{form}"
    );
    let setup = &stub.on(wire::SETUP_PATH)[0];
    assert_eq!(setup.auth.as_deref(), Some(&*format!("Bearer {TOKEN}")));

    // IDLE: a poll, whose directive activates.
    assert_eq!(
        c.step(&scene, 1500).await,
        Outcome::Sent {
            status: 200,
            detections: 0
        }
    );
    assert_eq!(c.state(), Some(SeneState::Active));
    // ACTIVE: the drone, detected (pd 1).
    assert_eq!(
        c.step(&scene, 2000).await,
        Outcome::Sent {
            status: 200,
            detections: 1
        }
    );
    let reports = stub.reports();
    assert_eq!(reports.len(), 2);
    assert_eq!(reports[0]["detections"], json!([]));
    assert_eq!(
        (reports[0]["seq"].as_u64(), reports[1]["seq"].as_u64()),
        (Some(0), Some(1))
    );
    assert_eq!(reports[1]["tMs"], 2000);
    let det = &reports[1]["detections"][0];
    // The drone is at (0, 20, 40) and the sensor at (-60, 0, 10).
    let (de, dn, du) = (60.0f64, 20.0f64, 30.0f64);
    let true_range = (de * de + dn * dn + du * du).sqrt();
    assert!(
        (det["rangeM"].as_f64().unwrap() - true_range).abs() < 3.0,
        "{det}"
    );
    let bearing = de.atan2(dn).to_degrees();
    assert!(
        (det["azDeg"].as_f64().unwrap() - bearing).abs() < 2.0,
        "{det} vs bearing {bearing}"
    );
    // The drone is east of the sensor and flies west: the range shrinks.
    assert!(det["dopplerMps"].as_f64().unwrap() < 0.0, "{det}");
    // The configured 0.2 m/s survives the engine's Hz and back.
    assert!(
        (det["sigma"]["dopplerMps"].as_f64().unwrap() - 0.2).abs() < 1e-9,
        "{det}"
    );
    assert!((det["sigma"]["rangeM"].as_f64().unwrap() - 0.5).abs() < 1e-12);
    for r in stub.on(wire::REPORTS_PATH) {
        assert_eq!(r.auth.as_deref(), Some(&*format!("Bearer {TOKEN}")));
    }
    let s = c.status().lock().unwrap().clone();
    assert_eq!(
        (s.state.as_str(), s.setups, s.reports_sent, s.reports_failed),
        ("ACTIVE", 1, 2, 0)
    );
    assert_eq!(s.senf.as_deref(), Some(&*stub.base));
}

/// A restarted gNB's setup answer can carry ACTIVE and an ACTIVATE: the first
/// period after it reports at once.
#[tokio::test]
async fn a_setup_can_start_active() {
    let senf = SenF::new().setup_answers(&[(200, fixture("setup-response-restart-active"))]);
    let (mut c, stub, _dir) = client(senf, true).await;
    assert_eq!(c.step(&[], 0).await, Outcome::SetUp);
    assert_eq!((c.state(), c.period_ms()), (Some(SeneState::Active), 100));
    assert!(matches!(
        c.step(&[drone(0.0)], 100).await,
        Outcome::Sent { detections: 1, .. }
    ));
    assert_eq!(stub.reports()[0]["seq"], 0);
}

/// Nothing in a report names a UE: only the contract's members, at every
/// level. A configured SenF is not discovered.
#[tokio::test]
async fn reports_carry_only_the_contract_keys() {
    let senf = SenF::new().setup_answers(&[active_setup()]);
    let (mut c, stub, _dir) = client(senf, true).await;
    c.step(&[], 0).await;
    for i in 0..20u32 {
        c.step(
            &[drone(-50.0 + f64::from(i)), drone(-100.0)],
            100 * u64::from(i),
        )
        .await;
    }
    let keys = |v: &Value| -> Vec<String> {
        let mut k: Vec<String> = v.as_object().unwrap().keys().cloned().collect();
        k.sort();
        k
    };
    let reports = stub.reports();
    assert_eq!(reports.len(), 20);
    for r in reports {
        assert_eq!(keys(&r), ["detections", "seneId", "seq", "tMs"]);
        for d in r["detections"].as_array().unwrap() {
            for k in keys(d) {
                assert!(
                    [
                        "azDeg",
                        "detectionId",
                        "dopplerMps",
                        "elDeg",
                        "rangeM",
                        "sigma"
                    ]
                    .contains(&k.as_str()),
                    "{k}"
                );
            }
            assert!(d["rangeM"].as_f64().unwrap() <= 90.0);
            assert_eq!(
                d.get("dopplerMps").is_some(),
                d["sigma"].get("dopplerMps").is_some()
            );
        }
    }
    assert!(!stub
        .seen()
        .iter()
        .any(|s| s.path.starts_with("/nnrf-disc/")));
}

/// A 409 SETUP_REQUIRED drops the session; the next period sets up again and
/// seq restarts at 0.
#[tokio::test]
async fn a_409_sets_up_again() {
    let senf = SenF::new()
        .setup_answers(&[active_setup(), active_setup()])
        .report_answers(&[(409, fixture("error-409-setup-required"))]);
    let (mut c, stub, _dir) = client(senf, true).await;
    assert_eq!(c.step(&[], 0).await, Outcome::SetUp);
    assert_eq!(c.step(&[], 100).await, Outcome::SetupRequired);
    assert_eq!(c.state(), None);
    assert_eq!(c.status().lock().unwrap().state, "NOT_SET_UP");
    assert_eq!(c.step(&[], 200).await, Outcome::SetUp);
    c.step(&[], 300).await;
    assert_eq!(stub.on(wire::SETUP_PATH).len(), 2);
    let seqs: Vec<u64> = stub
        .reports()
        .iter()
        .map(|r| r["seq"].as_u64().unwrap())
        .collect();
    assert_eq!(seqs, [0, 0]);
    let s = c.status().lock().unwrap().clone();
    assert_eq!((s.setups, s.reports_failed), (2, 1));
}

/// A refused or failed report is dropped, never retried, the session stands,
/// and seq moves on (a gap, never a repeat of a report senfd may hold).
#[tokio::test]
async fn a_refused_report_is_dropped_and_seq_moves_on() {
    let senf = SenF::new()
        .setup_answers(&[active_setup()])
        .report_answers(&[
            (429, fixture("error-429-report-rate-exceeded")),
            (413, fixture("error-413-max-json-size-exceeded")),
        ]);
    let (mut c, stub, _dir) = client(senf, true).await;
    c.step(&[], 0).await;
    assert!(matches!(
        c.step(&[drone(0.0)], 100).await,
        Outcome::Sent { status: 429, .. }
    ));
    assert!(matches!(
        c.step(&[drone(0.0)], 200).await,
        Outcome::Sent { status: 413, .. }
    ));
    assert!(matches!(
        c.step(&[drone(0.0)], 300).await,
        Outcome::Sent { status: 200, .. }
    ));
    let seqs: Vec<u64> = stub
        .reports()
        .iter()
        .map(|r| r["seq"].as_u64().unwrap())
        .collect();
    assert_eq!(seqs, [0, 1, 2]);
    assert_eq!(stub.on(wire::SETUP_PATH).len(), 1, "no re-setup");
    assert_eq!(c.state(), Some(SeneState::Active));
    let s = c.status().lock().unwrap().clone();
    assert_eq!((s.reports_failed, s.reports_sent), (2, 1));
    assert!(
        s.last_error
            .as_deref()
            .is_some_and(|e| e.starts_with("report: status 413")),
        "{:?}",
        s.last_error
    );
}

/// A failed setup backs off: the next period does not try again.
#[tokio::test]
async fn a_failed_setup_backs_off() {
    // The SenF's session cap (sen2/v0: 500 INSUFFICIENT_RESOURCES).
    let senf = SenF::new().setup_answers(&[(500, fixture("error-500-insufficient-resources"))]);
    let (mut c, stub, _dir) = client(senf, true).await;
    match c.step(&[], 0).await {
        Outcome::SetupFailed(why) => {
            assert!(why.contains("500 INSUFFICIENT_RESOURCES"), "{why}")
        }
        o => panic!("{o:?}"),
    }
    assert_eq!(c.step(&[], 100).await, Outcome::Backoff);
    assert_eq!(stub.on(wire::SETUP_PATH).len(), 1);
    assert_eq!(c.backoff, SETUP_BACKOFF_MIN * 2);
    assert!(c
        .status()
        .lock()
        .unwrap()
        .last_error
        .as_deref()
        .is_some_and(|e| e.contains("500")));
}

/// `last_error_ms` (nextgsim#773): unset before any failure, set with
/// `last_error` by a refused setup, and left alone by the setup that recovers,
/// whose `last_setup_ms` is then the later of the two.
#[tokio::test]
async fn a_recovered_setup_failure_is_older_than_the_last_setup() {
    let senf = SenF::new().setup_answers(&[
        (500, fixture("error-500-insufficient-resources")),
        active_setup(),
    ]);
    let (mut c, _stub, _dir) = client(senf, true).await;
    {
        let s = c.status().lock().unwrap().clone();
        assert_eq!((s.last_error.as_deref(), s.last_error_ms), (None, None));
    }
    let before = unix_ms();
    assert!(matches!(c.step(&[], 0).await, Outcome::SetupFailed(_)));
    let failed = c.status().lock().unwrap().clone();
    let at = failed.last_error_ms.expect("a failure sets last_error_ms");
    assert!(failed.last_error.is_some());
    assert!((before..=unix_ms()).contains(&at), "{at}");
    assert_eq!(failed.last_setup_ms, None);

    // The clock moves on before the retry, so the two times can differ.
    tokio::time::sleep(Duration::from_millis(5)).await;
    c.next_setup_at = None;
    assert_eq!(c.step(&[], 100).await, Outcome::SetUp);
    let s = c.status().lock().unwrap().clone();
    assert_eq!(s.last_error, failed.last_error, "recovery keeps the error");
    assert_eq!(s.last_error_ms, Some(at), "and its time");
    assert!(s.last_setup_ms.is_some_and(|t| t > at), "{s:?}");
    assert_eq!(s.setups, 1);
}

/// The backoff doubles to its cap and no further.
#[tokio::test]
async fn the_backoff_is_capped() {
    let senf = SenF::new().setup_answers(&vec![(503, json!({})); 8]);
    let (mut c, _stub, _dir) = client(senf, true).await;
    for _ in 0..8 {
        c.next_setup_at = None;
        assert!(matches!(c.step(&[], 0).await, Outcome::SetupFailed(_)));
    }
    assert_eq!(c.backoff, SETUP_BACKOFF_MAX);
}

/// An unparseable setup answer is a failed setup, not a state.
#[tokio::test]
async fn a_bad_setup_answer_is_a_failure() {
    let senf = SenF::new().setup_answers(&[(200, json!({"state": "SLEEPING"}))]);
    let (mut c, _stub, _dir) = client(senf, true).await;
    assert!(matches!(c.step(&[], 0).await, Outcome::SetupFailed(_)));
    assert_eq!(c.state(), None);
}

/// No token, no SEN2 request: the NRF refuses the scope and nothing reaches
/// the SenF's routes.
#[tokio::test]
async fn no_token_no_sen2_request() {
    let mut senf = SenF::new();
    senf.token_status = 400;
    let (mut c, stub, _dir) = client(senf, true).await;
    assert!(matches!(c.step(&[], 0).await, Outcome::SetupFailed(_)));
    assert!(stub.on(wire::SETUP_PATH).is_empty());
    assert!(stub.on(wire::REPORTS_PATH).is_empty());
}

/// The consent gate runs before anything is sensed or encoded.
#[tokio::test]
async fn a_denying_policy_sends_nothing() {
    let senf = SenF::new().setup_answers(&[active_setup()]);
    let stub = Stub::start(senf.handler()).await;
    let dir = tempfile::tempdir().unwrap();
    let mut c = Sen2Client::with_policy(
        &config(&stub.base, Some(&stub.base), dir.path()),
        Arc::new(Deny),
    )
    .unwrap();
    assert_eq!(c.step(&[], 0).await, Outcome::SetUp);
    assert_eq!(
        c.step(&[drone(20.0)], 100).await,
        Outcome::ConsentDenied("no consent".into())
    );
    assert!(stub.on(wire::REPORTS_PATH).is_empty());
    assert_eq!(c.status().lock().unwrap().consent_denied, 1);
}

/// DEACTIVATE returns to IDLE (polls only); PARAMS changes the period
/// (clamped) and the detection limit, and the cut is counted.
#[tokio::test]
async fn deactivate_and_params_apply() {
    let senf = SenF::new()
        .setup_answers(&[(200, directive("ACTIVE", 1, json!([])))])
        .report_answers(&[
            (
                200,
                directive(
                    "ACTIVE",
                    250,
                    json!([{"type": "PARAMS", "reportPeriodMs": 250, "maxDetections": 1}]),
                ),
            ),
            (200, directive("ACTIVE", 250, json!([]))),
            (200, fixture("directive-deactivate")),
        ]);
    let (mut c, stub, _dir) = client(senf, true).await;
    c.step(&[], 0).await;
    assert_eq!(c.period_ms(), MIN_REPORT_PERIOD_MS, "1 ms clamped");
    let five: Vec<ScenePoint> = (0..5).map(|i| drone(-40.0 + 10.0 * f64::from(i))).collect();
    c.step(&five, 50).await;
    assert_eq!(c.period_ms(), 250);
    assert!(matches!(
        c.step(&five, 300).await,
        Outcome::Sent { detections: 1, .. }
    ));
    let s = c.status().lock().unwrap().clone();
    assert_eq!((s.max_detections, s.detections_cut), (1, 4));
    c.step(&five, 550).await;
    assert_eq!(c.state(), Some(SeneState::Idle));
    c.step(&five, 800).await;
    let reports = stub.reports();
    assert_eq!(reports.len(), 4);
    assert_eq!(reports[0]["detections"].as_array().unwrap().len(), 5);
    assert_eq!(reports[1]["detections"].as_array().unwrap().len(), 1);
    assert_eq!(reports[3]["detections"], json!([]), "IDLE senses nothing");
    let s = c.status().lock().unwrap().clone();
    assert_eq!((s.state.as_str(), s.report_period_ms), ("IDLE", 1000));
}

/// `state` is authoritative: a directive that says IDLE with no command (its
/// DEACTIVATE was in a lost answer) still moves the SenE to IDLE.
#[tokio::test]
async fn the_directive_state_rules_without_a_command() {
    let senf = SenF::new()
        .setup_answers(&[active_setup()])
        .report_answers(&[(200, directive("IDLE", 1000, json!([])))]);
    let (mut c, _stub, _dir) = client(senf, true).await;
    c.step(&[], 0).await;
    c.step(&[drone(0.0)], 100).await;
    assert_eq!((c.state(), c.period_ms()), (Some(SeneState::Idle), 1000));
}

/// Withdraw stops all SEN2 traffic; enable sets up again.
#[tokio::test]
async fn withdraw_then_enable() {
    let (mut c, stub, _dir) = client(SenF::new(), true).await;
    c.step(&[], 0).await;
    c.control(Control::Withdraw);
    assert_eq!(c.status().lock().unwrap().state, "WITHDRAWN");
    let before = stub.seen().len();
    for t in 0..5 {
        assert_eq!(c.step(&[drone(20.0)], t).await, Outcome::Withdrawn);
    }
    assert_eq!(stub.seen().len(), before);
    c.control(Control::Enable);
    assert_eq!(c.status().lock().unwrap().state, "NOT_SET_UP");
    assert_eq!(c.step(&[], 10).await, Outcome::SetUp);
    assert_eq!(stub.on(wire::SETUP_PATH).len(), 2);
}

/// The withdraw line, as demo D442A's story arm matches it (nextgsim#469).
/// Tested through the function: log capture flakes in parallel runs.
#[test]
fn the_withdraw_line_names_the_sene() {
    assert_eq!(
        withdrawn_line("east"),
        "SEN2 withdrawn sene=east (isac-config disable)"
    );
}

/// A discovered SenF that stops answering is forgotten and discovered again.
#[tokio::test]
async fn an_unreachable_senf_is_rediscovered() {
    let stub = Stub::start(SenF::new().handler()).await;
    let dir = tempfile::tempdir().unwrap();
    let mut c = Sen2Client::new(&config(&stub.base, None, dir.path())).unwrap();
    c.senf = Some("http://127.0.0.1:1".into());
    assert!(matches!(c.step(&[], 0).await, Outcome::SetupFailed(_)));
    assert_eq!(c.senf, None, "forgotten");
    c.next_setup_at = None;
    assert_eq!(c.step(&[], 1).await, Outcome::SetUp);
    assert_eq!(c.senf.as_deref(), Some(&*stub.base));
}

/// The same seed, NCI and scenes give the same reports.
#[tokio::test]
async fn reports_are_reproducible() {
    async fn run() -> Vec<Value> {
        let senf = SenF::new().setup_answers(&[active_setup()]);
        let (mut c, stub, _dir) = client(senf, true).await;
        c.step(&[], 0).await;
        for i in 0..10u32 {
            c.step(&[drone(f64::from(i)), drone(-30.0)], u64::from(i))
                .await;
        }
        stub.reports()
    }
    let (a, b) = (run().await, run().await);
    assert_eq!(a.len(), 10);
    assert_eq!(a, b);
}

/// The run loop: a scene fed through the watch channel reaches the reports,
/// and a Withdraw control stops them.
#[tokio::test]
async fn the_run_loop_reports_the_latest_scene_until_withdrawn() {
    let senf = SenF::new().setup_answers(&[(200, directive("ACTIVE", 50, json!([])))]);
    let (c, stub, _dir) = client(senf, true).await;
    let (scene_tx, scene_rx) = watch::channel(Vec::new());
    let (ctl_tx, ctl_rx) = mpsc::channel(4);
    let task = tokio::spawn(c.run(scene_rx, ctl_rx));
    scene_tx.send_replace(vec![drone(0.0)]);
    let deadline = Instant::now() + Duration::from_secs(5);
    while stub.reports().len() < 3 && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let reports = stub.reports();
    assert!(reports.len() >= 3, "{}", reports.len());
    assert_eq!(
        reports.last().unwrap()["detections"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    ctl_tx.send(Control::Withdraw).await.unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    let n = stub.reports().len();
    tokio::time::sleep(Duration::from_millis(250)).await;
    assert_eq!(stub.reports().len(), n, "no reports once withdrawn");
    drop(ctl_tx);
    tokio::time::timeout(Duration::from_secs(2), task)
        .await
        .expect("the loop ends when its control channel closes")
        .unwrap();
}

/// TS 29.510 §6.1.6.2.2 NOTE 1 (nextgsim#909): the AF's profile has an address in the
/// first registration and in the one after a heart-beat answered 404. It is the
/// configured one, else the local one of the connection.
#[tokio::test]
async fn the_af_profile_has_an_address_in_each_registration() {
    for (configured, member, value) in [
        (None, "ipv4Addresses", json!(["127.0.0.1"])),
        (Some("192.0.2.7"), "ipv4Addresses", json!(["192.0.2.7"])),
        (Some("2001:db8::7"), "ipv6Addresses", json!(["2001:db8::7"])),
        (Some("gnb.example.org"), "fqdn", json!("gnb.example.org")),
    ] {
        let inner = SenF::new().handler();
        let stub = Stub::start(move |s, base| match s.method.as_str() {
            "PUT" => (201, json!({"heartBeatTimer": 1}).to_string()),
            "PATCH" => (404, String::new()),
            _ => inner(s, base),
        })
        .await;
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = config(&stub.base, Some(&stub.base), dir.path());
        cfg.sen2.as_mut().unwrap().nf_address = configured.map(str::to_string);
        let mut c = Sen2Client::new(&cfg).unwrap();
        c.step(&[], 0).await;
        let puts = || -> Vec<Value> {
            let seen = stub.seen();
            let puts = seen.iter().filter(|s| s.method == "PUT");
            puts.map(|s| serde_json::from_slice(&s.body).unwrap())
                .collect()
        };
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while puts().len() < 2 {
            assert!(tokio::time::Instant::now() < deadline, "{:?}", puts());
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        for profile in puts() {
            assert_eq!(profile[member], value, "{configured:?}: {profile}");
            let addresses = ["fqdn", "ipv4Addresses", "ipv6Addresses"];
            let given = addresses.iter().filter(|m| profile.get(**m).is_some());
            assert_eq!(given.count(), 1, "{profile}");
        }
        assert!(deregister(&c.registration()).await);
    }
}

/// The AF profile is deregistered (DELETE) once, its heart-beat stopped; a
/// client that never registered deregisters nothing.
#[tokio::test]
async fn the_af_profile_is_deregistered() {
    // An NRF that answers a 1 s heartBeatTimer, so the heart-beat would run
    // (and re-register a deleted profile) within the test if not stopped.
    let inner = SenF::new().handler();
    let stub = Stub::start(move |s, base| {
        if s.method == "PUT" {
            (201, json!({"heartBeatTimer": 1}).to_string())
        } else if s.method == "PATCH" {
            (404, String::new())
        } else {
            inner(s, base)
        }
    })
    .await;
    let dir = tempfile::tempdir().unwrap();
    let mut c = Sen2Client::new(&config(&stub.base, Some(&stub.base), dir.path())).unwrap();
    assert!(
        !deregister(&c.registration()).await,
        "nothing registered yet"
    );
    assert!(
        stub.seen().is_empty(),
        "no NRF contact before the first period"
    );
    c.step(&[], 0).await;
    let reg = c.registration();
    assert!(reg.lock().unwrap().is_some());
    assert!(deregister(&reg).await);
    let id = "6b1d7e3c-0000-4000-8000-000000000713";
    let deletes: Vec<Seen> = stub
        .seen()
        .into_iter()
        .filter(|s| s.method == "DELETE")
        .collect();
    assert_eq!(deletes.len(), 1);
    assert_eq!(deletes[0].path, format!("/nnrf-nfm/v1/nf-instances/{id}"));
    assert!(reg.lock().unwrap().is_none());
    assert!(!deregister(&reg).await, "once");
    // The heart-beat is stopped: no beat, and no re-registration, after it.
    let after = stub.seen().len();
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let late: Vec<String> = stub.seen()[after..]
        .iter()
        .map(|s| format!("{} {}", s.method, s.path))
        .collect();
    assert!(late.is_empty(), "{late:?}");
    if HANDLE.get().is_none() {
        shutdown().await;
        assert_eq!(
            stub.seen().iter().filter(|s| s.method == "DELETE").count(),
            1,
            "no client in this process: shutdown deregisters nothing"
        );
    }
}

// ---- demo D442A (nextgsim#469 S2b) -------------------------------------------

/// The mode shapes what the client posts, and a runtime switch applies to the
/// next report: against a twin client with no demo state (same seed, same
/// scene, so the same draws), `honest` is identical, `biased` is 2 m long on
/// every range, and `overconfident` has every sigma halved. A biased range
/// beyond `sensingRangeM` is dropped and counted in `sen2-status`.
#[cfg(feature = "demo-d442a-senf-tracking")]
#[tokio::test]
async fn the_d442a_mode_shapes_the_posted_report() {
    use crate::demo::{d442a_test_runtime, D442A_KEY};
    let rt = d442a_test_runtime(true, "honest");
    let (mut c, stub, _dir) = client(SenF::new().setup_answers(&[active_setup()]), true).await;
    let (mut twin, twin_stub, _dir2) =
        client(SenF::new().setup_answers(&[active_setup()]), true).await;
    c.set_d442a_demo(Some(rt));
    twin.set_d442a_demo(None);
    assert_eq!(c.step(&[], 0).await, Outcome::SetUp);
    assert_eq!(twin.step(&[], 0).await, Outcome::SetUp);
    // The drone, and a point 88.5 m from the sensor (-60, 0, 10), whose
    // biased range can fall beyond 90 m.
    let edge = ScenePoint {
        position: Vector3::new(28.5, 0.0, 10.0),
        velocity: None,
    };
    let scene = [drone(0.0), edge];
    let modes = ["honest", "biased", "overconfident", "biased", "honest"];
    let mut beyond = 0;
    for (i, mode) in modes.iter().enumerate() {
        if i > 0 {
            rt.set_mode(D442A_KEY, mode, "test").unwrap();
        }
        let t = 100 * (i as u64 + 1);
        c.step(&scene, t).await;
        twin.step(&scene, t).await;
        let got = &stub.reports()[i];
        let want = &twin_stub.reports()[i];
        let gd = got["detections"].as_array().unwrap();
        let wd = want["detections"].as_array().unwrap();
        match *mode {
            "honest" => assert_eq!(got, want, "report {i}"),
            "biased" => {
                let kept: Vec<&Value> = wd
                    .iter()
                    .filter(|d| d["rangeM"].as_f64().unwrap() + 2.0 <= 90.0)
                    .collect();
                beyond += wd.len() - kept.len();
                assert_eq!(gd.len(), kept.len(), "report {i}");
                for (g, w) in gd.iter().zip(kept) {
                    let (gr, wr) = (g["rangeM"].as_f64().unwrap(), w["rangeM"].as_f64().unwrap());
                    assert!((gr - wr - 2.0).abs() < 1e-9, "{gr} vs {wr}");
                    assert_eq!(
                        (&g["azDeg"], &g["elDeg"], &g["sigma"]),
                        (&w["azDeg"], &w["elDeg"], &w["sigma"])
                    );
                }
            }
            _ => {
                assert_eq!(gd.len(), wd.len());
                for (g, w) in gd.iter().zip(wd) {
                    assert_eq!(
                        (&g["rangeM"], &g["azDeg"], &g["elDeg"]),
                        (&w["rangeM"], &w["azDeg"], &w["elDeg"])
                    );
                    for k in ["rangeM", "azDeg", "elDeg", "dopplerMps"] {
                        let (gs, ws) = (&g["sigma"][k], &w["sigma"][k]);
                        match (gs.as_f64(), ws.as_f64()) {
                            (Some(a), Some(b)) => assert!((a * 2.0 - b).abs() < 1e-12, "{k}"),
                            (None, None) => {}
                            other => panic!("{k}: {other:?}"),
                        }
                    }
                }
            }
        }
    }
    assert!(beyond > 0, "the edge point was dropped at least once");
    assert_eq!(c.status().lock().unwrap().d442a_bias_dropped, beyond as u64);
    assert_eq!(twin.status().lock().unwrap().d442a_bias_dropped, 0);
}

/// nextgsim#469 S3, the path d442a-check.sh drives: `nr-cli <gnb> demo
/// d442a-senf-tracking set mode=biased` applies from the next report (the one
/// before is honest), a bogus mode is refused and leaves biased in force, and
/// a restart (a runtime built again from the same config) is honest: the
/// runtime change is not kept.
#[cfg(feature = "demo-d442a-senf-tracking")]
#[tokio::test]
async fn an_nr_cli_switch_applies_from_the_next_report_and_a_restart_loses_it() {
    use crate::demo::{d442a_test_runtime, D442A_KEY};
    let rt = d442a_test_runtime(true, "honest");
    let (mut c, stub, _dir) = client(SenF::new().setup_answers(&[active_setup()]), true).await;
    let (mut twin, twin_stub, _dir2) =
        client(SenF::new().setup_answers(&[active_setup()]), true).await;
    c.set_d442a_demo(Some(rt));
    twin.set_d442a_demo(None);
    assert_eq!(c.step(&[], 0).await, Outcome::SetUp);
    assert_eq!(twin.step(&[], 0).await, Outcome::SetUp);
    let scene = [drone(0.0)];
    let ranges = |r: &Value| -> Vec<f64> {
        r["detections"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d["rangeM"].as_f64().unwrap())
            .collect()
    };
    // Report i's ranges less the twin's: 0 honest, +2 m biased.
    let report = |i: usize| {
        let (got, want) = (ranges(&stub.reports()[i]), ranges(&twin_stub.reports()[i]));
        assert!(!want.is_empty(), "report {i}: the drone is in range");
        assert_eq!(got.len(), want.len(), "report {i}");
        got.iter()
            .zip(&want)
            .map(|(g, w)| g - w)
            .collect::<Vec<f64>>()
    };
    let mut t = 0;
    macro_rules! step {
        () => {
            t += 100;
            c.step(&scene, t).await;
            twin.step(&scene, t).await;
        };
    }

    step!();
    assert!(
        report(0).iter().all(|d| *d == 0.0),
        "honest before the switch"
    );

    let said = rt
        .handle_cli(&format!("{D442A_KEY} set mode=biased"), "nr-cli")
        .unwrap();
    assert_eq!(
        said,
        "demo=d442a-senf-tracking mode=biased (was honest; applies to the next decision)"
    );
    step!();
    assert!(
        report(1).iter().all(|d| (d - 2.0).abs() < 1e-9),
        "biased from the next report"
    );

    let err = rt
        .handle_cli(&format!("{D442A_KEY} set mode=bogus"), "nr-cli")
        .unwrap_err();
    assert!(err.to_string().contains("unknown mode \"bogus\""), "{err}");
    let show = rt
        .handle_cli(&format!("{D442A_KEY} show"), "nr-cli")
        .unwrap();
    assert!(show.contains("active=true mode=biased "), "{show}");
    step!();
    assert!(
        report(2).iter().all(|d| (d - 2.0).abs() < 1e-9),
        "a refused set changes nothing"
    );

    // The restart: the demo state is built again from the config, honest.
    let restarted = d442a_test_runtime(true, "honest");
    assert_eq!(restarted.mode(D442A_KEY).as_deref(), Some("honest"));
    c.set_d442a_demo(Some(restarted));
    step!();
    assert!(
        report(3).iter().all(|d| *d == 0.0),
        "honest after a restart"
    );
}

/// End to end in the process: an Echo given to the ISAC task joins the
/// process's scene, and a SEN2 run loop given that scene (as `spawn` gives it)
/// senses it, moved on to each report's time, with nothing on the client's own
/// scene channel. The only test that uses the process's Echo scene; every
/// other client has its own, empty.
#[cfg(feature = "demo-d442a-senf-tracking")]
#[tokio::test]
async fn an_echo_through_the_isac_task_is_sensed() {
    use crate::tasks::{GnbTaskBase, IsacMessage, Task, TaskMessage};
    let (task_base, ..) = GnbTaskBase::new(GnbConfig::default(), 4);
    let (isac_tx, isac_rx) = mpsc::channel(4);
    let mut isac = crate::isac::IsacTask::new(task_base);
    let isac_task = tokio::spawn(async move { isac.run(isac_rx).await });

    let senf = SenF::new().setup_answers(&[(200, directive("ACTIVE", 50, json!([])))]);
    let (mut c, stub, _dir) = client(senf, true).await;
    c.set_echo_scene(scene::shared());
    let (_scene_tx, scene_rx) = watch::channel(Vec::new());
    let (ctl_tx, ctl_rx) = mpsc::channel(4);
    let run = tokio::spawn(c.run(scene_rx, ctl_rx));

    // Two Echoes 1 s apart (in Echo time) moving 1 m/s north, 60 m from the
    // sensor at (-60, 0, 10).
    let t0 = unix_ms();
    for (dt, y) in [(0, 0.0), (1_000, 1.0)] {
        isac_tx
            .send(TaskMessage::Message(IsacMessage::Echo {
                t_ms: t0 - 1_000 + dt,
                sim_pos: (0.0, y, 10.0),
                velocity: None,
                #[cfg(feature = "demo-d442s-sense-to-connect")]
                ue_id: Some(7),
            }))
            .await
            .unwrap();
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    let found = loop {
        let hit = stub
            .reports()
            .into_iter()
            .find(|r| r["detections"].as_array().is_some_and(|d| !d.is_empty()));
        if let Some(r) = hit {
            break r;
        }
        assert!(Instant::now() < deadline, "no detection reported");
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    let d = &found["detections"][0];
    let t_ms = found["tMs"].as_u64().unwrap();
    // The target moved on to the report's time: y = 1 + (t - t0) / 1000.
    let y = 1.0 + (t_ms - t0) as f64 / 1000.0;
    let range = (60.0_f64.powi(2) + y * y).sqrt();
    assert!(
        (d["rangeM"].as_f64().unwrap() - range).abs() < 5.0 * 0.5,
        "{d} vs {range}"
    );
    assert!(
        d.get("dopplerMps").is_some(),
        "the second Echo gave a velocity"
    );
    // D442S (#451): the ISAC task kept the UE the Echoes came from.
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    assert_eq!(scene::scene_at_linked(&scene::shared(), t_ms).1, [Some(7)]);

    drop(ctl_tx);
    drop(isac_tx);
    tokio::time::timeout(Duration::from_secs(2), run)
        .await
        .unwrap()
        .unwrap();
    isac_task.await.unwrap();
}

// ---- demo D442S, sense-to-connect (nextgsim#451 S2) ------------------------

/// A D442S client in `mode` against a fresh stub, with the neighbour NCI 0x20
/// (`gnb-east`), every UE consenting by default, UE 7 linkable, and the RRC
/// queue it hands UEs over on.
#[cfg(feature = "demo-d442s-sense-to-connect")]
struct D442sRig {
    c: Sen2Client,
    stub: Stub,
    _dir: tempfile::TempDir,
    hints: crate::sensing_hints::SensingHints,
    rrc_rx: mpsc::Receiver<crate::tasks::TaskMessage<crate::tasks::RrcMessage>>,
}

#[cfg(feature = "demo-d442s-sense-to-connect")]
async fn d442s_rig(senf: SenF, demo: Option<&'static nextgsim_demo::DemoRuntime>) -> D442sRig {
    use crate::tasks::GnbTaskBase;
    let stub = Stub::start(senf.handler()).await;
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = config(&stub.base, Some(&stub.base), dir.path());
    cfg.handover_neighbours = vec![nextgsim_common::config::HandoverNeighbourConfig {
        nci: 0x20,
        tac: 1,
        plmn: None,
        gnb_id_length: None,
        position: None,
    }];
    let (task_base, _app_rx, _ngap_rx, rrc_rx, ..) = GnbTaskBase::new(cfg.clone(), 4);
    let hints = crate::sensing_hints::SensingHints::new(true);
    hints.refresh_linkable([7]);
    let mut c = Sen2Client::new(&cfg).unwrap();
    c.set_d442a_demo(demo);
    c.set_d442s(hints.clone(), task_base.rrc_tx.clone());
    D442sRig {
        c,
        stub,
        _dir: dir,
        hints,
        rrc_rx,
    }
}

/// senfd's HINT naming detections `ids` of report `seq`, crossing in
/// `in_ms`, as #2500's example otherwise.
#[cfg(feature = "demo-d442s-sense-to-connect")]
fn hint_cmd(seq: u64, ids: &[u32], in_ms: i64) -> Value {
    let mut h = fixture("directive-hint")["commands"][0].clone();
    h["reportSeq"] = json!(seq);
    h["detectionIds"] = json!(ids);
    h["crossingInMs"] = json!(in_ms);
    h
}

#[cfg(feature = "demo-d442s-sense-to-connect")]
fn rrc_hints(
    rx: &mut mpsc::Receiver<crate::tasks::TaskMessage<crate::tasks::RrcMessage>>,
) -> Vec<(i32, i32, String, i64)> {
    use crate::tasks::{RrcMessage, TaskMessage};
    let mut out = Vec::new();
    while let Ok(m) = rx.try_recv() {
        if let TaskMessage::Message(RrcMessage::SensingHandoverHint {
            ue_id,
            target_cell,
            object_id,
            crossing_in_ms,
        }) = m
        {
            out.push((ue_id, target_cell, object_id, crossing_in_ms));
        }
    }
    out
}

/// The row's core: a report senses the drone whose Echoes came from UE 7;
/// senfd's HINT in the response to the next report names that detection and
/// the next SenE `000000020`; the gNB asks RRC to hand UE 7 over to cell 32,
/// once, and the ledger says `sent`. The report itself never named the UE.
#[cfg(feature = "demo-d442s-sense-to-connect")]
#[tokio::test]
async fn a_linked_hint_asks_rrc_for_the_handover() {
    let senf = SenF::new().setup_answers(&[active_setup()]);
    let reports = senf.reports.clone();
    let mut r = d442s_rig(senf, Some(crate::demo::d442s_test_runtime("act"))).await;
    assert_eq!(r.c.step(&[], 0).await, Outcome::SetUp);
    r.c.set_scene_links(vec![Some(7)]);
    r.c.step(&[drone(0.0)], 100).await;
    assert_eq!(r.c.linked_reports(), 1);
    let first = &r.stub.reports()[0];
    let seq = first["seq"].as_u64().unwrap();
    assert_eq!(first["detections"].as_array().unwrap().len(), 1);
    reports.lock().unwrap().push_back((
        200,
        directive("ACTIVE", 100, json!([hint_cmd(seq, &[0], 850)])),
    ));
    r.c.step(&[drone(0.0)], 200).await;
    assert_eq!(rrc_hints(&mut r.rrc_rx), [(7, 32, "42".to_string(), 850)]);
    let rec = r.hints.record("42").unwrap();
    assert_eq!(rec.decision, crate::sensing_hints::Decision::Sent);
    assert_eq!((rec.ue_id, rec.target_cell), (Some(7), Some(32)));
    for body in r.stub.reports() {
        let text = body.to_string().to_lowercase();
        for banned in ["ue_id", "ueid", "supi", "imsi", "source"] {
            assert!(!text.contains(banned), "{banned} on the wire: {text}");
        }
    }
}

/// Mode `observe`: everything passes, the ledger says `observed`, and RRC is
/// asked for nothing.
#[cfg(feature = "demo-d442s-sense-to-connect")]
#[tokio::test]
async fn observe_mode_hands_nothing_over() {
    let senf = SenF::new().setup_answers(&[active_setup()]);
    let reports = senf.reports.clone();
    let mut r = d442s_rig(senf, Some(crate::demo::d442s_test_runtime("observe"))).await;
    r.c.step(&[], 0).await;
    r.c.set_scene_links(vec![Some(7)]);
    r.c.step(&[drone(0.0)], 100).await;
    let seq = r.stub.reports()[0]["seq"].as_u64().unwrap();
    reports.lock().unwrap().push_back((
        200,
        directive("ACTIVE", 100, json!([hint_cmd(seq, &[0], 850)])),
    ));
    r.c.step(&[drone(0.0)], 200).await;
    assert!(rrc_hints(&mut r.rrc_rx).is_empty());
    assert_eq!(
        r.hints.record("42").unwrap().decision,
        crate::sensing_hints::Decision::Observed
    );
}

/// An unlinked detection, one outside the lead, and a malformed HINT next to
/// an ACTIVATE: none reaches RRC, each is recorded with its reason, and the
/// ACTIVATE still applies (a bad HINT never costs the session).
#[cfg(feature = "demo-d442s-sense-to-connect")]
#[tokio::test]
async fn refused_hints_reach_no_one_and_a_bad_one_spares_the_directive() {
    use crate::sensing_hints::{Decision, Refusal};
    let senf = SenF::new();
    let reports = senf.reports.clone();
    let mut r = d442s_rig(senf, Some(crate::demo::d442s_test_runtime("act"))).await;
    assert_eq!(r.c.step(&[], 0).await, Outcome::SetUp);
    assert_eq!(r.c.state(), Some(SeneState::Idle));
    let mut malformed = hint_cmd(0, &[0], 850);
    malformed["objectId"] = json!(43);
    reports.lock().unwrap().push_back((
        200,
        directive(
            "ACTIVE",
            100,
            json!([malformed, {"type": "ACTIVATE", "reportPeriodMs": 100}]),
        ),
    ));
    r.c.step(&[], 50).await;
    assert_eq!(r.c.state(), Some(SeneState::Active), "the ACTIVATE applied");
    assert_eq!(
        r.hints.record("?").unwrap().decision,
        Decision::Refused(Refusal::Malformed)
    );

    // A drone no UE's Echoes made (a non-UE target), and UE 8 (no link to a
    // linkable UE).
    r.c.set_scene_links(vec![None]);
    r.c.step(&[drone(0.0)], 100).await;
    r.c.set_scene_links(vec![Some(8)]);
    r.c.step(&[drone(0.0)], 200).await;
    r.c.set_scene_links(vec![Some(7)]);
    r.c.step(&[drone(0.0)], 300).await;
    let seqs: Vec<u64> = r
        .stub
        .reports()
        .iter()
        .skip(1)
        .map(|b| b["seq"].as_u64().unwrap())
        .collect();
    let mut cmds = Vec::new();
    for (obj, seq, in_ms) in [
        ("1", seqs[0], 850),
        ("2", seqs[1], 850),
        ("3", seqs[2], 2_500),
    ] {
        let mut h = hint_cmd(seq, &[0], in_ms);
        h["objectId"] = json!(obj);
        cmds.push(h);
    }
    reports
        .lock()
        .unwrap()
        .push_back((200, directive("ACTIVE", 100, Value::Array(cmds))));
    r.c.step(&[], 400).await;
    assert!(rrc_hints(&mut r.rrc_rx).is_empty());
    assert_eq!(
        r.hints.record("1").unwrap().decision,
        Decision::Refused(Refusal::Unlinked)
    );
    assert_eq!(
        r.hints.record("2").unwrap().decision,
        Decision::Refused(Refusal::Unlinked)
    );
    assert_eq!(r.hints.record("3").unwrap().decision, Decision::Waiting);
    let c = r.hints.counters();
    assert_eq!((c.received, c.waiting, c.sent), (4, 1, 0));
}

/// `seq` starts again at every setup, so a new setup forgets the links: a
/// HINT naming the old session's report then links nothing.
#[cfg(feature = "demo-d442s-sense-to-connect")]
#[tokio::test]
async fn a_new_setup_forgets_the_links() {
    let senf = SenF::new().setup_answers(&[active_setup(), active_setup()]);
    let reports = senf.reports.clone();
    let mut r = d442s_rig(senf, Some(crate::demo::d442s_test_runtime("act"))).await;
    r.c.step(&[], 0).await;
    r.c.set_scene_links(vec![Some(7)]);
    r.c.step(&[drone(0.0)], 100).await;
    assert_eq!(r.c.linked_reports(), 1);
    reports
        .lock()
        .unwrap()
        .push_back((409, json!({"cause": wire::SETUP_REQUIRED})));
    assert_eq!(r.c.step(&[drone(0.0)], 200).await, Outcome::SetupRequired);
    assert_eq!(r.c.step(&[], 300).await, Outcome::SetUp);
    assert_eq!(r.c.linked_reports(), 0, "cleared at the setup");
}

/// Mixed enablement: D442A on and D442S off. A HINT is counted and ignored,
/// with one INFO line however many come; no link is kept, RRC is asked for
/// nothing, and nothing is noted.
#[cfg(feature = "demo-d442s-sense-to-connect")]
#[tokio::test]
async fn with_d442s_off_a_hint_is_counted_and_nothing_is_linked() {
    let senf = SenF::new().setup_answers(&[active_setup()]);
    let reports = senf.reports.clone();
    let mut r = d442s_rig(senf, Some(crate::demo::d442a_test_runtime(true, "honest"))).await;
    r.c.step(&[], 0).await;
    r.c.set_scene_links(vec![Some(7)]);
    r.c.step(&[drone(0.0)], 100).await;
    assert_eq!(r.c.linked_reports(), 0, "D442S off: no link map");
    for t in [200, 300] {
        reports.lock().unwrap().push_back((
            200,
            directive("ACTIVE", 100, json!([hint_cmd(0, &[0], 850)])),
        ));
        r.c.step(&[drone(0.0)], t).await;
    }
    assert_eq!(r.c.status().lock().unwrap().hints_ignored, 2);
    assert!(r.c.hint_ignored_logged, "the INFO line, once");
    assert!(rrc_hints(&mut r.rrc_rx).is_empty());
    assert_eq!(r.hints.counters().received, 0);
    assert!(r.hints.record("42").is_none());
}

/// D442A's `biased` mode drops and renumbers detections, and the detection
/// stage shuffles them: each detection's link is still its own scene
/// point's. Two points (UE 7 near, UE 8 at the range's edge) over many
/// reports; the link of each posted detection is the UE of the point its range
/// says it is.
#[cfg(feature = "demo-d442s-sense-to-connect")]
#[tokio::test]
async fn the_link_travels_with_the_detection() {
    use crate::demo::D442A_KEY;
    let rt = crate::demo::d442s_test_runtime("act");
    let senf = SenF::new().setup_answers(&[active_setup()]);
    let r = &mut d442s_rig(senf, Some(rt)).await;
    r.hints.refresh_linkable([7, 8]);
    r.c.step(&[], 0).await;
    // The sensor is at (-60, 0, 10); the near point is ~63 m away, the far one
    // 88.5 m, whose biased range can pass 90 m and be dropped.
    let far = ScenePoint {
        position: Vector3::new(28.5, 0.0, 10.0),
        velocity: None,
    };
    let mut checked = 0;
    for (i, mode) in ["honest", "biased"].iter().cycle().take(20).enumerate() {
        rt.set_mode(D442A_KEY, mode, "test").unwrap();
        r.c.set_scene_links(vec![Some(7), Some(8)]);
        r.c.step(&[drone(0.0), far], 100 * (i as u64 + 1)).await;
        let body = &r.stub.reports()[i];
        let seq = body["seq"].as_u64().unwrap();
        for d in body["detections"].as_array().unwrap() {
            let id = d["detectionId"].as_u64().unwrap() as u32;
            let want = if d["rangeM"].as_f64().unwrap() > 80.0 {
                8
            } else {
                7
            };
            assert_eq!(
                r.c.d442s
                    .links
                    .link(seq, &[id], tokio::time::Instant::now(), |_| true),
                Ok(want),
                "report {i} ({mode}) detection {id}"
            );
            checked += 1;
        }
    }
    assert!(checked >= 20, "{checked}");
}

/// With no HINT `NO_HINT_AFTER` after the first sensing report, the client
/// says so once; a HINT seen before then keeps it quiet.
#[cfg(feature = "demo-d442s-sense-to-connect")]
#[tokio::test]
async fn no_hint_after_a_minute_is_said_once() {
    let rt = crate::demo::d442s_test_runtime("act");
    let mut r = d442s_rig(SenF::new(), Some(rt)).await;
    r.c.d442s_no_hint_check();
    assert!(!r.c.d442s.no_hint_logged, "the clock starts");
    r.c.d442s.first_report_at =
        Some(tokio::time::Instant::now() - crate::sensing_hints::NO_HINT_AFTER);
    r.c.d442s_no_hint_check();
    assert!(r.c.d442s.no_hint_logged);

    let mut q = d442s_rig(SenF::new(), Some(rt)).await;
    q.c.d442s.hint_seen = true;
    q.c.d442s.first_report_at =
        Some(tokio::time::Instant::now() - crate::sensing_hints::NO_HINT_AFTER);
    q.c.d442s_no_hint_check();
    assert!(!q.c.d442s.no_hint_logged);
}

/// `sen2.link_consent` without D442S active (as in every test process) is
/// ignored with a WARN, not a start-up error; unset, nothing is said.
#[test]
fn link_consent_without_d442s_is_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = config("http://nrf", None, dir.path());
    assert!(!link_consent_check(&cfg));
    cfg.sen2.as_mut().unwrap().link_consent =
        Some(nextgsim_common::config::Sen2LinkConsent { default: true });
    assert!(link_consent_check(&cfg));
    assert!(prepare_startup(&cfg).is_ok(), "not a start-up error");
}

/// The no-UE guarantee: every SEN2 wire type, built with D442S on and a
/// detection that carries its scene-point source, serializes with no UE
/// identity (`ue_id`, `supi`, `imsi`) and no `source`, and round-trips.
#[cfg(feature = "demo-d442s-sense-to-connect")]
#[test]
fn no_sen2_wire_type_carries_a_ue() {
    fn check<T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug>(
        what: &str,
        v: &T,
        same: impl Fn(&T, &T) -> bool,
    ) {
        let text = serde_json::to_string(v).unwrap();
        let lower = text.to_lowercase();
        for banned in ["ue_id", "ueid", "supi", "imsi", "source"] {
            assert!(!lower.contains(banned), "{what}: {banned} in {text}");
        }
        let back: T = serde_json::from_str(&text).unwrap();
        assert!(same(v, &back), "{what}: {v:?} vs {back:?}");
    }
    let det = detection(30.0, Some(100.0));
    let mut report = Report::new("gnb-west", 3, 1_000, &[det.clone(), det], 3.5e9);
    for (i, d) in report.detections.iter_mut().enumerate() {
        d.source = Some(i as u32);
    }
    check("Report", &report, |a, b| {
        // `source` never leaves the gNB: it comes back unset.
        a.detections.len() == b.detections.len()
            && b.detections.iter().all(|d| d.source.is_none())
            && a.detections.iter().zip(&b.detections).all(|(x, y)| {
                WireDetection {
                    source: None,
                    ..x.clone()
                } == *y
            })
    });
    check("WireDetection", &report.detections[0], |a, b| {
        WireDetection {
            source: None,
            ..a.clone()
        } == *b
    });
    let setup: SetupRequest = serde_json::from_value(fixture("setup-request")).unwrap();
    check("SetupRequest", &setup, PartialEq::eq);
    for name in [
        "setup-response-idle",
        "setup-response-restart-active",
        "directive-activate",
        "directive-deactivate",
        "directive-params",
        "directive-hint",
    ] {
        let d: Directive = serde_json::from_value(fixture(name)).unwrap();
        check(name, &d, PartialEq::eq);
    }
    check("EnuM", &setup.position_enu_m, PartialEq::eq);
    check("Sigma", &setup.sigma, PartialEq::eq);
    check("SeneState", &SeneState::Active, PartialEq::eq);
}

/// A UE that did not consent when the report was made is not linked to it,
/// even if it consents by the time the HINT arrives: consent covers the
/// report, not only the HINT.
#[cfg(feature = "demo-d442s-sense-to-connect")]
#[tokio::test]
async fn consent_at_report_time_is_what_links() {
    use crate::sensing_hints::{Decision, Refusal};
    let senf = SenF::new().setup_answers(&[active_setup()]);
    let reports = senf.reports.clone();
    let mut r = d442s_rig(senf, Some(crate::demo::d442s_test_runtime("act"))).await;
    r.c.step(&[], 0).await;
    r.hints.set_consent(7, false);
    r.c.set_scene_links(vec![Some(7)]);
    r.c.step(&[drone(0.0)], 100).await;
    let seq = r.stub.reports()[0]["seq"].as_u64().unwrap();
    r.hints.set_consent(7, true);
    r.hints.refresh_linkable([7]);
    reports.lock().unwrap().push_back((
        200,
        directive("ACTIVE", 100, json!([hint_cmd(seq, &[0], 850)])),
    ));
    r.c.step(&[], 200).await;
    assert!(rrc_hints(&mut r.rrc_rx).is_empty());
    assert_eq!(
        r.hints.record("42").unwrap().decision,
        Decision::Refused(Refusal::Unlinked)
    );
}

/// A full RRC queue drops the HINT and counts it; the client does not wait.
/// The rig's queue holds 4, and nothing drains it here.
#[cfg(feature = "demo-d442s-sense-to-connect")]
#[tokio::test]
async fn a_full_rrc_queue_drops_the_hint() {
    use crate::sensing_hints::Decision;
    let senf = SenF::new().setup_answers(&[active_setup()]);
    let reports = senf.reports.clone();
    let mut r = d442s_rig(senf, Some(crate::demo::d442s_test_runtime("act"))).await;
    r.c.step(&[], 0).await;
    r.c.set_scene_links(vec![Some(7)]);
    r.c.step(&[drone(0.0)], 100).await;
    let seq = r.stub.reports()[0]["seq"].as_u64().unwrap();
    let cmds: Vec<Value> = (1..=6)
        .map(|obj| {
            let mut h = hint_cmd(seq, &[0], 850);
            h["objectId"] = json!(obj.to_string());
            h
        })
        .collect();
    reports
        .lock()
        .unwrap()
        .push_back((200, directive("ACTIVE", 100, Value::Array(cmds))));
    tokio::time::timeout(Duration::from_secs(5), r.c.step(&[], 200))
        .await
        .expect("the client never waits on RRC");
    assert_eq!(rrc_hints(&mut r.rrc_rx).len(), 4);
    let c = r.hints.counters();
    assert_eq!((c.sent, c.dropped), (4, 2));
    assert_eq!(r.hints.record("6").unwrap().decision, Decision::Dropped);
}

/// The gNB's worst position error (m) over a UE's take-off, turn and stop, in a
/// window of 2 s from each, for every phase of the heartbeats against the route.
/// `told`: the UE says how it moves (nextgsim#825); else it is one from before.
#[cfg(feature = "demo-d442a-senf-tracking")]
fn worst_error_at_velocity_changes(told: bool) -> [f64; 3] {
    use nextgsim_common::config::{SimPosition, SimRoute, UeConfig};
    use nextgsim_rls::{codec, RlsHeartbeat, RlsMessage};
    let at = |x, y| SimPosition { x, y, z: 40 };
    // 2.5 m/s, the D442S drone: off at 4 s, a right-angled turn at 12 s, a stop
    // at 20 s.
    let ue = UeConfig {
        sim_position: at(30, -32),
        sim_route: Some(SimRoute {
            waypoints: vec![at(50, -32), at(50, -12)],
            speed_mps: 2.5,
            start_after_secs: 4.0,
        }),
        ..Default::default()
    };
    let mut worst = [0.0_f64; 3];
    // Every 50 ms, and the heartbeat in the update's millisecond (1 ms after the
    // change), just after it and just before it.
    for phase in (0..1_000).step_by(50).chain([1, 3, 997]) {
        // When the UE sends: every second, and its motion updates.
        let mut sends: Vec<(u64, bool)> = (0..24).map(|i| (phase + i * 1_000, false)).collect();
        let mut due = ue.next_motion_update(Duration::from_millis(phase), None);
        while let Some(d) = due.filter(|_| told) {
            // The timer has a millisecond's resolution and never fires early.
            sends.push((d.as_millis() as u64 + 1, true));
            due = ue.next_motion_update(d + Duration::from_millis(1), Some(d));
        }
        sends.sort_unstable();
        let mut sends = sends.into_iter().peekable();
        let mut scene = scene::EchoScene::new();
        for t in (phase..23_000).step_by(10) {
            while let Some((sent, update)) = sends.next_if(|(s, _)| *s <= t) {
                let e = Duration::from_millis(sent);
                let mut hb = RlsHeartbeat::with_position_m(1, ue.sim_position_m_at(e));
                if told {
                    hb = hb.with_motion(ue.sim_velocity_mps_at(e).unwrap(), update);
                }
                let Ok(RlsMessage::Heartbeat(hb)) =
                    codec::decode(&codec::encode(&RlsMessage::Heartbeat(hb)))
                else {
                    panic!("a heartbeat");
                };
                let v3 = |p: [f64; 3]| Vector3::new(p[0], p[1], p[2]);
                scene.echo_moving(sent, v3(hb.position_m()), hb.velocity_mps().map(v3), None);
            }
            let points = scene.at(t);
            assert_eq!(points.len(), 1, "one target, at {t} ms");
            let truth = ue.sim_position_m_at(Duration::from_millis(t));
            let p = &points[0].position;
            let error =
                ((p.x - truth[0]).powi(2) + (p.y - truth[1]).powi(2) + (p.z - truth[2]).powi(2))
                    .sqrt();
            for (w, change) in worst.iter_mut().zip([4_000, 12_000, 20_000]) {
                if (change..change + 2_000).contains(&t) {
                    *w = w.max(error);
                }
            }
        }
    }
    worst
}

/// nextgsim#825: a velocity told in the millisecond of the last Echo is taken,
/// and an Echo of that millisecond without one leaves it.
#[cfg(feature = "demo-d442a-senf-tracking")]
#[test]
fn a_velocity_told_in_the_same_millisecond_is_taken() {
    let p = Vector3::new(0.0, 0.0, 0.0);
    let mut scene = scene::EchoScene::new();
    scene.echo_moving(1_000, p, Some(p), None);
    scene.echo_moving(1_000, p, Some(Vector3::new(2.5, 0.0, 0.0)), None);
    assert_eq!(scene.at(1_400)[0].position, Vector3::new(1.0, 0.0, 0.0));
    scene.echo_moving(1_000, p, None, None);
    assert_eq!(scene.at(1_400)[0].position, Vector3::new(1.0, 0.0, 0.0));
}

/// nextgsim#825: a told velocity above `MAX_SPEED_MPS`, or one that is not
/// finite, counts as not told. The Echo itself is taken: the source moves to
/// its position and goes on at the estimate. One at the bound is used.
#[cfg(feature = "demo-d442a-senf-tracking")]
#[test]
fn a_told_velocity_beyond_the_speed_bound_is_estimated_instead() {
    let at = |x: f64| Vector3::new(x, 0.0, 0.0);
    // The scene 400 ms after two Echoes 1 s and 2 m apart, the second telling
    // `told`: 2 m plus 400 ms at the velocity used.
    let after = |told: Vector3| {
        let mut scene = scene::EchoScene::new();
        scene.echo_moving(1_000, at(0.0), None, None);
        scene.echo_moving(2_000, at(2.0), Some(told), None);
        let points = scene.at(2_400);
        assert_eq!(points.len(), 1, "{told:?}");
        points[0].position
    };
    let bound = scene::MAX_SPEED_MPS;
    assert_eq!(after(at(bound)), at(2.0 + 0.4 * bound));
    let estimated = at(2.0 + 0.4 * 2.0);
    for told in [
        at(bound + 0.001),
        at(-bound - 0.001),
        // Each axis within the bound, the speed above it.
        Vector3::new(30.0, 30.0, 30.0),
        // The largest the RLS can carry.
        at(f64::from(i32::MAX) / 1000.0),
        at(f64::NAN),
        at(f64::INFINITY),
        at(f64::NEG_INFINITY),
    ] {
        assert_eq!(after(told), estimated, "{told:?}");
    }

    // On a source's first Echo there is nothing to estimate from: it stands.
    let mut scene = scene::EchoScene::new();
    scene.echo_moving(1_000, at(5.0), Some(at(bound + 1.0)), None);
    assert_eq!(scene.at(1_400)[0].position, at(5.0));
}

/// nextgsim#825: the gNB follows a take-off, a turn and a stop without a step of
/// metres. A UE that does not say how it moves is followed up to a heartbeat
/// late, as before.
#[cfg(feature = "demo-d442a-senf-tracking")]
#[test]
fn a_take_off_a_turn_and_a_stop_are_followed_at_once() {
    let before = worst_error_at_velocity_changes(false);
    let after = worst_error_at_velocity_changes(true);
    println!("worst position error, m: before {before:.3?}, after {after:.3?}");
    assert!(before.iter().all(|e| *e > 2.0), "before: {before:?}");
    assert!(after.iter().all(|e| *e < 0.05), "after: {after:?}");
}
