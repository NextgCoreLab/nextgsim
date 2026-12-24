//! The cascade run (nextgsim#474): the gate, the infer exchange over
//! loopback, and both together against the stub eesd.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use nextgsim_common::config::EecClientConfig;
use nextgsim_sbi_client::{SbiClient, SbiClientConfig};
use nextgsim_semantic::d443a_cascade::{
    committed_heldout, Decision, Labelled, LinearModel, WireSample, LARGE_SHA256, SMALL_SHA256,
    SMALL_WEIGHTS, TAU_PERCENT,
};
use tokio::net::UdpSocket;

use super::cascade::{classify, Gate, Keep, Outcome, Policy, Route, Summary, Target};
use super::eel::Selected;
use super::infer::{self, AskError, InferStats, RateLimit, Reply, Request};
use super::stub_ees::{EecReply, StubEes};
use super::EECREG_PATH;

const LOCAL: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);

fn gate(infer_port: u16) -> Gate {
    Gate {
        tau: f64::from(TAU_PERCENT) / 100.0,
        deadline_ms: 25,
        infer_port,
        answer_timeout: Duration::from_millis(1000),
    }
}

fn selected(budget: Option<u32>, ip: Option<IpAddr>) -> Vec<Selected> {
    ["eas-regional", "eas-local"]
        .into_iter()
        .map(|id| Selected {
            eas_id: id.into(),
            ip,
            achievable_latency_ms: budget,
            budget_src: None,
        })
        .collect()
}

// ---- the gate --------------------------------------------------------------

#[test]
fn the_policy_and_tau_decide_who_may_leave_474() {
    let g = gate(1);
    for (policy, conf, want) in [
        (Policy::Cascade, 0.5, Ok(())),
        (Policy::Cascade, 0.8799, Ok(())),
        (Policy::Cascade, 0.88, Err(Keep::Confident)),
        (Policy::Cascade, 1.0, Err(Keep::Confident)),
        (Policy::UeOnly, 0.1, Err(Keep::Policy)),
        (Policy::AlwaysOffload, 1.0, Ok(())),
    ] {
        assert_eq!(g.wants_help(policy, conf), want, "{policy} {conf}");
    }
    let zero = Gate { tau: 0.0, ..g };
    assert_eq!(zero.wants_help(Policy::Cascade, 0.0), Err(Keep::Confident));
}

#[test]
fn the_selection_is_taken_only_within_the_deadline_474() {
    let g = gate(9474);
    let target = Target {
        eas_id: "eas-regional".into(),
        addr: SocketAddr::new(LOCAL, 9474),
        budget_ms: 25,
    };
    for (selection, want) in [
        (Ok(selected(Some(25), Some(LOCAL))), Ok(target)),
        (Ok(selected(Some(26), Some(LOCAL))), Err(Keep::Deadline(26))),
        (Ok(selected(None, Some(LOCAL))), Err(Keep::NoBudget)),
        (Ok(selected(Some(1), None)), Err(Keep::NoAddress)),
        (Err("ees-404".to_string()), Err(Keep::Ees("ees-404".into()))),
        (Ok(vec![]), Err(Keep::Ees("no-discovered-eas".into()))),
    ] {
        assert_eq!(g.admit(selection.clone()), want, "{selection:?}");
    }
}

#[test]
fn a_policy_parses_back_and_nothing_else_does_474() {
    for p in [Policy::Cascade, Policy::UeOnly, Policy::AlwaysOffload] {
        assert_eq!(p.to_string().parse(), Ok(p));
    }
    assert!("Cascade".parse::<Policy>().is_err());
    assert!("".parse::<Policy>().is_err());
}

fn outcome(route: Route) -> Outcome {
    Outcome {
        batch: 7,
        n: 3,
        policy: Policy::Cascade,
        truth: 2,
        local: Decision {
            label: 1,
            confidence: 0.5,
            margin: 0.1,
        },
        route,
    }
}

fn escalated(answer: Result<(u8, f32, u32), AskError>) -> Route {
    Route::Escalated {
        target: Target {
            eas_id: "eas-local".into(),
            addr: SocketAddr::new(LOCAL, 1),
            budget_ms: 12,
        },
        answer,
    }
}

#[test]
fn every_outcome_has_its_own_line_and_count_474() {
    let head = "CASCADE batch=7 n=3 policy=cascade truth=2 local=1/0.500000 ";
    let sent = "decision=escalate eas=eas-local budget=12 deadline=25 ";
    let cases = [
        (
            Route::Kept(Keep::Policy),
            "decision=keep reason=policy final=1".to_string(),
        ),
        (
            Route::Kept(Keep::Confident),
            "decision=keep reason=confident final=1".into(),
        ),
        (
            Route::Kept(Keep::NoBudget),
            "decision=keep reason=no-budget final=1".into(),
        ),
        (
            Route::Kept(Keep::NoAddress),
            "decision=keep reason=eas-without-address final=1".into(),
        ),
        (
            Route::Kept(Keep::Ees("ees-error (a b\nn=9)".into())),
            "decision=keep reason=ees-error_(a_b_n_9) final=1".into(),
        ),
        (
            Route::Kept(Keep::Deadline(31)),
            "decision=keep reason=deadline budget=31 deadline=25 final=1".into(),
        ),
        (
            escalated(Ok((2, 0.75, 14))),
            format!("{sent}result=answered rtt=14 remote=2/0.750000 final=2"),
        ),
        (
            escalated(Err(AskError::NoAnswer("none".into()))),
            format!("{sent}result=no-answer why=none final=1"),
        ),
        (
            escalated(Err(AskError::BadAnswer("label 9".into()))),
            format!("{sent}result=bad-answer why=label_9 final=1"),
        ),
    ];
    let mut s = Summary::default();
    for (route, want) in cases {
        let o = outcome(route);
        assert_eq!(o.line(&gate(1)), format!("{head}{want}"));
        s.add(&o);
    }
    assert_eq!(
        s.line(7),
        "CASCADE-SUMMARY batch=7 n=9 escalated=3 answered=1 no_answer=1 bad_answer=1 \
         declined_deadline=1 declined_other=3 correct=1 correct_ue_only=0"
    );
}

// ---- the frames ------------------------------------------------------------

fn heldout() -> Vec<Labelled> {
    committed_heldout().expect("held-out set")
}

fn request(n: u32) -> Request {
    Request {
        batch: 7,
        n,
        sample: heldout()[n as usize].1.clone(),
    }
}

fn reply(n: u32) -> Reply {
    Reply {
        batch: 7,
        n,
        label: 2,
        confidence: 0.9,
        eas_id: "eas-local".into(),
    }
}

#[test]
fn the_frames_round_trip_and_anything_else_is_dropped_474() {
    let f = infer::request_frame(&request(3));
    assert_eq!(infer::parse_request(&f), Some(request(3)));
    let a = infer::answer_frame(&reply(3));
    assert_eq!(infer::parse_answer(&a), Some(reply(3)));
    assert!(a.len() < f.len(), "no amplification");
    assert_eq!(infer::parse_request(&f[..287]), None);
    assert_eq!(infer::parse_request(&[&f[..], &[0]].concat()), None);
    assert_eq!(infer::parse_request(&[]), None);
    assert_eq!(infer::parse_answer(&a[..63]), None);
    for at in [0, 4, 5] {
        let (mut f, mut a) = (f, a);
        f[at] ^= 0xff;
        a[at] ^= 0xff;
        assert_eq!(infer::parse_request(&f), None, "octet {at}");
        assert_eq!(infer::parse_answer(&a), None, "octet {at}");
    }
    let mut nan = f;
    nan[16..20].copy_from_slice(&f32::NAN.to_be_bytes());
    assert_eq!(infer::parse_request(&nan), None);
    let long = Reply {
        eas_id: "e".repeat(60),
        ..reply(3)
    };
    let cut = infer::parse_answer(&infer::answer_frame(&long)).unwrap();
    assert_eq!(cut.eas_id, "e".repeat(40));
}

#[test]
fn an_answer_is_refused_by_what_is_wrong_with_it_474() {
    assert_eq!(reply(0).check("eas-local"), Ok(()));
    assert!(reply(0)
        .check("eas-regional")
        .unwrap_err()
        .contains("eas-local"));
    for label in [8, 255] {
        let r = Reply { label, ..reply(0) };
        assert!(r.check("eas-local").unwrap_err().starts_with("label"));
    }
    for confidence in [f32::NAN, f32::INFINITY, -0.1, 1.1] {
        let r = Reply {
            confidence,
            ..reply(0)
        };
        assert!(r.check("eas-local").unwrap_err().starts_with("confidence"));
    }
}

#[test]
fn a_source_is_limited_alone_and_the_table_is_bounded_474() {
    let ip = |n: u32| IpAddr::V4(Ipv4Addr::from(0x0a00_0000 + n));
    let start = Instant::now();
    let mut l = RateLimit::default();
    let burst = (0..100).filter(|_| l.allow(ip(1), start)).count();
    assert_eq!(burst, infer::BURST as usize);
    assert!(l.allow(ip(2), start), "another source is served");
    assert!(!l.allow(ip(1), start + Duration::from_millis(15)));
    assert!(l.allow(ip(1), start + Duration::from_millis(40)));

    // Ten times the rate for ten seconds gets the rate.
    let mut l = RateLimit::default();
    let served = (0..5000u64)
        .filter(|i| l.allow(ip(1), start + Duration::from_millis(2 * i)))
        .count();
    assert!((500..=511).contains(&served), "{served}");

    let mut l = RateLimit::default();
    let sources = infer::MAX_SOURCES as u32;
    assert!((0..sources).all(|n| l.allow(ip(n), start)));
    assert!(!l.allow(ip(sources), start), "the table is full");
    assert!(l.allow(ip(0), start), "a tracked source is still served");
    let later = start + Duration::from_secs(1);
    assert!(l.allow(ip(sources), later), "idle sources make room");
}

// ---- over loopback ---------------------------------------------------------

async fn eas(eas_id: &str) -> (SocketAddr, Arc<InferStats>) {
    let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let at = socket.local_addr().unwrap();
    let stats = Arc::new(InferStats::default());
    let model = infer::large_model(LARGE_SHA256).unwrap();
    tokio::spawn(infer::serve(socket, eas_id.into(), model, stats.clone()));
    (at, stats)
}

/// An EAS that answers each request with `frames(request)`.
async fn fake_eas(frames: impl Fn(Request) -> Vec<Vec<u8>> + Send + 'static) -> SocketAddr {
    let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let at = socket.local_addr().unwrap();
    tokio::spawn(async move {
        let mut buf = [0u8; 2048];
        while let Ok((len, from)) = socket.recv_from(&mut buf).await {
            for f in frames(infer::parse_request(&buf[..len]).expect("a request")) {
                let _ = socket.send_to(&f, from).await;
            }
        }
    });
    at
}

const SHORT: Duration = Duration::from_millis(200);

#[tokio::test]
async fn the_eas_answers_what_the_large_model_says_474() {
    let (at, stats) = eas("eas-local").await;
    let large = infer::large_model(LARGE_SHA256).unwrap();
    for n in 0..5 {
        let (r, _) = infer::ask(at, None, "eas-local", &request(n), Duration::from_secs(5))
            .await
            .unwrap();
        let want = large.infer(&request(n).sample.features()).unwrap();
        assert_eq!(
            (r.label, r.confidence),
            (want.label, want.confidence as f32)
        );
    }
    assert_eq!(stats.answered.load(Ordering::Relaxed), 5);
    assert!(infer::large_model(SMALL_SHA256).is_err());
}

#[tokio::test]
async fn the_eas_drops_garbage_and_goes_on_474() {
    let (at, stats) = eas("eas-local").await;
    let c = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    c.send_to(&[0u8; 288], at).await.unwrap();
    c.send_to(b"x", at).await.unwrap();
    // A scale the task cannot produce.
    let mut huge = infer::request_frame(&request(0));
    huge[16..20].copy_from_slice(&1e34f32.to_be_bytes());
    c.send_to(&huge, at).await.unwrap();
    assert!(
        infer::ask(at, None, "eas-local", &request(1), Duration::from_secs(5))
            .await
            .is_ok()
    );
    assert_eq!(stats.malformed.load(Ordering::Relaxed), 3);
    assert_eq!(stats.answered.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn only_this_samples_answer_from_this_eas_counts_474() {
    // Answers for another sample and another batch come first, and are not taken.
    let at = fake_eas(|r| {
        let other = |batch, n| {
            infer::answer_frame(&Reply {
                batch,
                label: 5,
                ..reply(n)
            })
            .to_vec()
        };
        vec![
            other(r.batch, r.n.wrapping_sub(1)),
            other(r.batch + 1, r.n),
            infer::answer_frame(&reply(r.n)).to_vec(),
        ]
    })
    .await;
    let (r, _) = infer::ask(at, None, "eas-local", &request(4), Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!((r.n, r.label), (4, 2));

    let err = infer::ask(at, None, "eas-cloud", &request(4), Duration::from_secs(5)).await;
    assert!(matches!(err, Err(AskError::BadAnswer(_))), "{err:?}");

    let stale = fake_eas(|r| vec![infer::answer_frame(&reply(r.n - 1)).to_vec()]).await;
    let err = infer::ask(stale, None, "eas-local", &request(4), SHORT).await;
    assert!(matches!(err, Err(AskError::NoAnswer(_))), "{err:?}");
}

// ---- the gate and the exchange against the stub eesd -------------------------

async fn ees_with(eases: &[(&str, u32)]) -> (StubEes, EecClientConfig, SbiClient) {
    let ees = StubEes::start().await;
    for (id, _) in eases {
        ees.put_eas(serde_json::json!({ "easId": id, "endPt": { "ipv4Addrs": ["127.0.0.1"] } }));
    }
    ees.set_reply(EecReply::Select(
        eases.iter().map(|(id, ms)| ((*id).into(), *ms)).collect(),
    ));
    let cfg = serde_yaml::from_str(&format!(
        "ees: \"{}\"\neec_id: eec-474\neass: [eas-local]\n",
        ees.api_root
    ))
    .unwrap();
    let client = SbiClient::new(SbiClientConfig {
        timeout: Duration::from_secs(5),
        retries: 0,
        ..SbiClientConfig::default()
    });
    (ees, cfg, client)
}

fn small() -> LinearModel {
    LinearModel::load(SMALL_WEIGHTS, SMALL_SHA256).unwrap()
}

/// Selections asked of the stub.
fn asked(ees: &StubEes) -> usize {
    ees.seen()
        .iter()
        .filter(|s| s.method == "POST" && s.path == EECREG_PATH)
        .count()
}

/// The held-out batch gives the offline results: 77 escalations, 193 correct
/// against 172 for the UE alone. One selection per escalation, none kept.
#[tokio::test]
async fn the_heldout_batch_matches_the_offline_table_474() {
    let (at, stats) = eas("eas-local").await;
    let (ees, cfg, client) = ees_with(&[("eas-local", 12)]).await;
    let g = Gate {
        answer_timeout: Duration::from_secs(5),
        ..gate(at.port())
    };
    let (small, mut s) = (small(), Summary::default());
    for (n, sample) in (0u32..).zip(&heldout()) {
        let o = classify(&client, &cfg, &g, &small, Policy::Cascade, 1, n, sample)
            .await
            .unwrap();
        s.add(&o);
        if matches!(o.route, Route::Escalated { .. }) {
            // Below the EAS's rate for one source.
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }
    assert_eq!(
        s,
        Summary {
            n: 200,
            escalated: 77,
            answered: 77,
            correct: 193,
            correct_ue_only: 172,
            ..Summary::default()
        }
    );
    assert_eq!(asked(&ees), 77);
    assert_eq!(ees.eec_count(), 0, "each asking registration is deleted");
    assert_eq!(stats.answered.load(Ordering::Relaxed), 77);
}

/// The first held-out sample the small model is unsure about.
fn unsure() -> (u32, Labelled) {
    let (small, g) = (small(), gate(1));
    (0u32..)
        .zip(heldout())
        .find(|(_, (_, w))| small.infer(&w.features()).unwrap().confidence < g.tau)
        .expect("an escalation")
}

#[tokio::test]
async fn a_declined_or_unanswered_sample_keeps_its_local_label_474() {
    let (ees, cfg, client) = ees_with(&[("eas-local", 31)]).await;
    let (n, sample) = unsure();
    let silent = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let run = |g: Gate, policy| {
        let (client, cfg, sample) = (&client, &cfg, &sample);
        async move {
            classify(client, cfg, &g, &small(), policy, 1, n, sample)
                .await
                .unwrap()
        }
    };
    let g = Gate {
        answer_timeout: SHORT,
        ..gate(silent.local_addr().unwrap().port())
    };

    let o = run(g.clone(), Policy::Cascade).await;
    assert_eq!(o.route, Route::Kept(Keep::Deadline(31)));
    assert_eq!(o.label(), o.local.label);
    assert_eq!(asked(&ees), 1);

    let o = run(g.clone(), Policy::UeOnly).await;
    assert_eq!(o.route, Route::Kept(Keep::Policy));
    let tau0 = Gate {
        tau: 0.0,
        ..g.clone()
    };
    let o = run(tau0, Policy::Cascade).await;
    assert_eq!(o.route, Route::Kept(Keep::Confident));
    assert_eq!(asked(&ees), 1, "neither asks the EES");

    ees.set_reply(EecReply::Status(404));
    let o = run(g.clone(), Policy::Cascade).await;
    assert_eq!(o.route, Route::Kept(Keep::Ees("ees-404".into())));

    ees.set_reply(EecReply::Select(vec![("eas-local".into(), 12)]));
    let o = run(g, Policy::Cascade).await;
    assert!(
        matches!(
            &o.route,
            Route::Escalated {
                answer: Err(AskError::NoAnswer(_)),
                ..
            }
        ),
        "{o:?}"
    );
    assert_eq!(o.label(), o.local.label);
}

/// The answer comes after the deadline but within the answer timeout: it
/// counts, because the deadline judges eesd's prediction only.
#[tokio::test]
async fn a_slow_answer_within_the_timeout_counts_474() {
    let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let port = socket.local_addr().unwrap().port();
    tokio::spawn(async move {
        let mut buf = [0u8; 2048];
        let (len, from) = socket.recv_from(&mut buf).await.unwrap();
        let r = infer::parse_request(&buf[..len]).unwrap();
        tokio::time::sleep(Duration::from_millis(60)).await;
        let f = infer::answer_frame(&Reply {
            batch: r.batch,
            ..reply(r.n)
        });
        socket.send_to(&f, from).await.unwrap();
    });
    let (_ees, cfg, client) = ees_with(&[("eas-local", 12)]).await;
    let (n, sample) = unsure();
    let g = Gate {
        answer_timeout: Duration::from_secs(5),
        ..gate(port)
    };
    let o = classify(&client, &cfg, &g, &small(), Policy::Cascade, 1, n, &sample)
        .await
        .unwrap();
    let Route::Escalated {
        answer: Ok((label, _, rtt)),
        ..
    } = o.route
    else {
        panic!("{o:?}");
    };
    assert!(label == 2 && rtt >= 60, "{label} {rtt}");
}

/// A sample the small model has no finite answer for is no outcome, under any
/// policy, and the EES is not asked.
#[tokio::test]
async fn a_sample_without_a_finite_answer_is_no_outcome_474() {
    let (ees, cfg, client) = ees_with(&[("eas-local", 12)]).await;
    let far = (0, WireSample::from_features(&[f32::MAX; 128]));
    for policy in [Policy::Cascade, Policy::UeOnly, Policy::AlwaysOffload] {
        let o = classify(&client, &cfg, &gate(1), &small(), policy, 1, 0, &far).await;
        assert_eq!(o, None, "{policy}");
    }
    assert_eq!(asked(&ees), 0);
}

/// Random 288-octet frames never panic the parser, and what it accepts can be
/// classified.
#[test]
fn random_frames_are_dropped_or_classified_474() {
    let model = infer::large_model(LARGE_SHA256).unwrap();
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut parsed = 0;
    for i in 0..2000 {
        let mut f = [0u8; infer::REQUEST_LEN];
        for b in &mut f {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *b = x as u8;
        }
        if i % 2 == 0 {
            f[..6].copy_from_slice(b"D44I\x01\x01");
        }
        if let Some(r) = infer::parse_request(&f) {
            parsed += 1;
            let d = model.infer(&r.sample.features()).expect("finite");
            assert!(usize::from(d.label) < 8);
        }
    }
    assert!((1..=1000).contains(&parsed), "{parsed}");
    assert_eq!(WireSample::from_bytes(&[0; 260]), None);
}
