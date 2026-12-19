//! D446B's contest, request body, outcome classification and retry rules.

use std::net::Ipv4Addr;
use std::time::{Duration, Instant};

use bytes::Bytes;
use nextgsim_agent::AgentCoordinator;
use nextgsim_common::config::{AgentRuleConfig, AgentRuleKind, PolicyAuthorizationConfig};
use nextgsim_sbi_client::{SbiError, SbiResponse};
use serde_json::json;

use super::*;
use crate::agent::audit::{Audit, AuditRecord};

pub(crate) fn rule(id: &str, kind: AgentRuleKind, mbr: &str) -> AgentRuleConfig {
    AgentRuleConfig {
        id: id.into(),
        kind,
        cell: 0x10,
        priority: None,
        load_threshold_ues: 1,
        grace_s: 20,
        handback_hold_s: 60,
        peers: vec![],
        mar_bw_dl: Some(mbr.into()),
    }
}

pub(crate) fn agents() -> Vec<AgentRuleConfig> {
    vec![
        rule("premium-1", AgentRuleKind::PremiumQos, "100 Mbps"),
        rule("fair-1", AgentRuleKind::FairShare, "1 Mbps"),
    ]
}

pub(crate) fn pa(pcf_uri: &str) -> PolicyAuthorizationConfig {
    PolicyAuthorizationConfig {
        pcf_uri: pcf_uri.into(),
        ue_ipv4: Ipv4Addr::new(10, 45, 0, 2),
        flow_description: "permit out 17 from 10.45.0.1 to 10.45.0.2".into(),
        notif_uri: "http://10.33.0.10:9/af-notify".into(),
    }
}

fn demo() -> (D446b, Audit) {
    let audit = Audit::default();
    let d = D446b::from_config(&agents(), Some(&pa("http://pcf:7777")), audit.clone()).unwrap();
    (d, audit)
}

fn events(audit: &Audit) -> Vec<(String, String)> {
    audit
        .lock()
        .unwrap()
        .iter()
        .map(|r: &AuditRecord| (r.event.clone(), r.agent.clone()))
        .collect()
}

fn ev(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(e, a)| (e.to_string(), a.to_string()))
        .collect()
}

/// Both submission orders end in one execution, fair-1's, after a recorded
/// conflict on the UE's downlink flow; premium-1 is superseded when it was
/// queued first and blocked when it came second. Nothing is left queued.
#[test]
fn either_order_executes_fair_1_alone_once() {
    for (fair_first, loser) in [(false, "Superseded"), (true, "Blocked")] {
        let (mut d, audit) = demo();
        let mut coord = AgentCoordinator::new();
        d.arbitrate(&mut coord, fair_first);
        let (first, second) = if fair_first {
            ("fair-1", "premium-1")
        } else {
            ("premium-1", "fair-1")
        };
        assert_eq!(
            events(&audit),
            ev(&[
                ("IntentSubmitted", first),
                ("IntentSubmitted", second),
                ("ConflictDetected", second),
                ("Resolved", "fair-1"),
                (loser, "premium-1"),
                ("Executed", "fair-1"),
            ]),
            "fair_first={fair_first}"
        );
        let records = audit.lock().unwrap().clone();
        assert!(
            records[2].detail.ends_with("on QosFlow:ue:10.45.0.2/dl"),
            "{}",
            records[2].detail
        );
        assert_eq!(
            records[5].detail,
            "AdjustQos ue:10.45.0.2/dl marBwDl=1 Mbps: Npcf_PolicyAuthorization_Create to \
             http://pcf:7777"
        );
        assert!(
            coord.process_intents_full().is_empty(),
            "nothing left queued"
        );
        let d = d.decision.unwrap();
        assert_eq!(
            (d.agent.as_str(), d.mar_bw_dl.as_str()),
            ("fair-1", "1 Mbps")
        );
    }
}

/// The request pcfd needs to install an AF PCC rule: notifUri and suppFeat
/// (mandatory), one UE address, and one media component carrying the MBR, the
/// 5QI convention and the downlink flow.
#[test]
fn the_af_request_is_the_create_pcfd_installs() {
    let body = af_request_json(&pa("http://pcf:7777"), "1 Mbps");
    let golden = json!({
        "notifUri": "http://10.33.0.10:9/af-notify",
        "suppFeat": "0",
        "ueIpv4": "10.45.0.2",
        "medComponents": {"1": {
            "medCompN": 1,
            "qosReference": "9",
            "marBwDl": "1 Mbps",
            "fStatus": "ENABLED",
            "medSubComps": {"1": {
                "fNum": 1,
                "fDescs": ["permit out 17 from 10.45.0.1 to 10.45.0.2"]
            }}
        }}
    });
    assert_eq!(body, golden);
}

fn resp(status: u16, body: &str, location: Option<&str>) -> Result<SbiResponse, SbiError> {
    let mut headers = http::HeaderMap::new();
    if let Some(l) = location {
        headers.insert("location", l.parse().unwrap());
    }
    Ok(SbiResponse {
        status: http::StatusCode::from_u16(status).unwrap(),
        headers,
        body: Bytes::from(body.to_string()),
    })
}

/// What may be retried is what cannot have taken effect: a connection never
/// made, or pcfd's 500 PDU_SESSION_NOT_AVAILABLE. A timeout or another 5xx may
/// have been acted on (unknown, final); a 4xx or a local error is refused
/// (final).
#[test]
fn the_outcome_of_a_post_is_classified_by_what_may_have_taken_effect() {
    use PostOutcome::*;
    let cause = |c: &str| json!({"status": 500, "cause": c}).to_string();
    let cases: Vec<(Result<SbiResponse, SbiError>, PostOutcome)> = vec![
        (
            resp(
                201,
                "{}",
                Some("/npcf-policyauthorization/v1/app-sessions/42"),
            ),
            Created(Some("42".into())),
        ),
        (resp(201, "{}", None), Created(None)),
        (
            resp(500, &cause("PDU_SESSION_NOT_AVAILABLE"), None),
            NotSignalled("500 PDU_SESSION_NOT_AVAILABLE".into()),
        ),
        (resp(500, "", None), Unknown("500 (no cause)".into())),
        (
            resp(500, &cause("SYSTEM_FAILURE"), None),
            Unknown("500 SYSTEM_FAILURE".into()),
        ),
        (resp(503, "", None), Unknown("503 (no cause)".into())),
        (resp(200, "{}", None), Unknown("200 (no cause)".into())),
        (
            resp(
                400,
                &json!({"cause": "MANDATORY_IE_MISSING"}).to_string(),
                None,
            ),
            Rejected("400 MANDATORY_IE_MISSING".into()),
        ),
        (
            Err(SbiError::Forbidden),
            Rejected("403 Forbidden from the producer".into()),
        ),
        (
            Err(SbiError::Timeout(Duration::from_secs(5))),
            Unknown("no answer within 5s".into()),
        ),
        (
            Err(SbiError::Connect {
                authority: "pcf:7777".into(),
                source: std::io::Error::from(std::io::ErrorKind::ConnectionRefused),
            }),
            NotSignalled("connect to pcf:7777 failed: connection refused".into()),
        ),
    ];
    for (res, want) in cases {
        assert_eq!(PostOutcome::from_response(&res), want, "{res:?}");
    }
    // The ActuationResult fields: a refusal and an unknown are both final
    // (signalled), told apart by the detail prefix.
    assert_eq!(
        Created(None).actuation(),
        (true, true, "201 Created, appSessionId=-".into())
    );
    assert_eq!(
        NotSignalled("x".into()).actuation(),
        (false, false, "x".into())
    );
    assert_eq!(
        Rejected("x".into()).actuation(),
        (false, true, "rejected: x".into())
    );
    assert_eq!(
        Unknown("x".into()).actuation(),
        (false, true, "unknown: x".into())
    );
}

const ARB: Option<&str> = Some(MODE_ARBITRATED);

/// Nothing happens, and no agent is registered, unless the demo is active in
/// `arbitrated` and a UE is served; then one POST, and none while it is in
/// flight.
#[test]
fn only_an_arbitrated_tick_with_a_served_ue_posts_and_one_at_a_time() {
    let (mut d, audit) = demo();
    let mut coord = AgentCoordinator::new();
    let t = Instant::now();
    assert_eq!(d.on_tick(&mut coord, t, true, None), None, "demo off");
    assert_eq!(d.on_tick(&mut coord, t, true, Some("no-agents")), None);
    assert_eq!(d.on_tick(&mut coord, t, false, ARB), None, "no UE");
    assert_eq!(
        coord.agent_count(),
        0,
        "no agent registered before the contest"
    );
    assert!(audit.lock().unwrap().is_empty());

    let post = d.on_tick(&mut coord, t, true, ARB).unwrap();
    assert_eq!(coord.agent_count(), 2);
    assert_eq!(
        post.uri,
        "http://pcf:7777/npcf-policyauthorization/v1/app-sessions"
    );
    assert_eq!(post.body, af_request_json(&pa("http://pcf:7777"), "1 Mbps"));
    assert_eq!(post.attempt, 1);
    assert!(d.owns(&post.intent_id));
    assert_eq!(d.on_tick(&mut coord, t, true, ARB), None, "in flight");
}

/// A POST that signalled nothing goes again, the same request, at the first
/// tick at least [`RETRY_BACKOFF`] later that finds a UE served,
/// [`MAX_POST_ATTEMPTS`] in all.
#[test]
fn an_unsignalled_failure_is_retried_after_the_backoff_up_to_three_attempts() {
    let (mut d, audit) = demo();
    let mut coord = AgentCoordinator::new();
    let mut t = Instant::now();
    let first = d.on_tick(&mut coord, t, true, ARB).unwrap();
    let mut posts = vec![first.clone()];
    loop {
        let last = posts.last().unwrap().clone();
        assert!(d.on_actuation(
            &last.intent_id,
            false,
            false,
            "500 PDU_SESSION_NOT_AVAILABLE",
            t,
            ARB
        ));
        let early = t + RETRY_BACKOFF - Duration::from_millis(1);
        assert_eq!(
            d.on_tick(&mut coord, early, true, ARB),
            None,
            "inside the backoff"
        );
        t += RETRY_BACKOFF;
        assert_eq!(d.on_tick(&mut coord, t, false, ARB), None, "no UE");
        match d.on_tick(&mut coord, t, true, ARB) {
            Some(p) => posts.push(p),
            None => break,
        }
    }
    assert_eq!(posts.len() as u32, MAX_POST_ATTEMPTS);
    for (i, p) in posts.iter().enumerate() {
        assert_eq!(
            (p.attempt, &p.intent_id, &p.body),
            (i as u32 + 1, &first.intent_id, &first.body)
        );
    }
    assert!(d.is_done());
    let records = audit.lock().unwrap().clone();
    let failed: Vec<&str> = records
        .iter()
        .filter(|r| r.event == "ActuationFailed")
        .map(|r| r.detail.as_str())
        .collect();
    assert_eq!(failed.len(), 3);
    assert!(
        failed[0].ends_with(
            "attempt 1/3: 500 PDU_SESSION_NOT_AVAILABLE; not signalled, retried in 2000 ms or later"
        ),
        "{}",
        failed[0]
    );
    assert!(
        failed[2].ends_with(
            "attempt 3/3: 500 PDU_SESSION_NOT_AVAILABLE; not signalled, attempts exhausted"
        ),
        "{}",
        failed[2]
    );
}

/// A retry pending when the mode leaves `arbitrated` is cancelled, audited,
/// and never fires, not even after a switch back.
#[test]
fn a_retry_pending_at_a_switch_away_never_fires() {
    for away in [None, Some("no-agents")] {
        let (mut d, audit) = demo();
        let mut coord = AgentCoordinator::new();
        let t = Instant::now();
        let post = d.on_tick(&mut coord, t, true, ARB).unwrap();
        assert!(d.on_actuation(&post.intent_id, false, false, "connect refused", t, ARB));
        assert_eq!(d.on_tick(&mut coord, t + RETRY_BACKOFF, true, away), None);
        assert_eq!(
            d.on_tick(&mut coord, t + RETRY_BACKOFF * 2, true, ARB),
            None,
            "{away:?}"
        );
        assert!(d.is_done());
        let last = audit.lock().unwrap().last().cloned().unwrap();
        assert_eq!(
            (last.event.as_str(), last.agent.as_str()),
            ("Cancelled", "fair-1")
        );
        assert_eq!(
            last.detail,
            format!("retry 2/3 cancelled: mode {}", away.unwrap_or("off"))
        );
    }
}

/// A POST already out when the mode leaves `arbitrated` completes; its result
/// is audited `ActuationLate`, never as the demo's success, and nothing
/// follows it.
#[test]
fn a_result_after_a_switch_away_is_late_and_final() {
    for (success, signalled, detail) in [
        (true, true, "201 Created, appSessionId=42"),
        (false, false, "500 PDU_SESSION_NOT_AVAILABLE"),
    ] {
        let (mut d, audit) = demo();
        let mut coord = AgentCoordinator::new();
        let t = Instant::now();
        let post = d.on_tick(&mut coord, t, true, ARB).unwrap();
        assert!(d.on_actuation(
            &post.intent_id,
            success,
            signalled,
            detail,
            t,
            Some("no-agents")
        ));
        let last = audit.lock().unwrap().last().cloned().unwrap();
        assert_eq!(
            (last.event.as_str(), last.agent.as_str()),
            ("ActuationLate", "fair-1")
        );
        assert_eq!(
            last.detail,
            format!(
                "intent {} attempt 1/3 answered in mode no-agents: {detail}",
                post.intent_id
            )
        );
        assert!(d.is_done());
        assert_eq!(d.on_tick(&mut coord, t + RETRY_BACKOFF, true, ARB), None);
        assert_eq!(
            audit
                .lock()
                .unwrap()
                .iter()
                .filter(|r| r.event.starts_with("Actuation"))
                .count(),
            1
        );
    }
}

/// A 201 ends the demo; a final failure is `ActuationFailed` when refused and
/// `ActuationUnknown` when it may have taken effect; neither is retried.
#[test]
fn a_final_outcome_is_audited_and_never_retried() {
    for (success, detail, event) in [
        (true, "201 Created, appSessionId=42", "ActuationSucceeded"),
        (
            false,
            "rejected: 400 MANDATORY_IE_MISSING",
            "ActuationFailed",
        ),
        (false, "unknown: no answer within 5s", "ActuationUnknown"),
        (false, "unknown: 500 (no cause)", "ActuationUnknown"),
    ] {
        let (mut d, audit) = demo();
        let mut coord = AgentCoordinator::new();
        let t = Instant::now();
        let post = d.on_tick(&mut coord, t, true, ARB).unwrap();
        assert!(d.on_actuation(&post.intent_id, success, true, detail, t, ARB));
        assert_eq!(
            d.on_tick(&mut coord, t + RETRY_BACKOFF, true, ARB),
            None,
            "{detail}"
        );
        let last = audit.lock().unwrap().last().cloned().unwrap();
        assert_eq!(
            (last.event.as_str(), last.agent.as_str()),
            (event, "fair-1")
        );
        assert_eq!(
            last.detail,
            format!("intent {} attempt 1/3: {detail}", post.intent_id)
        );
    }
}

/// Another demo's result is not D446B's: it audits nothing and says so.
#[test]
fn a_result_for_another_intent_is_not_d446bs() {
    let (mut d, audit) = demo();
    let mut coord = AgentCoordinator::new();
    let t = Instant::now();
    let post = d.on_tick(&mut coord, t, true, ARB).unwrap();
    let before = audit.lock().unwrap().len();
    assert!(!d.on_actuation(
        "lb-1-intent",
        false,
        true,
        "HANDOVER PREPARATION FAILURE",
        t,
        ARB
    ));
    assert_eq!(audit.lock().unwrap().len(), before);
    assert!(d.owns(&post.intent_id), "still in flight");
}

/// Without both agents and the block there is no D446B.
#[test]
fn the_demo_needs_both_agents_and_the_pcf() {
    let audit = Audit::default();
    let p = pa("http://pcf:7777");
    assert!(D446b::from_config(&agents(), None, audit.clone()).is_none());
    assert!(D446b::from_config(&agents()[..1], Some(&p), audit.clone()).is_none());
    assert!(D446b::from_config(&agents()[1..], Some(&p), audit.clone()).is_none());
    assert!(D446b::from_config(&agents(), Some(&p), audit).is_some());
}
