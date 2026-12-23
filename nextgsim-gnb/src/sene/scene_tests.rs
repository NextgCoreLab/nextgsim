//! Demo D442A's Echo scene and mode perturbations (nextgsim#469 S2b).

use nextgsim_isac::detection::{Detection, DetectionKind};

use super::*;

fn v(x: f64, y: f64, z: f64) -> Vector3 {
    Vector3::new(x, y, z)
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

fn assert_point(p: &ScenePoint, pos: (f64, f64, f64), vel: Option<(f64, f64, f64)>) {
    assert!(
        near(p.position.x, pos.0) && near(p.position.y, pos.1) && near(p.position.z, pos.2),
        "position {:?}, want {pos:?}",
        p.position
    );
    match (p.velocity, vel) {
        (None, None) => {}
        (Some(got), Some(want)) => assert!(
            near(got.x, want.0) && near(got.y, want.1) && near(got.z, want.2),
            "velocity {got:?}, want {want:?}"
        ),
        (got, want) => panic!("velocity {got:?}, want {want:?}"),
    }
}

#[test]
fn an_empty_scene_has_no_targets() {
    assert!(EchoScene::new().at(1_000).is_empty());
}

/// The first Echo is a target with no velocity (so no Doppler), where it was
/// heard; it is not moved on, having no velocity.
#[test]
fn a_first_echo_is_a_target_without_velocity() {
    let mut s = EchoScene::new();
    s.echo(1_000, v(15.0, 0.0, 30.0));
    let at = s.at(1_900);
    assert_eq!(at.len(), 1);
    assert_point(&at[0], (15.0, 0.0, 30.0), None);
}

/// A second Echo gives the velocity, and the scene at a later time moves the
/// target on at it from the last Echo.
#[test]
fn the_scene_is_moved_on_to_the_report_time() {
    let mut s = EchoScene::new();
    s.echo(1_000, v(15.0, 0.0, 30.0));
    s.echo(2_000, v(16.0, 0.0, 30.0));
    let at = s.at(2_500);
    assert_eq!(at.len(), 1, "one source, not two");
    assert_point(&at[0], (16.5, 0.0, 30.0), Some((1.0, 0.0, 0.0)));
    // Not moved back for a time before the last Echo.
    assert_point(&s.at(1_500)[0], (16.0, 0.0, 30.0), Some((1.0, 0.0, 0.0)));
}

/// The velocity is that of the last heartbeat period, so it follows a start and
/// a stop within one Echo (nextgcore#2582).
#[test]
fn the_velocity_follows_a_start_and_a_stop() {
    let mut s = EchoScene::new();
    for (i, x) in [15.0, 15.0, 15.0, 17.5].into_iter().enumerate() {
        s.echo(1_000 * i as u64, v(x, 0.0, 30.0));
    }
    assert_point(&s.at(3_000)[0], (17.5, 0.0, 30.0), Some((2.5, 0.0, 0.0)));
    s.echo(4_000, v(17.5, 0.0, 30.0));
    assert_point(&s.at(4_000)[0], (17.5, 0.0, 30.0), Some((0.0, 0.0, 0.0)));
}

/// Two Echoes a moment apart do not make a velocity while an older one is kept.
#[test]
fn echoes_a_moment_apart_do_not_make_a_great_speed() {
    let mut s = EchoScene::new();
    s.echo(0, v(0.0, 0.0, 30.0));
    s.echo(1_000, v(1.0, 0.0, 30.0));
    s.echo(1_001, v(2.001, 0.0, 30.0));
    let got = s.at(1_001)[0].velocity.expect("a velocity");
    assert!(near(got.x, 2.001 / 1.001), "{got:?}, not 1001 m/s");
}

/// Two targets apart are two sources; each Echo joins the nearer one.
#[test]
fn each_echo_joins_the_nearest_source() {
    let mut s = EchoScene::new();
    s.echo(0, v(0.0, 0.0, 30.0));
    s.echo(0, v(60.0, 0.0, 30.0));
    s.echo(1_000, v(58.0, 0.0, 30.0));
    s.echo(1_000, v(1.0, 0.0, 30.0));
    let at = s.at(1_000);
    assert_eq!(at.len(), 2);
    assert_point(&at[0], (1.0, 0.0, 30.0), Some((1.0, 0.0, 0.0)));
    assert_point(&at[1], (58.0, 0.0, 30.0), Some((-2.0, 0.0, 0.0)));
    // Both within the gate: the nearer one, not the first.
    s.echo(2_000, v(50.0, 0.0, 30.0));
    let at = s.at(2_000);
    assert_point(&at[0], (2.0, 0.0, 30.0), Some((1.0, 0.0, 0.0)));
    assert_point(&at[1], (50.0, 0.0, 30.0), Some((-8.0, 0.0, 0.0)));
}

/// An Echo farther than MAX_SPEED_MPS could carry a source (plus the slack)
/// is a new source; one just inside joins.
#[test]
fn the_gate_is_the_fastest_travel_plus_the_slack() {
    let mut s = EchoScene::new();
    s.echo(0, v(0.0, 0.0, 0.0));
    let edge = MAX_SPEED_MPS * 0.5 + GATE_SLACK_M;
    s.echo(500, v(edge, 0.0, 0.0));
    assert_eq!(s.len(), 1, "on the gate: the same source");
    s.echo(1_000, v(edge + edge + 0.001, 0.0, 0.0));
    assert_eq!(s.len(), 2, "beyond it: a new source");
}

/// A source no Echo refreshed for STALE_MS is dropped, and a later Echo
/// starts a new one rather than joining it.
#[test]
fn a_stale_source_is_dropped() {
    let mut s = EchoScene::new();
    s.echo(0, v(0.0, 0.0, 0.0));
    s.echo(1_000, v(1.0, 0.0, 0.0));
    assert_eq!(s.at(1_000 + STALE_MS).len(), 1, "on the limit: kept");
    s.echo(1_000 + STALE_MS + 1, v(1.0, 0.0, 0.0));
    let at = s.at(1_000 + STALE_MS + 1);
    assert_eq!(at.len(), 1);
    assert_point(&at[0], (1.0, 0.0, 0.0), None);
}

/// An Echo older than the source it would join does not move it back.
#[test]
fn a_late_echo_is_ignored() {
    let mut s = EchoScene::new();
    s.echo(1_000, v(0.0, 0.0, 0.0));
    s.echo(2_000, v(1.0, 0.0, 0.0));
    s.echo(1_500, v(0.9, 0.0, 0.0));
    assert_eq!(s.len(), 1);
    assert_point(&s.at(2_000)[0], (1.0, 0.0, 0.0), Some((1.0, 0.0, 0.0)));
}

/// Two Echoes in one millisecond: the newer position, the velocity as it was.
#[test]
fn a_same_millisecond_echo_keeps_the_velocity() {
    let mut s = EchoScene::new();
    s.echo(0, v(0.0, 0.0, 0.0));
    s.echo(1_000, v(2.0, 0.0, 0.0));
    s.echo(1_000, v(2.5, 0.0, 0.0));
    assert_point(&s.at(1_000)[0], (2.5, 0.0, 0.0), Some((2.0, 0.0, 0.0)));
    s.echo(2_000, v(4.5, 0.0, 0.0));
    assert_point(&s.at(2_000)[0], (4.5, 0.0, 0.0), Some((2.0, 0.0, 0.0)));
}

/// The scene holds at most MAX_SOURCES; a new source past it replaces the one
/// heard from least recently.
#[test]
fn the_scene_is_bounded() {
    let mut s = EchoScene::new();
    for i in 0..MAX_SOURCES {
        s.echo(i as u64, v(1_000.0 * i as f64, 0.0, 0.0));
    }
    s.echo(100, v(-5_000.0, 0.0, 0.0));
    assert_eq!(s.len(), MAX_SOURCES);
    let xs: Vec<f64> = s.at(100).iter().map(|p| p.position.x).collect();
    assert!(!xs.contains(&0.0), "the oldest went: {xs:?}");
    assert!(xs.contains(&-5_000.0) && xs.contains(&1_000.0), "{xs:?}");
}

#[test]
fn a_non_finite_echo_is_ignored() {
    let mut s = EchoScene::new();
    s.echo(0, v(f64::NAN, 0.0, 0.0));
    s.echo(0, v(0.0, f64::INFINITY, 0.0));
    assert!(s.is_empty());
}

// ---- the modes ---------------------------------------------------------------

const FC: f64 = 3.5e9;

fn detection(range_m: f64, doppler_hz: Option<f64>) -> Detection {
    Detection {
        range_m,
        az_deg: 30.0,
        el_deg: 12.0,
        doppler_hz,
        sigma_range_m: 0.5,
        sigma_az_deg: 0.3,
        sigma_el_deg: 0.4,
        sigma_doppler_hz: doppler_hz.map(|_| super::super::wire::sigma_mps_to_hz(0.2, FC)),
        kind: DetectionKind::Target,
    }
}

fn report() -> Report {
    Report::new(
        "gnb-west",
        7,
        1_000,
        &[
            detection(40.0, Some(-100.0)),
            detection(88.5, None),
            detection(87.9, Some(50.0)),
        ],
        FC,
    )
}

#[test]
fn honest_and_unknown_modes_change_nothing() {
    for mode in ["honest", "bogus", ""] {
        let mut r = report();
        assert_eq!(perturb(&mut r, mode, 90.0), Perturbed::default());
        assert_eq!(
            serde_json::to_value(&r).unwrap(),
            serde_json::to_value(report()).unwrap(),
            "{mode}"
        );
    }
}

/// `biased` adds 2 m to each `rangeM` and nothing else; one pushed beyond
/// `sensingRangeM` is dropped and counted, and the rest are renumbered.
#[test]
fn biased_adds_two_metres_to_each_range() {
    let honest = report();
    let mut r = report();
    assert_eq!(perturb(&mut r, "biased", 90.0), Perturbed { dropped: 1 });
    assert_eq!(r.detections.len(), 2);
    let kept = [&honest.detections[0], &honest.detections[2]];
    for (i, (got, want)) in r.detections.iter().zip(kept).enumerate() {
        assert_eq!(got.detection_id, i as u32);
        assert!(near(got.range_m, want.range_m + BIAS_M), "{}", got.range_m);
        assert_eq!(
            (got.az_deg, got.el_deg, got.doppler_mps, &got.sigma),
            (want.az_deg, want.el_deg, want.doppler_mps, &want.sigma)
        );
    }
    assert_eq!((r.seq, r.t_ms, r.sene_id.as_str()), (7, 1_000, "gnb-west"));
    // On the limit: kept.
    let mut edge = Report::new("g", 0, 0, &[detection(88.0, None)], FC);
    assert_eq!(perturb(&mut edge, "biased", 90.0), Perturbed::default());
    assert!(near(edge.detections[0].range_m, 90.0));
}

/// `overconfident` halves every sigma, the Doppler's included, and nothing
/// else.
#[test]
fn overconfident_halves_each_sigma() {
    let honest = report();
    let mut r = report();
    assert_eq!(perturb(&mut r, "overconfident", 90.0), Perturbed::default());
    assert_eq!(r.detections.len(), 3);
    for (got, want) in r.detections.iter().zip(&honest.detections) {
        assert_eq!(
            (
                got.detection_id,
                got.range_m,
                got.az_deg,
                got.el_deg,
                got.doppler_mps
            ),
            (
                want.detection_id,
                want.range_m,
                want.az_deg,
                want.el_deg,
                want.doppler_mps
            )
        );
        assert!(near(got.sigma.range_m, want.sigma.range_m / 2.0));
        assert!(near(got.sigma.az_deg, want.sigma.az_deg / 2.0));
        assert!(near(got.sigma.el_deg, want.sigma.el_deg / 2.0));
        assert_eq!(
            got.sigma.doppler_mps.map(|s| s * 2.0),
            want.sigma.doppler_mps
        );
    }
    assert!(r.detections[0].sigma.doppler_mps.is_some());
    assert!(r.detections[1].sigma.doppler_mps.is_none());
}

/// The process's SEN2 client senses the process's scene, the one the ISAC
/// task's Echoes feed; any other client has its own.
#[test]
fn the_process_client_senses_the_shared_scene() {
    let dir = tempfile::tempdir().unwrap();
    let config = nextgsim_common::config::GnbConfig {
        isac_enabled: true,
        sen2: Some(
            serde_yaml::from_str(&format!(
                "{{nrf_uri: 'http://127.0.0.1:9', sene_id: g, position_enu_m: [0, 0, 0], \
                 sensing_range_m: 90, cca_key_file: '{}'}}",
                dir.path().join("k").display()
            ))
            .unwrap(),
        ),
        ..Default::default()
    };
    let own = super::super::Sen2Client::new(&config).unwrap();
    assert!(!Arc::ptr_eq(&own.echo_scene(), &shared()));
    let process = super::super::for_process(own);
    assert!(Arc::ptr_eq(&process.echo_scene(), &shared()));
}

/// Demo D442S (nextgsim#451): a source remembers the UE its Echoes came from;
/// an Echo naming no UE keeps the link; a second UE's Echo joining it makes
/// it ambiguous (no UE) until it goes stale, and a fresh source starts clean.
/// Each point's link is in the order of `at`'s points.
#[test]
fn a_source_links_to_the_one_ue_its_echoes_came_from() {
    let mut s = EchoScene::new();
    s.echo_from(1_000, Vector3::new(0.0, 0.0, 10.0), Some(7));
    s.echo_from(1_000, Vector3::new(100.0, 0.0, 10.0), None);
    s.echo_from(1_100, Vector3::new(0.5, 0.0, 10.0), None);
    let (points, links) = s.at_linked(1_100);
    assert_eq!(points.len(), 2);
    assert_eq!(links, [Some(7), None]);
    assert_eq!(points, s.at(1_100), "the same points as `at`");

    // UE 8 heard where UE 7 is: the source is ambiguous.
    s.echo_from(1_200, Vector3::new(1.0, 0.0, 10.0), Some(8));
    assert_eq!(s.at_linked(1_200).1, [None, None]);
    s.echo_from(1_300, Vector3::new(1.5, 0.0, 10.0), Some(7));
    assert_eq!(
        s.at_linked(1_300).1,
        [None, None],
        "ambiguous stays ambiguous"
    );

    // Stale, then heard again: a new source, linked afresh.
    let later = 1_300 + STALE_MS + 1;
    assert!(s.at_linked(later).1.is_empty());
    s.echo_from(later, Vector3::new(1.5, 0.0, 10.0), Some(7));
    assert_eq!(s.at_linked(later).1, [Some(7)]);
    // `echo` is `echo_from` with no UE.
    s.echo(later + 100, Vector3::new(2.0, 0.0, 10.0));
    assert_eq!(s.at_linked(later + 100).1, [Some(7)]);
}
