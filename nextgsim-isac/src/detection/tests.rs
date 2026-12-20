use super::*;

/// A noiseless, perfect model: every in-range point detected, exactly.
fn exact() -> DetectionModel {
    DetectionModel {
        sigma_range_m: 0.0,
        sigma_az_deg: 0.0,
        sigma_el_deg: 0.0,
        sigma_doppler_hz: 0.0,
        carrier_hz: 3.5e9,
        pd: 1.0,
        fa_rate: 0.0,
        ghost_rate: 0.0,
        ghost_extra_range_m: 5.0,
        max_range_m: 90.0,
    }
}

/// The #469 demo's model (plan §5): σ_r 0.5 m, σ_az = σ_el 0.3°, Pd 0.98.
fn demo() -> DetectionModel {
    DetectionModel {
        sigma_range_m: 0.5,
        sigma_az_deg: 0.3,
        sigma_el_deg: 0.3,
        sigma_doppler_hz: 5.0,
        carrier_hz: 3.5e9,
        pd: 0.98,
        fa_rate: 0.02,
        ghost_rate: 0.05,
        ghost_extra_range_m: 5.0,
        max_range_m: 90.0,
    }
}

fn at(x: f64, y: f64, z: f64) -> ScenePoint {
    ScenePoint {
        position: Vector3::new(x, y, z),
        velocity: None,
    }
}

fn origin() -> Vector3 {
    Vector3::new(0.0, 0.0, 0.0)
}

fn stage(model: DetectionModel, seed: u64) -> DetectionStage {
    DetectionStage::new(model, seed).expect("valid model")
}

fn mean_sd(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}

#[test]
fn every_field_is_validated() {
    assert!(exact().validate().is_ok());
    assert!(demo().validate().is_ok());
    type Mutate = fn(&mut DetectionModel);
    let cases: [(&str, Mutate); 12] = [
        ("sigma_range_m", |m| m.sigma_range_m = -0.1),
        ("sigma_az_deg", |m| m.sigma_az_deg = f64::NAN),
        ("sigma_el_deg", |m| m.sigma_el_deg = f64::INFINITY),
        ("sigma_doppler_hz", |m| m.sigma_doppler_hz = -1.0),
        ("ghost_extra_range_m", |m| m.ghost_extra_range_m = -1.0),
        ("carrier_hz", |m| m.carrier_hz = 0.0),
        ("max_range_m", |m| m.max_range_m = -5.0),
        ("pd", |m| m.pd = 1.01),
        ("pd", |m| m.pd = f64::NAN),
        ("ghost_rate", |m| m.ghost_rate = -0.01),
        ("fa_rate", |m| m.fa_rate = MAX_FA_RATE + 1.0),
        ("fa_rate", |m| m.fa_rate = f64::NAN),
    ];
    for (field, mutate) in cases {
        let mut m = demo();
        mutate(&mut m);
        let err = m.validate().expect_err(field);
        assert!(err.starts_with(field), "{field}: {err}");
        assert!(DetectionStage::new(m, 1).is_err(), "{field}");
    }
}

#[test]
fn an_empty_scene_with_no_false_alarms_detects_nothing() {
    let mut s = stage(
        DetectionModel {
            fa_rate: 0.0,
            ..demo()
        },
        7,
    );
    for _ in 0..100 {
        let dets = s.detect(origin(), &[]);
        assert!(dets.is_empty());
        assert_eq!(serde_json::to_string(&dets).expect("json"), "[]");
    }
}

/// The geometry, noiseless: range, azimuth, elevation and Doppler sign.
#[test]
fn a_noiseless_detection_is_the_exact_geometry() {
    let mut s = stage(exact(), 1);
    let sensor = Vector3::new(10.0, 20.0, 5.0);
    // 30 m east, 40 m north, 0 up: range 50, azimuth atan2(40, 30).
    let dets = s.detect(sensor, &[at(40.0, 60.0, 5.0)]);
    assert_eq!(dets.len(), 1);
    let d = &dets[0];
    assert!((d.range_m - 50.0).abs() < 1e-9);
    assert!((d.az_deg - 40f64.atan2(30.0).to_degrees()).abs() < 1e-9);
    assert!(d.el_deg.abs() < 1e-9);
    assert_eq!(d.doppler_hz, None, "no velocity, no Doppler");
    assert_eq!(d.sigma_doppler_hz, None);
    assert_eq!(d.kind, DetectionKind::Target);

    // Straight up 30 m: elevation 90.
    let up = s.detect(sensor, &[at(10.0, 20.0, 35.0)]);
    assert!((up[0].el_deg - 90.0).abs() < 1e-9);

    // Due west: azimuth -180 (the range is [-180, 180)).
    let west = s.detect(sensor, &[at(-20.0, 20.0, 5.0)]);
    assert!((west[0].az_deg + 180.0).abs() < 1e-9, "{}", west[0].az_deg);
}

/// Doppler is -2 v_r f_c / c: positive approaching, negative receding, 0 for
/// a tangential motion, from the point's velocity.
#[test]
fn doppler_follows_the_radial_velocity() {
    let mut s = stage(exact(), 1);
    let fc = exact().carrier_hz;
    let toward = ScenePoint {
        position: Vector3::new(50.0, 0.0, 0.0),
        velocity: Some(Vector3::new(-10.0, 0.0, 0.0)),
    };
    let d = s.detect(origin(), &[toward]);
    let expected = 2.0 * 10.0 * fc / C;
    assert!((d[0].doppler_hz.expect("doppler") - expected).abs() < 1e-6);
    assert_eq!(d[0].sigma_doppler_hz, Some(0.0));

    let away = ScenePoint {
        velocity: Some(Vector3::new(10.0, 0.0, 0.0)),
        ..toward
    };
    assert!(s.detect(origin(), &[away])[0].doppler_hz.expect("doppler") < 0.0);

    let across = ScenePoint {
        velocity: Some(Vector3::new(0.0, 10.0, 0.0)),
        ..toward
    };
    assert!(
        s.detect(origin(), &[across])[0]
            .doppler_hz
            .expect("doppler")
            .abs()
            < 1e-9
    );
}

/// A detection with no Doppler leaves the field out of its JSON rather than
/// reporting 0, and no detection serialises its kind.
#[test]
fn the_json_has_no_kind_and_no_absent_doppler() {
    let mut s = stage(exact(), 1);
    let dets = s.detect(origin(), &[at(30.0, 0.0, 0.0)]);
    let v = serde_json::to_value(&dets[0]).expect("json");
    let mut keys: Vec<&str> = v
        .as_object()
        .expect("object")
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "az_deg",
            "el_deg",
            "range_m",
            "sigma_az_deg",
            "sigma_el_deg",
            "sigma_range_m"
        ]
    );
}

#[test]
fn points_beyond_the_range_or_at_the_sensor_are_not_detected() {
    let mut s = stage(exact(), 1);
    assert_eq!(s.detect(origin(), &[at(89.9, 0.0, 0.0)]).len(), 1);
    assert_eq!(
        s.detect(origin(), &[at(90.0, 0.0, 0.0)]).len(),
        1,
        "at the edge"
    );
    assert!(s.detect(origin(), &[at(90.1, 0.0, 0.0)]).is_empty());
    assert!(
        s.detect(origin(), &[at(60.0, 60.0, 31.0)]).is_empty(),
        "3-D range past 90 (each axis within it)"
    );
    assert!(
        s.detect(origin(), &[at(0.0, 0.0, 0.0)]).is_empty(),
        "no angle"
    );
    let nan = at(f64::NAN, 0.0, 0.0);
    assert!(s.detect(origin(), &[nan]).is_empty());
}

/// On one platform, a seed and a scene sequence give byte-identical
/// detections; another seed gives other detections. (Across platforms only
/// the draws match: the values can differ in the last bit, see the module doc.)
#[test]
fn a_seed_and_a_scene_give_byte_identical_detections() {
    let scenes: Vec<Vec<ScenePoint>> = (0..50)
        .map(|i| {
            let x = 15.0 + f64::from(i);
            vec![
                ScenePoint {
                    position: Vector3::new(x, 0.0, 30.0),
                    velocity: Some(Vector3::new(1.0, 0.0, 0.0)),
                },
                at(-20.0, 35.0, 10.0),
            ]
        })
        .collect();
    let model = DetectionModel {
        fa_rate: 1.5,
        ghost_rate: 0.3,
        ..demo()
    };
    let run = |seed: u64| -> String {
        let mut s = stage(model.clone(), seed);
        let all: Vec<Vec<Detection>> = scenes.iter().map(|sc| s.detect(origin(), sc)).collect();
        serde_json::to_string(&all).expect("json")
    };
    assert_eq!(run(442), run(442));
    assert_ne!(run(442), run(443));
}

/// The empirical sigmas over N draws match the model's: each sample standard
/// deviation within 5 % (about 4.5 standard errors at N = 4000), each mean
/// within 4.5 sigma/sqrt(N) of the truth.
#[test]
fn the_empirical_sigmas_match_the_model() {
    const N: usize = 4000;
    let model = DetectionModel {
        pd: 1.0,
        fa_rate: 0.0,
        ghost_rate: 0.0,
        ..demo()
    };
    let mut s = stage(model.clone(), 20_261_218);
    // 50 m out, 20 degrees up: far from the azimuth wrap and the zenith.
    let el_true = 20f64;
    let target = at(
        50.0 * el_true.to_radians().cos(),
        0.0,
        50.0 * el_true.to_radians().sin(),
    );
    let (mut r, mut az, mut el) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..N {
        let d = s.detect(origin(), &[target]);
        assert_eq!(d.len(), 1);
        r.push(d[0].range_m);
        az.push(d[0].az_deg);
        el.push(d[0].el_deg);
    }
    let se = 4.5 / (N as f64).sqrt();
    for (name, xs, truth, sigma) in [
        ("range", &r, 50.0, model.sigma_range_m),
        ("az", &az, 0.0, model.sigma_az_deg),
        ("el", &el, el_true, model.sigma_el_deg),
    ] {
        let (mean, sd) = mean_sd(xs);
        assert!((mean - truth).abs() < sigma * se, "{name} mean {mean}");
        assert!(
            (sd / sigma - 1.0).abs() < 0.05,
            "{name} sd {sd} against {sigma}"
        );
    }
}

/// The hit rate over N periods is within 4.5 binomial standard deviations of
/// Pd.
#[test]
fn the_hit_rate_is_within_its_binomial_bound() {
    const N: usize = 10_000;
    let model = DetectionModel {
        fa_rate: 0.0,
        ghost_rate: 0.0,
        ..demo()
    };
    let mut s = stage(model.clone(), 5);
    let hits: usize = (0..N)
        .map(|_| s.detect(origin(), &[at(40.0, 10.0, 20.0)]).len())
        .sum();
    let n = N as f64;
    let expected = n * model.pd;
    let sd = (n * model.pd * (1.0 - model.pd)).sqrt();
    assert!(
        (hits as f64 - expected).abs() < 4.5 * sd,
        "{hits} hits, expected {expected}"
    );
}

/// The false-alarm count over N periods is within 4.5 Poisson standard
/// deviations of N * fa_rate, and every false alarm is inside the coverage
/// sphere with no Doppler.
#[test]
fn the_false_alarm_count_is_within_its_poisson_bound() {
    const N: usize = 5_000;
    let model = DetectionModel {
        fa_rate: 2.0,
        ghost_rate: 0.0,
        ..demo()
    };
    let mut s = stage(model.clone(), 9);
    let mut count = 0usize;
    let mut per_period = Vec::with_capacity(N);
    let mut inner = 0usize;
    for _ in 0..N {
        let dets = s.detect(origin(), &[]);
        per_period.push(dets.len() as f64);
        for d in dets {
            if d.range_m < model.max_range_m / 2.0 {
                inner += 1;
            }
            assert_eq!(d.kind, DetectionKind::FalseAlarm);
            assert!(d.range_m > 0.0 && d.range_m <= model.max_range_m);
            assert!((-180.0..180.0).contains(&d.az_deg));
            assert!((-90.0..=90.0).contains(&d.el_deg));
            assert_eq!(d.doppler_hz, None);
            count += 1;
        }
    }
    let mean = N as f64 * model.fa_rate;
    assert!(
        (count as f64 - mean).abs() < 4.5 * mean.sqrt(),
        "{count} against {mean}"
    );
    // Poisson, not a fixed count: the per-period variance is the mean too.
    // The sample variance's standard error is about sqrt((l + 2 l^2) / N).
    let (_, sd) = mean_sd(&per_period);
    let l = model.fa_rate;
    let se = ((l + 2.0 * l * l) / N as f64).sqrt();
    assert!(
        (sd * sd - l).abs() < 4.5 * se,
        "variance {} against {l}",
        sd * sd
    );
    // Uniform over the sphere's volume: 1/8 of them inside half the range.
    let c = count as f64;
    let sd_inner = (c * 0.125 * 0.875).sqrt();
    assert!(
        (inner as f64 - c * 0.125).abs() < 4.5 * sd_inner,
        "{inner} of {count} inside"
    );
}

/// Ghosts come at their binomial rate, each a mirrored, farther copy of a
/// target detection within the range.
#[test]
fn ghosts_are_farther_mirrored_copies_at_their_rate() {
    const N: usize = 10_000;
    let model = DetectionModel {
        pd: 1.0,
        fa_rate: 0.0,
        ghost_rate: 0.1,
        ..exact()
    };
    let mut s = stage(model.clone(), 11);
    let mut ghosts = 0usize;
    for _ in 0..N {
        let dets = s.detect(origin(), &[at(40.0, 0.0, 20.0)]);
        let target = dets
            .iter()
            .find(|d| d.kind == DetectionKind::Target)
            .expect("pd 1");
        for g in dets.iter().filter(|d| d.kind == DetectionKind::Ghost) {
            ghosts += 1;
            assert!((g.az_deg - target.az_deg).abs() < 1e-12);
            assert!((g.el_deg + target.el_deg).abs() < 1e-12, "mirrored");
            let extra = g.range_m - target.range_m;
            assert!(
                (model.ghost_extra_range_m..2.0 * model.ghost_extra_range_m).contains(&extra),
                "{extra}"
            );
        }
    }
    let n = N as f64;
    let sd = (n * 0.1 * 0.9).sqrt();
    assert!((ghosts as f64 - n * 0.1).abs() < 4.5 * sd, "{ghosts}");

    // A ghost that would land beyond the range is dropped.
    let mut edge = stage(
        DetectionModel {
            ghost_rate: 1.0,
            ..model
        },
        11,
    );
    let dets = edge.detect(origin(), &[at(88.0, 0.0, 0.0)]);
    assert_eq!(dets.len(), 1, "88 + at least 5 is past 90");
    assert_eq!(edge.last_range_dropped(), 1, "the ghost's drop is counted");
}

/// The list is shuffled, so the target is not always first.
#[test]
fn the_target_is_not_always_first() {
    let model = DetectionModel {
        pd: 1.0,
        fa_rate: 3.0,
        ghost_rate: 0.0,
        ..demo()
    };
    let mut s = stage(model, 3);
    let mut first = 0;
    let mut later = 0;
    for _ in 0..500 {
        let dets = s.detect(origin(), &[at(30.0, 0.0, 10.0)]);
        match dets.iter().position(|d| d.kind == DetectionKind::Target) {
            Some(0) => first += 1,
            Some(_) => later += 1,
            None => unreachable!("pd 1"),
        }
    }
    assert!(first > 0 && later > 0, "first {first}, later {later}");
}

/// nextgsim#451: each detection's scene point follows it through the shuffle
/// and the cut. A target names the point it detected (noiseless here, so its
/// range is that point's exact range); a false alarm or a ghost names none.
#[test]
fn each_target_names_its_scene_point_through_the_shuffle_and_the_cut() {
    let model = DetectionModel {
        fa_rate: 2.0,
        ghost_rate: 0.5,
        ..exact()
    };
    let scene: Vec<ScenePoint> = (0..6)
        .map(|i| at(10.0 + 10.0 * f64::from(i), 0.0, 0.0))
        .collect();
    let mut s = stage(model, 11);
    let mut moved = false;
    for round in 0..200 {
        if round == 100 {
            s.set_max_detections(3);
        }
        let dets = s.detect(origin(), &scene);
        let sources = s.last_sources().to_vec();
        assert_eq!(sources.len(), dets.len(), "round {round}");
        for (i, (d, src)) in dets.iter().zip(&sources).enumerate() {
            match (d.kind, src) {
                (DetectionKind::Target, Some(k)) => {
                    assert!(
                        (d.range_m - scene[*k].position.x).abs() < 1e-9,
                        "round {round}"
                    );
                    moved |= *k != i;
                }
                (DetectionKind::FalseAlarm | DetectionKind::Ghost, None) => {}
                other => panic!("round {round}: {other:?}"),
            }
        }
    }
    assert!(
        moved,
        "the shuffle moved a target away from its scene index"
    );
}

#[test]
fn a_report_is_cut_at_its_bound() {
    let model = DetectionModel {
        fa_rate: MAX_FA_RATE,
        ..demo()
    };
    let mut s = stage(model, 1);
    let scene: Vec<ScenePoint> = (0..40).map(|i| at(10.0 + f64::from(i), 0.0, 0.0)).collect();
    for _ in 0..20 {
        assert!(s.detect(origin(), &scene).len() <= MAX_DETECTIONS_PER_REPORT);
    }
}

/// The engine's measurements: metres for range, radians for the angles, Hz
/// for Doppler, each with its sigma in the same unit.
#[test]
fn to_measurements_uses_the_engine_units() {
    let d = Detection {
        range_m: 42.0,
        az_deg: 90.0,
        el_deg: -30.0,
        doppler_hz: Some(12.5),
        sigma_range_m: 0.5,
        sigma_az_deg: 0.3,
        sigma_el_deg: 0.3,
        sigma_doppler_hz: Some(5.0),
        kind: DetectionKind::Target,
    };
    let m = d.to_measurements(7, 1_000);
    let types: Vec<SensingType> = m.iter().map(|x| x.measurement_type).collect();
    assert_eq!(
        types,
        [
            SensingType::Rtt,
            SensingType::AoA,
            SensingType::ZoA,
            SensingType::Doppler
        ]
    );
    assert!(m
        .iter()
        .all(|x| x.anchor_id == 7 && x.timestamp_ms == 1_000));
    assert!((m[0].value - 42.0).abs() < 1e-12 && (m[0].uncertainty - 0.5).abs() < 1e-12);
    assert!((m[1].value - PI / 2.0).abs() < 1e-12);
    assert!((m[1].uncertainty - 0.3f64.to_radians()).abs() < 1e-12);
    assert!((m[2].value + PI / 6.0).abs() < 1e-12);
    assert!((m[3].value - 12.5).abs() < 1e-12 && (m[3].uncertainty - 5.0).abs() < 1e-12);

    let no_doppler = Detection {
        doppler_hz: None,
        sigma_doppler_hz: None,
        ..d
    };
    assert_eq!(no_doppler.to_measurements(7, 1_000).len(), 3);
}

#[test]
fn angles_wrap_into_minus_180_to_180() {
    assert_eq!(wrap_deg(180.0), -180.0);
    assert_eq!(wrap_deg(-180.0), -180.0);
    assert!((wrap_deg(190.0) + 170.0).abs() < 1e-12);
    assert!((wrap_deg(-190.0) - 170.0).abs() < 1e-12);
    assert!((wrap_deg(540.0) + 180.0).abs() < 1e-12);
    assert!(wrap_deg(-1e-17) < 180.0);
}

/// Box-Muller's first uniform is `1 - U`, in `(0, 1]`: a raw draw of 0 maps
/// to 1 (variate 0), and the smallest value it can take still gives a finite
/// variate.
#[test]
fn box_muller_never_takes_the_log_of_zero() {
    assert_eq!(open_zero(0.0), 1.0);
    assert_eq!(box_muller(open_zero(0.0), 0.25), 0.0);
    // The largest f64 below 1, the most a uniform draw can return.
    let top = 1.0 - f64::EPSILON / 2.0;
    let u1 = open_zero(top);
    assert!(u1 > 0.0, "{u1}");
    let v = box_muller(u1, 0.0);
    assert!(v.is_finite() && v > 8.0, "{v}");
    let tiny = box_muller(f64::MIN_POSITIVE, 0.0);
    assert!(tiny.is_finite() && (tiny - 37.64).abs() < 0.01, "{tiny}");
}

/// The cut keeps the first `n` of the shuffled list and changes no draw: a
/// limited stage returns a prefix of what an unlimited one with the same seed
/// returns, and counts the rest.
#[test]
fn the_cut_is_a_counted_prefix_and_draws_nothing() {
    let model = DetectionModel {
        pd: 1.0,
        fa_rate: 6.0,
        ghost_rate: 0.5,
        ..demo()
    };
    let scene: Vec<ScenePoint> = (0..10)
        .map(|i| at(10.0 + 5.0 * f64::from(i), 3.0, 4.0))
        .collect();
    let mut full = stage(model.clone(), 77);
    let mut cut = stage(model, 77);
    cut.set_max_detections(4);
    assert_eq!(cut.max_detections(), 4);
    let mut total = 0u64;
    for _ in 0..30 {
        let a = full.detect(origin(), &scene);
        let b = cut.detect(origin(), &scene);
        assert_eq!(full.last_cut(), 0);
        assert_eq!(b.len(), a.len().min(4));
        assert_eq!(b[..], a[..b.len()]);
        assert_eq!(cut.last_cut(), a.len().saturating_sub(4));
        total += cut.last_cut() as u64;
    }
    assert!(total > 0);
    assert_eq!(cut.cut_total(), total);
    assert_eq!(full.cut_total(), 0);

    let mut s = stage(demo(), 1);
    s.set_max_detections(0);
    assert_eq!(s.max_detections(), 1);
    s.set_max_detections(1000);
    assert_eq!(s.max_detections(), MAX_DETECTIONS_PER_REPORT);
}

/// A target near the edge whose noisy range lands past `max_range_m` is
/// dropped, never reported beyond the range.
#[test]
fn a_noisy_range_past_the_edge_is_dropped() {
    let model = DetectionModel {
        sigma_range_m: 2.0,
        pd: 1.0,
        fa_rate: 0.0,
        ghost_rate: 0.0,
        ..demo()
    };
    let mut s = stage(model, 13);
    let mut reported = 0;
    let mut dropped = 0;
    for _ in 0..1000 {
        let dets = s.detect(origin(), &[at(89.0, 0.0, 0.0)]);
        // One target, pd 1: each call reports it or counts its drop.
        assert_eq!(dets.len() + s.last_range_dropped(), 1);
        for d in dets {
            assert!(d.range_m <= 90.0, "{}", d.range_m);
            reported += 1;
        }
        dropped += s.last_range_dropped();
    }
    // P(89 + N(0, 2) <= 90) is about 0.69.
    assert!((600..780).contains(&reported), "{reported}");
    assert_eq!(reported + dropped, 1000);
    // The count is per call: a call that drops nothing reports 0.
    s.detect(origin(), &[]);
    assert_eq!(s.last_range_dropped(), 0);
}
