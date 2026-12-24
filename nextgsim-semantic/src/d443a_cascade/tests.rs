use super::*;

/// A two-component model with one centroid per class on a line, so its answers
/// are known by hand.
fn toy(k: usize) -> LinearModel {
    let mut projection = vec![0.0; k * FEATURE_DIM];
    for i in 0..k {
        projection[i * FEATURE_DIM + i] = 1.0;
    }
    LinearModel {
        k,
        temperature: 1.0,
        projection,
        offset: vec![0.0; k],
        centroids: (0..CLASSES)
            .flat_map(|c| (0..k).map(move |i| if i == 0 { 4.0 * c as f32 } else { 0.0 }))
            .collect(),
    }
}

fn point(v: f32) -> Vec<f32> {
    let mut x = vec![0.0; FEATURE_DIM];
    x[0] = v;
    x
}

#[test]
fn the_nearest_centroid_wins_and_a_midpoint_is_a_coin_toss_474() {
    let m = toy(2);
    for c in 0..CLASSES {
        let d = m.infer(&point(4.0 * c as f32)).unwrap();
        assert_eq!(usize::from(d.label), c);
        assert!(d.confidence > 0.99, "{d:?}");
        assert_eq!(m.infer_f64(&point(4.0 * c as f32)).unwrap().label, d.label);
    }
    let d = m.infer(&point(2.0)).unwrap();
    assert!(
        (d.confidence - 0.5).abs() < 0.01 && d.margin.abs() < 1e-6,
        "{d:?}"
    );
    let far = m.infer(&point(1e6)).unwrap();
    assert!(far.confidence.is_finite() && far.label == 7, "{far:?}");
}

#[test]
fn weights_round_trip_and_anything_else_is_refused_474() {
    let m = toy(3);
    let bytes = m.to_bytes();
    let sha = sha256_hex(&bytes);
    assert_eq!(LinearModel::load(&bytes, &sha).unwrap(), m);
    assert_eq!(LinearModel::load(&bytes, &sha.to_uppercase()).unwrap(), m);

    let mut tampered = bytes.clone();
    tampered[100] ^= 1;
    let err = LinearModel::load(&tampered, &sha).unwrap_err();
    assert!(err.starts_with("sha256 ") && err.contains(&sha), "{err}");
    assert!(LinearModel::load(&bytes, "").is_err());

    let refused = |b: &[u8]| LinearModel::load(b, &sha256_hex(b)).unwrap_err();
    assert!(refused(&[]).contains("not a cascade weights file"));
    assert!(refused(&bytes[..bytes.len() - 4]).contains("octets, expected"));
    let with = |at: usize, v: &[u8]| {
        let mut b = bytes.clone();
        b[at..at + v.len()].copy_from_slice(v);
        b
    };
    assert!(refused(&with(4, &[2])).contains("version 2"));
    assert!(refused(&with(6, &[0, 0])).contains("k 0"));
    assert!(refused(&with(6, &[255, 255])).contains("k 65535"));
    for bad in [f32::NAN, f32::INFINITY] {
        assert!(refused(&with(20, &bad.to_be_bytes())).contains("not finite"));
    }
    assert!(refused(&with(8, &0.0f32.to_be_bytes())).contains("not positive"));
}

#[test]
fn a_wire_sample_round_trips_and_a_bad_scale_is_refused_474() {
    let x: Vec<f32> = (0..FEATURE_DIM).map(|i| i as f32 / 7.0 - 9.0).collect();
    let w = WireSample::from_features(&x);
    let b = w.to_bytes();
    assert_eq!(b.len(), SAMPLE_LEN);
    assert_eq!(WireSample::from_bytes(&b), Some(w.clone()));
    for (a, b) in x.iter().zip(w.features()) {
        assert!((a - b).abs() < 1e-3, "{a} {b}");
    }
    assert_eq!(WireSample::from_bytes(&b[1..]), None);
    for bad in [f32::NAN, f32::INFINITY, f32::MAX, 0.0, -1.0] {
        let mut b = b.clone();
        b[..4].copy_from_slice(&bad.to_be_bytes());
        assert_eq!(WireSample::from_bytes(&b), None, "{bad}");
    }
}

/// The octets of a sample: `scale`, and every feature `q`.
fn wire(scale: f32, q: impl Fn(usize) -> i16) -> Vec<u8> {
    let mut b = scale.to_be_bytes().to_vec();
    b.extend((0..FEATURE_DIM).flat_map(|i| q(i).to_be_bytes()));
    b
}

/// Extreme features at the largest scale give finite answers; one step above,
/// the sample is refused.
#[test]
fn the_scale_is_bounded_where_the_models_stay_finite_474() {
    let c = committed();
    let above = f32::from_bits(MAX_SCALE.to_bits() + 1);
    let patterns: [fn(usize) -> i16; 4] = [
        |_| i16::MIN,
        |_| i16::MAX,
        |i| if i % 2 == 0 { i16::MIN } else { i16::MAX },
        |i| if i < 64 { i16::MIN } else { 0 },
    ];
    for (n, q) in patterns.into_iter().enumerate() {
        let x = WireSample::from_bytes(&wire(MAX_SCALE, q))
            .unwrap()
            .features();
        assert!(x.iter().all(|v| v.abs() <= MAX_FEATURE * 1.0001), "{n}");
        for m in [&c.small, &c.large] {
            let d = m.infer(&x).unwrap();
            assert!((1.0 / 8.0..=1.0).contains(&d.confidence), "{n}: {d:?}");
            assert_eq!(d.label, m.infer_f64(&x).unwrap().label, "{n}");
        }
        for scale in [above, 1.0, f32::MAX / 32768.0, f32::MAX / 32767.0] {
            assert_eq!(WireSample::from_bytes(&wire(scale, q)), None, "{scale}");
        }
    }
}

/// The bound does not touch the task: its samples stay well inside.
#[test]
fn the_generators_samples_are_within_the_bound_474() {
    for (base, n) in [(VALIDATION_BASE, 2000), (HELDOUT_BASE, 200)] {
        for (_, w) in samples(base, n) {
            assert!(w.scale < MAX_SCALE / 4.0, "{}", w.scale);
            assert_eq!(WireSample::from_bytes(&w.to_bytes()), Some(w));
        }
    }
}

/// Without a bound on its input, a model still never passes an overflow off as
/// an answer.
#[test]
fn a_result_that_is_not_finite_is_no_answer_474() {
    let c = committed();
    for m in [&c.small, &c.large] {
        for v in [f32::MAX, f32::MIN, f32::NAN, f32::INFINITY] {
            assert_eq!(m.infer(&vec![v; FEATURE_DIM]), None, "k={} {v}", m.k);
        }
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for at in 0..CLASSES {
            let mut logits = [0.0; CLASSES];
            logits[at] = bad;
            assert_eq!(decide(&logits), None, "{bad} at {at}");
        }
    }
    // Finite logits whose difference is not.
    assert_eq!(decide(&[f64::MAX, f64::MIN]), None);
    let far = WireSample {
        scale: f32::MAX / 32768.0,
        q: vec![i16::MIN; FEATURE_DIM],
    };
    let err = c.score(&[(0, far)]).unwrap_err();
    assert_eq!(err, "no finite answer for sample 0");
}

#[test]
fn the_heldout_file_round_trips_and_a_mismatch_is_refused_474() {
    let set = samples(7, 3);
    let (file, truth) = (heldout_file(&set), truth_list(&set));
    assert_eq!(read_heldout(&file, &truth).unwrap(), set);
    assert!(read_heldout(&file[1..], &truth).is_err());
    assert!(read_heldout(&file[..5], &truth).is_err());
    assert!(read_heldout(&file[..file.len() - 1], &truth).is_err());
    assert!(read_heldout(&file, "0 1\n1 2\n").is_err());
    assert!(read_heldout(&file, "0 1\n2 2\n1 3\n").is_err());
    assert!(read_heldout(&file, "0 1\n1 8\n2 3\n").is_err());
}

fn report() -> Report {
    Report {
        n: 10,
        escalated: 4,
        correct_small: 6,
        correct_large: 9,
        correct_cascade: 8,
        tau_gap: 0.01,
        logit_gap: 0.01,
        f64_disagreements: 0,
    }
}

#[test]
fn each_heldout_condition_fails_by_its_own_name_474() {
    assert_eq!(report().accept(), Ok(()));
    let cases: [(Report, &str); 7] = [
        (
            Report {
                correct_cascade: 6,
                ..report()
            },
            "not better than the small",
        ),
        (
            Report {
                escalated: 0,
                ..report()
            },
            "between 1 and n-1",
        ),
        (
            Report {
                escalated: 10,
                ..report()
            },
            "between 1 and n-1",
        ),
        (
            Report {
                tau_gap: 1e-4,
                ..report()
            },
            "too close to tau",
        ),
        (
            Report {
                tau_gap: f64::NAN,
                ..report()
            },
            "too close to tau",
        ),
        (
            Report {
                logit_gap: 0.0,
                ..report()
            },
            "top two logits",
        ),
        (
            Report {
                f64_disagreements: 1,
                ..report()
            },
            "f32 and f64",
        ),
    ];
    for (r, name) in cases {
        let err = r.accept().unwrap_err();
        assert!(err.contains(name) && !err.contains(';'), "{name}: {err}");
    }
}

#[test]
fn a_nan_gap_is_kept_474() {
    assert!(smaller(f64::NAN, 1.0).is_nan() && smaller(1.0, f64::NAN).is_nan());
    assert_eq!((smaller(1.0, 2.0), smaller(2.0, 1.0)), (1.0, 1.0));
}

#[test]
fn a_task_without_a_gap_has_no_small_model_474() {
    // Every class differs in the first component, so one component is enough.
    let set: Vec<Labelled> = (0..64u8)
        .map(|i| {
            let label = i % 8;
            (
                label,
                WireSample::from_features(&point(4.0 * f32::from(label))),
            )
        })
        .collect();
    let err = select_from(&toy(K_LARGE), &set).unwrap_err();
    assert!(err.starts_with("no small model"), "{err}");
}

fn committed() -> Cascade {
    Cascade {
        small: LinearModel::load(SMALL_WEIGHTS, SMALL_SHA256).expect("small weights"),
        large: LinearModel::load(LARGE_WEIGHTS, LARGE_SHA256).expect("large weights"),
        tau_percent: TAU_PERCENT,
    }
}

#[test]
fn the_manifest_states_the_compiled_in_data_474() {
    let m: serde_json::Value =
        serde_json::from_str(include_str!("../../data/d443a-cascade/manifest.json")).unwrap();
    let c = committed();
    for (name, model, sha) in [
        ("small", &c.small, SMALL_SHA256),
        ("large", &c.large, LARGE_SHA256),
    ] {
        assert_eq!(m[name]["sha256"], sha);
        assert_eq!(m[name]["k"], model.k());
        assert_eq!(m[name]["temperature"], f64::from(model.temperature()));
    }
    assert_eq!(m["seed"], DEFAULT_SEED);
    assert_eq!(m["tau_percent"], TAU_PERCENT);
    let held = &m["heldout"];
    assert_eq!(held["first_seq"], HELDOUT_BASE);
    assert_eq!(held["sha256"], HELDOUT_SHA256);
    assert_eq!(held["truth_sha256"], HELDOUT_TRUTH_SHA256);
    let r = c.score(&committed_heldout().unwrap()).unwrap();
    assert_eq!(held["n"], r.n);
    assert_eq!(held["escalated"], r.escalated);
    assert_eq!(held["correct_small"], r.correct_small);
    assert_eq!(held["correct_large"], r.correct_large);
    assert_eq!(held["correct_cascade"], r.correct_cascade);
}

/// The table a live run is compared with.
#[test]
fn the_heldout_results_are_pinned_and_meet_the_rule_474() {
    let r = committed().score(&committed_heldout().unwrap()).unwrap();
    assert_eq!(r.accept(), Ok(()), "{r:?}");
    assert_eq!(
        (
            r.n,
            r.escalated,
            r.correct_small,
            r.correct_large,
            r.correct_cascade
        ),
        (HELDOUT_SAMPLES, 77, 172, 197, 193)
    );
}

/// The committed data comes from the generator and the rule. The values are
/// compared within a tolerance because `ln` and `cos` are the platform's.
#[test]
fn the_rule_picks_the_committed_models_again_474() {
    let chosen = select(&samples(VALIDATION_BASE, VALIDATION_SAMPLES))
        .expect("an escalation window")
        .cascade;
    let c = committed();
    assert_eq!(chosen.tau_percent, c.tau_percent);
    for (new, old) in [(&chosen.small, &c.small), (&chosen.large, &c.large)] {
        assert_eq!((new.k, new.temperature), (old.k, old.temperature));
        let worst = new
            .values()
            .zip(old.values())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "k={} differs by {worst}", old.k);
    }
}

#[test]
fn the_heldout_samples_are_the_generators_474() {
    let old = committed_heldout().unwrap();
    let new = samples(HELDOUT_BASE, HELDOUT_SAMPLES as u64);
    assert_eq!(old.len(), new.len());
    for (n, ((l0, w0), (l1, w1))) in old.iter().zip(&new).enumerate() {
        assert_eq!(l0, l1, "label of {n}");
        for (a, b) in w0.features().iter().zip(w1.features()) {
            assert!((a - b).abs() < 1e-3, "sample {n}: {a} {b}");
        }
    }
}
