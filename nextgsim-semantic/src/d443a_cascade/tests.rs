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
        let d = m.infer(&point(4.0 * c as f32));
        assert_eq!(usize::from(d.label), c);
        assert!(d.confidence > 0.99, "{d:?}");
        assert_eq!(m.infer_f64(&point(4.0 * c as f32)).label, d.label);
    }
    let d = m.infer(&point(2.0));
    assert!(
        (d.confidence - 0.5).abs() < 0.01 && d.margin.abs() < 1e-6,
        "{d:?}"
    );
    let far = m.infer(&point(1e6));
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
