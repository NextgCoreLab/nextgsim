use std::time::Duration;

use serde_json::json;

use super::*;
use crate::sensing_hints::{SensingHints, HOLD_OFF, LINK_TTL, MAX_LINKED_REPORTS};

/// The HINT of the vendored `directive-hint.json` (nextgcore#2500's example).
fn body() -> Map<String, Value> {
    let v: Value = serde_json::from_str(include_str!("fixtures/sen2-v0/directive-hint.json"))
        .expect("fixture");
    let mut cmd = v["commands"][0].as_object().unwrap().clone();
    cmd.remove("type");
    cmd
}

fn with(edit: impl FnOnce(&mut Map<String, Value>)) -> Map<String, Value> {
    let mut b = body();
    edit(&mut b);
    b
}

/// One change to a HINT body.
type Edit = dyn Fn(&mut Map<String, Value>);

fn refusal(b: &Map<String, Value>) -> Refusal {
    parse(b).expect_err("refused").0
}

/// The vendored example parses to what it says.
#[test]
fn the_example_hint_parses() {
    let h = parse(&body()).expect("the #2500 example");
    assert_eq!(h.object_id, "42");
    assert_eq!(h.report_seq, 311);
    assert_eq!(h.detection_ids, vec![0]);
    assert_eq!(h.next_sene_id, "gnb-east");
    assert_eq!(h.next_nci, 0x20);
    assert_eq!(h.crossing_in_ms, 850);
    assert_eq!(h.validation, Validation::Pass);
    assert_eq!(h.validation_n, 30);
    // A newer senfd's extra member is ignored.
    assert!(parse(&with(|b| {
        b.insert("trackQuality".into(), json!(0.9));
    }))
    .is_ok());
}

/// `objectId` is a decimal string u64 of at least 1, with no sign or leading
/// zero; anything else is malformed (an integer `objectId` too).
#[test]
fn object_id_is_a_decimal_string() {
    for ok in ["1", "42", "18446744073709551615"] {
        let b = with(|b| {
            b.insert("objectId".into(), json!(ok));
        });
        assert_eq!(parse(&b).unwrap().object_id, ok);
    }
    for bad in [
        json!(42),
        json!(""),
        json!("0"),
        json!("042"),
        json!("+42"),
        json!("-1"),
        json!("4 2"),
        json!("0x2a"),
        json!("18446744073709551616"),
        json!(null),
    ] {
        let b = with(|b| {
            b.insert("objectId".into(), bad.clone());
        });
        assert_eq!(refusal(&b), Refusal::Malformed, "{bad}");
    }
    assert_eq!(
        refusal(&with(|b| {
            b.remove("objectId");
        })),
        Refusal::Malformed
    );
    assert_eq!(object_id_of(&body()), "42");
    assert_eq!(
        object_id_of(&with(|b| {
            b.insert("objectId".into(), json!(42));
        })),
        "?"
    );
}

/// Every member §5.4 pins is checked: a missing or mistyped one is malformed.
#[test]
fn every_pinned_member_is_checked() {
    let cases: Vec<(&str, Box<Edit>)> = vec![
        (
            "no reportSeq",
            Box::new(|b| {
                b.remove("reportSeq");
            }),
        ),
        (
            "negative reportSeq",
            Box::new(|b| {
                b.insert("reportSeq".into(), json!(-1));
            }),
        ),
        (
            "no detectionIds",
            Box::new(|b| {
                b.remove("detectionIds");
            }),
        ),
        (
            "empty detectionIds",
            Box::new(|b| {
                b.insert("detectionIds".into(), json!([]));
            }),
        ),
        (
            "65 detectionIds",
            Box::new(|b| {
                b.insert("detectionIds".into(), json!(vec![0; 65]));
            }),
        ),
        (
            "string detectionId",
            Box::new(|b| {
                b.insert("detectionIds".into(), json!(["0"]));
            }),
        ),
        (
            "detectionId past u32",
            Box::new(|b| {
                b.insert("detectionIds".into(), json!([4_294_967_296_u64]));
            }),
        ),
        (
            "no nextSenE",
            Box::new(|b| {
                b.remove("nextSenE");
            }),
        ),
        (
            "bad seneId",
            Box::new(|b| {
                b["nextSenE"]["seneId"] = json!("gnb east");
            }),
        ),
        (
            "empty seneId",
            Box::new(|b| {
                b["nextSenE"]["seneId"] = json!("");
            }),
        ),
        (
            "8-digit nci",
            Box::new(|b| {
                b["nextSenE"]["nci"] = json!("00000020");
            }),
        ),
        (
            "10-digit nci",
            Box::new(|b| {
                b["nextSenE"]["nci"] = json!("0000000020");
            }),
        ),
        (
            "non-hex nci",
            Box::new(|b| {
                b["nextSenE"]["nci"] = json!("00000002g");
            }),
        ),
        (
            "integer nci",
            Box::new(|b| {
                b["nextSenE"]["nci"] = json!(32);
            }),
        ),
        (
            "fractional crossing",
            Box::new(|b| {
                b.insert("crossingInMs".into(), json!(850.5));
            }),
        ),
        (
            "no position",
            Box::new(|b| {
                b.remove("predictedPositionEnuM");
            }),
        ),
        (
            "no position.u",
            Box::new(|b| {
                b["predictedPositionEnuM"]
                    .as_object_mut()
                    .unwrap()
                    .remove("u");
            }),
        ),
        (
            "string position.e",
            Box::new(|b| {
                b["predictedPositionEnuM"]["e"] = json!("1");
            }),
        ),
        (
            "negative unc95M",
            Box::new(|b| {
                b.insert("unc95M".into(), json!(-0.1));
            }),
        ),
        (
            "no unc95M",
            Box::new(|b| {
                b.remove("unc95M");
            }),
        ),
        (
            "integer validation",
            Box::new(|b| {
                b.insert("validation".into(), json!(1));
            }),
        ),
        (
            "validationN 31",
            Box::new(|b| {
                b.insert("validationN".into(), json!(31));
            }),
        ),
        (
            "no validationN",
            Box::new(|b| {
                b.remove("validationN");
            }),
        ),
        (
            "PASS on 19",
            Box::new(|b| {
                b.insert("validationN".into(), json!(19));
            }),
        ),
    ];
    for (what, edit) in cases {
        let mut b = body();
        edit(&mut b);
        assert_eq!(refusal(&b), Refusal::Malformed, "{what}");
    }
    // The edges that hold.
    for (k, v) in [
        ("validationN", json!(20)),
        ("unc95M", json!(0)),
        ("detectionIds", json!(vec![0; 64])),
    ] {
        let b = with(|b| {
            b.insert(k.into(), v.clone());
        });
        assert!(parse(&b).is_ok(), "{k} = {v}");
    }
    // FAIL and UNKNOWN may rest on few epochs.
    for v in ["FAIL", "UNKNOWN"] {
        let b = with(|b| {
            b.insert("validation".into(), json!(v));
            b.insert("validationN".into(), json!(0));
        });
        assert_eq!(parse(&b).unwrap().validation.as_str(), v);
    }
}

/// `crossingInMs` outside [-1000, 3000] and a verdict §5.4 does not name have
/// their own refusals.
#[test]
fn crossing_range_and_validation_have_their_own_refusals() {
    for (ms, ok) in [
        (-1_001, false),
        (-1_000, true),
        (3_000, true),
        (3_001, false),
    ] {
        let b = with(|b| {
            b.insert("crossingInMs".into(), json!(ms));
        });
        match parse(&b) {
            Ok(h) => assert!(ok && h.crossing_in_ms == ms, "{ms}"),
            Err((r, _)) => assert!(!ok && r == Refusal::CrossingOutOfRange, "{ms}: {r:?}"),
        }
    }
    for v in ["pass", "MAYBE", ""] {
        let b = with(|b| {
            b.insert("validation".into(), json!(v));
        });
        assert_eq!(refusal(&b), Refusal::UnknownValidation, "{v}");
    }
}

fn now() -> Instant {
    Instant::now()
}

/// A report's links are found by `seq` and detection id, for `LINK_TTL`.
#[test]
fn the_link_map_finds_one_consenting_ue() {
    let t = now();
    let mut m = LinkMap::default();
    assert!(m.is_empty());
    m.record(311, vec![Some(7), None, Some(7), Some(8)], t);
    let all = |_| true;
    assert_eq!(m.link(311, &[0], t, all), Ok(7));
    assert_eq!(m.link(311, &[0, 2], t, all), Ok(7), "the same UE twice");
    assert_eq!(
        m.link(311, &[0, 1], t, all),
        Ok(7),
        "a false alarm links nothing"
    );
    assert_eq!(m.link(311, &[1], t, all), Err(Refusal::Unlinked));
    assert_eq!(m.link(311, &[0, 3], t, all), Err(Refusal::AmbiguousLink));
    assert_eq!(
        m.link(311, &[0, 3], t, |u| u == 7),
        Ok(7),
        "8 is not linkable"
    );
    assert_eq!(m.link(311, &[0], t, |_| false), Err(Refusal::Unlinked));
    assert_eq!(m.link(311, &[4], t, all), Err(Refusal::UnknownDetection));
    assert_eq!(m.link(312, &[0], t, all), Err(Refusal::UnknownDetection));
    assert_eq!(m.link(311, &[0], t + LINK_TTL, all), Ok(7));
    assert_eq!(
        m.link(311, &[0], t + LINK_TTL + Duration::from_millis(1), all),
        Err(Refusal::UnknownDetection),
        "past the TTL"
    );
}

/// The map keeps at most `MAX_LINKED_REPORTS` reports and says how many the
/// bound evicted; a stale report is pruned without counting; a setup clears
/// it, and a reused `seq` then names the new report.
#[test]
fn the_link_map_is_bounded_and_cleared() {
    let t = now();
    let mut m = LinkMap::default();
    let mut evicted = 0;
    for seq in 0..(MAX_LINKED_REPORTS as u64 + 5) {
        evicted += m.record(seq, vec![Some(7)], t);
    }
    assert_eq!(m.len(), MAX_LINKED_REPORTS);
    assert_eq!(evicted, 5);
    assert_eq!(m.link(0, &[0], t, |_| true), Err(Refusal::UnknownDetection));
    assert_eq!(m.link(5, &[0], t, |_| true), Ok(7));

    let later = t + LINK_TTL + Duration::from_millis(1);
    assert_eq!(
        m.record(1_000, vec![Some(8)], later),
        0,
        "stale: not counted"
    );
    assert_eq!(m.len(), 1);

    m.clear();
    assert!(m.is_empty());
    m.record(0, vec![Some(9)], later);
    assert_eq!(m.link(0, &[0], later, |_| true), Ok(9));
}

fn neighbour(nci: u64) -> HandoverNeighbourConfig {
    HandoverNeighbourConfig {
        nci,
        tac: 1,
        plmn: None,
        gnb_id_length: None,
        position: None,
    }
}

fn hint(crossing_in_ms: i64) -> Hint {
    let mut h = parse(&body()).unwrap();
    h.crossing_in_ms = crossing_in_ms;
    h
}

/// The decision order and its edges: link, verdict, target, hold-off, time.
/// NCI 000000020 is cell 32; 1000 ms acts, 1001 waits; -300 acts, -301 is
/// too late.
#[test]
fn decide_checks_in_order() {
    let t = now();
    let hints = SensingHints::new(true);
    hints.refresh_linkable([7, 8]);
    let mut links = LinkMap::default();
    links.record(311, vec![Some(7)], t);
    let nb = [neighbour(0x10), neighbour(0x20)];
    let go = Verdict::Go { ue: 7, cell: 32 };

    assert_eq!(decide(&hint(850), &links, &hints, &nb, t), go);
    for (ms, want) in [
        (1_000, go.clone()),
        (1_001, Verdict::Waiting { ue: 7, cell: 32 }),
        (3_000, Verdict::Waiting { ue: 7, cell: 32 }),
        (-300, go.clone()),
        (
            -301,
            Verdict::Refused {
                ue: Some(7),
                cell: Some(32),
                why: Refusal::TooLate,
            },
        ),
    ] {
        assert_eq!(decide(&hint(ms), &links, &hints, &nb, t), want, "{ms} ms");
    }

    // The hold-off comes before the time.
    hints.start_holdoff(7, "41", t);
    for ms in [850, 2_000, -500] {
        assert_eq!(
            decide(&hint(ms), &links, &hints, &nb, t),
            Verdict::Refused {
                ue: Some(7),
                cell: Some(32),
                why: Refusal::DuplicateInHoldoff
            },
            "{ms}"
        );
    }
    assert_eq!(
        decide(&hint(850), &links, &hints, &nb, t + HOLD_OFF),
        go,
        "lapsed"
    );
    hints.clear_holdoff(7);

    // The target before the hold-off.
    hints.start_holdoff(7, "41", t);
    let mut far = hint(850);
    far.next_nci = 0x21;
    assert_eq!(
        decide(&far, &links, &hints, &nb, t),
        Verdict::Refused {
            ue: Some(7),
            cell: None,
            why: Refusal::UnknownNci
        }
    );
    hints.clear_holdoff(7);

    // The verdict before the target.
    for v in [Validation::Fail, Validation::Unknown] {
        let mut h = far.clone();
        h.validation = v;
        assert_eq!(
            decide(&h, &links, &hints, &nb, t),
            Verdict::Refused {
                ue: Some(7),
                cell: None,
                why: Refusal::ValidationNotPass
            }
        );
    }

    // The link before everything.
    let mut h = far.clone();
    h.validation = Validation::Fail;
    h.report_seq = 312;
    assert_eq!(
        decide(&h, &links, &hints, &nb, t),
        Verdict::Refused {
            ue: None,
            cell: None,
            why: Refusal::UnknownDetection
        }
    );
    hints.set_consent(7, false);
    assert_eq!(
        decide(&hint(850), &links, &hints, &nb, t),
        Verdict::Refused {
            ue: None,
            cell: None,
            why: Refusal::Unlinked
        },
        "consent revoked after the report: the old link is not used"
    );
}

/// The NCI compare is on the 36-bit NCI, and the cell is its low 32 bits as
/// `execute_handover` takes it.
#[test]
fn the_target_cell_is_the_neighbours_nci() {
    let t = now();
    let hints = SensingHints::new(true);
    hints.refresh_linkable([7]);
    let mut links = LinkMap::default();
    links.record(311, vec![Some(7)], t);
    let mut h = hint(850);
    h.next_nci = 0xF_0000_0420;
    assert_eq!(
        decide(&h, &links, &hints, &[neighbour(0xF_0000_0420)], t),
        Verdict::Go {
            ue: 7,
            cell: 0xF_0000_0420_u64 as u32 as i32
        }
    );
}
