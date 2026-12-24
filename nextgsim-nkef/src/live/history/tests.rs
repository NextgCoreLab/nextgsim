use super::*;

const CELL: &str = "cell-16";
const T0: u64 = 1_800_000_000_000;
/// A throughput of each level.
const LOW: f32 = 0.01;
const MEDIUM: f32 = 1.0;
const HIGH: f32 = 9.0;

fn at(ms: u64) -> At {
    At {
        wall_ms: T0 + ms,
        mono_ms: ms,
    }
}

/// A history with these limits that records from 0 on.
fn recording(limits: Limits) -> History {
    let mut h = History::new(CELL, limits);
    h.set_recording(true, at(0));
    h
}

fn history() -> History {
    recording(Limits::default())
}

/// Each change as `subject key old->new`.
fn rows(h: &History) -> Vec<String> {
    h.changes(|_| true).iter().map(|c| row(c)).collect()
}

fn row(c: &Change) -> String {
    let old = c.old.as_deref().unwrap_or("none");
    format!("{} {} {old}->{}", c.subject, c.key, c.new)
}

/// The state at `ms` as `key=value`, or what stands for it.
fn state(h: &History, subject: &str, ms: u64) -> String {
    match h.state_at(subject, Instant::Mono(ms)) {
        StateAt::Values(v) => v
            .iter()
            .map(|(k, v)| format!("{k}={}", v.as_deref().unwrap_or("unknown")))
            .collect::<Vec<_>>()
            .join(" "),
        other => format!("{other:?}"),
    }
}

#[test]
fn a_run_lists_what_changed_in_order() {
    let mut h = history();
    h.nf("nf-a", true, at(100));
    h.cell_load(LOW, at(200));
    let ue = h.ue(1, true, at(300));
    assert_eq!(
        ue[1].to_string(),
        "change seq=5 subject=cell-16 kind=membership ues 0->1 at=2027-01-15T08:00:00.300Z"
    );
    for ms in [400, 500] {
        h.cell_load(MEDIUM, at(ms));
        h.nf("nf-a", true, at(ms));
    }
    h.nf("nf-a", false, at(600));
    h.nf("nf-a", false, at(700));
    h.ue(1, false, at(800));
    h.nf("nf-a", true, at(900));
    assert_eq!(
        rows(&h),
        [
            "cell-16 ues none->0",
            "nf-a status none->live",
            "cell-16 congestion none->Low",
            "ue-1 membership none->present",
            "cell-16 ues 0->1",
            "cell-16 congestion Low->Medium",
            "nf-a status live->expired",
            "ue-1 membership present->absent",
            "cell-16 ues 1->0",
            "nf-a status expired->live",
        ]
    );
    let seqs: Vec<u64> = h.changes(|_| true).iter().map(|c| c.seq).collect();
    assert_eq!(seqs, (1..=10).collect::<Vec<_>>());
    assert_eq!((h.last_seq(), h.level_changes()), (10, 1));
    let levels = h.changes(|c| c.kind == ChangeKind::Level && c.old.is_some());
    assert_eq!(levels.len(), 1);
}

#[test]
fn a_level_counts_once_seen_in_two_windows_in_a_row() {
    let mut h = history();
    let loads = [
        LOW, MEDIUM, LOW, MEDIUM, HIGH, LOW, MEDIUM, HIGH, HIGH, LOW, LOW,
    ];
    let changed: Vec<String> = (0..)
        .zip(loads)
        .filter_map(|(i, mbps)| h.cell_load(mbps, at(i * 500)))
        .map(|c| format!("{} {}", c.at.mono_ms, row(&c)))
        .collect();
    assert_eq!(
        changed,
        [
            "0 cell-16 congestion none->Low",
            "4000 cell-16 congestion Low->High",
            "5000 cell-16 congestion High->Low",
        ]
    );
    assert_eq!(h.level_changes(), 2);
}

#[test]
fn the_state_at_an_instant_is_what_was_known_then() {
    let mut h = history();
    h.cell_load(LOW, at(1_000));
    h.ue(1, true, at(2_000));
    h.cell_load(HIGH, at(3_000));
    h.cell_load(HIGH, at(3_500));
    h.ue(1, false, at(5_000));
    for (ms, expected) in [
        (0, "congestion=unknown ues=0"),
        (999, "congestion=unknown ues=0"),
        (1_000, "congestion=Low ues=0"),
        (2_000, "congestion=Low ues=1"),
        (3_499, "congestion=Low ues=1"),
        (3_500, "congestion=High ues=1"),
        (5_000, "congestion=High ues=0"),
        (9_000, "congestion=High ues=0"),
    ] {
        assert_eq!(state(&h, CELL, ms), expected, "at {ms}");
        let wall = h.state_at(CELL, Instant::Wall(T0 + ms));
        assert_eq!(wall, h.state_at(CELL, Instant::Mono(ms)), "at {ms}");
    }
    assert_eq!(
        h.state_at(CELL, Instant::Wall(T0 - 1)),
        StateAt::NotRecorded
    );
    assert_eq!(state(&h, "cell-32", 9_000), "NoSuchSubject");
}

/// While recording is off nothing is recorded, the state is unknown, and the
/// next recording starts from what is true then.
#[test]
fn a_pause_leaves_a_gap_that_is_not_filled() {
    let mut h = History::new(CELL, Limits::default());
    h.ue(1, true, at(10));
    h.nf("nf-a", true, at(10));
    h.cell_load(LOW, at(10));
    assert_eq!((rows(&h).len(), h.recording_since()), (0, None));

    let first = h.set_recording(true, at(100));
    let first: Vec<String> = first.iter().map(row).collect();
    assert_eq!(
        first,
        ["ue-1 membership none->present", "cell-16 ues none->1"]
    );
    assert!(h.set_recording(true, at(150)).is_empty(), "already on");
    assert_eq!(h.recording_since(), Some(at(100)));
    h.nf("nf-a", true, at(150));
    h.cell_load(LOW, at(150));
    h.cell_load(HIGH, at(180));

    assert!(h.set_recording(false, at(200)).is_empty());
    h.ue(2, true, at(210));
    h.nf("nf-a", false, at(210));
    h.cell_load(HIGH, at(210));
    assert!(!h.is_recording());

    let again: Vec<String> = h.set_recording(true, at(300)).iter().map(row).collect();
    assert_eq!(
        again,
        [
            "ue-1 membership none->present",
            "ue-2 membership none->present",
            "cell-16 ues none->2"
        ]
    );
    assert_eq!(state(&h, CELL, 99), "NotRecorded");
    assert_eq!(state(&h, CELL, 199), "congestion=Low ues=1");
    assert_eq!(state(&h, CELL, 200), "NotRecorded");
    assert_eq!(state(&h, CELL, 299), "NotRecorded");
    assert_eq!(state(&h, CELL, 300), "congestion=unknown ues=2");
    assert_eq!(state(&h, "nf-a", 199), "status=live");
    assert_eq!(state(&h, "nf-a", 300), "status=unknown");
    // The level begins anew too: it was HIGH once before the pause.
    let level = h.cell_load(HIGH, at(310)).unwrap();
    assert_eq!(row(&level), "cell-16 congestion none->High");
    assert_eq!(h.level_changes(), 0);
}

#[test]
fn a_dropped_change_makes_the_time_before_it_unknown_and_nothing_else() {
    let mut h = recording(Limits {
        per_subject: 4,
        debounce: 1,
        ..Limits::default()
    });
    h.ue(1, true, at(100));
    for (ms, mbps) in [(200, LOW), (300, HIGH), (400, LOW), (500, HIGH), (600, LOW)] {
        h.cell_load(mbps, at(ms));
    }
    // Dropped: `ues none->0`, `ues 0->1` and `congestion none->Low` (at 200).
    assert_eq!((h.dropped(), h.level_changes()), (3, 4));
    assert_eq!(state(&h, CELL, 199), "congestion=unknown ues=unknown");
    assert_eq!(state(&h, CELL, 200), "congestion=Low ues=1");
    assert_eq!(state(&h, CELL, 300), "congestion=High ues=1");
    h.ue(1, false, at(700));
    assert_eq!(state(&h, CELL, 299), "congestion=unknown ues=unknown");
    assert_eq!(state(&h, CELL, 650), "congestion=Low ues=1");
    assert_eq!(state(&h, CELL, 700), "congestion=Low ues=0");
}

/// A flood of UEs does not push out the cell, which is observed all the time.
#[test]
fn the_subject_observed_longest_ago_makes_room() {
    let mut h = recording(Limits {
        subjects: 3,
        ..Limits::default()
    });
    h.nf("nf-a", true, at(1));
    for ue in 0..5 {
        h.cell_load(LOW, at(10 * ue + 10));
        h.ue(ue as i32, true, at(10 * ue + 11));
    }
    let kept: Vec<&str> = h.subjects.keys().map(String::as_str).collect();
    assert_eq!(kept, [CELL, "ue-3", "ue-4"]);
    assert_eq!(h.dropped(), 4, "nf-a, ue-0, ue-1 and ue-2 had one each");
    assert_eq!(state(&h, CELL, 51), "congestion=Low ues=5");
}

#[test]
fn recordings_are_bounded() {
    let mut h = History::new(CELL, Limits::default());
    for i in 0..=MAX_RECORDINGS as u64 {
        h.set_recording(true, at(100 * i));
        h.set_recording(false, at(100 * i + 50));
    }
    assert_eq!(h.recordings.len(), MAX_RECORDINGS);
    assert_eq!(state(&h, CELL, 10), "NotRecorded");
    assert_eq!(state(&h, CELL, 110), "ues=0");
}

/// The wall clock steps back an hour: the order and the monotonic lookups do
/// not notice.
#[test]
fn a_wall_clock_step_changes_no_order() {
    let mut h = history();
    let back = |ms| At {
        wall_ms: T0 + ms - 3_600_000,
        mono_ms: ms,
    };
    h.ue(1, true, at(1_000));
    h.ue(1, false, back(2_000));
    h.ue(1, true, back(3_000));
    let ues: Vec<String> = h
        .changes(|c| c.key == "ues")
        .iter()
        .map(|c| row(c))
        .collect();
    assert_eq!(
        ues,
        [
            "cell-16 ues none->0",
            "cell-16 ues 0->1",
            "cell-16 ues 1->0",
            "cell-16 ues 0->1"
        ]
    );
    assert_eq!(state(&h, CELL, 2_500), "ues=0");
}

#[test]
fn kinds_parse_as_they_are_written() {
    for k in [
        ChangeKind::Level,
        ChangeKind::Status,
        ChangeKind::Membership,
    ] {
        assert_eq!(ChangeKind::parse(k.as_str()), Some(k));
    }
    assert_eq!(ChangeKind::parse("levels"), None);
}

/// Without a history only the present can be told, and only of what is there.
#[test]
fn the_state_now_comes_from_the_live_facts() {
    use super::super::{Domain, Fact};
    let mut live = LiveStore::new(T0);
    live.upsert(
        Fact::new(Domain::Ran, FactKind::CellLoad, "gnb-rls", CELL, T0)
            .with("throughput_mbps", "9.000"),
    );
    live.upsert(Fact::new(
        Domain::Sba,
        FactKind::NfInstance,
        "nrf",
        "nf-a",
        T0,
    ));
    let mut h = History::new(CELL, Limits::default());
    h.ue(4, true, at(1));
    let now = |live: &LiveStore, s| {
        h.state_now(live, s)
            .map(|v| format!("{v:?}"))
            .unwrap_or_default()
    };
    assert_eq!(now(&live, CELL), r#"{"congestion": "High", "ues": "1"}"#);
    assert_eq!(now(&live, "nf-a"), r#"{"status": "live"}"#);
    assert_eq!(now(&live, "ue-4"), r#"{"membership": "present"}"#);
    for gone in ["ue-5", "cell-32", "nf-b", "x"] {
        assert_eq!(now(&live, gone), "", "{gone}");
    }
    live.expire_missing(FactKind::NfInstance, "nrf", &BTreeSet::new(), T0);
    assert_eq!(now(&live, "nf-a"), r#"{"status": "expired"}"#);
}
