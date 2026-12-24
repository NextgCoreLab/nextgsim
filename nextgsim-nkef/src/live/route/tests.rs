use super::*;

const WEST: u64 = 0x10;
const EAST: u64 = 0x20;
const EAST_PCI: u16 = 32;
const STI: u64 = 0xfeed;
const UE: i32 = 1;
const TIMEOUT_MS: u64 = 10_000;
/// The wall clock of a run's start; the monotonic one starts at 0.
const T0: u64 = 1_800_000_000_000;

fn at(ms: u64) -> At {
    At {
        wall_ms: T0 + ms,
        mono_ms: ms,
    }
}

fn store() -> RouteStore {
    RouteStore::new(WEST, TIMEOUT_MS)
}

/// A UE at x = 70 whose A3 report the core follows with a HANDOVER COMMAND.
fn commanded() -> RouteStore {
    let mut s = store();
    assert!(s.heartbeat(STI, UE, 70.0, -70, at(1_000)));
    s.a3_report(UE, -70, &[(EAST_PCI, -50)], at(1_500));
    // One that does not name the target does not replace it.
    s.a3_report(UE, -70, &[(EAST_PCI + 1, -52)], at(1_550));
    s.handover_command(UE, EAST, EAST_PCI, at(1_600));
    s
}

#[test]
fn one_completed_handover_gives_one_boundary() {
    let mut s = commanded();
    // A later report is not the one the handover followed from.
    s.a3_report(UE, -71, &[(EAST_PCI, -49)], at(1_700));
    let b = s.released(UE, true, true, at(3_700)).unwrap().unwrap();
    assert_eq!(
        b.to_string(),
        "HandoverBoundary ue=1 x=70.000 source_nci=0x010 target_nci=0x020 serving_rsrp=-70 \
         neighbour_rsrp=-50 margin_db=20 a3_seq=1 observed_at=2027-01-15T08:00:03.700Z"
    );
    assert_eq!(s.boundaries().collect::<Vec<_>>(), [&b]);
    assert_eq!(s.released(UE, true, true, at(3_800)), None, "only once");
}

#[test]
fn a_handover_that_does_not_complete_gives_none() {
    let mut s = commanded();
    assert_eq!(s.handover_cancelled(UE), Some(NotDerived::Cancelled));
    assert_eq!(s.released(UE, true, true, at(3_700)), None);

    let released = |cause_ok, rule_on, ms| commanded().released(UE, cause_ok, rule_on, at(ms));
    assert_eq!(
        released(false, true, 3_700),
        Some(Err(NotDerived::OtherCause))
    );
    assert_eq!(released(true, false, 3_700), Some(Err(NotDerived::RuleOff)));
    // The command was at 1600: the timeout itself is still in time.
    assert!(released(true, true, 1_600 + TIMEOUT_MS).unwrap().is_ok());
    assert_eq!(
        released(true, true, 1_601 + TIMEOUT_MS),
        Some(Err(NotDerived::NoRelease))
    );
    assert_eq!(store().released(UE, true, true, at(1)), None);
}

#[test]
fn a_command_without_a_release_expires_once() {
    let mut s = commanded();
    assert!(s.expire(at(1_600 + TIMEOUT_MS)).is_empty());
    assert_eq!(s.expire(at(1_601 + TIMEOUT_MS)), [UE]);
    assert!(s.expire(at(1_602 + TIMEOUT_MS)).is_empty());
    assert_eq!(s.boundaries().count(), 0);
}

#[test]
fn a_boundary_needs_a_recent_position_and_a_recent_report_of_the_target() {
    // The last heartbeat is one ms too old when the UE reports.
    let mut s = store();
    s.heartbeat(STI, UE, 70.0, -70, at(1_000));
    let r = s.a3_report(UE, -70, &[(EAST_PCI, -50)], at(1_001 + POSITION_STALE_MS));
    assert_eq!(r.unwrap().x_m, None);
    s.handover_command(UE, EAST, EAST_PCI, at(3_100));
    assert_eq!(
        s.released(UE, true, true, at(5_000)),
        Some(Err(NotDerived::StalePosition))
    );

    for (pci, reported, commanded) in [
        (EAST_PCI + 1, 1_500, 1_600),
        (EAST_PCI, 1_500, 1_501 + A3_MAX_AGE_MS),
    ] {
        let mut s = store();
        s.heartbeat(STI, UE, 70.0, -70, at(1_000));
        s.a3_report(UE, -70, &[(pci, -50)], at(reported));
        s.handover_command(UE, EAST, EAST_PCI, at(commanded));
        assert_eq!(
            s.released(UE, true, true, at(commanded + 2_000)),
            Some(Err(NotDerived::NoA3Report)),
            "pci {pci}, commanded at {commanded}"
        );
    }
}

#[test]
fn two_ues_do_not_share_a_position_or_a_report() {
    let mut s = store();
    s.heartbeat(STI, UE, 70.0, -70, at(1_000));
    s.heartbeat(STI + 1, UE + 1, 40.0, -40, at(1_100));
    s.a3_report(UE, -70, &[(EAST_PCI, -50)], at(1_200));
    s.a3_report(UE + 1, -40, &[(EAST_PCI, -34)], at(1_300));
    for ue in [UE, UE + 1] {
        s.handover_command(ue, EAST, EAST_PCI, at(1_400));
    }
    let mut x = |ue| s.released(ue, true, true, at(3_400)).unwrap().unwrap().x_m;
    assert_eq!((x(UE + 1), x(UE)), (40.0, 70.0));
}

/// The target numbers the UE anew once it is admitted: its bins stay one series.
#[test]
fn bins_follow_the_ue_through_a_renumbering() {
    let mut s = store();
    assert!(s.heartbeat(STI, 0, 60.0, -60, at(0)));
    assert!(s.heartbeat(STI, 0, 61.0, -61, at(1_000)));
    assert!(s.heartbeat(STI, 5, 62.4, -63, at(2_000)));
    assert!(s.heartbeat(STI, 5, 62.5, -64, at(3_000)));
    assert!(s.heartbeat(STI, 5, -0.1, -35, at(9_000)), "after a gap");
    let bins: Vec<_> = s
        .bins(STI)
        .iter()
        .map(|b| (b.x_m, b.mean_dbm, b.min_dbm, b.max_dbm, b.n))
        .collect();
    assert_eq!(
        bins,
        [
            (-2.5, -35.0, -35, -35, 1),
            (60.0, -184.0 / 3.0, -63, -60, 3),
            (62.5, -64.0, -64, -64, 1),
        ]
    );
    assert_eq!(s.routes().collect::<Vec<_>>(), [(STI, 5)]);
    let r = s.a3_report(5, -64, &[], at(9_100)).unwrap();
    assert_eq!(r.x_m, Some(-0.1));
}

#[test]
fn garbage_is_counted_and_not_kept() {
    let mut s = store();
    s.heartbeat(STI, UE, 0.0, -40, at(0));
    for (x, dbm) in [
        (f64::NAN, -40),
        (f64::INFINITY, -40),
        (MAX_ABS_X_M + 1.0, -40),
        (MAX_JUMP_M + 0.1, -40),
        (1.0, -30),
        (1.0, -157),
    ] {
        assert!(!s.heartbeat(STI, UE, x, dbm, at(1_000)), "{x} {dbm}");
    }
    assert!(s.a3_report(UE, 0, &[], at(1_000)).is_none());
    assert!(s.a3_report(UE, -70, &[(EAST_PCI, 5)], at(1_000)).is_none());
    assert_eq!(s.rejected(), 8);
    assert_eq!(s.bins(STI).len(), 1);
}

#[test]
fn everything_kept_is_bounded() {
    let mut s = store();
    for i in 0..MAX_BINS as u64 {
        assert!(s.heartbeat(STI, UE, i as f64 * BIN_M, -40, at(i * 1_000)));
    }
    let end = MAX_BINS as f64 * BIN_M;
    assert!(!s.heartbeat(STI, UE, end, -40, at(64_000)));
    assert!(s.heartbeat(STI, UE, end - 1.0, -40, at(65_000)));
    assert_eq!((s.bins(STI).len(), s.rejected()), (MAX_BINS, 1));

    let mut s = store();
    for i in 0..=MAX_ROUTES as u64 {
        s.heartbeat(i, i as i32, 0.0, -40, at(i));
    }
    let kept: Vec<u64> = s.routes().map(|(sti, _)| sti).collect();
    assert_eq!(kept, (1..=MAX_ROUTES as u64).collect::<Vec<_>>());

    let mut s = store();
    for ue in 0..=MAX_REPORTING_UES as i32 {
        for _ in 0..=MAX_A3_REPORTS {
            s.a3_report(ue, -70, &[(EAST_PCI, -50)], at(0));
        }
    }
    assert_eq!(s.reports.len(), MAX_REPORTING_UES);
    assert!(!s.reports.contains_key(&0));
    assert!(s.reports.values().all(|r| r.len() == MAX_A3_REPORTS));

    let mut s = store();
    for i in 0..=MAX_BOUNDARIES as i32 {
        s.heartbeat(STI, i, 70.0, -70, at(0));
        s.a3_report(i, -70, &[(EAST_PCI, -50)], at(0));
        s.handover_command(i, EAST, EAST_PCI, at(0));
        assert!(s.released(i, true, true, at(0)).unwrap().is_ok());
    }
    let ues: Vec<i32> = s.boundaries().map(|b| b.ue_id).collect();
    assert_eq!(ues, (1..=MAX_BOUNDARIES as i32).collect::<Vec<_>>());
    assert!(s.reports.is_empty() && s.pending.is_empty());
}

/// The demo's walk: x from 35 to 85 at 2.5 m/s, `west` at 0 and `east` at 120.
/// The level is the simulator's default one (-1 dBm per metre from the UE's
/// position in whole metres), and the UE evaluates A3 as `nextgsim-ue` does:
/// only every 2.5 s, on the level of its last heartbeat, reporting at the first
/// evaluation at least `timeToTrigger` after the one that began to hold.
/// `delay_ms` is how long a level takes to the UE, and a report back.
///
/// Returns the boundary's x and the first bin, by its lower edge, in which the
/// two gNBs' joined levels meet A3-1 (TS 38.331 §5.5.4.4).
fn walk(heartbeat_phase_ms: u64, rrc_phase_ms: u64, delay_ms: u64) -> (f64, f64) {
    const TTT_MS: u64 = 640;
    const MARGIN_DB: f64 = 4.0; // a3-Offset 3 dB and hysteresis 1 dB
    let x_at = |ms: u64| (35.0 + 2.5 * ms as f64 / 1_000.0).min(85.0);
    let levels = |x: f64| (-(x.round() as i32), -(120 - x.round() as i32));

    let (mut west, mut east) = (store(), RouteStore::new(EAST, TIMEOUT_MS));
    // The levels on their way to the UE or there: from when, west, east.
    let mut answers: Vec<(u64, i32, i32)> = Vec::new();
    let mut holds_since = None;
    let mut boundary = None;
    for ms in 0..=30_000_u64 {
        if ms % 1_000 == heartbeat_phase_ms {
            let (x, (w, e)) = (x_at(ms), levels(x_at(ms)));
            assert!(west.heartbeat(STI, UE, x, w, at(ms)));
            assert!(east.heartbeat(STI, 7, x, e, at(ms)));
            answers.push((ms + delay_ms, w, e));
        }
        if ms % 2_500 != rrc_phase_ms || boundary.is_some() {
            continue;
        }
        let Some(&(_, w, e)) = answers.iter().rfind(|(from, _, _)| *from <= ms) else {
            continue;
        };
        if f64::from(e) <= f64::from(w) + MARGIN_DB {
            holds_since = None;
        } else if ms - *holds_since.get_or_insert(ms) >= TTT_MS {
            west.a3_report(UE, w, &[(EAST_PCI, e)], at(ms + delay_ms));
            west.handover_command(UE, EAST, EAST_PCI, at(ms + delay_ms));
            boundary = west.released(UE, true, true, at(ms + 2_000));
        }
    }
    let (w, e) = (west.bins(STI), east.bins(STI));
    let holds: Vec<(f64, bool)> = w
        .iter()
        .zip(&e)
        .inspect(|(w, e)| assert_eq!((w.x_m, w.n), (e.x_m, e.n)))
        .map(|(w, e)| (w.x_m, e.mean_dbm > w.mean_dbm + MARGIN_DB))
        .collect();
    let first = holds.iter().position(|(_, h)| *h).unwrap();
    assert!(first >= 3 && holds.len() - first >= 3, "{holds:?}");
    assert!(holds[first..].iter().all(|(_, h)| *h), "{holds:?}");
    (boundary.unwrap().unwrap().x_m, holds[first].0)
}

/// How far past the crossing the boundary lies, whatever the phases of the UE's
/// heartbeat and RRC cycle: two to four heartbeats. The demo's scorer allows one
/// heartbeat (2.5 m) more on either side.
#[test]
fn the_walk_puts_the_boundary_two_to_four_heartbeats_past_the_crossing() {
    let (mut min, mut max) = (f64::MAX, f64::MIN);
    for heartbeat in (0..1_000).step_by(50) {
        for rrc in (0..2_500).step_by(50) {
            let (x, x_cross) = walk(heartbeat, rrc, 0);
            assert_eq!(x_cross, 62.5, "heartbeat {heartbeat}, rrc {rrc}");
            min = min.min(x - x_cross);
            max = max.max(x - x_cross);
        }
    }
    assert_eq!((min, max), (5.0, 12.375));
}

/// A slow answer or report moves the boundary by at most one heartbeat.
#[test]
fn a_delayed_link_stays_within_one_more_heartbeat() {
    for heartbeat in (0..1_000).step_by(100) {
        for rrc in (0..2_500).step_by(100) {
            let (x, x_cross) = walk(heartbeat, rrc, 90);
            let lag = x - x_cross;
            assert!((2.5..=15.0).contains(&lag), "{heartbeat} {rrc}: {lag}");
        }
    }
}

/// The second command counts: its target, and the report that led to it.
#[test]
fn a_second_command_replaces_the_one_that_waits() {
    const OTHER: u64 = 0x30;
    let mut s = store();
    s.heartbeat(STI, UE, 70.0, -70, at(0));
    s.a3_report(UE, -70, &[(EAST_PCI, -50)], at(100));
    assert_eq!(s.handover_command(UE, EAST, EAST_PCI, at(200)), None);
    s.heartbeat(STI, UE, 72.5, -73, at(1_000));
    s.a3_report(UE, -73, &[(0x30, -48)], at(1_100));
    let replaced = s.handover_command(UE, OTHER, 0x30, at(1_200));
    assert_eq!(replaced, Some(NotDerived::Replaced));
    assert_eq!(s.pending(), 1);

    let b = s.released(UE, true, true, at(3_200)).unwrap().unwrap();
    assert_eq!((b.target_nci, b.x_m, b.neighbour_dbm), (OTHER, 72.5, -48));
    assert_eq!(s.pending(), 0);
    assert!(s.released(UE, true, true, at(3_300)).is_none());
}
