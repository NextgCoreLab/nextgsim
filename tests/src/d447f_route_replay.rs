//! Demo D447F (nextgsim#491): where the boundary of the demo's walk lies, with
//! the UE's real A3 evaluator.
//!
//! `nextgsim-nkef` tests the same walk with a small model of the evaluator, over
//! a finer grid. Here the UE's own `MeasurementManager` decides when to report,
//! on the UE's own cycle, and the result must stay in the same range.

use std::time::{Duration, Instant};

use nextgsim_nkef::live::route::{At, RouteStore};
use nextgsim_ue::rrc::{MeasConfig, MeasurementManager};

const WEST: u64 = 0x10;
const EAST: u64 = 0x20;
const STI: u64 = 0xAB;
const MARGIN_DB: f64 = 4.0;

fn at(ms: u64) -> At {
    At {
        wall_ms: 1_800_000_000_000 + ms,
        mono_ms: ms,
    }
}

/// The walk of the demo: x from 35 to 85 m at 2.5 m/s, `west` at 0 and `east` at
/// 120, a level of -1 dBm per whole metre. Returns the boundary's x and the
/// first bin in which the joined levels meet A3-1.
fn walk(heartbeat_phase: u64, rrc_phase: u64) -> (f64, f64) {
    let mut ue = MeasurementManager::new();
    let mut a3 = MeasConfig::default();
    // Half dB steps: an offset of 3 dB and a hysteresis of 1 dB.
    a3.trigger_config.a3_offset = Some(6);
    a3.trigger_config.hysteresis = 2;
    a3.trigger_config.time_to_trigger = u64::from(nextgsim_gnb::rrc::meas::A3_TIME_TO_TRIGGER_MS);
    ue.add_config(a3);
    ue.set_serving_cell(Some(0));
    let clock = Instant::now();

    let (mut west, mut east) = (RouteStore::new(WEST, 10_000), RouteStore::new(EAST, 10_000));
    let mut boundary = None;
    let mut heard = false;
    for ms in 0..=30_000_u64 {
        if ms % 1_000 == heartbeat_phase {
            let x = (35.0 + 2.5 * ms as f64 / 1_000.0).min(85.0);
            let whole = x.round() as i32;
            let (w, e) = (-whole, -(120 - whole));
            assert!(west.heartbeat(STI, 1, x, w, at(ms)));
            assert!(east.heartbeat(STI, 1, x, e, at(ms)));
            ue.update_measurement(0, w);
            ue.update_measurement(1, e);
            heard = true;
        }
        let cycle = nextgsim_ue::rrc::task::RRC_CYCLE_INTERVAL_MS;
        if ms % cycle != rrc_phase || !heard || boundary.is_some() {
            continue;
        }
        ue.evaluate_events_at(clock + Duration::from_millis(ms));
        if !ue.take_pending_reports().is_empty() {
            let whole = west.bins(STI).last().unwrap().min_dbm;
            west.a3_report(1, whole, &[(EAST as u16, -120 - whole)], at(ms));
            west.handover_command(1, EAST, EAST as u16, at(ms));
            boundary = west.released(1, true, true, at(ms + 2_000));
        }
    }
    let (w, e) = (west.bins(STI), east.bins(STI));
    let cross = w
        .iter()
        .zip(&e)
        .find(|(w, e)| e.mean_dbm > w.mean_dbm + MARGIN_DB)
        .map(|(w, _)| w.x_m)
        .unwrap();
    (
        boundary.expect("the UE reported A3").expect("derived").x_m,
        cross,
    )
}

#[test]
fn the_ue_itself_reports_two_to_four_heartbeats_past_the_crossing() {
    let (mut min, mut max) = (f64::MAX, f64::MIN);
    for heartbeat in (0..1_000).step_by(100) {
        for rrc in (0..2_500).step_by(100) {
            let (x, cross) = walk(heartbeat, rrc);
            assert_eq!(cross, 62.5);
            min = min.min(x - cross);
            max = max.max(x - cross);
        }
    }
    assert!(min >= 5.0 && max <= 12.5, "{min}..{max}");
}
