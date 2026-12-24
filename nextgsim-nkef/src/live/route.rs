//! Where a UE's route crosses from one cell to the next, from a live N2
//! handover (nextgsim#491).
//!
//! Two things are kept, both from what this gNB saw during the run:
//!
//! - **Route bins.** The UE's received power on *this* cell, per
//!   [`BIN_M`]-metre stretch of its reported x. A gNB knows only its own cell's
//!   level along the route, so the levels of two cells side by side come from
//!   joining two gNBs' bins, which the reader does: there is no exchange between
//!   NKEFs.
//! - **[`HandoverBoundary`].** One fact per completed handover away from this
//!   gNB: the position and the two levels of the A3 report that led to it. It is
//!   derived when the AMF releases the UE's context with the cause "Successful
//!   handover" (TS 38.413 §9.3.1.2), never at the HANDOVER COMMAND: until then
//!   the UE may still fail to reach the target. A handover that does not end
//!   that way gives a [`NotDerived`] reason and no fact.
//!
//! The bins and the rule are project-defined. The position is the one the
//! simulated UE reports, not a measurement, and this is not MDT (TS 37.320).
//!
//! Nothing here reads a clock: every call takes the time it happens at.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;

use serde::Serialize;

use super::rfc3339_millis;

/// Metres of the route's x axis one bin covers.
pub const BIN_M: f64 = 2.5;
/// Bins kept per UE; a sample that would need another one is rejected.
pub const MAX_BINS: usize = 64;
/// UEs whose bins are kept; a new one replaces the one heard longest ago.
pub const MAX_ROUTES: usize = 32;
/// A3 reports kept per UE.
pub const MAX_A3_REPORTS: usize = 16;
/// Boundary facts kept; a new one replaces the oldest.
pub const MAX_BOUNDARIES: usize = 64;
/// UEs with A3 reports or a pending handover; a new one replaces the one that
/// reported longest ago.
pub const MAX_REPORTING_UES: usize = 256;
/// A position older than this does not say where the UE is.
pub const POSITION_STALE_MS: u64 = 2_000;
/// A HANDOVER COMMAND belongs to an A3 report at most this old: two RRC cycles
/// of the simulated UE. With none, something else started the handover.
pub const A3_MAX_AGE_MS: u64 = 5_000;
/// How far a UE can move between two heartbeats, in metres.
const MAX_JUMP_M: f64 = 50.0;
/// The largest |x| taken, in metres.
const MAX_ABS_X_M: f64 = 10_000.0;
/// The SS-RSRP values a UE can report (TS 38.133 §10.1.6), in dBm.
const RSRP_DBM: std::ops::RangeInclusive<i32> = -156..=-31;

/// When something happened, on both clocks. Ages and timeouts use `mono_ms`,
/// which never steps; `wall_ms` is only shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct At {
    /// Milliseconds since the Unix epoch.
    pub wall_ms: u64,
    /// Milliseconds on a monotonic clock.
    pub mono_ms: u64,
}

/// This cell's level over one stretch of a UE's route.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RouteBin {
    /// The stretch's lower edge, in metres.
    pub x_m: f64,
    /// The mean level, in dBm.
    pub mean_dbm: f64,
    /// The weakest level.
    pub min_dbm: i32,
    /// The strongest level.
    pub max_dbm: i32,
    /// Heartbeats in it.
    pub n: u32,
}

/// A handover's place on the route.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HandoverBoundary {
    /// The UE, as this gNB numbers it.
    pub ue_id: i32,
    /// Where the UE was when it sent the A3 report, in metres.
    pub x_m: f64,
    /// The cell it left.
    pub source_nci: u64,
    /// The cell it went to.
    pub target_nci: u64,
    /// The source cell's level in that report, in dBm.
    pub serving_dbm: i32,
    /// The target cell's level in that report, in dBm.
    pub neighbour_dbm: i32,
    /// The report's number, as [`RouteStore::a3_report`] returned it.
    pub a3_seq: u64,
    /// When the source released the UE, ms since the Unix epoch.
    pub observed_at_ms: u64,
}

impl fmt::Display for HandoverBoundary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "HandoverBoundary ue={} x={:.3} source_nci={:#05x} target_nci={:#05x} \
             serving_rsrp={} neighbour_rsrp={} margin_db={} a3_seq={} observed_at={}",
            self.ue_id,
            self.x_m,
            self.source_nci,
            self.target_nci,
            self.serving_dbm,
            self.neighbour_dbm,
            self.neighbour_dbm - self.serving_dbm,
            self.a3_seq,
            rfc3339_millis(self.observed_at_ms),
        )
    }
}

/// Why a handover gave no [`HandoverBoundary`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotDerived {
    /// It was cancelled.
    Cancelled,
    /// Another HANDOVER COMMAND for the UE came before its release.
    Replaced,
    /// The UE was released for another reason than a successful handover.
    OtherCause,
    /// No release came in time.
    NoRelease,
    /// No recent A3 report named the target cell.
    NoA3Report,
    /// The UE's position was unknown or too old when it reported.
    StalePosition,
    /// The rule is switched off.
    RuleOff,
}

impl NotDerived {
    /// The reason as it is logged.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cancelled => "cancelled",
            Self::Replaced => "replaced",
            Self::OtherCause => "other-cause",
            Self::NoRelease => "no-release",
            Self::NoA3Report => "no-a3-report",
            Self::StalePosition => "stale-position",
            Self::RuleOff => "rule-off",
        }
    }
}

/// An A3 report as it was kept.
#[derive(Debug, Clone, PartialEq)]
pub struct A3Report {
    /// Its number, counted over this store.
    pub seq: u64,
    /// Where the UE was, if a recent heartbeat said so.
    pub x_m: Option<f64>,
    serving_dbm: i32,
    /// Reported neighbours: physical cell id and level.
    neighbours: Vec<(u16, i32)>,
    at: At,
}

#[derive(Debug, Clone, Default)]
struct Level {
    sum_dbm: i64,
    min_dbm: i32,
    max_dbm: i32,
    n: u32,
}

#[derive(Debug, Clone)]
struct Route {
    ue_id: i32,
    x_m: f64,
    heard: At,
    bins: BTreeMap<i64, Level>,
}

/// A HANDOVER COMMAND waiting for the source's release.
#[derive(Debug, Clone)]
struct Pending {
    target_nci: u64,
    report: Option<A3Report>,
    at: At,
}

/// One gNB's route bins, A3 reports and handover boundaries.
#[derive(Debug, Clone)]
pub struct RouteStore {
    source_nci: u64,
    release_timeout_ms: u64,
    /// By the UE's RLS identifier, which a handover does not change, unlike the
    /// UE id: the target renumbers the UE once it is admitted.
    routes: BTreeMap<u64, Route>,
    reports: BTreeMap<i32, VecDeque<A3Report>>,
    pending: BTreeMap<i32, Pending>,
    boundaries: VecDeque<HandoverBoundary>,
    last_seq: u64,
    rejected: u64,
}

impl RouteStore {
    /// A store for the gNB whose cell is `source_nci`. A HANDOVER COMMAND waits
    /// `release_timeout_ms` for its release.
    pub fn new(source_nci: u64, release_timeout_ms: u64) -> Self {
        Self {
            source_nci,
            release_timeout_ms,
            routes: BTreeMap::new(),
            reports: BTreeMap::new(),
            pending: BTreeMap::new(),
            boundaries: VecDeque::new(),
            last_seq: 0,
            rejected: 0,
        }
    }

    /// A heartbeat of the UE known here as `ue_id`, heard with `rsrp_dbm` at
    /// `x_m`. Returns whether it was taken; an implausible one is counted in
    /// [`Self::rejected`].
    pub fn heartbeat(&mut self, sti: u64, ue_id: i32, x_m: f64, rsrp_dbm: i32, at: At) -> bool {
        let taken = self.take_heartbeat(sti, ue_id, x_m, rsrp_dbm, at);
        if !taken {
            self.rejected += 1;
        }
        taken
    }

    fn take_heartbeat(&mut self, sti: u64, ue_id: i32, x_m: f64, rsrp_dbm: i32, at: At) -> bool {
        // NaN fails the comparison too.
        let plausible = x_m.abs() <= MAX_ABS_X_M && RSRP_DBM.contains(&rsrp_dbm);
        if !plausible {
            return false;
        }
        let bin = (x_m / BIN_M).floor() as i64;
        if let Some(route) = self.routes.get(&sti) {
            let recent = age_ms(route.heard, at) <= POSITION_STALE_MS;
            if recent && (x_m - route.x_m).abs() > MAX_JUMP_M {
                return false;
            }
            if route.bins.len() >= MAX_BINS && !route.bins.contains_key(&bin) {
                return false;
            }
        } else if self.routes.len() >= MAX_ROUTES {
            let oldest = self.routes.iter().min_by_key(|(_, r)| r.heard.mono_ms);
            if let Some(sti) = oldest.map(|(sti, _)| *sti) {
                self.routes.remove(&sti);
            }
        }
        let route = self.routes.entry(sti).or_insert_with(|| Route {
            ue_id,
            x_m,
            heard: at,
            bins: BTreeMap::new(),
        });
        route.ue_id = ue_id;
        route.x_m = x_m;
        route.heard = at;
        let level = route.bins.entry(bin).or_insert(Level {
            sum_dbm: 0,
            min_dbm: rsrp_dbm,
            max_dbm: rsrp_dbm,
            n: 0,
        });
        level.sum_dbm += i64::from(rsrp_dbm);
        level.min_dbm = level.min_dbm.min(rsrp_dbm);
        level.max_dbm = level.max_dbm.max(rsrp_dbm);
        level.n += 1;
        true
    }

    /// An A3 report of `ue_id`: the serving cell's level and the neighbours', by
    /// physical cell id. It is stamped with where the UE last was. Returns the
    /// report as kept, or `None` for one with an impossible level.
    pub fn a3_report(
        &mut self,
        ue_id: i32,
        serving_dbm: i32,
        neighbours: &[(u16, i32)],
        at: At,
    ) -> Option<&A3Report> {
        let possible = RSRP_DBM.contains(&serving_dbm)
            && neighbours.iter().all(|(_, dbm)| RSRP_DBM.contains(dbm));
        if !possible {
            self.rejected += 1;
            return None;
        }
        if !self.reports.contains_key(&ue_id) && self.reports.len() >= MAX_REPORTING_UES {
            let oldest = self
                .reports
                .iter()
                .min_by_key(|(_, kept)| kept.back().map(|r| r.seq));
            if let Some(ue) = oldest.map(|(ue, _)| *ue) {
                self.reports.remove(&ue);
            }
        }
        self.last_seq += 1;
        let report = A3Report {
            seq: self.last_seq,
            x_m: self.position(ue_id, at),
            serving_dbm,
            neighbours: neighbours.to_vec(),
            at,
        };
        let kept = self.reports.entry(ue_id).or_default();
        if kept.len() >= MAX_A3_REPORTS {
            kept.pop_front();
        }
        kept.push_back(report);
        kept.back()
    }

    /// The core commanded `ue_id` to `target_nci`, whose physical cell id is
    /// `target_pci`. The A3 report the handover follows from is fixed here: the
    /// last one that named the target.
    ///
    /// A handover of the UE still waiting for its release gives way to this one,
    /// and [`NotDerived::Replaced`] is returned: a UE has one source context, so
    /// only one of them can end with its release.
    pub fn handover_command(
        &mut self,
        ue_id: i32,
        target_nci: u64,
        target_pci: u16,
        at: At,
    ) -> Option<NotDerived> {
        let report = self
            .reports
            .get(&ue_id)
            .into_iter()
            .flatten()
            .rev()
            .find(|r| r.neighbours.iter().any(|(pci, _)| *pci == target_pci))
            .filter(|r| age_ms(r.at, at) <= A3_MAX_AGE_MS)
            .map(|r| {
                let mut r = r.clone();
                r.neighbours.retain(|(pci, _)| *pci == target_pci);
                r
            });
        let new = Pending {
            target_nci,
            report,
            at,
        };
        self.pending
            .insert(ue_id, new)
            .map(|_| NotDerived::Replaced)
    }

    /// The handover of `ue_id` was cancelled. `None` when there was none.
    pub fn handover_cancelled(&mut self, ue_id: i32) -> Option<NotDerived> {
        self.pending.remove(&ue_id).map(|_| NotDerived::Cancelled)
    }

    /// The context of `ue_id` was released here. `successful_handover` is whether
    /// the AMF gave that cause, `rule_on` whether a boundary may be derived now.
    ///
    /// `None` for a release with no handover under way.
    pub fn released(
        &mut self,
        ue_id: i32,
        successful_handover: bool,
        rule_on: bool,
        at: At,
    ) -> Option<Result<HandoverBoundary, NotDerived>> {
        self.reports.remove(&ue_id);
        let pending = self.pending.remove(&ue_id)?;
        let derived = self.derive(ue_id, pending, successful_handover, rule_on, at);
        if let Ok(boundary) = &derived {
            if self.boundaries.len() >= MAX_BOUNDARIES {
                self.boundaries.pop_front();
            }
            self.boundaries.push_back(boundary.clone());
        }
        Some(derived)
    }

    fn derive(
        &self,
        ue_id: i32,
        pending: Pending,
        successful_handover: bool,
        rule_on: bool,
        at: At,
    ) -> Result<HandoverBoundary, NotDerived> {
        if !rule_on {
            return Err(NotDerived::RuleOff);
        }
        if !successful_handover {
            return Err(NotDerived::OtherCause);
        }
        if self.timed_out(&pending, at) {
            return Err(NotDerived::NoRelease);
        }
        let report = pending.report.ok_or(NotDerived::NoA3Report)?;
        let (_, neighbour_dbm) = *report.neighbours.first().ok_or(NotDerived::NoA3Report)?;
        Ok(HandoverBoundary {
            ue_id,
            x_m: report.x_m.ok_or(NotDerived::StalePosition)?,
            source_nci: self.source_nci,
            target_nci: pending.target_nci,
            serving_dbm: report.serving_dbm,
            neighbour_dbm,
            a3_seq: report.seq,
            observed_at_ms: at.wall_ms,
        })
    }

    /// The UEs whose HANDOVER COMMAND has waited too long for a release
    /// ([`NotDerived::NoRelease`]). Each is returned once.
    pub fn expire(&mut self, at: At) -> Vec<i32> {
        let late: Vec<i32> = self
            .pending
            .iter()
            .filter(|(_, p)| self.timed_out(p, at))
            .map(|(ue, _)| *ue)
            .collect();
        for ue in &late {
            self.pending.remove(ue);
        }
        late
    }

    fn timed_out(&self, pending: &Pending, at: At) -> bool {
        age_ms(pending.at, at) > self.release_timeout_ms
    }

    /// Where `ue_id` is at `at`, if a recent heartbeat said so.
    fn position(&self, ue_id: i32, at: At) -> Option<f64> {
        self.routes
            .values()
            .filter(|r| r.ue_id == ue_id && age_ms(r.heard, at) <= POSITION_STALE_MS)
            .max_by_key(|r| r.heard.mono_ms)
            .map(|r| r.x_m)
    }

    /// The bins of the UE with the RLS identifier `sti`, along x.
    pub fn bins(&self, sti: u64) -> Vec<RouteBin> {
        self.routes
            .get(&sti)
            .into_iter()
            .flat_map(|r| &r.bins)
            .map(|(bin, level)| RouteBin {
                x_m: *bin as f64 * BIN_M,
                mean_dbm: level.sum_dbm as f64 / f64::from(level.n),
                min_dbm: level.min_dbm,
                max_dbm: level.max_dbm,
                n: level.n,
            })
            .collect()
    }

    /// The UEs with bins: RLS identifier and current UE id.
    pub fn routes(&self) -> impl Iterator<Item = (u64, i32)> + '_ {
        self.routes.iter().map(|(sti, r)| (*sti, r.ue_id))
    }

    /// The boundaries derived so far, oldest first.
    pub fn boundaries(&self) -> impl Iterator<Item = &HandoverBoundary> {
        self.boundaries.iter()
    }

    /// Handovers waiting for the UE's release.
    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    /// Heartbeats and reports not taken.
    pub fn rejected(&self) -> u64 {
        self.rejected
    }
}

fn age_ms(then: At, now: At) -> u64 {
    now.mono_ms.saturating_sub(then.mono_ms)
}

#[cfg(test)]
mod tests;
