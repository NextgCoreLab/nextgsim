//! Unified access control (TS 38.331 §5.3.14): the access barring check with the barring that a
//! cell broadcasts in SIB1, and timer T390 of each access category.
//!
//! T302, which an RRCReject or RRCRelease starts, bars the categories except '0' and '2'
//! together. It stays with the RRC task, which gives the check whether it runs.

use std::collections::{BTreeMap, HashMap};
use std::time::Duration;

use nextgsim_rrc::procedures::access_barring::{UacBarringInfo, UacBarringInfoSet};
use tokio::time::Instant;

use crate::rrc::state::RrcState;
use crate::tasks::{AccessCategories, AccessCategory, AccessIdentities};

/// What SIB1 of one cell bars, and which of its PLMNs the UE selected.
#[derive(Debug)]
struct CellBarring {
    info: UacBarringInfo,
    plmn_identity_index: Option<u8>,
}

/// The access barring state of the UE.
#[derive(Debug, Default)]
pub struct AccessControl {
    /// The access barring of each cell whose SIB1 has one
    cells: HashMap<i32, CellBarring>,
    /// T390 of each barred access category
    t390: BTreeMap<AccessCategory, Instant>,
    /// The cell and state in which T390 runs: it stops when the UE leaves them
    barred_in: Option<(i32, RrcState)>,
}

/// The access barring check of TS 38.331 §5.3.14.5, with `rand` uniform in 0 to below 1.
fn passes(set: &UacBarringInfoSet, identities: AccessIdentities, rand: f64) -> bool {
    use nextgsim_rrc::procedures::access_barring::UAC_ACCESS_IDENTITIES;
    let exempt = UAC_ACCESS_IDENTITIES
        .iter()
        .any(|id| identities.contains(*id) && !set.checked_identities.contains(id));
    exempt || rand < f64::from(set.factor_percent) / 100.0
}

/// The value of T390 (TS 38.331 §5.3.14.5): (0.7 + 0.6 * rand) * `uac-BarringTime`.
fn t390_value(set: &UacBarringInfoSet, rand: f64) -> Duration {
    Duration::from_secs_f64((0.7 + 0.6 * rand) * f64::from(set.time_s))
}

impl AccessControl {
    /// Takes over the access barring of a received SIB1. A running T390 goes on.
    pub fn set_cell_barring(
        &mut self,
        cell_id: i32,
        info: Option<UacBarringInfo>,
        plmn_identity_index: Option<u8>,
    ) {
        match info {
            Some(info) => {
                self.cells.insert(
                    cell_id,
                    CellBarring {
                        info,
                        plmn_identity_index,
                    },
                );
            }
            None => {
                self.cells.remove(&cell_id);
            }
        }
    }

    /// Forgets the cells, whose ids are given again.
    pub fn forget_cells(&mut self) {
        self.cells.clear();
    }

    /// TS 38.331 §5.3.14.2 for an access attempt from `state` in cell `cell_id`: `None` when it
    /// is allowed, else the access categories for which the upper layers are told that access
    /// is barred. A check that bars the attempt starts T390 of its category.
    pub fn check(
        &mut self,
        category: AccessCategory,
        identities: AccessIdentities,
        cell_id: Option<i32>,
        state: RrcState,
        t302_running: bool,
        mut rand: impl FnMut() -> f64,
    ) -> Option<AccessCategories> {
        let now = Instant::now();
        let t390_running = self.t390.get(&category).is_some_and(|end| now < *end);
        if t302_running {
            // §5.3.14.2: with T390 of category '2' running, that one is barred too.
            let barred = if self.t390.contains_key(&AccessCategory::EMERGENCY) {
                AccessCategories::ALL_BUT_MT
            } else {
                AccessCategories::BARRED_BY_T302
            };
            return (t390_running || category.barred_by_t302()).then_some(barred);
        }
        if t390_running {
            return Some(AccessCategories::only(category));
        }
        if category == AccessCategory::MT_ACCESS {
            return None;
        }
        let cell_id = cell_id?;
        let cell = self.cells.get(&cell_id)?;
        let set = cell
            .info
            .barring_for(cell.plmn_identity_index, category.0)?;
        if passes(set, identities, rand()) {
            return None;
        }
        let t390 = t390_value(set, rand());
        tracing::info!(
            "{category} barred by SIB1 of cell {cell_id} ({} % allowed): T390 started ({} ms)",
            set.factor_percent,
            t390.as_millis()
        );
        self.t390.insert(category, now + t390);
        self.barred_in = Some((cell_id, state));
        Some(AccessCategories::only(category))
    }

    /// The access categories whose T390 runs.
    pub fn t390_running(&self) -> AccessCategories {
        self.t390
            .keys()
            .fold(AccessCategories::NONE, |all, category| {
                all.union(AccessCategories::only(*category))
            })
    }

    /// When the next T390 expires.
    pub fn next_expiry(&self) -> Option<Instant> {
        self.t390.values().min().copied()
    }

    /// Ends each T390 that has expired and returns its access category.
    pub fn take_expired(&mut self) -> AccessCategories {
        let before = self.t390_running();
        let now = Instant::now();
        self.t390.retain(|_, end| now < *end);
        before.minus(self.t390_running())
    }

    /// Stops T390 for all access categories, and returns those it ran for.
    pub fn stop_t390(&mut self) -> AccessCategories {
        let stopped = self.t390_running();
        self.t390.clear();
        self.barred_in = None;
        stopped
    }

    /// Lets each running T390 end now.
    #[cfg(test)]
    pub fn expire_t390(&mut self) {
        let now = Instant::now();
        self.t390.values_mut().for_each(|end| *end = now);
    }

    /// Whether T390 runs, but the UE has left the cell or the state in which it started: on a
    /// cell (re)selection (TS 38.331 §5.3.3.6, §5.3.13.6), in RRC_CONNECTED (§5.3.3.4,
    /// §5.3.13.4) and on going to RRC_IDLE (§5.3.11) it stops. Without a serving cell the UE
    /// has not selected another one yet.
    pub fn has_moved(&self, cell_id: Option<i32>, state: RrcState) -> bool {
        !self.t390.is_empty()
            && self.barred_in.is_some_and(|(barred_cell, barred_state)| {
                state != barred_state || cell_id.is_some_and(|cell_id| cell_id != barred_cell)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nextgsim_rrc::procedures::access_barring::{UacCategoryBarring, UacPlmnBarring};

    const CELL: i32 = 1;

    fn set(factor_percent: u8, time_s: u16, checked_identities: &[u8]) -> UacBarringInfoSet {
        UacBarringInfoSet {
            factor_percent,
            time_s,
            checked_identities: checked_identities.to_vec(),
        }
    }

    /// Category 2 and 7 use set 1 (nobody passes), category 3 set 2 (half of them).
    fn info() -> UacBarringInfo {
        let entry = |access_category, info_set_index| UacCategoryBarring {
            access_category,
            info_set_index,
        };
        UacBarringInfo {
            info_sets: vec![set(0, 16, &[2]), set(50, 4, &[])],
            common: vec![entry(2, 1), entry(3, 2), entry(7, 1)],
            per_plmn: vec![UacPlmnBarring {
                plmn_identity_index: 2,
                categories: vec![],
            }],
        }
    }

    fn control() -> AccessControl {
        let mut control = AccessControl::default();
        control.set_cell_barring(CELL, Some(info()), Some(1));
        control
    }

    fn check(
        control: &mut AccessControl,
        category: u8,
        identities: &[u8],
        t302_running: bool,
        rand: f64,
    ) -> Option<AccessCategories> {
        control.check(
            AccessCategory(category),
            identities.iter().copied().collect(),
            Some(CELL),
            RrcState::Idle,
            t302_running,
            || rand,
        )
    }

    fn only(category: u8) -> Option<AccessCategories> {
        Some(AccessCategories::only(AccessCategory(category)))
    }

    #[test]
    fn the_factor_decides_and_a_barred_attempt_starts_t390() {
        let mut control = control();
        assert_eq!(check(&mut control, 3, &[], false, 0.49), None);
        assert!(control.next_expiry().is_none(), "allowed: no T390");
        assert_eq!(check(&mut control, 3, &[], false, 0.5), only(3));
        assert!(control.next_expiry().is_some());
        assert_eq!(
            check(&mut control, 3, &[], false, 0.0),
            only(3),
            "barred while T390 runs, without another draw"
        );
        assert_eq!(
            check(&mut control, 7, &[], false, 0.0),
            only(7),
            "factor 0 bars every attempt"
        );
        assert_eq!(control.t390_running(), {
            only(3).unwrap().union(only(7).unwrap())
        });
    }

    #[test]
    fn category_0_is_never_checked_and_category_2_only_with_an_entry() {
        let mut control = control();
        assert_eq!(check(&mut control, 0, &[], false, 0.99), None);
        assert_eq!(check(&mut control, 0, &[], true, 0.99), None, "T302");
        assert_eq!(check(&mut control, 2, &[], true, 0.99), None, "T302");
        assert_eq!(check(&mut control, 2, &[], false, 0.99), only(2));
        assert_eq!(check(&mut control, 8, &[], false, 0.99), None, "no entry");
    }

    /// TS 38.331 §5.3.14.5: an access identity whose bit is zero is allowed whatever the
    /// factor; one whose bit is one takes the check, and so does access identity 0.
    #[test]
    fn an_access_identity_whose_bit_is_zero_is_allowed() {
        assert_eq!(check(&mut control(), 7, &[1], false, 0.99), None);
        assert_eq!(check(&mut control(), 7, &[2], false, 0.99), only(7));
        assert_eq!(check(&mut control(), 7, &[2, 15], false, 0.99), None);
        assert_eq!(check(&mut control(), 7, &[], false, 0.99), only(7));
        // An identity that has no bit does not help
        assert_eq!(check(&mut control(), 7, &[3], false, 0.99), only(7));
    }

    /// §5.3.14.2: what the upper layers are told while T302 runs.
    #[test]
    fn t302_bars_all_but_0_and_2_and_t390_of_category_2_adds_it() {
        let mut control = control();
        assert_eq!(
            check(&mut control, 8, &[1], true, 0.0),
            Some(AccessCategories::BARRED_BY_T302),
            "T302 asks for no access identity"
        );
        assert_eq!(check(&mut control, 2, &[], false, 0.5), only(2));
        for category in [2, 8] {
            assert_eq!(
                check(&mut control, category, &[], true, 0.0),
                Some(AccessCategories::ALL_BUT_MT)
            );
        }
        assert_eq!(check(&mut control, 0, &[], true, 0.0), None);
    }

    #[test]
    fn t390_is_between_0_7_and_1_3_times_the_barring_time() {
        let set = set(0, 512, &[]);
        assert_eq!(t390_value(&set, 0.0), Duration::from_secs_f64(0.7 * 512.0));
        assert_eq!(t390_value(&set, 0.5).as_secs(), 512);
        assert!(t390_value(&set, 1.0 - f64::EPSILON) < Duration::from_secs_f64(1.3 * 512.0 + 0.1));
    }

    #[test]
    fn nothing_is_barred_without_information_for_the_cell_or_the_plmn() {
        let mut silent = control();
        silent.set_cell_barring(CELL, Some(info()), Some(2));
        assert_eq!(check(&mut silent, 7, &[], false, 0.99), None, "PLMN entry");

        let mut gone = control();
        gone.set_cell_barring(CELL, None, Some(1));
        assert_eq!(check(&mut gone, 7, &[], false, 0.99), None, "SIB1 changed");

        let mut forgotten = control();
        forgotten.forget_cells();
        assert_eq!(check(&mut forgotten, 7, &[], false, 0.99), None);
    }

    #[test]
    fn t390_ends_for_each_category_alone_and_stops_for_all() {
        let mut control = control();
        check(&mut control, 3, &[], false, 0.9);
        check(&mut control, 7, &[], false, 0.9);
        assert!(control.take_expired().is_empty(), "both run");
        control.t390.insert(AccessCategory(3), Instant::now());
        assert_eq!(Some(control.take_expired()), only(3));
        assert_eq!(Some(control.stop_t390()), only(7));
        assert!(control.next_expiry().is_none());
        assert!(control.stop_t390().is_empty());
    }

    #[test]
    fn t390_belongs_to_the_cell_and_the_state_it_started_in() {
        let mut control = control();
        assert!(
            !control.has_moved(Some(2), RrcState::Connected),
            "none runs"
        );
        check(&mut control, 7, &[], false, 0.9);
        assert!(!control.has_moved(Some(CELL), RrcState::Idle));
        assert!(!control.has_moved(None, RrcState::Idle), "no cell yet");
        assert!(control.has_moved(Some(2), RrcState::Idle), "reselection");
        assert!(control.has_moved(Some(CELL), RrcState::Connected));
    }
}
