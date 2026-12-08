//! What each cell last broadcast, so its system information is logged when it
//! is first seen or changes, not on every broadcast (#602).
//!
//! A cell sends its MIB about every 80 ms and SIB1/SIB2 about every 160 ms.
//! Logging each at INFO gave about 760 lines a minute in steady state, and
//! about 4,900 at the k8s debug filter, so the container log rotated the
//! registration history away within minutes. The content a procedure log needs
//! (the cell's PLMN, TAC and NCI, its reselection parameters, its barring) is
//! still logged at INFO, the first time the cell is seen and whenever it
//! changes. The repeats go to TRACE.

use std::collections::HashMap;

use crate::rrc::cell_selection::Plmn;

/// The last broadcast content of each cell, per kind.
#[derive(Debug, Default)]
pub struct BroadcastLog {
    cells: HashMap<i32, CellBroadcast>,
}

#[derive(Debug, Default)]
struct CellBroadcast {
    mib: Option<(bool, bool)>,
    sib1: Option<(Plmn, Option<u32>, u64)>,
    sib1_timers: Option<[u32; 7]>,
    sib2: Option<(i32, u8, u8)>,
    sib3: Option<Vec<(u16, i32)>>,
}

/// Records `value` in `slot`. True when the slot was empty or held something
/// else: the value is worth logging.
fn changed<T: PartialEq>(slot: &mut Option<T>, value: T) -> bool {
    if slot.as_ref() == Some(&value) {
        return false;
    }
    *slot = Some(value);
    true
}

impl BroadcastLog {
    /// A MIB from `cell_id` with these `cellBarred` and `intraFreqReselection`
    /// values. True when they are new for the cell or changed.
    pub fn mib(&mut self, cell_id: i32, barred: bool, intra_freq_reselection: bool) -> bool {
        changed(
            &mut self.cell(cell_id).mib,
            (barred, intra_freq_reselection),
        )
    }

    /// A SIB1 from `cell_id` naming this PLMN, TAC and NR Cell Identity. True
    /// when they are new for the cell or changed.
    pub fn sib1(&mut self, cell_id: i32, plmn: Plmn, tac: Option<u32>, nci: u64) -> bool {
        changed(&mut self.cell(cell_id).sib1, (plmn, tac, nci))
    }

    /// The `ue-TimersAndConstants` of a SIB1 from `cell_id` (t300, t301, t310,
    /// n310, t311, n311, t319). True when they are new for the cell or changed.
    pub fn sib1_timers(&mut self, cell_id: i32, timers: [u32; 7]) -> bool {
        changed(&mut self.cell(cell_id).sib1_timers, timers)
    }

    /// The reselection parameters of a SIB2 from `cell_id` (q-Hyst,
    /// t-ReselectionNR, cellReselectionPriority). True when they are new for the
    /// cell or changed.
    pub fn sib2(
        &mut self,
        cell_id: i32,
        q_hyst_db: i32,
        t_reselection_s: u8,
        priority: u8,
    ) -> bool {
        changed(
            &mut self.cell(cell_id).sib2,
            (q_hyst_db, t_reselection_s, priority),
        )
    }

    /// The intra-frequency neighbour offsets of a SIB3 from `cell_id`. True when
    /// they are new for the cell or changed.
    pub fn sib3(&mut self, cell_id: i32, offsets: &[(u16, i32)]) -> bool {
        let slot = &mut self.cell(cell_id).sib3;
        if slot.as_deref() == Some(offsets) {
            return false;
        }
        *slot = Some(offsets.to_vec());
        true
    }

    /// The UE no longer hears `cell_id`: when it does again, its broadcast is
    /// logged as new.
    pub fn forget(&mut self, cell_id: i32) {
        self.cells.remove(&cell_id);
    }

    fn cell(&mut self, cell_id: i32) -> &mut CellBroadcast {
        self.cells.entry(cell_id).or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plmn(mnc: u16) -> Plmn {
        Plmn {
            mcc: 999,
            mnc,
            long_mnc: false,
        }
    }

    /// #602: the first SIB1 of a cell is logged, the same content again is not,
    /// and a change of PLMN, TAC or NCI is.
    #[test]
    fn a_sib1_is_logged_when_first_seen_or_changed_602() {
        let mut log = BroadcastLog::default();
        assert!(log.sib1(1, plmn(70), Some(1), 0x10), "first sight");
        for _ in 0..10 {
            assert!(!log.sib1(1, plmn(70), Some(1), 0x10), "a repeat");
        }
        assert!(log.sib1(1, plmn(70), Some(2), 0x10), "a new TAC");
        assert!(!log.sib1(1, plmn(70), Some(2), 0x10));
        assert!(log.sib1(1, plmn(71), Some(2), 0x10), "a new PLMN");
        assert!(log.sib1(1, plmn(71), Some(2), 0x11), "a new NCI");
        assert!(log.sib1(1, plmn(71), None, 0x11), "the TAC withdrawn");
    }

    /// #602: each cell has its own record, and each kind of broadcast its own.
    #[test]
    fn cells_and_kinds_are_tracked_apart_602() {
        let mut log = BroadcastLog::default();
        assert!(log.sib1(1, plmn(70), Some(1), 0x10));
        assert!(log.sib1(2, plmn(70), Some(1), 0x20), "another cell");
        assert!(!log.sib1(1, plmn(70), Some(1), 0x10));
        assert!(log.sib2(1, 4, 1, 7), "SIB2 is not SIB1");
        assert!(!log.sib2(1, 4, 1, 7));
        assert!(log.sib2(1, 2, 1, 7), "a new q-Hyst");
        assert!(log.mib(1, false, true));
        assert!(!log.mib(1, false, true));
        assert!(log.mib(1, true, true), "the cell barred");
        assert!(log.mib(1, false, true), "and unbarred");
        assert!(log.sib1_timers(1, [1000, 1000, 1000, 1, 3000, 1, 1000]));
        assert!(!log.sib1_timers(1, [1000, 1000, 1000, 1, 3000, 1, 1000]));
        assert!(
            log.sib1_timers(1, [2000, 1000, 1000, 1, 3000, 1, 1000]),
            "a new t300"
        );
        assert!(log.sib3(1, &[(2, -2)]));
        assert!(!log.sib3(1, &[(2, -2)]));
        assert!(log.sib3(1, &[]), "the neighbour withdrawn");
    }

    /// #602: a cell the UE lost and hears again (a gNB restart) is logged as new.
    #[test]
    fn a_cell_heard_again_after_its_loss_is_logged_as_new_602() {
        let mut log = BroadcastLog::default();
        assert!(log.sib1(1, plmn(70), Some(1), 0x10));
        assert!(log.mib(1, false, true));
        log.forget(1);
        assert!(log.sib1(1, plmn(70), Some(1), 0x10), "SIB1 after the loss");
        assert!(log.mib(1, false, true), "MIB after the loss");
    }
}
