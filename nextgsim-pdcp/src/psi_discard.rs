//! PSI-based SDU discard and PDU Set based discard (TS 38.323 Rel-18, §5.2.1 and
//! §5.3; issue #478, PR 1).
//!
//! Two Rel-18 additions to the transmit side of a DRB's PDCP entity, both
//! configured by `PDCP-Config` (TS 38.331 §6.3.2) and both off until configured:
//!
//! - **`discardTimerForLowImportance`** (§5.2.1). At reception of an SDU from upper
//!   layers the entity starts this shorter timer instead of `discardTimer` when the
//!   timer is configured, PSI-based SDU discard is *activated*, and the SDU belongs to
//!   a low-importance PDU Set. Activation is the MAC's to indicate (TS 38.321
//!   §5.18.34, the PSI-Based SDU Discard Activation/Deactivation MAC CE); this entity
//!   only holds the state, through [`crate::Pdcp::set_psi_discard_active`].
//! - **`pdu-SetDiscard`** (§5.3). When either timer expires for an SDU of a PDU Set,
//!   every SDU of that set is discarded, and (NOTE 1) so is every SDU of the set
//!   received from upper layers afterwards.
//!
//! "Identification of PSI of a PDU Set and determination of low importance PDU Set
//! are left up to UE implementation" (§5.2.1 NOTE 0), so the caller tags each SDU
//! with a [`PduSetTag`]; an untagged SDU behaves exactly as before.
//!
//! # Readings where the specification is silent
//!
//! - **A set's importance is that of its first SDU.** TS 38.323 does not define a
//!   PDU Set whose SDUs disagree on importance. A later SDU with the other flag takes
//!   the set's importance and is counted in
//!   [`PsiDiscardCounters::importance_conflict`].
//! - **Activation changes nothing already armed.** §5.2.1 chooses the timer "at
//!   reception of a PDCP SDU", so (de)activation applies to SDUs received after it.
//! - **The table of PDU Sets is bounded and ages out.** The entity remembers at most
//!   [`PDU_SET_TABLE_CAPACITY`] sets, each for `discardTimer` after its last SDU, or
//!   after its discard for a discarded set. A set identifier that wraps and is used
//!   again later then starts a new set rather than being discarded as a NOTE 1
//!   follower of an old one. With `discardTimer` infinite (not configured) entries
//!   leave only by eviction, oldest first, counted in
//!   [`PsiDiscardCounters::set_table_evictions`].
//! - **A NOTE 1 follower is discarded before it is given a COUNT.** §5.3 NOTE 2 says
//!   a discard after COUNT association leaves an SN gap the receiver waits on, and
//!   leaves minimising it to the UE. Discarding the follower at reception, before
//!   `TX_NEXT` is associated with it, leaves no gap at all.
//! - **"The discard is indicated to lower layers" is a no-op here.** §5.3 asks for
//!   that indication when the discarded SDU's PDU was already submitted to RLC. The
//!   UE and the gNB in this simulator hand a PDU to RLC and drain RLC in the same
//!   call, so a PDU that left PDCP has been sent, and there is nothing below to
//!   withdraw. Discard here acts only on SDUs still held by this entity.

use std::collections::BTreeMap;

/// The values `discardTimerForLowImportance-r18` can take, in milliseconds, in the
/// order of the TS 38.331 enumeration `ENUMERATED {ms0, ms2, ms4, ms6, ms8, ms10,
/// ms12, ms14, ms18, ms22, ms26, ms30, ms40, ms50, ms75, ms100}`.
pub const DISCARD_TIMER_FOR_LOW_IMPORTANCE_MS: [u64; 16] =
    [0, 2, 4, 6, 8, 10, 12, 14, 18, 22, 26, 30, 40, 50, 75, 100];

/// How many PDU Sets the entity remembers at once (their importance, and whether
/// they were discarded). Bounded so a stream of set identifiers cannot grow the
/// entity without limit.
pub const PDU_SET_TABLE_CAPACITY: usize = 64;

/// The Rel-18 PSI discard part of a DRB's `PDCP-Config` (TS 38.331 §6.3.2).
///
/// The default is neither field configured, which is the entity's behaviour before
/// Rel-18: one `discardTimer` per SDU and per-SDU discard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PsiDiscardConfig {
    /// `discardTimerForLowImportance-r18` in milliseconds. Its presence "indicates
    /// that PSI-based SDU discard is configured for a DRB" (TS 38.331). One of
    /// [`DISCARD_TIMER_FOR_LOW_IMPORTANCE_MS`], and shorter than `discardTimer`.
    pub discard_timer_for_low_importance_ms: Option<u64>,
    /// `pdu-SetDiscard-r18`: on a timer expiry, discard the SDU's whole PDU Set
    /// (TS 38.323 §5.3).
    pub pdu_set_discard: bool,
}

/// Why a [`PsiDiscardConfig`] was refused. Refused, never adjusted: a timer rounded
/// to a neighbouring value is a configuration the network did not send.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PsiDiscardConfigError {
    /// The value is not one TS 38.331 `DiscardTimerForLowImportance-r18` can carry.
    #[error(
        "discardTimerForLowImportance {low_ms} ms is not one of the TS 38.331 values \
         (ms0..ms100: 0, 2, 4, 6, 8, 10, 12, 14, 18, 22, 26, 30, 40, 50, 75, 100)"
    )]
    NotEnumerated {
        /// The refused value.
        low_ms: u64,
    },
    /// TS 38.331: the timer "is always configured shorter than discardTimer".
    #[error(
        "discardTimerForLowImportance {low_ms} ms is not shorter than discardTimer \
         {discard_timer_ms} ms (TS 38.331 PDCP-Config)"
    )]
    NotShorterThanDiscardTimer {
        /// The refused value.
        low_ms: u64,
        /// The entity's `discardTimer`.
        discard_timer_ms: u64,
    },
}

impl PsiDiscardConfig {
    /// Check the configuration against an entity whose `discardTimer` is
    /// `discard_timer_ms` (`None`: not configured, that is, infinite).
    pub fn validate(&self, discard_timer_ms: Option<u64>) -> Result<(), PsiDiscardConfigError> {
        let Some(low_ms) = self.discard_timer_for_low_importance_ms else {
            return Ok(());
        };
        if !DISCARD_TIMER_FOR_LOW_IMPORTANCE_MS.contains(&low_ms) {
            return Err(PsiDiscardConfigError::NotEnumerated { low_ms });
        }
        match discard_timer_ms {
            Some(discard_timer_ms) if low_ms >= discard_timer_ms => {
                Err(PsiDiscardConfigError::NotShorterThanDiscardTimer {
                    low_ms,
                    discard_timer_ms,
                })
            }
            _ => Ok(()),
        }
    }
}

/// Why a pending-SDU cap was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PendingCapError {
    /// A cap of zero would discard every SDU at reception.
    #[error("a pending-SDU cap of 0 would discard every SDU")]
    Zero,
    /// Above `Window_Size - 1`: holding that many SNs of contiguous SDUs that may
    /// all be discarded risks HFN desynchronisation (TS 38.323 §5.2.1 NOTE 1).
    #[error(
        "a pending-SDU cap of {cap} exceeds Window_Size - 1 = {max} for this SN size \
         (TS 38.323 §5.2.1 NOTE 1)"
    )]
    AboveHalfTheSnSpace {
        /// The refused cap.
        cap: usize,
        /// The largest cap accepted.
        max: usize,
    },
}

/// The PDU Set an SDU belongs to, as upper layers identified it (TS 38.323 §5.2.1
/// NOTE 0: identification is left to the UE implementation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PduSetTag {
    /// The PDU Set's identifier. It may wrap; see the module documentation.
    pub set_id: u32,
    /// Whether upper layers flagged the set as low importance.
    pub low_importance: bool,
}

/// What the PSI and PDU Set discard did, so a caller can report it rather than
/// infer it from missing payload. All zero on an entity that is never given a
/// [`PduSetTag`] and never given a pending cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PsiDiscardCounters {
    /// Tagged SDUs received from upper layers whose set is low importance.
    pub submitted_low: u64,
    /// Tagged SDUs received from upper layers whose set is high importance.
    pub submitted_high: u64,
    /// Tagged SDUs of low-importance sets discarded by §5.3, NOTE 1 followers
    /// included.
    pub discarded_low: u64,
    /// Tagged SDUs of high-importance sets discarded by §5.3, NOTE 1 followers
    /// included.
    pub discarded_high: u64,
    /// PDU Sets discarded whole under `pdu-SetDiscard`.
    pub discarded_sets: u64,
    /// SDUs discarded at reception because their set had already been discarded
    /// (§5.3 NOTE 1). Also counted in `discarded_low` or `discarded_high`.
    pub followers: u64,
    /// SDUs whose importance flag disagreed with their set's first SDU.
    pub importance_conflict: u64,
    /// SDUs discarded, oldest first, because the pending cap was reached. Never a
    /// PSI or PDU Set discard, and never counted as one.
    pub overflow: u64,
    /// PDU Sets dropped from the full table to make room for a new one.
    pub set_table_evictions: u64,
}

/// The PDU Set a pending SDU belongs to, with the importance the set resolved to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PendingSet {
    pub(crate) set_id: u32,
    pub(crate) low_importance: bool,
}

#[derive(Debug, Clone, Copy)]
struct SetEntry {
    low_importance: bool,
    /// The last SDU's reception, or the discard for a discarded set.
    since_ms: u64,
    discarded: bool,
}

/// What the table knows about the set of an SDU being received.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResolvedSet {
    pub(crate) low_importance: bool,
    pub(crate) conflict: bool,
    pub(crate) discarded: bool,
}

/// The PDU Sets the entity remembers: each one's importance (its first SDU's) and
/// whether it was discarded. Bounded by [`PDU_SET_TABLE_CAPACITY`].
#[derive(Debug, Default)]
pub(crate) struct PduSetTable {
    entries: BTreeMap<u32, SetEntry>,
}

impl PduSetTable {
    /// Forget every set whose entry is `age_ms` old. `None` (infinite
    /// `discardTimer`) ages nothing out.
    pub(crate) fn age_out(&mut self, now_ms: u64, age_ms: Option<u64>) {
        let Some(age_ms) = age_ms else {
            return;
        };
        self.entries
            .retain(|_, entry| now_ms.saturating_sub(entry.since_ms) < age_ms);
    }

    /// The set an SDU flagged `low_importance` belongs to, recording it if new.
    /// Returns whether the table had to evict a set to make room.
    pub(crate) fn resolve(
        &mut self,
        set_id: u32,
        low_importance: bool,
        now_ms: u64,
    ) -> (ResolvedSet, bool) {
        if let Some(entry) = self.entries.get_mut(&set_id) {
            // A discarded set ages from its discard, so a follower does not keep
            // it alive; a live set ages from its last SDU.
            if !entry.discarded {
                entry.since_ms = now_ms;
            }
            let resolved = ResolvedSet {
                low_importance: entry.low_importance,
                conflict: entry.low_importance != low_importance,
                discarded: entry.discarded,
            };
            return (resolved, false);
        }
        let evicted = self.make_room();
        self.entries.insert(
            set_id,
            SetEntry {
                low_importance,
                since_ms: now_ms,
                discarded: false,
            },
        );
        let resolved = ResolvedSet {
            low_importance,
            conflict: false,
            discarded: false,
        };
        (resolved, evicted)
    }

    /// Record that the set was discarded at `now_ms` (§5.3), so its later SDUs are
    /// discarded at reception (NOTE 1). Returns whether a set had to be evicted.
    pub(crate) fn mark_discarded(&mut self, set: PendingSet, now_ms: u64) -> bool {
        let evicted = if self.entries.contains_key(&set.set_id) {
            false
        } else {
            self.make_room()
        };
        let entry = self.entries.entry(set.set_id).or_insert(SetEntry {
            low_importance: set.low_importance,
            since_ms: now_ms,
            discarded: true,
        });
        entry.discarded = true;
        entry.since_ms = now_ms;
        evicted
    }

    /// Forget every discard, keeping the importance of the sets: `pdu-SetDiscard`
    /// was released, so no SDU is a NOTE 1 follower any more.
    pub(crate) fn forget_discards(&mut self) {
        self.entries.retain(|_, entry| !entry.discarded);
    }

    /// How many sets are remembered.
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Evict the oldest set if the table is full. Returns whether it evicted.
    fn make_room(&mut self) -> bool {
        if self.entries.len() < PDU_SET_TABLE_CAPACITY {
            return false;
        }
        let oldest = self
            .entries
            .iter()
            .min_by_key(|(id, entry)| (entry.since_ms, **id))
            .map(|(id, _)| *id);
        if let Some(id) = oldest {
            self.entries.remove(&id);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Pdcp, PdcpConfig, PdcpSnSize};

    /// `discardTimer` 100 ms; the low-importance timer 10 ms with `pdu-SetDiscard`.
    fn psi_entity() -> Pdcp {
        let mut pdcp = Pdcp::new(PdcpConfig {
            sn_size: PdcpSnSize::Sn12,
            discard_timer_ms: Some(100),
            t_reordering_ms: Some(50),
            sn_gap_report: false,
        });
        pdcp.configure_psi_discard(PsiDiscardConfig {
            discard_timer_for_low_importance_ms: Some(10),
            pdu_set_discard: true,
        })
        .expect("a valid configuration");
        pdcp
    }

    fn low(set_id: u32) -> Option<PduSetTag> {
        Some(PduSetTag {
            set_id,
            low_importance: true,
        })
    }

    fn high(set_id: u32) -> Option<PduSetTag> {
        Some(PduSetTag {
            set_id,
            low_importance: false,
        })
    }

    /// The COUNTs (12-bit SN, so SN == COUNT here) of the PDUs drained.
    fn drained_counts(pdus: &[Vec<u8>]) -> Vec<u32> {
        pdus.iter()
            .map(|p| (u32::from(p[0] & 0x0F) << 8) | u32::from(p[1]))
            .collect()
    }

    // ---- §5.2.1: which timer is started at reception ----

    #[test]
    fn a_low_importance_sdu_uses_the_low_timer_only_when_activated() {
        let mut pdcp = psi_entity();
        // Not activated: discardTimer (100 ms), so still pending at 99.
        pdcp.submit_sdu_in_set(&[1], 0, low(1));
        assert!(pdcp.discard_expired(99).is_empty());
        assert_eq!(pdcp.discard_expired(100), vec![0]);

        assert!(pdcp.set_psi_discard_active(true));
        pdcp.submit_sdu_in_set(&[2], 1_000, low(2));
        assert!(pdcp.discard_expired(1_009).is_empty());
        assert_eq!(pdcp.discard_expired(1_010), vec![1], "low timer is 10 ms");
    }

    #[test]
    fn a_high_importance_sdu_uses_the_discard_timer_while_activated() {
        let mut pdcp = psi_entity();
        assert!(pdcp.set_psi_discard_active(true));
        pdcp.submit_sdu_in_set(&[1], 0, high(1));
        assert!(pdcp.discard_expired(99).is_empty());
        assert_eq!(pdcp.discard_expired(100), vec![0]);
        let c = pdcp.psi_discard_counters();
        assert_eq!((c.discarded_high, c.discarded_low), (1, 0));
    }

    #[test]
    fn without_a_low_timer_activation_is_refused_and_the_low_timer_never_starts() {
        let mut pdcp = Pdcp::new(PdcpConfig {
            discard_timer_ms: Some(100),
            ..PdcpConfig::default()
        });
        pdcp.configure_psi_discard(PsiDiscardConfig {
            discard_timer_for_low_importance_ms: None,
            pdu_set_discard: true,
        })
        .expect("valid");
        assert!(
            !pdcp.set_psi_discard_active(true),
            "the MAC indicates activation only for a DRB with the low timer (TS 38.321 §5.18.34)"
        );
        assert!(!pdcp.psi_discard_active());
        pdcp.submit_sdu_in_set(&[1], 0, low(1));
        assert!(pdcp.discard_expired(99).is_empty());
    }

    #[test]
    fn activation_applies_to_sdus_received_after_it() {
        let mut pdcp = psi_entity();
        pdcp.submit_sdu_in_set(&[1], 0, low(1)); // before: discardTimer
        assert!(pdcp.set_psi_discard_active(true));
        pdcp.submit_sdu_in_set(&[2], 0, low(2)); // after: the low timer
        assert_eq!(pdcp.discard_expired(10), vec![1]);
        assert!(pdcp.discard_expired(99).is_empty());
        assert_eq!(pdcp.discard_expired(100), vec![0]);
    }

    #[test]
    fn deactivation_keeps_armed_low_timers() {
        let mut pdcp = psi_entity();
        assert!(pdcp.set_psi_discard_active(true));
        pdcp.submit_sdu_in_set(&[1], 0, low(1)); // low timer armed
        assert!(pdcp.set_psi_discard_active(false));
        pdcp.submit_sdu_in_set(&[2], 0, low(2)); // discardTimer
        assert_eq!(
            pdcp.discard_expired(10),
            vec![0],
            "the armed low timer still runs"
        );
        assert!(pdcp.discard_expired(99).is_empty());
    }

    #[test]
    fn reconfiguration_deactivates() {
        let mut pdcp = psi_entity();
        assert!(pdcp.set_psi_discard_active(true));
        pdcp.configure_psi_discard(*pdcp.psi_discard_config())
            .expect("valid");
        assert!(
            !pdcp.psi_discard_active(),
            "initially deactivated upon (re-)configuration (TS 38.321 §5.18.34)"
        );
    }

    #[test]
    fn a_zero_ms_low_timer_expires_at_reception() {
        let mut pdcp = Pdcp::new(PdcpConfig {
            discard_timer_ms: Some(100),
            ..PdcpConfig::default()
        });
        pdcp.configure_psi_discard(PsiDiscardConfig {
            discard_timer_for_low_importance_ms: Some(0),
            pdu_set_discard: false,
        })
        .expect("ms0 is a TS 38.331 value");
        assert!(pdcp.set_psi_discard_active(true));
        pdcp.submit_sdu_in_set(&[1], 5, low(1));
        assert!(pdcp.take_transmittable(5).is_empty());
        assert_eq!(pdcp.psi_discard_counters().discarded_low, 1);
    }

    // ---- §5.3: whole-set discard and NOTE 1 ----

    #[test]
    fn expired_low_sdu_discards_its_whole_set_including_later_sdus() {
        let mut pdcp = psi_entity();
        assert!(pdcp.set_psi_discard_active(true));
        pdcp.submit_sdu_in_set(&[1], 0, low(7));
        pdcp.submit_sdu_in_set(&[2], 5, low(7));
        // The first SDU's 10 ms expires at 10: the second (armed at 5) goes with it.
        assert_eq!(pdcp.discard_expired(10), vec![0, 1]);
        // NOTE 1: a later SDU of set 7 is discarded at reception, with no COUNT.
        assert_eq!(pdcp.submit_sdu_in_set(&[3], 11, low(7)), None);
        assert_eq!(pdcp.tx_count_for_next_sdu(), 2, "a follower takes no COUNT");
        assert!(pdcp.take_transmittable(11).is_empty());
        let c = pdcp.psi_discard_counters();
        assert_eq!(
            (c.discarded_low, c.discarded_sets, c.followers),
            (3, 1, 1),
            "{c:?}"
        );
        assert_eq!(pdcp.discarded_on_expiry(), 2);
    }

    #[test]
    fn interleaved_a_b_a_after_a_expiry_discards_the_later_a() {
        let mut pdcp = psi_entity();
        assert!(pdcp.set_psi_discard_active(true));
        pdcp.submit_sdu_in_set(&[0xA1], 0, low(1)); // A
        assert_eq!(pdcp.discard_expired(10), vec![0]);
        let b = pdcp.submit_sdu_in_set(&[0xB1], 11, high(2)); // B in between
        let a = pdcp.submit_sdu_in_set(&[0xA2], 12, low(1)); // A again
        assert_eq!((b, a), (Some(1), None));
        assert_eq!(drained_counts(&pdcp.take_transmittable(12)), vec![1]);
    }

    #[test]
    fn only_the_expired_set_is_discarded() {
        let mut pdcp = psi_entity();
        assert!(pdcp.set_psi_discard_active(true));
        pdcp.submit_sdu_in_set(&[1], 0, low(1));
        pdcp.submit_sdu_in_set(&[2], 0, low(2));
        pdcp.submit_sdu(&[3], 0);
        pdcp.submit_sdu_in_set(&[4], 0, high(1)); // set 1, a conflicting flag
        pdcp.submit_sdu_in_set(&[5], 9, low(2));
        // Sets 1 and 2 both expire at 10, and set 2's second SDU (armed at 9) goes
        // with its set. Set 1's high-flagged SDU took the set's low importance, so
        // it ran the low timer too. The untagged SDU stays.
        assert_eq!(pdcp.discard_expired(10), vec![0, 1, 3, 4]);
        assert_eq!(drained_counts(&pdcp.take_transmittable(10)), vec![2]);
        assert_eq!(pdcp.psi_discard_counters().discarded_sets, 2);
    }

    #[test]
    fn discard_timer_expiry_with_pdu_set_discard_drops_the_set() {
        // Not activated, so every SDU runs discardTimer: §5.3 applies the set rule
        // to "the discardTimer or discardTimerForLowImportance".
        let mut pdcp = psi_entity();
        pdcp.submit_sdu_in_set(&[1], 0, high(3));
        pdcp.submit_sdu_in_set(&[2], 50, high(3));
        assert_eq!(pdcp.discard_expired(100), vec![0, 1]);
        assert_eq!(pdcp.submit_sdu_in_set(&[3], 101, high(3)), None);
        let c = pdcp.psi_discard_counters();
        assert_eq!((c.discarded_high, c.discarded_sets, c.followers), (3, 1, 1));
    }

    #[test]
    fn without_pdu_set_discard_an_expiry_discards_one_sdu() {
        let mut pdcp = psi_entity();
        pdcp.configure_psi_discard(PsiDiscardConfig {
            discard_timer_for_low_importance_ms: Some(10),
            pdu_set_discard: false,
        })
        .expect("valid");
        assert!(pdcp.set_psi_discard_active(true));
        pdcp.submit_sdu_in_set(&[1], 0, low(1));
        pdcp.submit_sdu_in_set(&[2], 5, low(1));
        assert_eq!(pdcp.discard_expired(10), vec![0]);
        assert_eq!(pdcp.submit_sdu_in_set(&[3], 11, low(1)), Some(2));
        assert_eq!(pdcp.psi_discard_counters().discarded_sets, 0);
    }

    #[test]
    fn releasing_pdu_set_discard_forgets_the_discarded_sets() {
        let mut pdcp = psi_entity();
        assert!(pdcp.set_psi_discard_active(true));
        pdcp.submit_sdu_in_set(&[1], 0, low(1));
        assert_eq!(pdcp.discard_expired(10), vec![0]);
        pdcp.configure_psi_discard(PsiDiscardConfig {
            discard_timer_for_low_importance_ms: Some(10),
            pdu_set_discard: false,
        })
        .expect("valid");
        assert_eq!(pdcp.submit_sdu_in_set(&[2], 11, low(1)), Some(1));
        // Forgotten, not just ignored while released: configured again, set 1's
        // old discard does not make its next SDU a NOTE 1 follower.
        pdcp.configure_psi_discard(PsiDiscardConfig {
            discard_timer_for_low_importance_ms: Some(10),
            pdu_set_discard: true,
        })
        .expect("valid");
        assert_eq!(pdcp.submit_sdu_in_set(&[3], 12, low(1)), Some(2));
    }

    #[test]
    fn a_reused_set_id_after_age_out_is_not_discarded() {
        let mut pdcp = psi_entity(); // discardTimer 100: the age-out
        assert!(pdcp.set_psi_discard_active(true));
        pdcp.submit_sdu_in_set(&[1], 0, low(9));
        assert_eq!(pdcp.discard_expired(10), vec![0]);
        // Still remembered just before the age-out...
        assert_eq!(pdcp.submit_sdu_in_set(&[2], 109, low(9)), None);
        // ...and a new set from discardTimer after the discard on.
        assert_eq!(pdcp.submit_sdu_in_set(&[3], 110, low(9)), Some(1));
    }

    #[test]
    fn a_follower_does_not_keep_a_discarded_set_alive() {
        let mut pdcp = psi_entity();
        assert!(pdcp.set_psi_discard_active(true));
        pdcp.submit_sdu_in_set(&[1], 0, low(9));
        assert_eq!(pdcp.discard_expired(10), vec![0]);
        for t in (20..110).step_by(10) {
            assert_eq!(pdcp.submit_sdu_in_set(&[2], t, low(9)), None, "at {t}");
        }
        assert!(pdcp.submit_sdu_in_set(&[3], 110, low(9)).is_some());
    }

    #[test]
    fn mixed_flags_in_one_set_follow_the_first_sdu_and_count_a_conflict() {
        let mut pdcp = psi_entity();
        assert!(pdcp.set_psi_discard_active(true));
        pdcp.submit_sdu_in_set(&[1], 0, high(4));
        pdcp.submit_sdu_in_set(&[2], 0, low(4)); // takes the set's high importance
        assert!(
            pdcp.discard_expired(10).is_empty(),
            "the low-flagged SDU runs discardTimer, as its set is high"
        );
        let c = pdcp.psi_discard_counters();
        assert_eq!(
            (c.importance_conflict, c.submitted_high, c.submitted_low),
            (1, 2, 0)
        );
        assert_eq!(pdcp.discard_expired(100), vec![0, 1]);
        assert_eq!(pdcp.psi_discard_counters().discarded_high, 2);
    }

    #[test]
    fn discarded_set_table_is_bounded() {
        let mut pdcp = psi_entity();
        assert!(pdcp.set_psi_discard_active(true));
        let sets = PDU_SET_TABLE_CAPACITY as u32 + 16;
        for id in 0..sets {
            pdcp.submit_sdu_in_set(&[1], u64::from(id), low(id));
            pdcp.discard_expired(u64::from(id) + 10);
        }
        assert_eq!(pdcp.pdu_set_table_len(), PDU_SET_TABLE_CAPACITY);
        assert_eq!(pdcp.psi_discard_counters().set_table_evictions, 16);
        // The oldest sets were evicted; the newest are still remembered.
        let now = u64::from(sets) + 10;
        assert!(pdcp.submit_sdu_in_set(&[2], now, low(0)).is_some());
        assert_eq!(pdcp.submit_sdu_in_set(&[2], now, low(sets - 1)), None);
    }

    #[test]
    fn an_infinite_discard_timer_ages_nothing_out() {
        let mut pdcp = Pdcp::new(PdcpConfig {
            discard_timer_ms: None,
            ..PdcpConfig::default()
        });
        pdcp.configure_psi_discard(PsiDiscardConfig {
            discard_timer_for_low_importance_ms: Some(100),
            pdu_set_discard: true,
        })
        .expect("any low value is shorter than infinity");
        assert!(pdcp.set_psi_discard_active(true));
        pdcp.submit_sdu_in_set(&[1], 0, low(1));
        assert_eq!(pdcp.discard_expired(100), vec![0]);
        assert_eq!(pdcp.submit_sdu_in_set(&[2], 1_000_000, low(1)), None);
    }

    // ---- expiry at submission ----

    #[test]
    fn expiry_is_evaluated_at_submission_and_on_drain() {
        let mut pdcp = psi_entity();
        assert!(pdcp.set_psi_discard_active(true));
        pdcp.submit_sdu_in_set(&[1], 0, low(1));
        // At 9 the set is still live: the new SDU joins it.
        assert_eq!(pdcp.submit_sdu_in_set(&[2], 9, low(1)), Some(1));
        // At exactly 10 the first SDU's low timer has expired. The submission
        // evaluates it before the new SDU is placed, with no drain in between, so
        // the whole set goes and the new SDU is a NOTE 1 follower.
        assert_eq!(pdcp.submit_sdu_in_set(&[3], 10, low(1)), None);
        assert_eq!(pdcp.pending_len(), 0);
        assert_eq!(pdcp.psi_discard_counters().discarded_low, 3);
        // And the drain still evaluates it on its own.
        pdcp.submit_sdu_in_set(&[4], 20, low(2));
        assert!(pdcp.take_transmittable(30).is_empty());
    }

    #[test]
    fn an_untagged_submission_also_evaluates_expiry() {
        let mut pdcp = psi_entity();
        assert!(pdcp.set_psi_discard_active(true));
        pdcp.submit_sdu_in_set(&[1], 0, low(1));
        pdcp.submit_sdu(&[2], 10);
        assert_eq!(pdcp.pending_len(), 1, "the low SDU went at the submission");
    }

    // ---- validation against TS 38.331 ----

    #[test]
    fn only_the_16_enumerated_low_values_are_accepted() {
        for ms in 0..=1_000u64 {
            let config = PsiDiscardConfig {
                discard_timer_for_low_importance_ms: Some(ms),
                pdu_set_discard: false,
            };
            let accepted = config.validate(None).is_ok();
            assert_eq!(
                accepted,
                DISCARD_TIMER_FOR_LOW_IMPORTANCE_MS.contains(&ms),
                "{ms} ms"
            );
        }
        assert_eq!(
            DISCARD_TIMER_FOR_LOW_IMPORTANCE_MS.len(),
            16,
            "ms0..ms100: sixteen values"
        );
    }

    #[test]
    fn a_low_timer_not_shorter_than_discard_timer_is_refused_and_not_applied() {
        let mut pdcp = Pdcp::new(PdcpConfig {
            discard_timer_ms: Some(50),
            ..PdcpConfig::default()
        });
        let config = PsiDiscardConfig {
            discard_timer_for_low_importance_ms: Some(50),
            pdu_set_discard: true,
        };
        assert_eq!(
            pdcp.configure_psi_discard(config),
            Err(PsiDiscardConfigError::NotShorterThanDiscardTimer {
                low_ms: 50,
                discard_timer_ms: 50
            })
        );
        assert_eq!(*pdcp.psi_discard_config(), PsiDiscardConfig::default());
        assert!(pdcp
            .configure_psi_discard(PsiDiscardConfig {
                discard_timer_for_low_importance_ms: Some(40),
                ..config
            })
            .is_ok());
        assert_eq!(
            pdcp.configure_psi_discard(PsiDiscardConfig {
                discard_timer_for_low_importance_ms: Some(3),
                ..config
            }),
            Err(PsiDiscardConfigError::NotEnumerated { low_ms: 3 })
        );
        assert_eq!(
            pdcp.psi_discard_config()
                .discard_timer_for_low_importance_ms,
            Some(40),
            "a refused configuration leaves the one in force"
        );
    }

    // ---- re-establishment (§5.1.2) ----

    #[test]
    fn reestablish_keeps_the_low_timer_kind_and_start() {
        // §5.1.2: "without restarting the discardTimer or the
        // discardTimerForLowImportance".
        let mut pdcp = Pdcp::new(PdcpConfig {
            discard_timer_ms: Some(100),
            ..PdcpConfig::default()
        });
        pdcp.configure_psi_discard(PsiDiscardConfig {
            discard_timer_for_low_importance_ms: Some(10),
            pdu_set_discard: true,
        })
        .expect("valid");
        assert!(pdcp.set_psi_discard_active(true));
        pdcp.submit_sdu_in_set(&[1], 5, low(1)); // low timer, armed at 5
        pdcp.submit_sdu_in_set(&[2], 5, high(2)); // discardTimer, armed at 5
        assert!(pdcp.set_psi_discard_active(false));
        pdcp.reestablish();
        // The low SDU keeps its 10 ms from 5, though PSI discard is now
        // deactivated, and keeps its set: its expiry discards the set.
        assert_eq!(pdcp.discard_expired(15), vec![0]);
        assert_eq!(pdcp.submit_sdu_in_set(&[3], 16, low(1)), None);
        assert!(pdcp.discard_expired(104).is_empty());
        assert_eq!(pdcp.discard_expired(105), vec![1]);
    }

    // ---- the grant-limited drain ----

    #[test]
    fn a_grant_limited_drain_takes_whole_pdus_in_count_order() {
        let mut pdcp = psi_entity();
        for i in 0..4u8 {
            pdcp.submit_sdu(&[i; 8], 0); // 2-octet header + 8 = 10 octets each
        }
        assert_eq!(
            drained_counts(&pdcp.take_transmittable_within(0, 25)),
            [0, 1]
        );
        assert!(
            pdcp.take_transmittable_within(0, 9).is_empty(),
            "no partial PDU"
        );
        assert_eq!(pdcp.pending_len(), 2);
        assert_eq!(drained_counts(&pdcp.take_transmittable_within(0, 10)), [2]);
        // The rest stays pending and is still subject to its discardTimer.
        assert_eq!(pdcp.discard_expired(100), vec![3]);
    }

    #[test]
    fn a_grant_limited_drain_discards_expired_sdus_first() {
        let mut pdcp = psi_entity();
        assert!(pdcp.set_psi_discard_active(true));
        pdcp.submit_sdu_in_set(&[0; 8], 0, low(1));
        pdcp.submit_sdu_in_set(&[0; 8], 0, high(2));
        assert_eq!(
            drained_counts(&pdcp.take_transmittable_within(10, 10)),
            [1],
            "the expired low SDU does not use the grant"
        );
    }

    // ---- the pending cap ----

    #[test]
    fn pending_cap_never_exceeds_window_size_minus_one() {
        for sn_size in [PdcpSnSize::Sn12, PdcpSnSize::Sn18] {
            let mut pdcp = Pdcp::new(PdcpConfig {
                sn_size,
                ..PdcpConfig::default()
            });
            let max = sn_size.window_size() as usize - 1;
            assert_eq!(
                pdcp.set_pending_cap(Some(max + 1)),
                Err(PendingCapError::AboveHalfTheSnSpace { cap: max + 1, max })
            );
            assert_eq!(pdcp.set_pending_cap(Some(0)), Err(PendingCapError::Zero));
            assert_eq!(pdcp.pending_cap(), None, "a refused cap is not applied");
            assert_eq!(pdcp.set_pending_cap(Some(max)), Ok(()));
        }
        let mut pdcp = Pdcp::new(PdcpConfig::default());
        pdcp.set_pending_cap(Some(2_047)).expect("Window_Size - 1");
        for _ in 0..3_000 {
            pdcp.submit_sdu(&[0], 0);
            assert!(pdcp.pending_len() <= 2_047);
        }
        assert_eq!(pdcp.psi_discard_counters().overflow, 3_000 - 2_047);
    }

    #[test]
    fn pending_cap_counts_overflow_separately() {
        let mut pdcp = psi_entity();
        assert!(pdcp.set_psi_discard_active(true));
        pdcp.set_pending_cap(Some(2)).expect("valid");
        pdcp.submit_sdu_in_set(&[1], 0, low(1));
        pdcp.submit_sdu_in_set(&[2], 0, high(2));
        pdcp.submit_sdu_in_set(&[3], 0, high(3)); // the oldest (set 1) overflows
        assert_eq!(drained_counts(&pdcp.take_transmittable(0)), [1, 2]);
        let c = pdcp.psi_discard_counters();
        assert_eq!(c.overflow, 1);
        assert_eq!(
            (c.discarded_low, c.discarded_high, c.discarded_sets),
            (0, 0, 0),
            "an overflow is never a PSI or PDU Set discard"
        );
        assert_eq!(pdcp.discarded_on_expiry(), 0);
        // Set 1 was not marked discarded: its next SDU is transmitted.
        assert_eq!(pdcp.submit_sdu_in_set(&[4], 1, low(1)), Some(3));
    }

    #[test]
    fn lowering_the_cap_trims_the_oldest_at_once() {
        let mut pdcp = psi_entity();
        for i in 0..5u8 {
            pdcp.submit_sdu(&[i], 0);
        }
        pdcp.set_pending_cap(Some(2)).expect("valid");
        assert_eq!(drained_counts(&pdcp.take_transmittable(0)), [3, 4]);
        assert_eq!(pdcp.psi_discard_counters().overflow, 3);
    }

    // ---- with none of it configured, nothing changes ----

    /// An entity on `PdcpConfig::default()` that is never given a tag, a PSI
    /// configuration or a cap produces exactly the PDUs it produced before Rel-18:
    /// the golden bytes below are the 12-bit header (D/C=1, SN) and the payload,
    /// with discardTimer 500 ms discarding COUNT 1 only.
    #[test]
    fn default_config_has_no_cap_and_is_byte_identical() {
        let mut pdcp = Pdcp::new(PdcpConfig::default());
        assert_eq!(pdcp.pending_cap(), None);
        assert_eq!(*pdcp.psi_discard_config(), PsiDiscardConfig::default());
        assert!(!pdcp.psi_discard_active());

        assert_eq!(pdcp.submit_sdu(&[0xAA], 0), 0);
        assert_eq!(pdcp.take_transmittable(0), vec![vec![0x80, 0x00, 0xAA]]);
        assert_eq!(pdcp.submit_sdu(&[0xBB, 0xCC], 100), 1);
        // COUNT 2 arrives at 600, when COUNT 1's 500 ms have run out.
        assert_eq!(pdcp.submit_sdu(&[0xDD], 600), 2);
        assert_eq!(pdcp.take_transmittable(600), vec![vec![0x80, 0x02, 0xDD]]);
        assert_eq!(pdcp.discarded_on_expiry(), 1);
        // An unbounded queue: 5000 SDUs stay pending, none overflows.
        for _ in 0..5_000 {
            pdcp.submit_sdu(&[0], 600);
        }
        assert_eq!(pdcp.pending_len(), 5_000);
        let drained = pdcp.take_transmittable(600);
        assert_eq!(drained.len(), 5_000);
        assert_eq!(drained[0], vec![0x80, 0x03, 0x00]);
        assert_eq!(pdcp.psi_discard_counters(), PsiDiscardCounters::default());
    }
}
