//! NR PDCP entity for DRB user-plane bearers (3GPP TS 38.323)
//!
//! One entity per DRB, sitting between the upper layer (NAS/TUN on the UE, GTP-U
//! on the gNB) and RLC. Before this crate the two data paths wired RLC directly to
//! those upper layers (issue #33), so a DRB had no PDCP header, no sequence number,
//! no COUNT, no in-order delivery and no discard timer.
//!
//! ## What is implemented
//!
//! - **Transmit** (§5.2.1): `TX_NEXT`, the PDCP SN, the 32-bit COUNT, the data-PDU
//!   header, and a `discardTimer` armed per SDU whose expiry discards the SDU
//!   before it reaches RLC.
//! - **Receive** (§5.2.2.1): `RX_NEXT`, `RX_DELIV`, `RX_REORD`, the reordering
//!   window, duplicate and out-of-window discard, and strictly in-order delivery.
//! - **`t-Reordering`** (§5.2.2.2): on expiry, everything below `RX_REORD` is
//!   delivered and the state advances.
//! - **PSI-based SDU discard and PDU Set based discard** (Rel-18, §5.2.1, §5.3):
//!   `discardTimerForLowImportance` for SDUs of low-importance PDU Sets while the
//!   MAC has it activated, and `pdu-SetDiscard`'s whole-set discard. Off until
//!   [`Pdcp::configure_psi_discard`] configures it; see [`psi_discard`].
//! - **PDCP SN gap report** (Rel-18, §5.16, §6.2.3.5): with
//!   [`PdcpConfig::sn_gap_report`], an SDU discarded per §5.3 while a later one
//!   is still held is reported to the peer, which delivers past it instead of
//!   waiting for `t-Reordering`. Receiving a report needs no configuration
//!   (§5.16.2). See [`sn_gap_report`].
//!
//! ## What is deliberately not
//!
//! - **ROHC / EHC header compression.** All ROHC profiles are advertised
//!   unsupported by `nextgsim-rrc`, so compressing here would contradict the
//!   capability on the wire.
//! - **`outOfOrderDelivery`.** §5.2.2.1 allows immediate delivery when configured;
//!   this entity always reorders, which is the behaviour a DRB gets by default.
//!
//! ## User-plane security (§5.8, §5.9)
//!
//! Optional and off until [`Pdcp::set_security`] installs it (issue #32). It has to
//! live *inside* the entity rather than beside it: ciphering and integrity are keyed
//! on the COUNT, and the COUNT is this entity's state — on transmit it is `TX_NEXT`,
//! and on receive it is `RCVD_COUNT`, which only exists after the header has been
//! parsed and the reordering window consulted. A caller outside the entity could
//! only guess at it.
//!
//! [`UpSecurity`] owns the byte layout; this entity owns *when* it is applied:
//! after the header is formed on transmit, and after the window and duplicate
//! checks on receive, which is the order §5.2.2.1 gives.
//! ## Time is a parameter, never read here
//!
//! Every method that could care about time takes a `now_ms`. A PDCP entity that
//! read a clock would be untestable at the millisecond boundaries that decide
//! whether a discard timer expired, and this crate has no business choosing the
//! simulator's time source.

pub mod algorithms;
pub mod lte_drb;
pub mod lte_srb;
pub mod psi_discard;
pub mod sdap;
pub mod sn_gap_report;
pub mod srb_security;
pub mod up_security;
pub use lte_drb::{LteDrbPdcp, LteDrbPdcpError};
pub use lte_srb::{LteSrbPdcp, LteSrbPdcpError, LteSrbReceived};
pub use psi_discard::{
    PduSetTag, PendingCapError, PsiDiscardConfig, PsiDiscardConfigError, PsiDiscardCounters,
    DISCARD_TIMER_FOR_LOW_IMPORTANCE_MS, PDU_SET_TABLE_CAPACITY,
};
pub use sdap::{SdapError, SdapHeader, SDAP_HEADER_LEN};
pub use sn_gap_report::{SnGapReport, SnGapReportError};
pub use srb_security::{SrbSecurity, SrbSecurityError, MAC_I_LEN, SRB_HEADER_LEN};
pub use up_security::{UpSecurity, UpSecurityError, DIRECTION_DOWNLINK, DIRECTION_UPLINK};

use std::collections::{BTreeMap, BTreeSet};

use psi_discard::{PduSetTable, PendingSet};
use tracing::{debug, trace, warn};

/// PDCP SN length for a DRB (TS 38.331 `PDCP-Config.drb.pdcp-SN-SizeUL`/`DL`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PdcpSnSize {
    /// 12-bit SN: a 2-octet data-PDU header.
    #[default]
    Sn12,
    /// 18-bit SN: a 3-octet data-PDU header.
    Sn18,
}

impl PdcpSnSize {
    /// Number of SN bits.
    pub fn bits(self) -> u32 {
        match self {
            Self::Sn12 => 12,
            Self::Sn18 => 18,
        }
    }

    /// Size of the data-PDU header in octets.
    pub fn header_len(self) -> usize {
        match self {
            Self::Sn12 => 2,
            Self::Sn18 => 3,
        }
    }

    /// `2^bits` — the SN modulus.
    pub fn sn_modulus(self) -> u32 {
        1u32 << self.bits()
    }

    /// `Window_Size = 2^(SN length - 1)` (TS 38.323 §7.2).
    pub fn window_size(self) -> u32 {
        1u32 << (self.bits() - 1)
    }
}

/// Why a received PDU was not delivered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PdcpReceiveError {
    /// The PDU is shorter than its own header, so it carries no SN.
    Truncated,
    /// The D/C bit says this is a control PDU of a type this entity does not
    /// handle. An SN gap report (§5.16.2) is handled, not reported here.
    ///
    /// Not an error the peer made: PDCP control PDUs (status report, EHC feedback)
    /// are legitimate and simply have no place on this path yet.
    ControlPdu,
    /// `RCVD_COUNT < RX_DELIV`: the PDU is older than what has already been
    /// delivered, so delivering it would break in-order delivery (§5.2.2.1).
    BelowDeliveryWindow,
    /// A PDU with this COUNT has already been received.
    Duplicate,
    /// User-plane integrity verification failed, so the PDU was discarded
    /// (TS 38.323 §5.2.2.1, TS 33.501 §6.6.3).
    ///
    /// Distinct from every other variant here: the others are ordering or framing
    /// problems a well-behaved peer can cause, and this one cannot happen unless a
    /// PDU was altered, forged, or protected with keys the two ends do not share.
    IntegrityFailure(UpSecurityError),
}

/// A PDCP data PDU decoded far enough to place it in the reordering buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PdcpPdu {
    /// The COUNT this PDU was received at (`RCVD_COUNT`).
    pub count: u32,
    /// The SDU payload, after the header.
    pub sdu: Vec<u8>,
}

/// Configuration of one DRB's PDCP entity (TS 38.331 `PDCP-Config`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdcpConfig {
    /// SN length.
    pub sn_size: PdcpSnSize,
    /// `discardTimer` in milliseconds. `None` means "not configured", in which
    /// case §5.2.1 arms no timer and an SDU is never discarded for age.
    pub discard_timer_ms: Option<u64>,
    /// `t-Reordering` in milliseconds. `None` disables reordering *timeouts*, not
    /// reordering: a gap then waits indefinitely, which is what an unconfigured
    /// `t-Reordering` means.
    pub t_reordering_ms: Option<u64>,
    /// `sn-GapReport` (TS 38.331 `PDCP-Config`, Rel-18): send a PDCP SN gap
    /// report when SDUs are discarded (TS 38.323 §5.16.1). Off by default, as
    /// the field is absent unless the network configures it. A received report
    /// is acted on whatever this says (§5.16.2 has no condition).
    pub sn_gap_report: bool,
}

impl Default for PdcpConfig {
    fn default() -> Self {
        Self {
            sn_size: PdcpSnSize::Sn12,
            // TS 38.331 offers ms10..ms1500 plus infinity. 500 ms discards a
            // genuinely stalled SDU while leaving room for the 500 ms task tick
            // that drains the transmit queue -- a shorter value would discard SDUs
            // the scheduler simply had not reached yet.
            discard_timer_ms: Some(500),
            // ms0..ms3000. 1000 ms, and the reason is a real interaction rather
            // than a preference: t-Reordering MUST exceed the RLC AM recovery
            // cycle, or PDCP gives up on a COUNT that ARQ is about to recover and
            // then discards the recovered PDU as too old (§5.2.2.1). In this
            // simulator that cycle is bounded by the 500 ms task tick which drives
            // both the STATUS report and the retransmission, so anything under
            // ~1 s defeats AM entirely. Found by an AM bearer test failing exactly
            // that way.
            t_reordering_ms: Some(1_000),
            sn_gap_report: false,
        }
    }
}

/// A DRB's user-plane security binding: the keys and layout, plus the two inputs
/// that are properties of the bearer rather than of the PDU (issue #32).
///
/// `bearer` and `tx_direction` are held here rather than passed per call because
/// getting either wrong is silent — the PDUs still round trip against an entity
/// that made the same mistake, and only the peer notices. Binding them once, where
/// the entity is created, is the only place the endpoint's identity is known.
#[derive(Debug, Clone)]
pub struct PdcpSecurity {
    /// The keys, algorithms and byte layout (TS 38.323 §5.8, §5.9).
    pub security: UpSecurity,
    /// BEARER: the radio bearer identity minus one (TS 33.501 Annex D.3.1.2).
    pub bearer: u8,
    /// DIRECTION of PDUs this entity *transmits*: [`DIRECTION_UPLINK`] on a UE,
    /// [`DIRECTION_DOWNLINK`] on a gNB. Received PDUs take the other value, which
    /// is derived rather than configured so the two cannot be set inconsistently.
    pub tx_direction: u8,
}

impl PdcpSecurity {
    /// The DIRECTION of PDUs this entity receives — the opposite of what it sends.
    fn rx_direction(&self) -> u8 {
        1 - self.tx_direction
    }
}

/// An SDU held on the transmit side awaiting submission to RLC.
#[derive(Debug, Clone)]
struct PendingSdu {
    count: u32,
    /// The SDU itself, so a re-establishment can transmit it again under a new
    /// COUNT (TS 38.323 §5.1.2, #364 review).
    sdu: Vec<u8>,
    pdu: Vec<u8>,
    armed_at_ms: u64,
    /// The timer started at reception (§5.2.1): `discardTimer`, or
    /// `discardTimerForLowImportance` when `low_timer`. `None` is no timer. Fixed
    /// at reception, and kept across a re-establishment (§5.1.2).
    timer_ms: Option<u64>,
    low_timer: bool,
    /// The PDU Set the SDU belongs to, if upper layers tagged it.
    set: Option<PendingSet>,
}

/// A PDCP entity for one DRB (TS 38.323 §5.2).
#[derive(Debug)]
pub struct Pdcp {
    config: PdcpConfig,
    /// User-plane security, once activated. `None` is an unprotected DRB, which is
    /// what every entity is until `set_security` is called.
    security: Option<PdcpSecurity>,

    // -- transmit state (§5.2.1) --
    /// COUNT of the next PDCP SDU to be transmitted.
    tx_next: u32,
    /// PDUs formed but not yet handed to RLC, so `discardTimer` has something to
    /// discard. An entity that submitted straight to RLC would have no window in
    /// which a discard could happen at all.
    tx_pending: Vec<PendingSdu>,
    /// PDCP SN gap reports (§5.16.1) compiled but not yet taken for RLC. They
    /// leave ahead of the data PDUs.
    tx_control: Vec<Vec<u8>>,
    sn_gap_reports_sent: u64,

    // -- receive state (§5.2.2) --
    /// COUNT of the next PDCP SDU expected to be received.
    rx_next: u32,
    /// COUNT of the first PDCP SDU not delivered to upper layers, but still
    /// waited for.
    rx_deliv: u32,
    /// COUNT following the PDU that triggered `t-Reordering`.
    rx_reord: u32,
    /// Reception buffer, keyed by COUNT so iteration is in COUNT order.
    rx_buffer: BTreeMap<u32, Vec<u8>>,
    /// COUNTs at or above `RX_DELIV` that a received SN gap report says the
    /// peer discarded (§5.16.2). Delivery counts them as consecutive with the
    /// stored SDUs (§5.2.2.1, §5.2.2.2); each is dropped once `RX_DELIV`
    /// passes it.
    rx_discarded: BTreeSet<u32>,
    sn_gap_reports_received: u64,
    /// When `t-Reordering` was started, if it is running.
    t_reordering_started_ms: Option<u64>,
    /// Counters, so a caller can see what was dropped rather than inferring it
    /// from missing payload.
    discarded_duplicates: u64,
    discarded_out_of_window: u64,
    discarded_on_expiry: u64,
    discarded_integrity_failures: u64,

    // -- Rel-18 PSI and PDU Set discard (§5.2.1, §5.3), off until configured --
    psi: PsiDiscardConfig,
    /// Whether the MAC indicated PSI-based SDU discard activated (TS 38.321
    /// §5.18.34). Only ever true with `discardTimerForLowImportance` configured.
    psi_active: bool,
    pdu_sets: PduSetTable,
    /// A non-normative bound on `tx_pending`. `None`, unbounded, unless set.
    pending_cap: Option<usize>,
    psi_counters: PsiDiscardCounters,
}

impl Pdcp {
    /// Create an entity with the given configuration.
    pub fn new(config: PdcpConfig) -> Self {
        Self {
            config,
            security: None,
            tx_next: 0,
            tx_pending: Vec::new(),
            tx_control: Vec::new(),
            sn_gap_reports_sent: 0,
            rx_next: 0,
            rx_deliv: 0,
            rx_reord: 0,
            rx_buffer: BTreeMap::new(),
            rx_discarded: BTreeSet::new(),
            sn_gap_reports_received: 0,
            t_reordering_started_ms: None,
            discarded_duplicates: 0,
            discarded_out_of_window: 0,
            discarded_on_expiry: 0,
            discarded_integrity_failures: 0,
            psi: PsiDiscardConfig::default(),
            psi_active: false,
            pdu_sets: PduSetTable::default(),
            pending_cap: None,
            psi_counters: PsiDiscardCounters::default(),
        }
    }

    /// Re-establish the entity (TS 38.323 §5.1.2) for a UM DRB, keeping its
    /// configuration and security (#315).
    ///
    /// Transmit side: `TX_NEXT` back to its initial value; then, for a UM DRB,
    /// "for each PDCP SDU already associated with a PDCP SN but for which a
    /// corresponding PDU has not previously been submitted to lower layers", the
    /// SDU is considered "as received from upper layer" and transmitted again
    /// "in ascending order of the COUNT value associated to the PDCP SDU prior to
    /// the PDCP re-establishment without restarting the discardTimer or the
    /// discardTimerForLowImportance" (§5.1.2; discarding them is the rule for
    /// SRBs). Each keeps the timer started at its first reception, and its PDU
    /// Set. They take new COUNTs from 0 and the security in force, so a caller
    /// with new keys installs them with [`Self::set_security`] first. Receive
    /// side: `t-Reordering` stopped, every SDU held in the
    /// reception buffer delivered (returned here in ascending COUNT order), and
    /// `RX_NEXT`/`RX_DELIV`/`RX_REORD` back to their initial values. The keys stay
    /// as installed: §5.1.2 applies keys "provided by upper layers", and a caller
    /// that has new ones installs them with [`Self::set_security`].
    ///
    /// Without this, a peer that started a fresh entity at COUNT 0 (a restarted
    /// gNB, a handover target) faced one still at COUNT N: past half the SN space
    /// every PDU fell outside the receive window, and under user-plane security the
    /// two ends ciphered with different COUNTs.
    pub fn reestablish(&mut self) -> Vec<Vec<u8>> {
        let delivered: Vec<Vec<u8>> = std::mem::take(&mut self.rx_buffer).into_values().collect();
        self.tx_next = 0;
        // An SN gap report not yet sent names COUNTs from before the
        // re-establishment; the peer's restarted entity would read them as its
        // new COUNTs and skip SDUs that are on their way (§5.16.1 NOTE 2 leaves
        // re-sending to the UE). Likewise discards reported to this side.
        self.tx_control.clear();
        self.rx_discarded.clear();
        let mut pending = std::mem::take(&mut self.tx_pending);
        pending.sort_by_key(|p| p.count);
        for p in pending {
            self.associate(&p.sdu, p.armed_at_ms, p.timer_ms, p.low_timer, p.set);
        }
        self.rx_next = 0;
        self.rx_deliv = 0;
        self.rx_reord = 0;
        self.t_reordering_started_ms = None;
        delivered
    }

    /// The configuration in force.
    pub fn config(&self) -> &PdcpConfig {
        &self.config
    }

    /// Install user-plane security on this DRB (TS 33.501 §6.6.1, issue #32).
    ///
    /// Takes effect from the **next** PDU in each direction. It deliberately does
    /// not reset `TX_NEXT` or `RX_DELIV`: the COUNT is the crypto input, so
    /// restarting it here would let the first protected PDU reuse a COUNT an
    /// unprotected one already spent. Activation mid-stream is therefore only safe
    /// when both ends do it at the same COUNT, which is why the caller — not this
    /// entity — decides when.
    pub fn set_security(&mut self, security: Option<PdcpSecurity>) {
        match &security {
            Some(s) => debug!(
                "PDCP: user-plane security installed (bearer {}, tx direction {}, {:?})",
                s.bearer, s.tx_direction, s.security
            ),
            None => debug!("PDCP: user-plane security removed"),
        }
        self.security = security;
    }

    /// The user-plane security in force, if any.
    pub fn security(&self) -> Option<&PdcpSecurity> {
        self.security.as_ref()
    }

    /// The COUNT the next submitted SDU will be associated with (`TX_NEXT`).
    ///
    /// Exposed for the user-plane security work, which needs the COUNT that
    /// ciphering and integrity are keyed on (§5.8, §5.9).
    pub fn tx_count_for_next_sdu(&self) -> u32 {
        self.tx_next
    }

    /// `RX_DELIV`: the COUNT of the first SDU not yet delivered upward.
    pub fn rx_deliv(&self) -> u32 {
        self.rx_deliv
    }

    /// `RX_NEXT`: one past the highest COUNT received.
    pub fn rx_next(&self) -> u32 {
        self.rx_next
    }

    /// `RX_REORD`, meaningful while `t-Reordering` runs.
    pub fn rx_reord(&self) -> u32 {
        self.rx_reord
    }

    /// Whether `t-Reordering` is running.
    pub fn t_reordering_running(&self) -> bool {
        self.t_reordering_started_ms.is_some()
    }

    /// How many SDUs are held in the reordering buffer.
    pub fn buffered_count(&self) -> usize {
        self.rx_buffer.len()
    }

    /// How many PDUs were discarded as duplicates.
    pub fn discarded_duplicates(&self) -> u64 {
        self.discarded_duplicates
    }

    /// How many PDUs were discarded as older than `RX_DELIV`.
    pub fn discarded_out_of_window(&self) -> u64 {
        self.discarded_out_of_window
    }

    /// How many transmit SDUs were discarded by `discardTimer` expiry.
    pub fn discarded_on_expiry(&self) -> u64 {
        self.discarded_on_expiry
    }

    /// How many received PDUs were discarded for failing user-plane integrity.
    ///
    /// Worth its own counter rather than folding into the others: a non-zero value
    /// means something forged or altered a PDU, or the two ends disagree about the
    /// keys, and neither is an ordering problem.
    pub fn discarded_integrity_failures(&self) -> u64 {
        self.discarded_integrity_failures
    }

    /// How many SDUs are held on the transmit side, not yet taken for RLC.
    pub fn pending_len(&self) -> usize {
        self.tx_pending.len()
    }

    /// How many PDCP SN gap reports this entity compiled (§5.16.1).
    pub fn sn_gap_reports_sent(&self) -> u64 {
        self.sn_gap_reports_sent
    }

    /// How many PDCP SN gap reports this entity received (§5.16.2).
    pub fn sn_gap_reports_received(&self) -> u64 {
        self.sn_gap_reports_received
    }

    // ========================================================================
    // PSI-based SDU discard, PDU Set discard (Rel-18; see `psi_discard`)
    // ========================================================================

    /// Configure `discardTimerForLowImportance` and `pdu-SetDiscard` (TS 38.331
    /// `PDCP-Config`); [`PsiDiscardConfig::default`] releases both.
    ///
    /// PSI-based SDU discard is left **deactivated**: it "is initially deactivated
    /// upon (re-)configuration by upper layers" (TS 38.321 §5.18.34). SDUs already
    /// pending keep the timer they were given at reception. Releasing
    /// `pdu-SetDiscard` forgets which PDU Sets were discarded, so no later SDU is a
    /// NOTE 1 follower. A refused configuration leaves the one in force untouched.
    pub fn configure_psi_discard(
        &mut self,
        config: PsiDiscardConfig,
    ) -> Result<(), PsiDiscardConfigError> {
        config.validate(self.config.discard_timer_ms)?;
        debug!("PDCP: PSI discard configured {config:?}, deactivated");
        self.psi = config;
        self.psi_active = false;
        if !config.pdu_set_discard {
            self.pdu_sets.forget_discards();
        }
        Ok(())
    }

    /// The PSI discard configuration in force.
    pub fn psi_discard_config(&self) -> &PsiDiscardConfig {
        &self.psi
    }

    /// Apply the MAC's activation or deactivation of PSI-based SDU discard (TS
    /// 38.321 §5.18.34), from the next SDU received on (§5.2.1 chooses the timer
    /// at reception).
    ///
    /// Returns `false`, and changes nothing, on an entity without
    /// `discardTimerForLowImportance`: the MAC indicates it only "for each DRB
    /// configured with discardTimerForLowImportance".
    pub fn set_psi_discard_active(&mut self, active: bool) -> bool {
        if self.psi.discard_timer_for_low_importance_ms.is_none() {
            return false;
        }
        self.psi_active = active;
        true
    }

    /// Whether PSI-based SDU discard is activated.
    pub fn psi_discard_active(&self) -> bool {
        self.psi_active
    }

    /// What the PSI and PDU Set discard and the pending cap did.
    pub fn psi_discard_counters(&self) -> PsiDiscardCounters {
        self.psi_counters
    }

    /// How many PDU Sets the entity remembers (at most
    /// [`PDU_SET_TABLE_CAPACITY`]).
    pub fn pdu_set_table_len(&self) -> usize {
        self.pdu_sets.len()
    }

    /// Bound the SDUs held on the transmit side; `None` (the default) leaves them
    /// unbounded. **Not TS 38.323:** a simulator affordance for a caller that
    /// limits the drain ([`Self::take_transmittable_within`]).
    ///
    /// When the bound is reached the oldest SDU is discarded, counted in
    /// [`PsiDiscardCounters::overflow`] and never as a PSI or PDU Set discard. The
    /// cap is at most `Window_Size - 1`: associating more than half the SN space
    /// with contiguous SDUs that may all be discarded "may cause HFN
    /// desynchronization" (§5.2.1 NOTE 1). Lowering it below what is held
    /// discards the excess at once.
    pub fn set_pending_cap(&mut self, cap: Option<usize>) -> Result<(), PendingCapError> {
        if let Some(cap) = cap {
            let max = self.config.sn_size.window_size() as usize - 1;
            if cap == 0 {
                return Err(PendingCapError::Zero);
            }
            if cap > max {
                return Err(PendingCapError::AboveHalfTheSnSpace { cap, max });
            }
        }
        self.pending_cap = cap;
        self.enforce_pending_cap();
        Ok(())
    }

    /// The pending cap in force.
    pub fn pending_cap(&self) -> Option<usize> {
        self.pending_cap
    }

    fn enforce_pending_cap(&mut self) {
        let Some(cap) = self.pending_cap else {
            return;
        };
        if self.tx_pending.len() <= cap {
            return;
        }
        let excess = self.tx_pending.len() - cap;
        let dropped: Vec<u32> = self.tx_pending.drain(..excess).map(|p| p.count).collect();
        self.psi_counters.overflow += excess as u64;
        debug!("PDCP TX: pending cap {cap} reached, COUNT(s) {dropped:?} discarded as overflow");
    }

    // ========================================================================
    // Transmit (TS 38.323 §5.2.1)
    // ========================================================================

    /// Accept an SDU from upper layers, form its PDCP data PDU and arm its
    /// `discardTimer`.
    ///
    /// The PDU is *held*, not submitted: `take_transmittable` hands it to RLC.
    /// A discard timer that could never fire because the PDU had already left
    /// would be a timer in name only.
    ///
    /// `TX_NEXT` advances even when the SDU is later discarded, per §5.2.1's
    /// NOTE 1 — the COUNT is associated at reception from upper layers, so
    /// reusing it for the next SDU would give two SDUs one COUNT.
    ///
    /// Expired timers are evaluated first, at `now_ms`, as on a drain: a caller
    /// that drains only on a coarse tick still discards on time, and a PDU Set
    /// that expired just now catches this SDU as a NOTE 1 follower (§5.3).
    pub fn submit_sdu(&mut self, sdu: &[u8], now_ms: u64) -> u32 {
        self.discard_expired(now_ms);
        let timer_ms = self.config.discard_timer_ms;
        self.associate(sdu, now_ms, timer_ms, false, None)
    }

    /// Accept an SDU of the PDU Set `tag` from upper layers (§5.2.1, §5.3).
    /// `None` is an untagged SDU, exactly as [`Self::submit_sdu`].
    ///
    /// The set's importance is its first SDU's (see [`psi_discard`]). The timer
    /// started is `discardTimerForLowImportance` when it is configured, PSI-based
    /// SDU discard is activated, and the set is low importance; otherwise
    /// `discardTimer`. Returns the COUNT, or `None` when the set was already
    /// discarded under `pdu-SetDiscard` and this SDU is discarded at reception
    /// (§5.3 NOTE 1) before any COUNT is associated with it.
    pub fn submit_sdu_in_set(
        &mut self,
        sdu: &[u8],
        now_ms: u64,
        tag: Option<PduSetTag>,
    ) -> Option<u32> {
        let Some(tag) = tag else {
            return Some(self.submit_sdu(sdu, now_ms));
        };
        self.discard_expired(now_ms);
        let (set, evicted) = self
            .pdu_sets
            .resolve(tag.set_id, tag.low_importance, now_ms);
        let counters = &mut self.psi_counters;
        counters.set_table_evictions += u64::from(evicted);
        counters.importance_conflict += u64::from(set.conflict);
        if set.low_importance {
            counters.submitted_low += 1;
        } else {
            counters.submitted_high += 1;
        }
        if set.discarded && self.psi.pdu_set_discard {
            counters.followers += 1;
            if set.low_importance {
                counters.discarded_low += 1;
            } else {
                counters.discarded_high += 1;
            }
            trace!(
                "PDCP TX: SDU of discarded PDU Set {} discarded at reception",
                tag.set_id
            );
            return None;
        }
        let low_timer_ms = self
            .psi
            .discard_timer_for_low_importance_ms
            .filter(|_| self.psi_active && set.low_importance);
        let (timer_ms, low_timer) = match low_timer_ms {
            Some(ms) => (Some(ms), true),
            None => (self.config.discard_timer_ms, false),
        };
        let pending_set = PendingSet {
            set_id: tag.set_id,
            low_importance: set.low_importance,
        };
        Some(self.associate(sdu, now_ms, timer_ms, low_timer, Some(pending_set)))
    }

    /// Associate `TX_NEXT` with the SDU, form its PDU and hold it with its timer.
    fn associate(
        &mut self,
        sdu: &[u8],
        armed_at_ms: u64,
        timer_ms: Option<u64>,
        low_timer: bool,
        set: Option<PendingSet>,
    ) -> u32 {
        let count = self.tx_next;
        // The SN is the COUNT's low bits, and `encode_header`'s masks are what
        // narrow it -- the modulo `sn_modulus` would express the same thing twice,
        // and a reader would then have to check the two agree.
        let header = Self::encode_header(self.config.sn_size, count);
        // §5.9 then §5.8: the MAC covers the header, and only the data part and the
        // MAC-I are ciphered. Both need the header, so protection happens here
        // rather than in `take_transmittable` -- and it happens before the
        // discardTimer is armed, so a discarded SDU has still spent its COUNT.
        let pdu = match &self.security {
            Some(s) => s
                .security
                .protect(count, s.bearer, s.tx_direction, &header, sdu),
            None => {
                let mut pdu = header;
                pdu.extend_from_slice(sdu);
                pdu
            }
        };

        self.tx_pending.push(PendingSdu {
            count,
            sdu: sdu.to_vec(),
            pdu,
            armed_at_ms,
            timer_ms,
            low_timer,
            set,
        });
        self.tx_next = self.tx_next.wrapping_add(1);
        trace!(
            "PDCP TX: SDU at COUNT {count} (SN {}), {} pending",
            count % self.config.sn_size.sn_modulus(),
            self.tx_pending.len()
        );
        self.enforce_pending_cap();
        count
    }

    /// Take the PDUs ready for RLC, discarding any whose `discardTimer` expired.
    ///
    /// Returns them in COUNT order, after any PDCP SN gap report (§5.16.1) the
    /// discards triggered: the report goes first, so the peer knows not to wait
    /// for the discarded COUNTs by the time the later ones arrive. Expiry is
    /// evaluated here rather than on a separate tick so a discard cannot be
    /// missed by a caller that only ever drains.
    pub fn take_transmittable(&mut self, now_ms: u64) -> Vec<Vec<u8>> {
        self.discard_expired(now_ms);
        let mut ready: Vec<PendingSdu> = std::mem::take(&mut self.tx_pending);
        ready.sort_by_key(|pending| pending.count);
        let mut pdus = std::mem::take(&mut self.tx_control);
        pdus.extend(ready.into_iter().map(|pending| pending.pdu));
        pdus
    }

    /// Take, in the order received (COUNT order), the whole PDUs that fit in
    /// `max_bytes`, after discarding any whose timer expired; the rest stay
    /// pending, their timers running. **Not TS 38.323:** a simulator affordance
    /// standing in for an uplink grant at the PDCP/RLC boundary. A PDU is never
    /// split, and the drain stops at the first PDU that does not fit, so a budget
    /// smaller than the next PDU takes nothing.
    ///
    /// PDCP SN gap reports (§5.16.1) go first and count against the budget, as
    /// in [`Self::take_transmittable`]: a data PDU never overtakes a report.
    pub fn take_transmittable_within(&mut self, now_ms: u64, max_bytes: usize) -> Vec<Vec<u8>> {
        self.discard_expired(now_ms);
        // One running total for the reports and the data: once a PDU does not
        // fit, the total is past the budget and nothing after it fits either,
        // so a data PDU never overtakes a report.
        let mut used = 0usize;
        let mut fits_in_budget = |len: usize| {
            used += len;
            used <= max_bytes
        };
        let control = self
            .tx_control
            .iter()
            .take_while(|pdu| fits_in_budget(pdu.len()))
            .count();
        let data = self
            .tx_pending
            .iter()
            .take_while(|pending| fits_in_budget(pending.pdu.len()))
            .count();
        let mut pdus: Vec<Vec<u8>> = self.tx_control.drain(..control).collect();
        pdus.extend(self.tx_pending.drain(..data).map(|pending| pending.pdu));
        pdus
    }

    /// Drop every pending SDU whose `discardTimer` or
    /// `discardTimerForLowImportance` has expired (§5.2.1, §5.3), and under
    /// `pdu-SetDiscard` every pending SDU of the PDU Set of such an SDU.
    ///
    /// Returns the COUNTs discarded, in the order they were held, so a caller can
    /// log or count them. A discarded SDU whose PDU already went to RLC would be
    /// "indicated to lower layers" (§5.3); here none has, see [`psi_discard`].
    pub fn discard_expired(&mut self, now_ms: u64) -> Vec<u32> {
        self.pdu_sets.age_out(now_ms, self.config.discard_timer_ms);
        // `saturating_sub`, because a caller passing a `now_ms` earlier than the
        // arming instant must not wrap into a huge elapsed time and discard
        // everything.
        let expired = |pending: &PendingSdu| {
            pending
                .timer_ms
                .is_some_and(|timer_ms| now_ms.saturating_sub(pending.armed_at_ms) >= timer_ms)
        };
        let mut sets: BTreeSet<u32> = BTreeSet::new();
        let mut set_entries: Vec<PendingSet> = Vec::new();
        if self.psi.pdu_set_discard {
            for pending in self.tx_pending.iter().filter(|p| expired(p)) {
                if let Some(set) = pending.set {
                    if sets.insert(set.set_id) {
                        set_entries.push(set);
                    }
                }
            }
        }
        let mut discarded = Vec::new();
        let mut low_timer_expired = false;
        let counters = &mut self.psi_counters;
        self.tx_pending.retain(|pending| {
            let own = expired(pending);
            let with_set = pending.set.is_some_and(|set| sets.contains(&set.set_id));
            if !(own || with_set) {
                return true;
            }
            low_timer_expired |= own && pending.low_timer;
            discarded.push(pending.count);
            if let Some(set) = pending.set {
                if set.low_importance {
                    counters.discarded_low += 1;
                } else {
                    counters.discarded_high += 1;
                }
            }
            false
        });
        for set in set_entries {
            let evicted = self.pdu_sets.mark_discarded(set, now_ms);
            self.psi_counters.set_table_evictions += u64::from(evicted);
            self.psi_counters.discarded_sets += 1;
        }
        if discarded.is_empty() {
            return discarded;
        }
        self.discarded_on_expiry += discarded.len() as u64;
        self.trigger_sn_gap_report(&discarded);
        match self.config.discard_timer_ms {
            Some(timer_ms) if !low_timer_expired && sets.is_empty() => {
                debug!(
                    "PDCP TX: discardTimer expired for COUNT(s) {discarded:?} after {timer_ms} ms"
                );
            }
            _ => debug!(
                "PDCP TX: discardTimer or discardTimerForLowImportance expired, COUNT(s) \
                 {discarded:?} discarded, {} PDU Set(s) whole",
                sets.len()
            ),
        }
        discarded
    }

    /// Trigger and compile a PDCP SN gap report for SDUs just discarded per
    /// §5.3 (§5.16.1), when `sn-GapReport` is configured.
    ///
    /// §5.16.1 triggers one when "there is at least one stored PDCP SDU(s) which
    /// is associated with a COUNT value larger than the COUNT value associated
    /// to the discarded PDCP SDU(s)": a later SDU the receiver would otherwise
    /// hold behind the gap. Its third condition, that the discarded SDUs "have
    /// not been submitted by any RLC entity to lower layers", always holds here:
    /// a pending SDU has not even reached RLC. One report per discard (NOTE 1
    /// leaves the frequency to the UE).
    fn trigger_sn_gap_report(&mut self, discarded: &[u32]) {
        if !self.config.sn_gap_report {
            return;
        }
        let Some(&first) = discarded.iter().min() else {
            return;
        };
        if !self.tx_pending.iter().any(|pending| pending.count > first) {
            trace!("PDCP TX: COUNT(s) {discarded:?} discarded with no later SDU held, no SN gap report");
            return;
        }
        let Some(report) = SnGapReport::compile(discarded) else {
            return;
        };
        debug!(
            "PDCP TX: SN gap report for COUNT(s) {discarded:?}: FDC {}, {}-octet Discard Bitmap",
            report.fdc,
            report.bitmap.len()
        );
        self.tx_control.push(report.encode());
        self.sn_gap_reports_sent += 1;
    }

    /// Encode a data-PDU header (TS 38.323 §6.2.2.2 / §6.2.2.3).
    ///
    /// D/C is 1 for a data PDU; the reserved bits are zero. The SN is big-endian
    /// across the header octets, which is what puts its most significant bits in
    /// the first octet alongside D/C.
    fn encode_header(sn_size: PdcpSnSize, sn: u32) -> Vec<u8> {
        const DATA_PDU: u8 = 0x80;
        match sn_size {
            PdcpSnSize::Sn12 => {
                // Octet 1: D/C | R R R | SN[11:8];  octet 2: SN[7:0].
                vec![DATA_PDU | ((sn >> 8) & 0x0F) as u8, (sn & 0xFF) as u8]
            }
            PdcpSnSize::Sn18 => {
                // Octet 1: D/C | R R R R R | SN[17:16]; octets 2-3: SN[15:0].
                vec![
                    DATA_PDU | ((sn >> 16) & 0x03) as u8,
                    ((sn >> 8) & 0xFF) as u8,
                    (sn & 0xFF) as u8,
                ]
            }
        }
    }

    /// Read the SN out of a data-PDU header, or report why it cannot be read.
    fn decode_header(sn_size: PdcpSnSize, pdu: &[u8]) -> Result<u32, PdcpReceiveError> {
        if pdu.len() < sn_size.header_len() {
            return Err(PdcpReceiveError::Truncated);
        }
        if pdu[0] & 0x80 == 0 {
            return Err(PdcpReceiveError::ControlPdu);
        }
        Ok(match sn_size {
            PdcpSnSize::Sn12 => (u32::from(pdu[0] & 0x0F) << 8) | u32::from(pdu[1]),
            PdcpSnSize::Sn18 => {
                (u32::from(pdu[0] & 0x03) << 16) | (u32::from(pdu[1]) << 8) | u32::from(pdu[2])
            }
        })
    }

    // ========================================================================
    // Receive (TS 38.323 §5.2.2)
    // ========================================================================

    /// Handle a PDCP data PDU from lower layers (§5.2.2.1).
    ///
    /// Returns the SDUs now deliverable to upper layers, **in COUNT order** —
    /// possibly empty when the PDU filled no gap, and possibly several when it
    /// filled one.
    ///
    /// A PDCP SN gap report (a control PDU, §6.2.3.5) is handled here too
    /// (§5.16.2): the SDUs it releases are returned the same way.
    ///
    /// # Errors
    /// Returns [`PdcpReceiveError`] when the PDU is not deliverable at all: it is
    /// truncated, it is a control PDU other than an SN gap report, it is older
    /// than `RX_DELIV`, or it duplicates one already received. Each is a
    /// *discard* in the spec's terms, and each is reported rather than silently
    /// dropped so a caller can count it.
    pub fn receive_pdu(
        &mut self,
        pdu: &[u8],
        now_ms: u64,
    ) -> Result<Vec<Vec<u8>>, PdcpReceiveError> {
        if sn_gap_report::control_pdu_type(pdu) == Some(sn_gap_report::PDU_TYPE_SN_GAP_REPORT) {
            let report = SnGapReport::decode(pdu).map_err(|_| PdcpReceiveError::Truncated)?;
            return Ok(self.receive_sn_gap_report(&report, now_ms));
        }
        let sn_size = self.config.sn_size;
        let rcvd_sn = Self::decode_header(sn_size, pdu)?;
        let Some(rcvd_count) = self.rcvd_count(rcvd_sn) else {
            // Of the hyperframe before the first one, so of no COUNT at all (#940)
            self.discarded_out_of_window += 1;
            return Err(PdcpReceiveError::BelowDeliveryWindow);
        };

        if rcvd_count < self.rx_deliv {
            self.discarded_out_of_window += 1;
            return Err(PdcpReceiveError::BelowDeliveryWindow);
        }
        if self.rx_buffer.contains_key(&rcvd_count) {
            self.discarded_duplicates += 1;
            return Err(PdcpReceiveError::Duplicate);
        }

        // §5.2.2.1 orders this after the window and duplicate checks and before
        // the SDU is buffered: deciphering a PDU that is about to be discarded
        // anyway would burn a COUNT's keystream, and buffering one that failed
        // integrity would deliver it when the gap ahead of it closed.
        let sdu = match &self.security {
            Some(s) => match s.security.unprotect(
                rcvd_count,
                s.bearer,
                s.rx_direction(),
                pdu,
                sn_size.header_len(),
            ) {
                Ok(sdu) => sdu,
                Err(e) => {
                    // Counted with the other discards so a caller sees it at all,
                    // and warned rather than traced because on a correctly
                    // configured pair this cannot happen.
                    self.discarded_integrity_failures += 1;
                    warn!(
                        "PDCP RX: integrity verification failed at COUNT {rcvd_count},                          discarding the PDU: {e}"
                    );
                    return Err(PdcpReceiveError::IntegrityFailure(e));
                }
            },
            None => pdu[sn_size.header_len()..].to_vec(),
        };
        self.rx_buffer.insert(rcvd_count, sdu);

        if rcvd_count >= self.rx_next {
            self.rx_next = rcvd_count.wrapping_add(1);
        }

        let mut delivered = Vec::new();
        if rcvd_count == self.rx_deliv {
            // Deliver every consecutively-numbered SDU from RX_DELIV upward, then
            // advance RX_DELIV to the first COUNT still missing.
            delivered = self.drain_consecutive_from(self.rx_deliv);
        }

        // §5.2.2.1: stop t-Reordering when the gap it was started for has closed,
        // then start it again if a gap remains. Both in that order, because a
        // single PDU can close one gap and reveal another.
        if self.t_reordering_running() && self.rx_deliv >= self.rx_reord {
            self.stop_t_reordering();
        }
        if !self.t_reordering_running() && self.rx_deliv < self.rx_next {
            self.rx_reord = self.rx_next;
            self.start_t_reordering(now_ms);
        }

        Ok(delivered)
    }

    /// Act on a received PDCP SN gap report (§5.16.2); returns the SDUs it
    /// releases, in COUNT order.
    ///
    /// Each reported COUNT is "considered as discarded", and only those from
    /// `RX_DELIV` up to `RX_DELIV + Window_Size` are kept: one below `RX_DELIV`
    /// is already behind delivery, and one past the window is no COUNT a data
    /// PDU could arrive at (§5.2.2.1), so keeping it would only grow the set.
    /// Then, if any remain, `RX_NEXT` moves past the last of them, and if
    /// `RX_DELIV` is one of them, delivery runs on through the stored and the
    /// discarded COUNTs to the first that is neither. `t-Reordering` is stopped
    /// and restarted as after a data PDU.
    fn receive_sn_gap_report(&mut self, report: &SnGapReport, now_ms: u64) -> Vec<Vec<u8>> {
        self.sn_gap_reports_received += 1;
        let window = self.config.sn_size.window_size();
        let reported = report.discarded_counts();
        let in_window: Vec<u32> = reported
            .iter()
            .copied()
            .filter(|&count| count >= self.rx_deliv && count - self.rx_deliv < window)
            .collect();
        debug!(
            "PDCP RX: SN gap report, FDC {}, {} COUNT(s) discarded, {} at or past RX_DELIV {} \
             and in the window",
            report.fdc,
            reported.len(),
            in_window.len(),
            self.rx_deliv
        );
        // `in_window` is ascending, as `discarded_counts` is.
        let Some(&largest) = in_window.last() else {
            return Vec::new();
        };
        self.rx_discarded.extend(in_window);
        if self.rx_next <= largest {
            self.rx_next = largest.wrapping_add(1);
        }
        let mut delivered = Vec::new();
        if self.rx_discarded.contains(&self.rx_deliv) {
            delivered = self.drain_consecutive_from(self.rx_deliv);
        }
        if self.t_reordering_running() && self.rx_deliv >= self.rx_reord {
            self.stop_t_reordering();
        }
        if !self.t_reordering_running() && self.rx_deliv < self.rx_next {
            self.rx_reord = self.rx_next;
            self.start_t_reordering(now_ms);
        }
        delivered
    }

    /// Drive `t-Reordering` (§5.2.2.2).
    ///
    /// Returns the SDUs flushed by an expiry, empty when the timer is not running
    /// or has not expired. Called from whatever the caller already ticks; the
    /// entity has no timer of its own to fire.
    pub fn poll_t_reordering(&mut self, now_ms: u64) -> Vec<Vec<u8>> {
        let Some(started) = self.t_reordering_started_ms else {
            return Vec::new();
        };
        let Some(timer_ms) = self.config.t_reordering_ms else {
            return Vec::new();
        };
        if now_ms.saturating_sub(started) < timer_ms {
            return Vec::new();
        }

        // Everything below RX_REORD is given up on and delivered, then everything
        // consecutively numbered from RX_REORD.
        let mut delivered: Vec<Vec<u8>> = Vec::new();
        let below: Vec<u32> = self
            .rx_buffer
            .range(..self.rx_reord)
            .map(|(count, _)| *count)
            .collect();
        for count in below {
            if let Some(sdu) = self.rx_buffer.remove(&count) {
                delivered.push(sdu);
            }
        }
        // Discarded COUNTs below RX_REORD are given up on with the rest.
        self.rx_discarded = self.rx_discarded.split_off(&self.rx_reord);
        // RX_DELIV moves to the first COUNT at or after RX_REORD that is missing,
        // which `drain_consecutive_from` assigns -- it returns having set RX_DELIV
        // to the first COUNT it could not deliver, and that is exactly the spec's
        // "first PDCP SDU which has not been delivered ... with COUNT >= RX_REORD".
        delivered.extend(self.drain_consecutive_from(self.rx_reord));

        self.stop_t_reordering();
        if self.rx_deliv < self.rx_next {
            self.rx_reord = self.rx_next;
            self.start_t_reordering(now_ms);
        }

        if !delivered.is_empty() {
            debug!(
                "PDCP RX: t-Reordering expired, flushed {} SDU(s); RX_DELIV now {}",
                delivered.len(),
                self.rx_deliv
            );
        }
        delivered
    }

    /// Deliver the consecutive run starting at `from`, advancing `RX_DELIV` to the
    /// first COUNT that is missing.
    ///
    /// "Consecutively associated COUNT value(s) include COUNT value(s) of both
    /// the stored PDCP SDU(s) and PDCP SDU(s) which are considered as discarded
    /// as specified in clause 5.16.2" (§5.2.2.1, §5.2.2.2, §5.16.2): a COUNT a
    /// gap report named continues the run without delivering anything, and
    /// `RX_DELIV` lands on the first COUNT neither stored nor discarded.
    fn drain_consecutive_from(&mut self, from: u32) -> Vec<Vec<u8>> {
        let mut delivered = Vec::new();
        let mut count = from;
        loop {
            let discarded = self.rx_discarded.remove(&count);
            if let Some(sdu) = self.rx_buffer.remove(&count) {
                delivered.push(sdu);
            } else if !discarded {
                break;
            }
            count = count.wrapping_add(1);
        }
        self.rx_deliv = count;
        delivered
    }

    /// `RCVD_COUNT` from `RCVD_SN` (§5.2.2.1), which is where the HFN is inferred.
    ///
    /// The three-way comparison against `SN(RX_DELIV) +/- Window_Size` is the
    /// spec's own, and it is what makes an SN that has wrapped resolve to the
    /// *next* hyper-frame rather than to a COUNT far in the past.
    ///
    /// `None` when the HFN would be the one before 0.
    fn rcvd_count(&self, rcvd_sn: u32) -> Option<u32> {
        let sn_bits = self.config.sn_size.bits();
        let window = self.config.sn_size.window_size();
        let sn_modulus = self.config.sn_size.sn_modulus();

        let sn_deliv = self.rx_deliv % sn_modulus;
        let hfn_deliv = self.rx_deliv >> sn_bits;

        let rcvd_hfn = if rcvd_sn + window < sn_deliv {
            // RCVD_SN < SN(RX_DELIV) - Window_Size, without underflowing.
            hfn_deliv.wrapping_add(1)
        } else if rcvd_sn >= sn_deliv.saturating_add(window) {
            hfn_deliv.checked_sub(1)?
        } else {
            hfn_deliv
        };

        Some((rcvd_hfn << sn_bits) | rcvd_sn)
    }

    fn start_t_reordering(&mut self, now_ms: u64) {
        if self.config.t_reordering_ms.is_none() {
            // Not configured: a gap waits indefinitely rather than being flushed
            // on a timer the operator did not ask for.
            trace!(
                "PDCP RX: gap at RX_DELIV {} with no t-Reordering configured",
                self.rx_deliv
            );
            return;
        }
        self.t_reordering_started_ms = Some(now_ms);
        trace!(
            "PDCP RX: t-Reordering started, RX_REORD {} (RX_DELIV {})",
            self.rx_reord,
            self.rx_deliv
        );
    }

    fn stop_t_reordering(&mut self) {
        self.t_reordering_started_ms = None;
    }

    /// Flush the reordering buffer and reset receive state, delivering everything
    /// held in COUNT order.
    ///
    /// For a bearer release: TS 38.323 §5.1.2 delivers stored SDUs upward rather
    /// than dropping them, because the data arrived and only the ordering
    /// guarantee is being abandoned.
    pub fn flush_receive(&mut self) -> Vec<Vec<u8>> {
        let delivered: Vec<Vec<u8>> = std::mem::take(&mut self.rx_buffer).into_values().collect();
        if !delivered.is_empty() {
            warn!(
                "PDCP RX: flushing {} buffered SDU(s) out of order on release",
                delivered.len()
            );
        }
        self.rx_deliv = self.rx_next;
        self.rx_discarded.clear();
        self.stop_t_reordering();
        delivered
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entity() -> Pdcp {
        // Short timers, stated explicitly: these tests are about the MECHANISM at
        // its boundaries, and riding the production defaults would make every
        // boundary assertion re-break whenever a default is retuned.
        Pdcp::new(PdcpConfig {
            sn_size: PdcpSnSize::Sn12,
            discard_timer_ms: Some(100),
            t_reordering_ms: Some(50),
            sn_gap_report: false,
        })
    }

    /// A test that the PRODUCTION defaults are internally consistent, which the
    /// short-timer entity above deliberately cannot check.
    #[test]
    fn the_default_t_reordering_exceeds_the_rlc_am_recovery_cycle() {
        let config = PdcpConfig::default();
        let t_reordering = config.t_reordering_ms.expect("a default t-Reordering");
        // The 500 ms task tick drives both the RLC STATUS report and the
        // retransmission, so a recovery needs at least two of them. A t-Reordering
        // below that makes PDCP discard the PDU ARQ just recovered.
        assert!(
            t_reordering >= 1_000,
            "t-Reordering {t_reordering} ms is shorter than the RLC AM recovery cycle"
        );
        // And the discard timer must not bin an SDU the receiver is still waiting
        // for -- otherwise a retransmission has nothing left to retransmit.
        let discard = config.discard_timer_ms.expect("a default discardTimer");
        assert!(
            discard >= 500,
            "discardTimer {discard} ms is shorter than the tick that drains the queue"
        );
    }

    /// Build the PDU a transmitter would produce for `sn`, carrying `payload`.
    fn pdu(sn_size: PdcpSnSize, sn: u32, payload: &[u8]) -> Vec<u8> {
        let mut p = Pdcp::encode_header(sn_size, sn);
        p.extend_from_slice(payload);
        p
    }

    // ---- re-establishment (§5.1.2, #315) ----

    /// After 2100 SDUs (past half the 12-bit SN space) a re-established entity
    /// talks to a fresh peer again: TX restarts at COUNT 0, RX accepts COUNT 0,
    /// held SDUs are delivered, and the installed security is kept.
    #[test]
    fn a_reestablished_entity_restarts_its_counts_and_keeps_its_keys() {
        let mut e = entity();
        for i in 0..2100u32 {
            let sn = i % PdcpSnSize::Sn12.sn_modulus();
            e.receive_pdu(&pdu(PdcpSnSize::Sn12, sn, &[1]), 0).unwrap();
            e.submit_sdu(&[2], 0);
        }
        e.take_transmittable(0);
        assert_eq!(e.rx_deliv(), 2100);
        assert_eq!(e.tx_count_for_next_sdu(), 2100);
        // A gap, so one SDU is held for reordering.
        // SN 2101: SN == COUNT here because COUNT < 4096
        e.receive_pdu(&pdu(PdcpSnSize::Sn12, 2101, &[9]), 0)
            .unwrap();
        assert_eq!(e.buffered_count(), 1);
        // A fresh peer's first PDU (SN 0) is not delivered: past half the SN space
        // it reads as COUNT 4096 -- far in the future -- and waits behind the gap.
        let fresh = e.receive_pdu(&pdu(PdcpSnSize::Sn12, 0, &[3]), 0);
        assert!(matches!(&fresh, Ok(d) if d.is_empty()), "{fresh:?}");

        let sec = PdcpSecurity {
            security: UpSecurity::new([1; 16], [2; 16], 2, Some(2)).unwrap(),
            bearer: 0,
            tx_direction: 1,
        };
        e.set_security(Some(sec));
        let held = e.reestablish();
        assert_eq!(
            held,
            vec![vec![9], vec![3]],
            "held SDUs are delivered in COUNT order"
        );
        assert_eq!(e.tx_count_for_next_sdu(), 0);
        assert_eq!((e.rx_next(), e.rx_deliv(), e.rx_reord()), (0, 0, 0));
        assert!(!e.t_reordering_running());
        assert!(e.security().is_some(), "the keys stay");
    }

    /// #364 review, TS 38.323 §5.1.2: SDUs that had an SN but were not yet
    /// submitted to lower layers are transmitted again after the re-establishment,
    /// in their old COUNT order, under new COUNTs from 0, and keep their
    /// discardTimer.
    #[test]
    fn a_reestablishment_transmits_the_unsent_sdus_again() {
        let mut e = Pdcp::new(PdcpConfig {
            discard_timer_ms: Some(100),
            ..PdcpConfig::default()
        });
        for _ in 0..5 {
            e.submit_sdu(&[0], 0);
        }
        e.take_transmittable(0); // COUNT 0..4 went to RLC
        e.submit_sdu(&[0xA], 10);
        e.submit_sdu(&[0xB], 10); // COUNT 5, 6: SN assigned, not yet submitted
        e.reestablish();
        assert_eq!(e.tx_count_for_next_sdu(), 2, "re-sent at COUNT 0 and 1");
        let sent = e.take_transmittable(20);
        assert_eq!(
            sent,
            vec![
                pdu(PdcpSnSize::Sn12, 0, &[0xA]),
                pdu(PdcpSnSize::Sn12, 1, &[0xB])
            ]
        );
        // The discardTimer was not restarted: armed at 10, it expires at 110.
        e.submit_sdu(&[0xC], 10);
        e.reestablish();
        assert!(
            e.take_transmittable(110).is_empty(),
            "discarded on the original timer"
        );
    }

    // ---- header and SN/COUNT (§5.2.1, §6.2.2.2/§6.2.2.3) ----

    #[test]
    fn a_twelve_bit_header_carries_the_data_bit_and_the_sn_big_endian() {
        // Octet 1: D/C=1, R R R = 0, SN[11:8];  octet 2: SN[7:0].
        assert_eq!(Pdcp::encode_header(PdcpSnSize::Sn12, 0), vec![0x80, 0x00]);
        assert_eq!(Pdcp::encode_header(PdcpSnSize::Sn12, 1), vec![0x80, 0x01]);
        assert_eq!(
            Pdcp::encode_header(PdcpSnSize::Sn12, 0x0FFF),
            vec![0x8F, 0xFF]
        );
        assert_eq!(
            Pdcp::encode_header(PdcpSnSize::Sn12, 0x0100),
            vec![0x81, 0x00]
        );
        // The reserved bits stay zero.
        for sn in [0u32, 5, 0x0ABC, 0x0FFF] {
            assert_eq!(
                Pdcp::encode_header(PdcpSnSize::Sn12, sn)[0] & 0x70,
                0,
                "reserved bits must be zero for SN {sn}"
            );
        }
    }

    #[test]
    fn an_eighteen_bit_header_is_three_octets_with_two_sn_bits_in_the_first() {
        assert_eq!(
            Pdcp::encode_header(PdcpSnSize::Sn18, 0x3FFFF),
            vec![0x83, 0xFF, 0xFF]
        );
        assert_eq!(
            Pdcp::encode_header(PdcpSnSize::Sn18, 0x10000),
            vec![0x81, 0x00, 0x00]
        );
        for sn in [0u32, 7, 0x1234, 0x3FFFF] {
            assert_eq!(
                Pdcp::encode_header(PdcpSnSize::Sn18, sn)[0] & 0x7C,
                0,
                "reserved bits must be zero for SN {sn}"
            );
        }
    }

    #[test]
    fn every_sn_round_trips_through_the_header() {
        for sn_size in [PdcpSnSize::Sn12, PdcpSnSize::Sn18] {
            // Every value for SN12; a spread for SN18, whose space is 262144.
            let candidates: Vec<u32> = match sn_size {
                PdcpSnSize::Sn12 => (0..sn_size.sn_modulus()).collect(),
                PdcpSnSize::Sn18 => (0..sn_size.sn_modulus()).step_by(97).collect(),
            };
            for sn in candidates {
                let encoded = Pdcp::encode_header(sn_size, sn);
                assert_eq!(encoded.len(), sn_size.header_len());
                assert_eq!(Pdcp::decode_header(sn_size, &encoded), Ok(sn), "SN {sn}");
            }
        }
    }

    #[test]
    fn a_control_pdu_and_a_truncated_pdu_are_reported_not_parsed() {
        // D/C = 0 is a control PDU.
        assert_eq!(
            Pdcp::decode_header(PdcpSnSize::Sn12, &[0x00, 0x01]),
            Err(PdcpReceiveError::ControlPdu)
        );
        // Shorter than its own header.
        assert_eq!(
            Pdcp::decode_header(PdcpSnSize::Sn12, &[0x80]),
            Err(PdcpReceiveError::Truncated)
        );
        assert_eq!(
            Pdcp::decode_header(PdcpSnSize::Sn18, &[0x80, 0x00]),
            Err(PdcpReceiveError::Truncated)
        );
    }

    #[test]
    fn transmit_assigns_a_monotonically_increasing_sn_and_count() {
        let mut pdcp = entity();
        for expected in 0..5u32 {
            assert_eq!(pdcp.tx_count_for_next_sdu(), expected);
            assert_eq!(pdcp.submit_sdu(b"payload", 0), expected);
        }
        let pdus = pdcp.take_transmittable(0);
        assert_eq!(pdus.len(), 5);
        for (expected_sn, pdu) in pdus.iter().enumerate() {
            assert_eq!(
                Pdcp::decode_header(PdcpSnSize::Sn12, pdu),
                Ok(expected_sn as u32)
            );
            assert_eq!(&pdu[2..], b"payload");
        }
    }

    #[test]
    fn the_count_keeps_counting_across_an_sn_wrap() {
        // The point of a 32-bit COUNT over a 12-bit SN: at SN wrap the COUNT must
        // continue rather than restart, or two different SDUs share one COUNT and
        // any COUNT-keyed security would reuse a keystream.
        let mut pdcp = entity();
        let modulus = PdcpSnSize::Sn12.sn_modulus();
        pdcp.tx_next = modulus - 1;

        let last_of_hfn0 = pdcp.submit_sdu(b"a", 0);
        let first_of_hfn1 = pdcp.submit_sdu(b"b", 0);
        assert_eq!(last_of_hfn0, modulus - 1);
        assert_eq!(first_of_hfn1, modulus, "COUNT continues past the SN wrap");

        let pdus = pdcp.take_transmittable(0);
        assert_eq!(
            Pdcp::decode_header(PdcpSnSize::Sn12, &pdus[0]),
            Ok(modulus - 1)
        );
        assert_eq!(
            Pdcp::decode_header(PdcpSnSize::Sn12, &pdus[1]),
            Ok(0),
            "the SN wraps even though the COUNT did not"
        );
        // And the wrap must happen in the ENCODER, not be papered over by this
        // decoder's own mask: a COUNT past the SN space must not leak its high bits
        // into the reserved field. Both ends here share the code, so a decode-side
        // mask hides the defect -- only the reserved bits expose it, and only they
        // are what a conformant peer would see.
        assert_eq!(
            pdus[1][0] & 0x70,
            0,
            "reserved bits must stay zero for a COUNT beyond the SN space, got {:#04x}",
            pdus[1][0]
        );
    }

    // ---- discardTimer (§5.2.1) ----

    #[test]
    fn a_stalled_sdu_is_discarded_when_its_discard_timer_expires() {
        let mut pdcp = entity(); // discardTimer 100 ms
        pdcp.submit_sdu(b"stalled", 1_000);
        pdcp.submit_sdu(b"fresh", 1_080);

        // At 1 099 ms neither has reached 100 ms of age.
        assert!(pdcp.discard_expired(1_099).is_empty());
        // At 1 100 ms the first has, exactly.
        assert_eq!(pdcp.discard_expired(1_100), vec![0]);
        assert_eq!(pdcp.discarded_on_expiry(), 1);

        // And the survivor is still transmittable, carrying its own payload.
        let pdus = pdcp.take_transmittable(1_100);
        assert_eq!(pdus.len(), 1);
        assert_eq!(&pdus[0][2..], b"fresh");
    }

    #[test]
    fn a_discarded_sdu_does_not_reach_rlc_at_all() {
        // The claim that matters: the discard happens BEFORE submission, so a
        // draining caller never sees the PDU.
        let mut pdcp = entity();
        pdcp.submit_sdu(b"stalled", 0);
        let pdus = pdcp.take_transmittable(500);
        assert!(
            pdus.is_empty(),
            "an SDU whose discardTimer expired must not be handed to RLC"
        );
        assert_eq!(pdcp.discarded_on_expiry(), 1);
    }

    #[test]
    fn a_discarded_count_is_not_reused_by_the_next_sdu() {
        // §5.2.1 NOTE 1: the COUNT is associated when the SDU arrives from upper
        // layers. Reusing a discarded COUNT would give two SDUs one COUNT.
        let mut pdcp = entity();
        assert_eq!(pdcp.submit_sdu(b"doomed", 0), 0);
        assert_eq!(pdcp.discard_expired(1_000), vec![0]);
        assert_eq!(pdcp.submit_sdu(b"next", 1_000), 1, "COUNT 0 is spent");
    }

    #[test]
    fn an_unconfigured_discard_timer_never_discards() {
        let mut pdcp = Pdcp::new(PdcpConfig {
            discard_timer_ms: None,
            ..PdcpConfig::default()
        });
        pdcp.submit_sdu(b"kept", 0);
        assert!(pdcp.discard_expired(u64::MAX / 2).is_empty());
        assert_eq!(pdcp.take_transmittable(u64::MAX / 2).len(), 1);
    }

    #[test]
    fn a_now_earlier_than_the_arming_instant_does_not_discard_everything() {
        // A saturating subtraction, not a wrapping one: an unsigned wrap here
        // would read as an enormous elapsed time and bin the whole queue.
        let mut pdcp = entity();
        pdcp.submit_sdu(b"kept", 10_000);
        assert!(pdcp.discard_expired(5_000).is_empty());
    }

    // ---- in-order delivery and reordering (§5.2.2.1) ----

    #[test]
    fn in_order_pdus_are_delivered_immediately_and_in_order() {
        let mut pdcp = entity();
        for sn in 0..4u32 {
            let delivered = pdcp
                .receive_pdu(&pdu(PdcpSnSize::Sn12, sn, &[sn as u8]), 0)
                .expect("deliverable");
            assert_eq!(delivered, vec![vec![sn as u8]]);
        }
        assert_eq!(pdcp.rx_deliv(), 4);
        assert!(!pdcp.t_reordering_running(), "no gap, no timer");
        assert_eq!(pdcp.buffered_count(), 0);
    }

    #[test]
    fn out_of_order_pdus_are_released_in_count_order_once_the_gap_is_filled() {
        let mut pdcp = entity();

        // SN 1 and 2 arrive first: held, nothing delivered, and t-Reordering runs.
        assert!(pdcp
            .receive_pdu(&pdu(PdcpSnSize::Sn12, 1, b"one"), 0)
            .expect("accepted")
            .is_empty());
        assert!(pdcp
            .receive_pdu(&pdu(PdcpSnSize::Sn12, 2, b"two"), 0)
            .expect("accepted")
            .is_empty());
        assert!(pdcp.t_reordering_running(), "a gap must start t-Reordering");
        assert_eq!(pdcp.buffered_count(), 2);

        // SN 0 closes the gap: all three come out, in order.
        let delivered = pdcp
            .receive_pdu(&pdu(PdcpSnSize::Sn12, 0, b"zero"), 0)
            .expect("accepted");
        assert_eq!(
            delivered,
            vec![b"zero".to_vec(), b"one".to_vec(), b"two".to_vec()]
        );
        assert_eq!(pdcp.rx_deliv(), 3);
        assert!(!pdcp.t_reordering_running(), "the gap closed");
        assert_eq!(pdcp.buffered_count(), 0);
    }

    #[test]
    fn a_duplicate_and_an_already_delivered_pdu_are_discarded() {
        let mut pdcp = entity();
        pdcp.receive_pdu(&pdu(PdcpSnSize::Sn12, 0, b"zero"), 0)
            .expect("accepted");

        // Already delivered, so below RX_DELIV.
        assert_eq!(
            pdcp.receive_pdu(&pdu(PdcpSnSize::Sn12, 0, b"zero"), 0),
            Err(PdcpReceiveError::BelowDeliveryWindow)
        );
        assert_eq!(pdcp.discarded_out_of_window(), 1);

        // Buffered but not yet delivered, so a true duplicate.
        pdcp.receive_pdu(&pdu(PdcpSnSize::Sn12, 2, b"two"), 0)
            .expect("accepted");
        assert_eq!(
            pdcp.receive_pdu(&pdu(PdcpSnSize::Sn12, 2, b"two"), 0),
            Err(PdcpReceiveError::Duplicate)
        );
        assert_eq!(pdcp.discarded_duplicates(), 1);
    }

    #[test]
    fn a_replayed_payload_cannot_overwrite_a_buffered_one() {
        // A duplicate is DISCARDED, not stored: if the second copy replaced the
        // first, a peer could rewrite buffered data by resending an SN.
        let mut pdcp = entity();
        pdcp.receive_pdu(&pdu(PdcpSnSize::Sn12, 1, b"original"), 0)
            .expect("accepted");
        let _ = pdcp.receive_pdu(&pdu(PdcpSnSize::Sn12, 1, b"replaced"), 0);

        let delivered = pdcp
            .receive_pdu(&pdu(PdcpSnSize::Sn12, 0, b"zero"), 0)
            .expect("accepted");
        assert_eq!(delivered, vec![b"zero".to_vec(), b"original".to_vec()]);
    }

    // ---- t-Reordering (§5.2.2.2) ----

    #[test]
    fn t_reordering_expiry_flushes_stored_sdus_up_to_the_reordering_point() {
        let mut pdcp = entity(); // t-Reordering 50 ms

        // SN 1, 2 arrive at t=0 with SN 0 missing; SN 3 at t=10.
        pdcp.receive_pdu(&pdu(PdcpSnSize::Sn12, 1, b"one"), 0)
            .expect("accepted");
        pdcp.receive_pdu(&pdu(PdcpSnSize::Sn12, 2, b"two"), 0)
            .expect("accepted");
        pdcp.receive_pdu(&pdu(PdcpSnSize::Sn12, 3, b"three"), 10)
            .expect("accepted");
        // RX_REORD is set to RX_NEXT when t-Reordering STARTS and not touched
        // afterwards (§5.2.2.1 updates it only on a (re)start), so it is 2 -- the
        // RX_NEXT at the moment SN 1 revealed the gap -- and not 4.
        assert_eq!(pdcp.rx_reord(), 2);

        // Not yet expired.
        assert!(pdcp.poll_t_reordering(49).is_empty());

        // At 50 ms: SN 0 is given up on, and 1..3 come out in order.
        let flushed = pdcp.poll_t_reordering(50);
        assert_eq!(
            flushed,
            vec![b"one".to_vec(), b"two".to_vec(), b"three".to_vec()]
        );
        assert_eq!(pdcp.rx_deliv(), 4);
        assert!(
            !pdcp.t_reordering_running(),
            "no gap remains, so no new timer"
        );
    }

    #[test]
    fn t_reordering_restarts_when_a_gap_remains_after_a_flush() {
        let mut pdcp = entity();
        // Missing 0; have 1. Then missing 2; have 3.
        pdcp.receive_pdu(&pdu(PdcpSnSize::Sn12, 1, b"one"), 0)
            .expect("accepted");
        pdcp.receive_pdu(&pdu(PdcpSnSize::Sn12, 3, b"three"), 0)
            .expect("accepted");

        // RX_REORD is 2: the RX_NEXT at the moment SN 1 revealed the first gap.
        assert_eq!(pdcp.rx_reord(), 2);

        // The expiry gives up on SN 0 and delivers everything below RX_REORD --
        // SN 1 only. SN 2 is still missing, so SN 3 stays buffered and a NEW timer
        // starts for the remaining gap. This is the behaviour that stops one
        // expiry from flushing the entire buffer regardless of later gaps.
        let flushed = pdcp.poll_t_reordering(50);
        assert_eq!(flushed, vec![b"one".to_vec()]);
        assert_eq!(pdcp.rx_deliv(), 2, "waiting for SN 2 now");
        assert_eq!(pdcp.buffered_count(), 1, "SN 3 is still held");
        assert!(
            pdcp.t_reordering_running(),
            "a gap remains, so the timer restarts"
        );
        assert_eq!(
            pdcp.rx_reord(),
            4,
            "RX_REORD advanced to RX_NEXT on the restart"
        );

        // The second expiry gives up on SN 2 and releases SN 3.
        let flushed = pdcp.poll_t_reordering(100);
        assert_eq!(flushed, vec![b"three".to_vec()]);
        assert_eq!(pdcp.rx_deliv(), 4);
        assert!(!pdcp.t_reordering_running(), "nothing left to wait for");
    }

    #[test]
    fn an_sdu_below_the_reordering_point_is_delivered_by_the_expiry() {
        // §5.2.2.2's first bullet: everything with COUNT < RX_REORD goes up, even
        // the SDUs that are not consecutive with RX_DELIV.
        let mut pdcp = entity();
        pdcp.receive_pdu(&pdu(PdcpSnSize::Sn12, 5, b"five"), 0)
            .expect("accepted");
        assert_eq!(pdcp.rx_reord(), 6);
        pdcp.receive_pdu(&pdu(PdcpSnSize::Sn12, 2, b"two"), 0)
            .expect("accepted");

        let flushed = pdcp.poll_t_reordering(50);
        assert_eq!(flushed, vec![b"two".to_vec(), b"five".to_vec()]);
        assert_eq!(pdcp.buffered_count(), 0);
    }

    #[test]
    fn an_unconfigured_t_reordering_waits_indefinitely_rather_than_flushing() {
        let mut pdcp = Pdcp::new(PdcpConfig {
            t_reordering_ms: None,
            ..PdcpConfig::default()
        });
        pdcp.receive_pdu(&pdu(PdcpSnSize::Sn12, 1, b"one"), 0)
            .expect("accepted");
        assert!(!pdcp.t_reordering_running());
        assert!(pdcp.poll_t_reordering(u64::MAX / 2).is_empty());
        assert_eq!(pdcp.buffered_count(), 1, "held, not flushed");
    }

    #[test]
    fn a_release_flush_delivers_what_is_held() {
        // §5.1.2: the data arrived; only the ordering guarantee is abandoned.
        let mut pdcp = entity();
        pdcp.receive_pdu(&pdu(PdcpSnSize::Sn12, 2, b"two"), 0)
            .expect("accepted");
        pdcp.receive_pdu(&pdu(PdcpSnSize::Sn12, 1, b"one"), 0)
            .expect("accepted");

        let flushed = pdcp.flush_receive();
        assert_eq!(flushed.len(), 2);
        assert!(!pdcp.t_reordering_running());
        assert_eq!(pdcp.buffered_count(), 0);
    }

    // ---- COUNT derivation across the SN wrap (§5.2.2.1) ----

    #[test]
    fn a_wrapped_sn_resolves_to_the_next_hyper_frame_not_a_past_count() {
        // The whole reason for the three-way Window_Size comparison. With
        // RX_DELIV just below the wrap, a small SN belongs to the NEXT hyper-frame.
        let modulus = PdcpSnSize::Sn12.sn_modulus();
        let mut pdcp = entity();
        pdcp.rx_deliv = modulus - 1;
        pdcp.rx_next = modulus - 1;

        assert_eq!(
            pdcp.rcvd_count(modulus - 1).unwrap(),
            modulus - 1,
            "the current frame"
        );
        assert_eq!(
            pdcp.rcvd_count(0).unwrap(),
            modulus,
            "SN 0 after the wrap is COUNT 4096, not COUNT 0"
        );
        assert_eq!(pdcp.rcvd_count(5), Some(modulus + 5));
    }

    /// #940: an SN of the hyperframe before the first one has no COUNT. The PDU is
    /// discarded, and the bearer goes on.
    #[test]
    fn an_sn_before_the_first_hyperframe_is_discarded_940() {
        for size in [PdcpSnSize::Sn12, PdcpSnSize::Sn18] {
            let mut pdcp = Pdcp::new(PdcpConfig {
                sn_size: size,
                ..PdcpConfig::default()
            });
            for sn in [size.window_size(), size.sn_modulus() - 1] {
                assert_eq!(
                    pdcp.receive_pdu(&pdu(size, sn, b"early"), 0),
                    Err(PdcpReceiveError::BelowDeliveryWindow),
                    "{size:?} SN {sn}"
                );
            }
            assert_eq!((pdcp.rx_next(), pdcp.buffered_count()), (0, 0));
            assert_eq!(pdcp.discarded_out_of_window(), 2);
            assert_eq!(
                pdcp.receive_pdu(&pdu(size, 0, b"first"), 0),
                Ok(vec![b"first".to_vec()])
            );
        }
    }

    #[test]
    fn an_sn_far_ahead_resolves_to_the_previous_hyper_frame() {
        // The other branch: with RX_DELIV early in a hyper-frame, an SN more than
        // a window ahead is a straggler from the previous one.
        let modulus = PdcpSnSize::Sn12.sn_modulus();
        let mut pdcp = entity();
        pdcp.rx_deliv = modulus + 2; // HFN 1, SN 2
        pdcp.rx_next = modulus + 2;

        assert_eq!(pdcp.rcvd_count(3), Some(modulus + 3), "same hyper-frame");
        // SN 4000 is far above SN(RX_DELIV) + Window_Size (2 + 2048).
        assert_eq!(
            pdcp.rcvd_count(4_000).unwrap(),
            4_000,
            "HFN 0, i.e. the previous frame"
        );
    }

    #[test]
    fn a_pdu_from_the_previous_hyper_frame_is_discarded_as_too_old() {
        // Following from the derivation above: such a COUNT is below RX_DELIV, and
        // delivering it would break in-order delivery.
        let modulus = PdcpSnSize::Sn12.sn_modulus();
        let mut pdcp = entity();
        pdcp.rx_deliv = modulus + 2;
        pdcp.rx_next = modulus + 2;

        assert_eq!(
            pdcp.receive_pdu(&pdu(PdcpSnSize::Sn12, 4_000, b"stale"), 0),
            Err(PdcpReceiveError::BelowDeliveryWindow)
        );
    }

    #[test]
    fn an_18_bit_entity_carries_its_own_header_length_end_to_end() {
        let mut tx = Pdcp::new(PdcpConfig {
            sn_size: PdcpSnSize::Sn18,
            ..PdcpConfig::default()
        });
        let mut rx = Pdcp::new(PdcpConfig {
            sn_size: PdcpSnSize::Sn18,
            ..PdcpConfig::default()
        });

        tx.submit_sdu(b"eighteen", 0);
        let pdus = tx.take_transmittable(0);
        assert_eq!(pdus[0].len(), 3 + b"eighteen".len());
        let delivered = rx.receive_pdu(&pdus[0], 0).expect("deliverable");
        assert_eq!(delivered, vec![b"eighteen".to_vec()]);
    }

    #[test]
    fn a_transmit_receive_pair_carries_payload_intact_and_in_order() {
        // The in-crate half of the end-to-end criterion: what one entity produces,
        // another accepts, in order, unchanged -- including when the network
        // reorders it.
        let mut tx = entity();
        let mut rx = entity();
        let payloads: Vec<Vec<u8>> = (0..6u8).map(|i| vec![i; 20]).collect();
        for payload in &payloads {
            tx.submit_sdu(payload, 0);
        }
        let mut pdus = tx.take_transmittable(0);
        // Deliver 2 and 3 swapped, which is what a reordering network does.
        pdus.swap(2, 3);

        let mut delivered = Vec::new();
        for pdu in &pdus {
            delivered.extend(rx.receive_pdu(pdu, 0).expect("deliverable"));
        }
        assert_eq!(delivered, payloads, "payload intact and back in order");
        assert_eq!(rx.buffered_count(), 0);
    }

    // --- The duplicate-suppression handover from RLC (issue #103) ---

    /// CRITERION 3 of issue #103: a replayed **complete** SDU is delivered twice by
    /// RLC — which has no SN on such a PDU to recognise a replay by — and PDCP
    /// discards the second copy on its own SN.
    ///
    /// The one test that spans both layers, and the reason #103 had to land after
    /// #33: removing the RLC SN before this entity existed would have reintroduced
    /// duplicate delivery with nothing to catch it.
    #[test]
    fn rlc_delivers_a_replayed_complete_sdu_twice_and_pdcp_passes_one() {
        use nextgsim_rlc::{RlcEntity, RlcMode, SnSize};

        let payload = vec![0x33u8; 24];

        // One PDCP PDU, carried whole by RLC.
        let mut pdcp_tx = Pdcp::new(PdcpConfig::default());
        pdcp_tx.submit_sdu(&payload, 0);
        let pdcp_pdu = pdcp_tx
            .take_transmittable(0)
            .pop()
            .expect("one PDU per SDU");

        let mut rlc_tx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        rlc_tx.submit_sdu(pdcp_pdu.clone());
        let rlc_pdu = rlc_tx.build_pdu(1500).expect("it fits whole");

        // RLC receives the SAME PDU twice and hands BOTH copies up: a conformant
        // complete-SDU UMD PDU has no SN, so there is nothing to dedupe on.
        let mut rlc_rx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        rlc_rx.receive_pdu(&rlc_pdu);
        rlc_rx.receive_pdu(&rlc_pdu);
        let mut from_rlc = Vec::new();
        while let Some(sdu) = rlc_rx.poll_reassembled() {
            from_rlc.push(sdu);
        }
        assert_eq!(
            from_rlc.len(),
            2,
            "RLC must deliver both copies -- it cannot tell them apart"
        );
        assert_eq!(from_rlc[0], pdcp_pdu);
        assert_eq!(from_rlc[1], pdcp_pdu);

        // PDCP passes the first and discards the second on its PDCP SN.
        let mut pdcp_rx = Pdcp::new(PdcpConfig::default());
        assert_eq!(
            pdcp_rx.receive_pdu(&from_rlc[0], 0),
            Ok(vec![payload.clone()]),
            "the first copy is delivered"
        );
        assert_eq!(
            pdcp_rx.receive_pdu(&from_rlc[1], 0),
            Err(PdcpReceiveError::BelowDeliveryWindow),
            "the second is discarded: its COUNT is below RX_DELIV"
        );
        assert_eq!(pdcp_rx.discarded_out_of_window(), 1);
    }

    // ========================================================================
    // User-plane security through the entity (issue #32)
    // ========================================================================

    const UP_KEY_ENC: [u8; 16] = [
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF,
        0x00,
    ];
    const UP_KEY_INT: [u8; 16] = [
        0xAB, 0xCD, 0xEF, 0x01, 0x23, 0x45, 0x67, 0x89, 0x98, 0x76, 0x54, 0x32, 0x10, 0xFE, 0xDC,
        0xBA,
    ];

    /// A pair of entities keyed identically, as the two ends of one DRB.
    fn secured_pair(integrity: Option<u8>) -> (Pdcp, Pdcp) {
        let mut ue = Pdcp::new(PdcpConfig::default());
        let mut gnb = Pdcp::new(PdcpConfig::default());
        let sec = || UpSecurity::new(UP_KEY_ENC, UP_KEY_INT, 2, integrity).expect("legal ids");
        ue.set_security(Some(PdcpSecurity {
            security: sec(),
            bearer: 0,
            tx_direction: DIRECTION_UPLINK,
        }));
        gnb.set_security(Some(PdcpSecurity {
            security: sec(),
            bearer: 0,
            tx_direction: DIRECTION_DOWNLINK,
        }));
        (ue, gnb)
    }

    /// #32, criterion 3 end to end through the entity: the UE's uplink PDUs are
    /// protected on the wire and the gNB's entity recovers them, with the COUNT
    /// taken from each entity's own state rather than signalled.
    #[test]
    fn a_secured_drb_round_trips_between_two_entities() {
        let (mut ue, mut gnb) = secured_pair(Some(2));
        let packets: [&[u8]; 3] = [b"first-ip-packet", b"second", b"third-one-here"];
        for (i, packet) in packets.iter().enumerate() {
            ue.submit_sdu(packet, 0);
            let pdus = ue.take_transmittable(0);
            assert_eq!(pdus.len(), 1);
            let pdu = &pdus[0];
            assert_eq!(
                pdu.len(),
                PdcpSnSize::Sn12.header_len() + packet.len() + MAC_I_LEN,
                "the PDU carries a header, the payload and a MAC-I"
            );
            assert!(
                !pdu.windows(packet.len()).any(|w| w == *packet),
                "packet {i} went out in the clear"
            );
            assert_eq!(
                gnb.receive_pdu(pdu, 0).expect("must verify and deliver"),
                vec![packet.to_vec()],
                "packet {i} must arrive intact"
            );
        }
        assert_eq!(gnb.discarded_integrity_failures(), 0);
    }

    /// An altered PDU is discarded by the entity and never reaches upper layers,
    /// and the reordering state does not advance past it.
    #[test]
    fn a_forged_pdu_is_discarded_by_the_entity_and_the_window_does_not_advance() {
        let (mut ue, mut gnb) = secured_pair(Some(2));
        ue.submit_sdu(b"good-packet", 0);
        let mut pdu = ue.take_transmittable(0).remove(0);
        let payload_start = PdcpSnSize::Sn12.header_len();
        pdu[payload_start] ^= 0x01;

        let result = gnb.receive_pdu(&pdu, 0);
        assert!(
            matches!(
                result,
                Err(PdcpReceiveError::IntegrityFailure(
                    UpSecurityError::IntegrityCheckFailed
                ))
            ),
            "expected an integrity failure, got {result:?}"
        );
        assert_eq!(gnb.discarded_integrity_failures(), 1);
        assert_eq!(
            gnb.buffered_count(),
            0,
            "a PDU that failed integrity must not be buffered, or it would be \
             delivered as soon as the gap ahead of it closed"
        );
        assert_eq!(
            gnb.rx_deliv(),
            0,
            "RX_DELIV must not advance past a discard"
        );
        assert!(
            !gnb.t_reordering_running(),
            "and no reordering timer should be waiting for it"
        );
    }

    /// A gNB entity whose peer is unsecured discards everything rather than
    /// delivering ciphertext upward. This is the failure mode that makes
    /// `up-security` a build-time feature: one end alone takes the data path down.
    #[test]
    fn a_secured_entity_rejects_an_unsecured_peers_pdus() {
        let (_, mut gnb) = secured_pair(Some(2));
        let mut unsecured = Pdcp::new(PdcpConfig::default());
        unsecured.submit_sdu(b"plain-packet", 0);
        let pdu = unsecured.take_transmittable(0).remove(0);
        assert!(
            gnb.receive_pdu(&pdu, 0).is_err(),
            "an unprotected PDU must not be accepted on a protected bearer"
        );
        assert_eq!(gnb.discarded_integrity_failures(), 1);
    }

    /// The two DIRECTION bits are derived from one another, so a pair configured as
    /// UE and gNB agrees while a pair configured the *same* way does not. Without
    /// this, both ends could be built with `tx_direction` downlink and every test
    /// above would still pass.
    #[test]
    fn two_entities_configured_with_the_same_direction_do_not_interoperate() {
        let mut a = Pdcp::new(PdcpConfig::default());
        let mut b = Pdcp::new(PdcpConfig::default());
        for e in [&mut a, &mut b] {
            e.set_security(Some(PdcpSecurity {
                security: UpSecurity::new(UP_KEY_ENC, UP_KEY_INT, 2, Some(2)).expect("legal ids"),
                bearer: 0,
                tx_direction: DIRECTION_UPLINK,
            }));
        }
        a.submit_sdu(b"packet", 0);
        let pdu = a.take_transmittable(0).remove(0);
        assert!(
            b.receive_pdu(&pdu, 0).is_err(),
            "two entities that both transmit uplink cannot verify each other, \
             so `rx_direction` must be the opposite of `tx_direction`"
        );
    }

    /// A DRB configured for ciphering without integrity carries no MAC-I, and the
    /// entity must not strip four octets of payload looking for one.
    #[test]
    fn a_ciphering_only_drb_delivers_the_whole_payload() {
        let (mut ue, mut gnb) = secured_pair(None);
        let packet = b"exactly-this-payload";
        ue.submit_sdu(packet, 0);
        let pdu = ue.take_transmittable(0).remove(0);
        assert_eq!(
            pdu.len(),
            PdcpSnSize::Sn12.header_len() + packet.len(),
            "no integrity means no MAC-I on the wire"
        );
        assert_eq!(
            gnb.receive_pdu(&pdu, 0).expect("must deliver"),
            vec![packet.to_vec()]
        );
    }

    /// Reordering still works through security: each PDU's COUNT is recovered from
    /// its own header, so an out-of-order arrival deciphers with the right keystream
    /// rather than the next expected one.
    #[test]
    fn out_of_order_protected_pdus_each_decipher_under_their_own_count() {
        let (mut ue, mut gnb) = secured_pair(Some(2));
        let mut wire = Vec::new();
        for packet in [b"aaa".as_slice(), b"bbb", b"ccc"] {
            ue.submit_sdu(packet, 0);
            wire.push(ue.take_transmittable(0).remove(0));
        }
        // Deliver 2, then 0, then 1.
        assert_eq!(
            gnb.receive_pdu(&wire[2], 0).expect("verifies"),
            Vec::<Vec<u8>>::new()
        );
        assert_eq!(
            gnb.receive_pdu(&wire[0], 0).expect("verifies"),
            vec![b"aaa".to_vec()]
        );
        assert_eq!(
            gnb.receive_pdu(&wire[1], 0).expect("verifies"),
            vec![b"bbb".to_vec(), b"ccc".to_vec()],
            "the buffered COUNT 2 must have deciphered under COUNT 2, not COUNT 0"
        );
        assert_eq!(gnb.discarded_integrity_failures(), 0);
    }

    /// Installing security does not rewind the COUNT, so a bearer that carried
    /// unprotected PDUs first cannot replay their COUNTs under keys.
    #[test]
    fn installing_security_does_not_rewind_the_count() {
        let mut ue = Pdcp::new(PdcpConfig::default());
        ue.submit_sdu(b"before", 0);
        let _ = ue.take_transmittable(0);
        assert_eq!(ue.tx_count_for_next_sdu(), 1);
        ue.set_security(Some(PdcpSecurity {
            security: UpSecurity::new(UP_KEY_ENC, UP_KEY_INT, 2, Some(2)).expect("legal ids"),
            bearer: 0,
            tx_direction: DIRECTION_UPLINK,
        }));
        assert_eq!(
            ue.tx_count_for_next_sdu(),
            1,
            "the first protected PDU must not reuse a COUNT an unprotected one spent"
        );
    }
}
