//! RLC entity — the stateful per-bearer RLC instance
//!
//! One `RlcEntity` is created per RLC bearer (per logical channel).
//! The same entity handles both the transmit and receive sides.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::num::{NonZeroU32, NonZeroU64, NonZeroU8};
use std::time::{Duration, Instant};

use tracing::{debug, trace, warn};

use crate::error::RlcError;
use crate::pdu::{RlcAmPdu, RlcStatusNack, RlcStatusPdu, RlcUmPdu, SegmentationInfo};
use crate::{RlcMode, SnSize};

/// Default `t-Reassembly` (TS 38.331 `t-Reassembly`, `ms50`).
///
/// A UM receiver with no `t-Reassembly` keeps a partially received SDU forever,
/// so the reassembly buffer grows without bound on a lossy channel; 50 ms is
/// well inside the enumerated range and far above the in-process RLS latency, so
/// a lossless path never sees it fire.
pub const DEFAULT_T_REASSEMBLY: Duration = Duration::from_millis(50);

/// Default `t-PollRetransmit` (TS 38.331 `t-PollRetransmit`, `ms45`).
///
/// The AM sender restarts it whenever it sends a poll; expiry means the STATUS
/// report never came back, so the poll is repeated. Without it a lost STATUS
/// report stalls the bearer permanently, because nothing else asks again.
pub const DEFAULT_T_POLL_RETRANSMIT: Duration = Duration::from_millis(45);

/// Default `t-StatusProhibit` (TS 38.331 `t-StatusProhibit`, `ms10`).
///
/// Bounds how often the receiver may answer with a STATUS report, so a bearer
/// losing many PDUs does not answer every poll with its own control PDU.
pub const DEFAULT_T_STATUS_PROHIBIT: Duration = Duration::from_millis(10);

/// Default `pollPDU` (TS 38.331 `PollPDU`, `p4`): a poll at least every 4 new
/// AMD PDUs (TS 38.322 §5.3.3.2).
///
/// `p4`, `kB1` and `t32` are what the gNB's DRB `RLC-Config` states (nextgsim-rrc
/// `drb_l2_config`), so an entity that is not given a configuration behaves as the
/// one that was advertised.
pub const DEFAULT_POLL_PDU: Option<NonZeroU32> = NonZeroU32::new(4);

/// Default `pollByte` (TS 38.331 `PollByte`, `kB1`), in bytes: a poll at least
/// every 1000 new data bytes (TS 38.322 §5.3.3.2). A TS 38.331 kByte is taken
/// as 1000 bytes. See [`DEFAULT_POLL_PDU`].
pub const DEFAULT_POLL_BYTE: Option<NonZeroU64> = NonZeroU64::new(1000);

/// Default `maxRetxThreshold` (TS 38.331 `UL-AM-RLC`, `t32`): the RETX_COUNT at
/// which the AM transmitter indicates to upper layers that max retransmission
/// has been reached (TS 38.322 §5.3.2). See [`DEFAULT_POLL_PDU`].
pub const DEFAULT_MAX_RETX_THRESHOLD: NonZeroU8 = match NonZeroU8::new(32) {
    Some(v) => v,
    None => unreachable!(),
};

/// The SDUs an AM entity holds behind a full transmitting window; one that
/// arrives when this many wait is dropped and counted
/// ([`RlcEntity::am_sdus_dropped`]).
///
/// The window fills only when acknowledgements stop, so this bounds the memory a
/// bearer takes while its peer is silent. It is `AM_Window_Size` of the 12-bit SN
/// the DRBs use (TS 38.322 §7.2): as much waiting as can be in flight.
pub const AM_TX_QUEUE_SDUS: usize = 2048;

/// The AM parameters RRC configures for one RLC entity (TS 38.331 `RLC-Config`,
/// TS 38.322 §7.3 timers and §7.4 configurable parameters).
///
/// Apply with [`RlcEntity::apply_am_config`]; read back with
/// [`RlcEntity::am_config`]. The field names are TS 38.331's. In `RLC-Config`
/// the transmitting side's parameters (`t_poll_retransmit`, `poll_pdu`,
/// `poll_byte`, `max_retx_threshold`) are in `UL-AM-RLC` for the UE, and the
/// receiving side's (`t_reassembly`, `t_status_prohibit`) in `DL-AM-RLC`; the
/// gNB's own entity takes the mirror image. Values are in the units the entity
/// uses: a duration for a timer, PDUs for `poll_pdu`, bytes for `poll_byte`
/// (TS 38.331 `kB25` is 25 000), and `None` for TS 38.331 `infinity` or an
/// absent timer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RlcAmConfig {
    /// `t-PollRetransmit` (TS 38.322 §5.3.3); `None` disables it.
    pub t_poll_retransmit: Option<Duration>,
    /// `pollPDU` (TS 38.322 §5.3.3.2); `None` is `infinity`.
    pub poll_pdu: Option<NonZeroU32>,
    /// `pollByte` in bytes (TS 38.322 §5.3.3.2); `None` is `infinity`.
    pub poll_byte: Option<NonZeroU64>,
    /// `maxRetxThreshold` (TS 38.322 §5.3.2): `t1` is 1, ..., `t32` is 32.
    pub max_retx_threshold: NonZeroU8,
    /// `t-Reassembly` (TS 38.322 §5.2.3.2); `None` disables it.
    pub t_reassembly: Option<Duration>,
    /// `t-StatusProhibit` (TS 38.322 §5.3.4); `None` disables it.
    pub t_status_prohibit: Option<Duration>,
}

impl Default for RlcAmConfig {
    /// The entity's defaults: the `DEFAULT_*` constants of this module.
    fn default() -> Self {
        Self {
            t_poll_retransmit: Some(DEFAULT_T_POLL_RETRANSMIT),
            poll_pdu: DEFAULT_POLL_PDU,
            poll_byte: DEFAULT_POLL_BYTE,
            max_retx_threshold: DEFAULT_MAX_RETX_THRESHOLD,
            t_reassembly: Some(DEFAULT_T_REASSEMBLY),
            t_status_prohibit: Some(DEFAULT_T_STATUS_PROHIBIT),
        }
    }
}

// ── Reassembly bookkeeping ───────────────────────────────────────────────────

/// One received segment waiting for reassembly
#[derive(Debug, Clone)]
pub struct RlcSegment {
    /// Byte offset of this segment within the original SDU
    pub offset: u16,
    /// Whether this is the last segment (so we know total length eventually)
    pub is_last: bool,
    /// Payload of this segment
    pub data: Vec<u8>,
}

/// State of one SDU being reassembled
#[derive(Debug)]
struct Reassembly {
    /// All received segments, keyed by byte offset
    segments: BTreeMap<u16, RlcSegment>,
    /// Known total length once the last segment arrives
    total_len: Option<usize>,
}

impl Reassembly {
    fn new() -> Self {
        Self {
            segments: BTreeMap::new(),
            total_len: None,
        }
    }

    /// Insert a segment. Returns `Err` when every byte of it was received
    /// before (TS 38.322 §5.2.3.2.2: such a byte segment is discarded).
    ///
    /// A segment may overlap ones already held: an AM retransmission is
    /// re-segmented to the grant at that moment (§5.3.2, #717), so its
    /// boundaries need not match the original transmission's. It is kept when
    /// it brings any new byte; reassembly takes each byte once.
    fn insert(&mut self, seg: RlcSegment) -> Result<(), RlcError> {
        let start = usize::from(seg.offset);
        let end = start + seg.data.len();
        if self.covers(start, end) {
            return Err(RlcError::DuplicateSegment {
                sn: 0, // caller fills in SN for the error message
                so: seg.offset,
            });
        }
        if seg.is_last {
            self.total_len = Some(end);
        }
        let longer = self
            .segments
            .get(&seg.offset)
            .is_none_or(|held| held.data.len() < seg.data.len());
        if longer {
            self.segments.insert(seg.offset, seg);
        }
        Ok(())
    }

    /// Whether bytes `[start, end)` are all held already.
    fn covers(&self, start: usize, end: usize) -> bool {
        let mut reached = start;
        for (offset, held) in &self.segments {
            let offset = usize::from(*offset);
            if offset > reached {
                break;
            }
            reached = reached.max(offset + held.data.len());
            if reached >= end {
                return true;
            }
        }
        reached >= end && end > start
    }

    /// Try to reassemble if we have a contiguous run from offset 0, taking
    /// each byte once where segments overlap.
    fn try_reassemble(&self) -> Option<Vec<u8>> {
        let total = self.total_len?;
        let mut sdu = Vec::with_capacity(total);
        for (offset, seg) in &self.segments {
            let offset = usize::from(*offset);
            if offset > sdu.len() {
                return None; // gap
            }
            let seg_end = offset + seg.data.len();
            if seg_end > sdu.len() {
                sdu.extend_from_slice(&seg.data[sdu.len() - offset..]);
            }
        }
        if sdu.len() == total {
            Some(sdu)
        } else {
            None
        }
    }
}

/// One AM RLC SDU sent and not yet acknowledged (TS 38.322 §5.3.2).
///
/// Kept whole, not as the PDUs it went out in: every segment of an SDU has the
/// same SN, so a store keyed by SN that held PDUs kept only the last segment
/// and a NACK resent only that (#717). A NACKed byte range is cut from the SDU
/// and re-segmented to the grant in force when it is retransmitted.
#[derive(Debug)]
struct AmTxSdu {
    /// The SDU
    sdu: Vec<u8>,
    /// How many bytes from its start have been submitted to lower layer
    sent: usize,
    /// Byte ranges `[start, end)` considered for retransmission and not yet
    /// resent: sorted, disjoint and within `sent`
    retx: Vec<(usize, usize)>,
}

impl AmTxSdu {
    /// Adds `[start, end)`, clipped to the bytes already submitted, to the
    /// ranges awaiting retransmission. Returns whether anything was added.
    fn add_retx(&mut self, start: usize, end: usize) -> bool {
        let end = end.min(self.sent);
        if start >= end {
            return false;
        }
        self.retx.push((start, end));
        self.retx.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(self.retx.len());
        for (s, e) in self.retx.drain(..) {
            match merged.last_mut() {
                Some(last) if s <= last.1 => last.1 = last.1.max(e),
                _ => merged.push((s, e)),
            }
        }
        self.retx = merged;
        true
    }
}

// ── RlcEntity ────────────────────────────────────────────────────────────────

/// A single RLC bearer entity handling both TX and RX for one logical channel.
///
/// Create one per bearer with [`RlcEntity::new`], then drive it by:
/// 1. Calling [`submit_sdu`] when PDCP passes down an SDU.
/// 2. Calling [`build_pdu`] each TTI when MAC asks for data.
/// 3. Calling [`receive_pdu`] when MAC passes up a received PDU.
/// 4. Calling [`poll_reassembled`] to collect complete SDUs for PDCP.
///
/// [`submit_sdu`]: RlcEntity::submit_sdu
/// [`build_pdu`]: RlcEntity::build_pdu
/// [`receive_pdu`]: RlcEntity::receive_pdu
/// [`poll_reassembled`]: RlcEntity::poll_reassembled
#[derive(Debug)]
pub struct RlcEntity {
    /// Operating mode
    pub mode: RlcMode,
    /// Sequence number field size
    sn_size: SnSize,

    // ── TX side ──────────────────────────────────────────────────────────────
    /// SDUs waiting to be segmented and sent
    pub tx_buffer: VecDeque<Vec<u8>>,
    /// `TX_Next` (TS 38.322 §7.1): the SN the next new SDU gets, always below
    /// the modulus of the SN size
    pub tx_next: u32,
    /// The SDU currently being segmented (may have bytes already sent)
    tx_current_sdu: Option<Vec<u8>>,
    /// How many bytes of `tx_current_sdu` have already been placed in PDUs
    tx_current_offset: usize,

    // ── AM ARQ state (TS 38.322 §7.1) ────────────────────────────────────────
    /// SDUs that have been sent but not yet acknowledged, keyed by SN
    am_unacked: BTreeMap<u32, AmTxSdu>,
    /// SNs pending retransmission (added on NACK or `t-PollRetransmit` expiry)
    am_retx_queue: VecDeque<u32>,
    /// `TX_Next_Ack`: the lowest SN still awaiting acknowledgement
    tx_next_ack: u32,
    /// `RX_Next`: the next SN awaited in sequence on the AM receive side
    am_rx_next: u32,
    /// `RX_Next_Highest`: one past the highest SN received
    am_rx_next_highest: u32,
    /// `RX_Highest_Status`: the SN up to which a STATUS report reports
    am_rx_highest_status: u32,
    /// SNs whose SDU is fully received, above `RX_Next` (everything below it is
    /// received by definition, so those are pruned)
    am_received: BTreeSet<u32>,
    /// `RX_Next_Status_Trigger`: the SN `t-Reassembly` is waiting past
    am_rx_next_status_trigger: u32,
    /// Whether a STATUS report has been triggered and not yet built
    am_status_triggered: bool,
    /// `t-PollRetransmit` duration (TS 38.331); `None` disables it
    t_poll_retransmit: Option<Duration>,
    /// Deadline of a running `t-PollRetransmit`
    t_poll_retransmit_deadline: Option<Instant>,
    /// `t-StatusProhibit` duration (TS 38.331); `None` reports on every trigger
    t_status_prohibit: Option<Duration>,
    /// Deadline of a running `t-StatusProhibit`
    t_status_prohibit_deadline: Option<Instant>,
    /// `pollPDU` (TS 38.331); `None` is `infinity`
    poll_pdu: Option<NonZeroU32>,
    /// `pollByte` in bytes (TS 38.331); `None` is `infinity`
    poll_byte: Option<NonZeroU64>,
    /// `maxRetxThreshold` (TS 38.331)
    max_retx_threshold: NonZeroU8,
    /// `PDU_WITHOUT_POLL` (TS 38.322 §7.1): new AMD PDUs sent since the last poll
    am_pdu_without_poll: u32,
    /// `BYTE_WITHOUT_POLL` (TS 38.322 §7.1): new data bytes sent since the last poll
    am_byte_without_poll: u64,
    /// `POLL_SN` (TS 38.322 §7.1): the highest SN submitted when the last poll was
    am_poll_sn: u32,
    /// The highest SN submitted to lower layer, `None` before the first
    am_tx_highest_sn: Option<u32>,
    /// A `t-PollRetransmit` expiry asked for a poll in the next AMD PDU
    /// (TS 38.322 §5.3.3.4) and none has been sent yet
    am_poll_pending: bool,
    /// `RETX_COUNT` per SN considered for retransmission at least once
    /// (TS 38.322 §5.3.2); removed when the SN is acknowledged
    am_retx_count: BTreeMap<u32, u32>,
    /// SNs whose `RETX_COUNT` reached `maxRetxThreshold`, not yet taken by
    /// upper layers ([`RlcEntity::take_max_retx_reached`])
    am_max_retx_reached: VecDeque<u32>,
    /// SDUs dropped because [`AM_TX_QUEUE_SDUS`] were waiting
    am_sdus_dropped: u64,

    // ── RX side ───────────────────────────────────────────────────────────────
    /// Reassembly state per SN: `BTreeMap<sn, Reassembly>`
    rx_reassembly: BTreeMap<u32, Reassembly>,
    /// Fully reassembled SDUs ready for PDCP
    rx_ready: VecDeque<Vec<u8>>,

    // ── UM receive state variables (TS 38.322 §7.1) ──────────────────────────
    /// `RX_Next_Reassembly`: the SN of the earliest SDU still awaiting
    /// reassembly. Everything below it has been delivered or discarded.
    rx_next_reassembly: u32,
    /// `RX_Next_Highest`: one past the highest SN received so far; the upper
    /// edge of the reassembly window.
    rx_next_highest: u32,
    /// `RX_Timer_Trigger`: the SN that was `RX_Next_Highest` when `t-Reassembly`
    /// was started, i.e. the SN reassembly is waiting past.
    rx_timer_trigger: u32,
    /// `t-Reassembly` duration (RRC-configured, TS 38.331 `t-Reassembly`).
    /// `None` disables the timer, in which case a partially received SDU waits
    /// forever — the pre-#34 behaviour, kept configurable rather than removed.
    t_reassembly: Option<Duration>,
    /// Deadline of a running `t-Reassembly`, `None` when it is not running
    t_reassembly_deadline: Option<Instant>,
}

impl RlcEntity {
    /// Create a new RLC entity.
    ///
    /// # Panics
    /// Panics if `sn_size` is `Sn18` for `UnacknowledgedMode` or
    /// `Sn6` for `AcknowledgedMode` (illegal per TS 38.322).
    pub fn new(mode: RlcMode, sn_size: SnSize) -> Self {
        // Validate SN / mode combinations
        match (mode, sn_size) {
            (RlcMode::UnacknowledgedMode, SnSize::Sn18) => {
                panic!("18-bit SN is not valid for UM mode (TS 38.322 §6.2.3.3)");
            }
            (RlcMode::AcknowledgedMode, SnSize::Sn6) => {
                panic!("6-bit SN is not valid for AM mode (TS 38.322 §6.2.3.3)");
            }
            _ => {}
        }
        Self {
            mode,
            sn_size,
            tx_buffer: VecDeque::new(),
            tx_next: 0,
            tx_current_sdu: None,
            tx_current_offset: 0,
            am_unacked: BTreeMap::new(),
            am_retx_queue: VecDeque::new(),
            tx_next_ack: 0,
            am_rx_next: 0,
            am_rx_next_highest: 0,
            am_rx_highest_status: 0,
            am_received: BTreeSet::new(),
            am_rx_next_status_trigger: 0,
            am_status_triggered: false,
            t_poll_retransmit: Some(DEFAULT_T_POLL_RETRANSMIT),
            t_poll_retransmit_deadline: None,
            t_status_prohibit: Some(DEFAULT_T_STATUS_PROHIBIT),
            t_status_prohibit_deadline: None,
            poll_pdu: DEFAULT_POLL_PDU,
            poll_byte: DEFAULT_POLL_BYTE,
            max_retx_threshold: DEFAULT_MAX_RETX_THRESHOLD,
            am_pdu_without_poll: 0,
            am_byte_without_poll: 0,
            am_poll_sn: 0,
            am_tx_highest_sn: None,
            am_poll_pending: false,
            am_retx_count: BTreeMap::new(),
            am_max_retx_reached: VecDeque::new(),
            am_sdus_dropped: 0,
            rx_reassembly: BTreeMap::new(),
            rx_ready: VecDeque::new(),
            rx_next_reassembly: 0,
            rx_next_highest: 0,
            rx_timer_trigger: 0,
            t_reassembly: Some(DEFAULT_T_REASSEMBLY),
            t_reassembly_deadline: None,
        }
    }

    // ── Public SDU/PDU interface ──────────────────────────────────────────────

    /// Accept an SDU from PDCP / upper layer.
    ///
    /// In TM mode the SDU is passed through unchanged.
    /// In UM/AM mode it is queued for segmented transmission. An AM entity whose
    /// transmitting window is full holds at most [`AM_TX_QUEUE_SDUS`] and drops
    /// what comes after.
    pub fn submit_sdu(&mut self, data: Vec<u8>) {
        if data.is_empty() {
            warn!("RLC: empty SDU submitted, dropping");
            return;
        }
        if self.mode == RlcMode::AcknowledgedMode && self.tx_buffer.len() >= AM_TX_QUEUE_SDUS {
            self.am_sdus_dropped += 1;
            // At 1, 2, 4, 8, ... so a dead peer does not fill the log.
            if self.am_sdus_dropped.is_power_of_two() {
                warn!(
                    dropped = self.am_sdus_dropped,
                    unacked = self.am_unacked.len(),
                    "RLC AM: no acknowledgements and the transmission queue is full, dropping SDU"
                );
            }
            return;
        }
        trace!(mode = ?self.mode, len = data.len(), "RLC submit_sdu");
        self.tx_buffer.push_back(data);
    }

    /// Build one PDU of at most `max_size` bytes for MAC.
    ///
    /// Returns `None` when there is nothing to send.
    ///
    /// In TM mode the SDU is returned verbatim (no header added).
    /// In UM/AM mode segmentation headers are prepended.
    pub fn build_pdu(&mut self, max_size: usize) -> Option<Vec<u8>> {
        match self.mode {
            RlcMode::TransparentMode => self.build_tm_pdu(max_size),
            RlcMode::UnacknowledgedMode => self.build_um_pdu(max_size),
            RlcMode::AcknowledgedMode => self.build_am_pdu(max_size),
        }
    }

    /// Process a received PDU from MAC.
    ///
    /// Decoded segments are placed in the reassembly buffer.
    /// Complete SDUs are moved to the ready queue.
    pub fn receive_pdu(&mut self, data: &[u8]) {
        if let Err(e) = self.receive_pdu_checked(data) {
            warn!("RLC receive_pdu error: {e}");
        }
    }

    /// As [`RlcEntity::receive_pdu`], but reports why a PDU was not accepted.
    ///
    /// A discard is a normal event on the receive path — a duplicate, an SN below
    /// `RX_Next_Reassembly`, a repeated byte segment — so [`receive_pdu`] logs and
    /// moves on. A caller that wants to count or assert on those reasons (a test,
    /// or a statistics counter) needs to see them.
    ///
    /// [`receive_pdu`]: RlcEntity::receive_pdu
    pub fn receive_pdu_checked(&mut self, data: &[u8]) -> Result<(), RlcError> {
        match self.mode {
            RlcMode::TransparentMode => self.receive_tm_pdu(data),
            RlcMode::UnacknowledgedMode => self.receive_um_pdu(data),
            RlcMode::AcknowledgedMode => self.receive_am_pdu(data),
        }
    }

    /// Return the next fully reassembled SDU to PDCP, if any.
    pub fn poll_reassembled(&mut self) -> Option<Vec<u8>> {
        self.rx_ready.pop_front()
    }

    /// Return `true` if there are pending SDUs to transmit.
    pub fn has_data(&self) -> bool {
        self.tx_current_sdu.is_some() || !self.tx_buffer.is_empty()
    }

    // ── TM ────────────────────────────────────────────────────────────────────

    fn build_tm_pdu(&mut self, max_size: usize) -> Option<Vec<u8>> {
        let sdu = self.tx_buffer.pop_front()?;
        if sdu.len() > max_size {
            // TM does not support segmentation — drop and warn
            warn!(
                len = sdu.len(),
                max_size, "RLC TM: SDU too large for MAC grant, dropping"
            );
            return None;
        }
        Some(sdu)
    }

    fn receive_tm_pdu(&mut self, data: &[u8]) -> Result<(), RlcError> {
        self.rx_ready.push_back(data.to_vec());
        Ok(())
    }

    // ── UM ────────────────────────────────────────────────────────────────────

    /// Header overhead for a UM PDU given the SN size and whether SO is needed.
    /// UMD header size in octets for a PDU with the given segmentation info.
    ///
    /// Takes the `si` rather than just `has_so` because a **complete** SDU has no SN
    /// field at all (TS 38.322 §6.2.2.3), so a 12-bit-SN complete-SDU header is one
    /// octet where a segment's is two. Getting this wrong understates the payload
    /// capacity by an octet and segments an SDU that would have fit whole.
    fn um_header_overhead(&self, si: SegmentationInfo) -> usize {
        match self.sn_size {
            SnSize::Sn6 => RlcUmPdu::header_len_sn6(si),
            SnSize::Sn12 => RlcUmPdu::header_len_sn12(si),
            // UM is configured with a 6- or 12-bit SN only (TS 38.322 §6.2.2.3);
            // 18 bits is AM. Sized as a segment so a caller that got here anyway
            // under-fills rather than overflowing the grant.
            SnSize::Sn18 => 2 + if si.has_so() { 2 } else { 0 },
        }
    }

    fn build_um_pdu(&mut self, max_size: usize) -> Option<Vec<u8>> {
        // Load the next SDU to work on if none is in progress
        if self.tx_current_sdu.is_none() {
            let sdu = self.tx_buffer.pop_front()?;
            self.tx_current_sdu = Some(sdu);
            self.tx_current_offset = 0;
        }

        let sdu = self.tx_current_sdu.as_ref().unwrap();
        let remaining = &sdu[self.tx_current_offset..];
        let is_first = self.tx_current_offset == 0;

        // The header size depends on the SI, and the SI depends on whether the whole
        // remaining SDU fits -- which depends on the header size. Resolved by trying
        // the COMPLETE-SDU header first: it is the smallest, so if the SDU does not
        // fit under it, it does not fit at all.
        let has_so = !is_first; // SO only on non-first segments
        let complete_si = if is_first {
            SegmentationInfo::FullSdu
        } else {
            SegmentationInfo::LastSegment
        };
        let complete_hdr = self.um_header_overhead(complete_si);
        let fits_whole = max_size > complete_hdr && remaining.len() <= max_size - complete_hdr;

        let (si, hdr) = if fits_whole {
            (complete_si, complete_hdr)
        } else {
            let si = if is_first {
                SegmentationInfo::FirstSegment
            } else {
                SegmentationInfo::MiddleSegment
            };
            (si, self.um_header_overhead(si))
        };

        if max_size <= hdr {
            // Not enough room even for the header
            return None;
        }
        let payload_capacity = max_size - hdr;
        let payload_len = remaining.len().min(payload_capacity);
        let is_last = payload_len == remaining.len();
        debug_assert_eq!(
            is_last, fits_whole,
            "the header choice and the segmentation decision must agree"
        );

        let so = if has_so {
            Some(self.tx_current_offset as u16)
        } else {
            None
        };

        let sn = (self.tx_next % self.sn_size.modulus()) as u16;
        let pdu_data = remaining[..payload_len].to_vec();

        let pdu = RlcUmPdu {
            si,
            sn,
            so,
            data: pdu_data,
        };
        let encoded = match self.sn_size {
            SnSize::Sn6 => pdu.encode_sn6(),
            SnSize::Sn12 => pdu.encode_sn12(),
            SnSize::Sn18 => unreachable!(),
        };

        // Advance state
        self.tx_current_offset += payload_len;
        if is_last {
            // TS 38.322 §5.2.2.1.1: TX_Next moves after the SEGMENT that ends an
            // SDU. An SDU sent whole has no SN on the wire, so counting it would
            // move the sender out of the receiver's window unseen (#920).
            if si != SegmentationInfo::FullSdu {
                self.tx_next = (self.tx_next + 1) % self.sn_size.modulus();
            }
            self.tx_current_sdu = None;
            self.tx_current_offset = 0;
        }

        debug!(si = ?si, sn, payload_len, "RLC UM build_pdu");
        Some(encoded)
    }

    /// Whether `sn` falls in the reassembly window (TS 38.322 §5.2.2.2.1):
    /// `(RX_Next_Highest - UM_Window_Size) <= SN < RX_Next_Highest`.
    ///
    /// Compared modulo the SN space, so a window that straddles the wrap point
    /// still admits the SNs inside it.
    fn um_sn_in_reassembly_window(&self, sn: u32) -> bool {
        self.um_sn_distance(self.um_window_lower_edge(), sn) < self.sn_size.um_window_size()
    }

    /// `RX_Next_Highest - UM_Window_Size`, the inclusive lower edge of the
    /// reassembly window.
    fn um_window_lower_edge(&self) -> u32 {
        let modulus = self.sn_size.modulus();
        (self.rx_next_highest + modulus - self.sn_size.um_window_size()) % modulus
    }

    /// Distance from `base` forward to `sn`, modulo the SN space. Used to order
    /// SNs relative to a state variable without assuming they never wrap.
    fn um_sn_distance(&self, base: u32, sn: u32) -> u32 {
        let modulus = self.sn_size.modulus();
        (sn + modulus - base % modulus) % modulus
    }

    fn receive_um_pdu(&mut self, data: &[u8]) -> Result<(), RlcError> {
        let pdu = match self.sn_size {
            SnSize::Sn6 => RlcUmPdu::decode_sn6(data)?,
            SnSize::Sn12 => RlcUmPdu::decode_sn12(data)?,
            SnSize::Sn18 => unreachable!(),
        };

        let sn = pdu.sn as u32;
        trace!(si = ?pdu.si, sn, "RLC UM receive_pdu");

        // TS 38.322 §5.2.2.2.2, FIRST branch: a UMD PDU whose header contains no SN
        // — i.e. one carrying a complete SDU (§6.2.2.3) — is delivered to upper
        // layers immediately. No window check, and no state variables to update:
        // there is no SN to place in the reception buffer.
        //
        // This is also why duplicate suppression for whole SDUs is NOT RLC's job.
        // A complete-SDU PDU carries nothing to recognise a replay by, so both
        // copies go up and PDCP discards the second on its own SN
        // (TS 38.323 §5.2.2.1) — which is why issue #103 was ordered after #33.
        if pdu.si == SegmentationInfo::FullSdu {
            self.rx_ready.push_back(pdu.data);
            return Ok(());
        }

        // TS 38.322 §5.2.2.2.2: discard the PDU when
        // `(RX_Next_Highest - UM_Window_Size) <= SN < RX_Next_Reassembly`, i.e.
        // when its SDU has already been delivered or discarded. That is also
        // what suppresses a replay of a SEGMENT, which does carry an SN.
        let lower_edge = self.um_window_lower_edge();
        if self.um_sn_distance(lower_edge, sn)
            < self.um_sn_distance(lower_edge, self.rx_next_reassembly)
        {
            debug!(
                sn,
                rx_next_reassembly = self.rx_next_reassembly,
                "RLC UM: discarding PDU below RX_Next_Reassembly (already delivered)"
            );
            return Err(RlcError::SnOutsideWindow { sn });
        }

        let delivered = {
            let so = pdu.so.unwrap_or(0);
            let is_last = pdu.si.is_last();
            let seg = RlcSegment {
                offset: so,
                is_last,
                data: pdu.data,
            };

            let entry = self.rx_reassembly.entry(sn).or_insert_with(Reassembly::new);
            if let Err(mut e) = entry.insert(seg) {
                // Patch in the real SN for the error message
                if let RlcError::DuplicateSegment { sn: ref mut s, .. } = e {
                    *s = sn;
                }
                return Err(e);
            }

            match entry.try_reassemble() {
                Some(sdu) => {
                    self.rx_reassembly.remove(&sn);
                    self.rx_ready.push_back(sdu);
                    true
                }
                None => false,
            }
        };

        self.um_pdu_placed_in_reception_buffer(sn, delivered);
        Ok(())
    }

    /// TS 38.322 §5.2.2.2.3: the state-variable, window and timer updates that
    /// follow placing a UMD PDU with `SN = x` in the reception buffer.
    ///
    /// `delivered` says whether all byte segments of `x` are now in, i.e.
    /// whether the SDU was reassembled and handed up.
    fn um_pdu_placed_in_reception_buffer(&mut self, sn: u32, delivered: bool) {
        let modulus = self.sn_size.modulus();

        // §5.2.2.2.3, second branch: an SN ahead of the window MOVES the window
        // up rather than being dropped — dropping it would stall the receiver
        // permanently after a burst loss. Whatever then falls out of the bottom
        // is gone for good.
        //
        // Only segments reach this function -- a complete SDU has no SN and was
        // delivered straight up by `receive_um_pdu` -- so the window advance runs on
        // exactly the PDUs the spec means it for.
        if !self.um_sn_in_reassembly_window(sn) {
            self.rx_next_highest = (sn + 1) % modulus;
            let lower_edge = self.um_window_lower_edge();
            let dropped: Vec<u32> = self
                .rx_reassembly
                .keys()
                .copied()
                .filter(|buffered| !self.um_sn_in_reassembly_window(*buffered))
                .collect();
            for stale in dropped {
                debug!(
                    sn = stale,
                    "RLC UM: discarding PDU outside the advanced window"
                );
                self.rx_reassembly.remove(&stale);
            }
            if !self.um_sn_in_reassembly_window(self.rx_next_reassembly)
                && self.rx_next_reassembly != self.rx_next_highest
            {
                self.rx_next_reassembly = self.first_sn_not_reassembled_after(lower_edge);
            }
        }

        // §5.2.2.2.3, first branch: the SDU at RX_Next_Reassembly completed, so
        // the pointer moves to the next SN that has not been delivered.
        if delivered && sn == self.rx_next_reassembly % modulus {
            self.rx_next_reassembly = self.first_sn_not_reassembled_after(self.rx_next_reassembly);
        }

        // §5.2.2.2.3: stop t-Reassembly when RX_Timer_Trigger has been reached,
        // when it has fallen out of the window, or when nothing is missing any
        // more. SNs are ordered by their distance from the window's lower edge
        // so a wrapped comparison still holds.
        if self.t_reassembly_deadline.is_some() {
            let edge = self.um_window_lower_edge();
            let trigger_reached = self.um_sn_distance(edge, self.rx_timer_trigger)
                <= self.um_sn_distance(edge, self.rx_next_reassembly);
            let trigger_out_of_window = !self.um_sn_in_reassembly_window(self.rx_timer_trigger)
                && self.rx_timer_trigger != self.rx_next_highest;
            if trigger_reached || trigger_out_of_window || !self.um_reassembly_outstanding() {
                trace!("RLC UM: stopping t-Reassembly");
                self.t_reassembly_deadline = None;
            }
        }

        if self.t_reassembly_deadline.is_none() && self.um_reassembly_outstanding() {
            if let Some(duration) = self.t_reassembly {
                self.t_reassembly_deadline = Some(Instant::now() + duration);
                self.rx_timer_trigger = self.rx_next_highest;
                trace!(
                    rx_timer_trigger = self.rx_timer_trigger,
                    "RLC UM: starting t-Reassembly"
                );
            }
        }
    }

    /// Whether reassembly is still outstanding, i.e. whether `t-Reassembly`
    /// should be running (TS 38.322 §5.2.2.2.3, last two conditions):
    /// either more than one SN separates `RX_Next_Reassembly` from
    /// `RX_Next_Highest`, or the SDU at `RX_Next_Reassembly` is still missing a
    /// byte segment.
    fn um_reassembly_outstanding(&self) -> bool {
        let gap = self.um_sn_distance(self.rx_next_reassembly, self.rx_next_highest);
        if gap > 1 {
            return true;
        }
        gap == 1 && self.rx_reassembly.contains_key(&self.rx_next_reassembly)
    }

    /// The first SN at or after `from` whose SDU has not been reassembled and
    /// delivered — i.e. either still in the reassembly buffer, or never seen.
    fn first_sn_not_reassembled_after(&self, from: u32) -> u32 {
        let modulus = self.sn_size.modulus();
        let mut sn = from % modulus;
        // Bounded by the window: past RX_Next_Highest nothing has been received,
        // so that SN is by definition not reassembled.
        while sn != self.rx_next_highest % modulus {
            if self.rx_reassembly.contains_key(&sn) {
                return sn;
            }
            sn = (sn + 1) % modulus;
        }
        sn
    }

    /// Drives whichever timers this entity's mode has, returning `true` when one
    /// expired: `t-Reassembly` for UM, `t-PollRetransmit` and `t-Reassembly` for
    /// AM, nothing for TM.
    ///
    /// The single entry point exists so a caller ticking a map of entities does
    /// not have to know each one's mode — the reason the AM timers went unwired
    /// before was that no caller had a reason to look.
    pub fn poll_timers(&mut self, now: Instant) -> bool {
        match self.mode {
            RlcMode::UnacknowledgedMode => self.poll_t_reassembly(now),
            RlcMode::AcknowledgedMode => self.poll_am_timers(now),
            RlcMode::TransparentMode => false,
        }
    }

    /// Configure `t-Reassembly` (TS 38.331 `t-Reassembly`); `None` disables it,
    /// which leaves a partially received SDU buffered indefinitely.
    pub fn set_t_reassembly(&mut self, duration: Option<Duration>) {
        self.t_reassembly = duration;
        if duration.is_none() {
            self.t_reassembly_deadline = None;
        }
    }

    /// Whether `t-Reassembly` is currently running.
    pub fn t_reassembly_running(&self) -> bool {
        self.t_reassembly_deadline.is_some()
    }

    /// `RX_Next_Reassembly` (TS 38.322 §7.1): the SN of the earliest SDU still
    /// awaiting reassembly.
    pub fn rx_next_reassembly(&self) -> u32 {
        self.rx_next_reassembly
    }

    /// `RX_Next_Highest` (TS 38.322 §7.1): one past the highest SN received.
    pub fn rx_next_highest(&self) -> u32 {
        self.rx_next_highest
    }

    /// Number of SNs currently held in the reassembly buffer (observability: an
    /// unbounded buffer was the leak `t-Reassembly` exists to bound).
    pub fn reassembly_buffer_len(&self) -> usize {
        self.rx_reassembly.len()
    }

    /// Drive `t-Reassembly` (TS 38.322 §5.2.2.2.4). Call periodically with the
    /// current time; returns `true` when the timer expired and its actions ran.
    ///
    /// On expiry `RX_Next_Reassembly` advances to the first SN at or after
    /// `RX_Timer_Trigger` that has not been reassembled, every buffered segment
    /// below it is discarded, and the timer restarts if reassembly is still
    /// outstanding.
    pub fn poll_t_reassembly(&mut self, now: Instant) -> bool {
        if self.mode != RlcMode::UnacknowledgedMode {
            // AM shares the timer field but not the state variables it advances;
            // its expiry actions are in `poll_am_timers`.
            return false;
        }
        let Some(deadline) = self.t_reassembly_deadline else {
            return false;
        };
        if now < deadline {
            return false;
        }
        self.t_reassembly_deadline = None;

        let modulus = self.sn_size.modulus();
        let advanced = self.first_sn_not_reassembled_after(self.rx_timer_trigger);
        let previous = self.rx_next_reassembly;
        self.rx_next_reassembly = advanced;

        let discarded: Vec<u32> = self
            .rx_reassembly
            .keys()
            .copied()
            .filter(|sn| {
                let distance = self.um_sn_distance(previous, *sn);
                distance < self.um_sn_distance(previous, advanced % modulus)
            })
            .collect();
        for sn in &discarded {
            self.rx_reassembly.remove(sn);
        }
        debug!(
            rx_next_reassembly = self.rx_next_reassembly,
            discarded = discarded.len(),
            "RLC UM: t-Reassembly expired"
        );

        if self.um_reassembly_outstanding() {
            if let Some(duration) = self.t_reassembly {
                self.t_reassembly_deadline = Some(now + duration);
                self.rx_timer_trigger = self.rx_next_highest;
            }
        }
        true
    }

    // ── AM ────────────────────────────────────────────────────────────────────

    fn am_header_overhead(&self, has_so: bool) -> usize {
        let base = match self.sn_size {
            SnSize::Sn12 => 2,
            SnSize::Sn18 => 3,
            SnSize::Sn6 => unreachable!(),
        };
        base + if has_so { 2 } else { 0 }
    }

    fn build_am_pdu(&mut self, max_size: usize) -> Option<Vec<u8>> {
        // Prioritise retransmissions (TS 38.322 §5.2.3.1.1)
        let header_no_so = self.am_header_overhead(false);
        let header_so = self.am_header_overhead(true);
        while let Some(retx_sn) = self.am_retx_queue.front().copied() {
            let Some(entry) = self.am_unacked.get_mut(&retx_sn) else {
                // SN no longer unacked (got ACKed between enqueue and now)
                self.am_retx_queue.pop_front();
                continue;
            };
            let Some(&(start, end)) = entry.retx.first() else {
                self.am_retx_queue.pop_front();
                continue;
            };
            // TS 38.322 §5.3.2: segment the NACKed SDU or SDU segment to fit the
            // grant, and map only its original bytes to the new AMD PDU.
            let hdr = if start > 0 { header_so } else { header_no_so };
            if max_size <= hdr {
                break;
            }
            let len = (end - start).min(max_size - hdr);
            let si = match (start == 0, start + len == entry.sdu.len()) {
                (true, true) => SegmentationInfo::FullSdu,
                (true, false) => SegmentationInfo::FirstSegment,
                (false, true) => SegmentationInfo::LastSegment,
                (false, false) => SegmentationInfo::MiddleSegment,
            };
            let data = entry.sdu[start..start + len].to_vec();
            if start + len == end {
                entry.retx.remove(0);
            } else {
                entry.retx[0].0 = start + len;
            }
            if entry.retx.is_empty() {
                self.am_retx_queue.pop_front();
            }
            // TS 38.322 §5.3.2: the P field of the new AMD PDU is set per §5.3.3.
            // A retransmission adds no new bytes, so the counters do not move
            // (§5.3.3.2, first paragraph); it carries a poll when it empties the
            // buffers, when the window is stalled, or when a t-PollRetransmit
            // expiry asked for one (§5.3.3.4).
            let poll = self.am_poll_pending || self.am_buffers_empty() || self.am_window_stalled();
            let pdu = RlcAmPdu {
                dc: true,
                p: poll,
                si,
                sn: retx_sn,
                so: (start > 0).then_some(start as u16),
                data,
            };
            let encoded = match self.sn_size {
                SnSize::Sn12 => pdu.encode_sn12(),
                SnSize::Sn18 => pdu.encode_sn18(),
                SnSize::Sn6 => unreachable!(),
            };
            if poll {
                self.am_include_poll();
            }
            debug!(sn = retx_sn, so = start, len, poll, "RLC AM retransmitting");
            return Some(encoded);
        }

        // New data. TS 38.322 §5.2.3.1.1: no SN outside the transmitting window is
        // submitted, so a new SDU waits until TX_Next_Ack moves. The segments of an
        // SDU already begun have an SN inside it.
        if self.tx_current_sdu.is_none() {
            if self.am_window_stalled() {
                return None;
            }
            let sdu = self.tx_buffer.pop_front()?;
            self.tx_current_sdu = Some(sdu);
            self.tx_current_offset = 0;
        }

        let sdu = self.tx_current_sdu.as_ref().unwrap();
        let remaining = &sdu[self.tx_current_offset..];
        let is_first = self.tx_current_offset == 0;
        let has_so = !is_first;
        let hdr = self.am_header_overhead(has_so);
        // The SDU is kept whole for retransmission from its first segment on.
        let whole = is_first.then(|| sdu.clone());

        if max_size <= hdr {
            return None;
        }
        let payload_capacity = max_size - hdr;
        let payload_len = remaining.len().min(payload_capacity);
        let is_last = payload_len == remaining.len();

        let si = match (is_first, is_last) {
            (true, true) => SegmentationInfo::FullSdu,
            (true, false) => SegmentationInfo::FirstSegment,
            (false, true) => SegmentationInfo::LastSegment,
            (false, false) => SegmentationInfo::MiddleSegment,
        };

        let so = if has_so {
            Some(self.tx_current_offset as u16)
        } else {
            None
        };
        let sn = self.tx_next;
        let pdu_data = remaining[..payload_len].to_vec();

        // TS 38.322 §5.3.3.2: every new AMD PDU counts towards pollPDU, and its
        // data bytes towards pollByte. A poll goes in when either threshold is
        // reached, when this PDU empties the transmission and retransmission
        // buffers, when no new SDU can follow it because the window is full, or
        // when a t-PollRetransmit expiry asked for one (§5.3.3.4).
        self.am_pdu_without_poll = self.am_pdu_without_poll.saturating_add(1);
        self.am_byte_without_poll = self.am_byte_without_poll.saturating_add(payload_len as u64);
        let empties_buffers = is_last && self.tx_buffer.is_empty() && self.am_retx_queue.is_empty();
        let fills_window = is_last
            && self.am_sn_distance(self.tx_next_ack, sn) + 1 >= self.sn_size.am_window_size();
        let p = self
            .poll_pdu
            .is_some_and(|n| self.am_pdu_without_poll >= n.get())
            || self
                .poll_byte
                .is_some_and(|n| self.am_byte_without_poll >= n.get())
            || empties_buffers
            || fills_window
            || self.am_poll_pending;

        let am_pdu = RlcAmPdu {
            dc: true,
            p,
            si,
            sn,
            so,
            data: pdu_data,
        };
        let encoded = match self.sn_size {
            SnSize::Sn12 => am_pdu.encode_sn12(),
            SnSize::Sn18 => am_pdu.encode_sn18(),
            SnSize::Sn6 => unreachable!(),
        };

        // Kept for possible retransmission: the whole SDU, and how much of it
        // has been submitted.
        if let Some(whole) = whole {
            self.am_unacked.insert(
                sn,
                AmTxSdu {
                    sdu: whole,
                    sent: 0,
                    retx: Vec::new(),
                },
            );
        }
        if let Some(entry) = self.am_unacked.get_mut(&sn) {
            entry.sent = self.tx_current_offset + payload_len;
        }
        self.am_tx_highest_sn = Some(sn);

        self.tx_current_offset += payload_len;
        if is_last {
            // TS 38.322 §7.1: AM state variables are modulo the SN space, so the
            // SNs `am_unacked` is keyed by are the ones a STATUS PDU names (#917).
            self.tx_next = (self.tx_next + 1) % self.sn_size.modulus();
            self.tx_current_sdu = None;
            self.tx_current_offset = 0;
        }

        // TS 38.322 §5.3.3.2: including a poll resets the counters, sets POLL_SN
        // and starts (restarts) t-PollRetransmit.
        if p {
            self.am_include_poll();
        }

        debug!(si = ?si, sn, payload_len, poll = p, "RLC AM build_pdu");
        Some(encoded)
    }

    /// The bookkeeping of an AMD PDU submitted with a poll (TS 38.322 §5.3.3.2):
    /// `PDU_WITHOUT_POLL` and `BYTE_WITHOUT_POLL` to 0, `POLL_SN` to the highest
    /// SN submitted, and `t-PollRetransmit` started or restarted.
    fn am_include_poll(&mut self) {
        self.am_pdu_without_poll = 0;
        self.am_byte_without_poll = 0;
        self.am_poll_pending = false;
        if let Some(highest) = self.am_tx_highest_sn {
            self.am_poll_sn = highest;
        }
        if let Some(duration) = self.t_poll_retransmit {
            self.t_poll_retransmit_deadline = Some(Instant::now() + duration);
        }
    }

    /// Whether the transmission and retransmission buffers are both empty
    /// (TS 38.322 §5.3.3.2, §5.3.3.4), PDUs awaiting acknowledgement aside.
    fn am_buffers_empty(&self) -> bool {
        self.tx_current_sdu.is_none() && self.tx_buffer.is_empty() && self.am_retx_queue.is_empty()
    }

    /// Whether no new SDU can be sent because `TX_Next` is outside the
    /// transmitting window, `TX_Next_Ack <= SN < TX_Next_Ack + AM_Window_Size`
    /// (TS 38.322 §5.2.3.1.1).
    fn am_window_stalled(&self) -> bool {
        self.tx_current_sdu.is_none()
            && self.am_sn_distance(self.tx_next_ack, self.tx_next) >= self.sn_size.am_window_size()
    }

    /// Considers bytes `[bytes.0, bytes.1)` of `sn` for retransmission
    /// (TS 38.322 §5.3.2), clipped to the bytes submitted; `usize::MAX` as the
    /// end means to the end of the SDU. `RETX_COUNT` is set
    /// to 0 the first time, and otherwise incremented unless the SN is already
    /// pending retransmission; reaching `maxRetxThreshold` is indicated to upper
    /// layers. The SN is then queued, once.
    ///
    /// A STATUS PDU that NACKs several segments of one SDU counts once: the
    /// first NACK queues the SN, so the others find it pending.
    fn am_consider_for_retransmission(&mut self, sn: u32, bytes: (usize, usize)) {
        let added = self
            .am_unacked
            .get_mut(&sn)
            .is_some_and(|entry| entry.add_retx(bytes.0, bytes.1));
        if !added {
            return;
        }
        let pending = self.am_retx_queue.contains(&sn);
        match self.am_retx_count.get_mut(&sn) {
            None => {
                self.am_retx_count.insert(sn, 0);
            }
            Some(count) if !pending => {
                *count = count.saturating_add(1);
                if *count == u32::from(self.max_retx_threshold.get()) {
                    warn!(
                        sn,
                        max_retx_threshold = self.max_retx_threshold.get(),
                        "RLC AM: max retransmission reached"
                    );
                    self.am_max_retx_reached.push_back(sn);
                }
            }
            Some(_) => {}
        }
        if !pending {
            self.am_retx_queue.push_back(sn);
        }
    }

    fn receive_am_pdu(&mut self, data: &[u8]) -> Result<(), RlcError> {
        // Distinguish Data vs Control by D/C bit
        if data.is_empty() {
            return Err(RlcError::PduTooShort { need: 1, got: 0 });
        }

        let dc_bit = (data[0] & 0x80) != 0;

        if !dc_bit {
            // Control (STATUS) PDU
            return self.handle_status_pdu(data);
        }

        // Data PDU
        let pdu = match self.sn_size {
            SnSize::Sn12 => RlcAmPdu::decode_sn12(data)?,
            SnSize::Sn18 => RlcAmPdu::decode_sn18(data)?,
            SnSize::Sn6 => unreachable!(),
        };

        let sn = pdu.sn;
        let polled = pdu.p;
        trace!(si = ?pdu.si, sn, poll = polled, "RLC AM receive data PDU");

        // TS 38.322 §5.2.3.2.2: a PDU outside the receiving window, or of an SDU
        // already received, is discarded. §5.3.4: a poll in it still triggers a
        // STATUS report, or the sender would ask forever.
        let outside = self.am_sn_distance(self.am_rx_next, sn) >= self.sn_size.am_window_size();
        if outside || self.am_received.contains(&sn) {
            self.am_status_triggered |= polled;
            return Err(if outside {
                RlcError::SnOutsideWindow { sn }
            } else {
                RlcError::DuplicateSegment {
                    sn,
                    so: pdu.so.unwrap_or(0),
                }
            });
        }

        let complete = if pdu.si == SegmentationInfo::FullSdu {
            self.rx_ready.push_back(pdu.data);
            self.rx_reassembly.remove(&sn);
            true
        } else {
            let so = pdu.so.unwrap_or(0);
            let is_last = pdu.si.is_last();
            let seg = RlcSegment {
                offset: so,
                is_last,
                data: pdu.data,
            };

            let entry = self.rx_reassembly.entry(sn).or_insert_with(Reassembly::new);
            if let Err(mut e) = entry.insert(seg) {
                if let RlcError::DuplicateSegment { sn: ref mut s, .. } = e {
                    *s = sn;
                }
                // A duplicate is not a protocol failure on the AM path: the peer
                // retransmitted something already held. The STATUS trigger still
                // has to be honoured, or a poll on a duplicate goes unanswered
                // and the sender re-polls forever.
                if polled {
                    self.am_status_triggered = true;
                }
                return Err(e);
            }

            match entry.try_reassemble() {
                Some(sdu) => {
                    self.rx_reassembly.remove(&sn);
                    self.rx_ready.push_back(sdu);
                    true
                }
                None => false,
            }
        };

        let modulus = self.sn_size.modulus();
        // TS 38.322 §5.2.3.2.3: RX_Next_Highest is one past the highest SN
        // received.
        if self.am_sn_distance(self.am_rx_next_highest, sn) < self.sn_size.am_window_size() {
            self.am_rx_next_highest = (sn + 1) % modulus;
        }

        if complete {
            // §5.2.3.2.3 delivers each SDU AS IT COMPLETES — AM does not reorder
            // in RLC (that is PDCP's t-Reordering, TS 38.323 §5.2.2). The state
            // variables below are what makes the STATUS report right, not a
            // delivery order.
            self.am_received.insert(sn);
            if sn == self.am_rx_highest_status % modulus {
                self.am_rx_highest_status = self.am_first_not_received_after(sn + 1);
            }
            if sn == self.am_rx_next % modulus {
                self.am_rx_next = self.am_first_not_received_after(sn + 1);
                // Everything below RX_Next is received by definition, so the
                // set only has to remember what arrived out of order above it.
                let next = self.am_rx_next;
                let window = self.sn_size.am_window_size();
                let modulus = self.sn_size.modulus();
                self.am_received
                    .retain(|held| (held + modulus - next % modulus) % modulus < window);
            }
        }

        // §5.3.4: a poll triggers a STATUS report. The spec delays it until the
        // polled SN is outside the receiving window (to let HARQ reordering
        // finish); there is no HARQ here, so it is honoured immediately.
        if polled {
            self.am_status_triggered = true;
        }
        self.am_update_reassembly_timer();
        Ok(())
    }

    /// The first SN at or after `from` whose SDU is not fully received
    /// (TS 38.322 §5.2.3.2.3 / §5.2.3.2.4), bounded by `RX_Next_Highest` because
    /// nothing beyond it has arrived at all.
    fn am_first_not_received_after(&self, from: u32) -> u32 {
        let modulus = self.sn_size.modulus();
        let mut sn = from % modulus;
        while sn != self.am_rx_next_highest % modulus {
            if !self.am_received.contains(&sn) {
                return sn;
            }
            sn = (sn + 1) % modulus;
        }
        sn
    }

    /// Distance from `base` forward to `sn`, modulo the AM SN space.
    fn am_sn_distance(&self, base: u32, sn: u32) -> u32 {
        let modulus = self.sn_size.modulus();
        (sn + modulus - base % modulus) % modulus
    }

    /// Starts or stops the AM `t-Reassembly` (TS 38.322 §5.2.3.2.3).
    ///
    /// It runs while an SDU at or above `RX_Next` is still missing: either more
    /// than one SN separates `RX_Next` from `RX_Next_Highest`, or the SDU at
    /// `RX_Next` is itself partly received.
    fn am_update_reassembly_timer(&mut self) {
        let modulus = self.sn_size.modulus();
        if self.t_reassembly_deadline.is_some() {
            // Stop when what the timer was waiting past has been reached, or when
            // RX_Next has gone beyond it: the trigger is then outside the
            // receiving window (and not at its upper edge).
            let trigger_reached = self.am_rx_next_status_trigger % modulus
                == self.am_rx_next % modulus
                || (self.am_sn_distance(self.am_rx_next, self.am_rx_next_status_trigger) == 1
                    && !self
                        .rx_reassembly
                        .contains_key(&(self.am_rx_next % modulus)))
                || self.am_sn_distance(self.am_rx_next, self.am_rx_next_status_trigger)
                    > self.sn_size.am_window_size();
            if trigger_reached {
                self.t_reassembly_deadline = None;
            }
        }
        if self.t_reassembly_deadline.is_none() && self.am_reassembly_outstanding() {
            if let Some(duration) = self.t_reassembly {
                self.t_reassembly_deadline = Some(Instant::now() + duration);
                self.am_rx_next_status_trigger = self.am_rx_next_highest;
            }
        }
    }

    /// Whether an SDU at or above `RX_Next` is still missing bytes
    /// (TS 38.322 §5.2.3.2.3, the two `start t-Reassembly` conditions).
    fn am_reassembly_outstanding(&self) -> bool {
        let modulus = self.sn_size.modulus();
        let gap = self.am_sn_distance(self.am_rx_next, self.am_rx_next_highest);
        if gap > 1 {
            return true;
        }
        gap == 1
            && self
                .rx_reassembly
                .contains_key(&(self.am_rx_next % modulus))
    }

    /// Builds a STATUS PDU when one is due (TS 38.322 §5.3.4), or `None`.
    ///
    /// Returns `None` when no report is triggered or `t-StatusProhibit` is still
    /// running — the prohibit timer is what stops a lossy bearer from answering
    /// every poll with its own PDU. Submitting a report starts the timer.
    pub fn build_status_pdu(&mut self) -> Option<Vec<u8>> {
        if self.mode != RlcMode::AcknowledgedMode || !self.am_status_triggered {
            return None;
        }
        let now = Instant::now();
        if let Some(deadline) = self.t_status_prohibit_deadline {
            if now < deadline {
                return None;
            }
            self.t_status_prohibit_deadline = None;
        }

        let modulus = self.sn_size.modulus();
        let mut nacks = Vec::new();
        let mut sn = self.am_rx_next % modulus;
        while sn != self.am_rx_highest_status % modulus {
            if !self.am_received.contains(&sn) {
                nacks.push(RlcStatusNack::sdu(sn));
            }
            sn = (sn + 1) % modulus;
        }

        // §6.2.3.10: ACK_SN is the next SN not received and not reported as
        // missing, i.e. the top of the reported range.
        let status = RlcStatusPdu::with_nacks(self.am_rx_highest_status % modulus, nacks);
        let encoded = match self.sn_size {
            SnSize::Sn12 => status.encode_sn12(),
            SnSize::Sn18 => status.encode_sn18(),
            SnSize::Sn6 => unreachable!("6-bit SN is UM only"),
        };
        debug!(
            ack_sn = status.ack_sn,
            nacks = status.nacks.len(),
            "RLC AM: sending STATUS report"
        );

        self.am_status_triggered = false;
        if let Some(duration) = self.t_status_prohibit {
            self.t_status_prohibit_deadline = Some(now + duration);
        }
        Some(encoded)
    }

    /// Whether a STATUS report is pending (triggered and not yet built).
    pub fn status_report_pending(&self) -> bool {
        self.am_status_triggered
    }

    fn handle_status_pdu(&mut self, data: &[u8]) -> Result<(), RlcError> {
        let status = match self.sn_size {
            SnSize::Sn12 => RlcStatusPdu::decode_sn12(data)?,
            SnSize::Sn18 => RlcStatusPdu::decode_sn18(data)?,
            // A 6-bit SN entity is UM, which has no STATUS PDU; reaching here
            // means an entity was built with an illegal mode/SN pair, which
            // `RlcEntity::new` rejects.
            SnSize::Sn6 => unreachable!("6-bit SN is UM only"),
        };
        let ack_sn = status.ack_sn;
        debug!(
            ack_sn,
            nacks = status.nacks.len(),
            "RLC AM received STATUS PDU"
        );

        // ACK_SN lies between TX_Next_Ack and one past the highest SN submitted.
        // One behind that is a report overtaken by a newer one, and says nothing
        // new; taken modulo the SN space it would acknowledge everything
        // outstanding, received or not (#919).
        let submitted_end = self.am_tx_highest_sn.map_or(self.tx_next, |sn| sn + 1);
        if self.am_sn_distance(self.tx_next_ack, ack_sn)
            > self.am_sn_distance(self.tx_next_ack, submitted_end)
        {
            debug!(
                ack_sn,
                tx_next_ack = self.tx_next_ack,
                "RLC AM: discarding a STATUS PDU whose ACK_SN is not outstanding"
            );
            return Err(RlcError::SnOutsideWindow { sn: ack_sn });
        }

        // §6.2.3.10: everything below ACK_SN is acknowledged EXCEPT the NACKed
        // SNs. Clearing them all would drop exactly the PDUs that need resending.
        //
        // Each NACK names an SDU, or with SOstart/SOend a byte range of it; with
        // a NACK range, SOstart applies to the first SDU of the run and SOend to
        // the last, and an SOend of 0xFFFF means "to the last byte"
        // (§6.2.3.14, §6.2.3.15, §6.2.3.17).
        let modulus = self.sn_size.modulus();
        let mut nacked: Vec<(u32, (usize, usize))> = Vec::new();
        for nack in &status.nacks {
            let run = u32::from(nack.nack_range.unwrap_or(0)).max(1);
            for offset in 0..run {
                let start = match nack.so_range {
                    Some((so_start, _)) if offset == 0 => usize::from(so_start),
                    _ => 0,
                };
                let end = match nack.so_range {
                    Some((_, so_end)) if offset == run - 1 && so_end != u16::MAX => {
                        usize::from(so_end) + 1
                    }
                    _ => usize::MAX,
                };
                nacked.push(((nack.nack_sn + offset) % modulus, (start, end)));
            }
        }
        let acked: Vec<u32> = self
            .am_unacked
            .iter()
            // An SDU with segments still to be sent cannot have been received.
            .filter(|(_, entry)| entry.sent == entry.sdu.len())
            .map(|(sn, _)| *sn)
            .filter(|sn| {
                self.am_sn_distance(self.tx_next_ack, *sn)
                    < self.am_sn_distance(self.tx_next_ack, ack_sn)
                    && !nacked
                        .iter()
                        .any(|(nacked_sn, _)| *nacked_sn == sn % modulus)
            })
            .collect();
        for sn in acked {
            self.am_unacked.remove(&sn);
            self.am_retx_count.remove(&sn);
            self.am_retx_queue.retain(|queued| *queued != sn);
        }

        // §5.3.2: a negative acknowledgement schedules retransmission. Nothing
        // else does: before this, `request_retransmit` had to be called by hand,
        // so a running AM bearer never retransmitted at all.
        for (sn, bytes) in nacked {
            if self.am_unacked.contains_key(&sn) {
                debug!(
                    sn,
                    so_start = bytes.0,
                    "RLC AM: NACK received, considering it for retransmission"
                );
                self.am_consider_for_retransmission(sn, bytes);
            }
        }

        // §5.3.3.3: t-PollRetransmit stops only when the report positively or
        // negatively acknowledges POLL_SN, i.e. when ACK_SN is past it. A report
        // that stops short (one triggered by t-Reassembly, say) leaves the poll
        // outstanding.
        let previous_next_ack = self.tx_next_ack;
        if self.am_sn_distance(previous_next_ack, self.am_poll_sn)
            < self.am_sn_distance(previous_next_ack, ack_sn)
        {
            self.t_poll_retransmit_deadline = None;
        }

        // TX_Next_Ack is the lowest SN still awaiting acknowledgement.
        self.tx_next_ack = self
            .am_unacked
            .keys()
            .copied()
            .min_by_key(|sn| self.am_sn_distance(self.tx_next_ack, *sn))
            .unwrap_or(ack_sn % modulus);
        Ok(())
    }

    /// Drives the AM timers (`t-PollRetransmit`, `t-Reassembly`). Call
    /// periodically with the current time; returns `true` when a timer expired.
    ///
    /// `t-PollRetransmit` expiry re-offers an unacknowledged PDU with a poll
    /// (TS 38.322 §5.3.3.4) — the recovery path when the STATUS report itself is
    /// lost. `t-Reassembly` expiry advances `RX_Highest_Status` over the missing
    /// SDU and triggers a STATUS report (§5.2.3.2.4, §5.3.4).
    pub fn poll_am_timers(&mut self, now: Instant) -> bool {
        if self.mode != RlcMode::AcknowledgedMode {
            return false;
        }
        let mut expired = false;

        if let Some(deadline) = self.t_poll_retransmit_deadline {
            if now >= deadline {
                self.t_poll_retransmit_deadline = None;
                expired = true;
                // §5.3.3.4: with both buffers empty, or with the window stalled so
                // that nothing new can carry the poll, consider the highest SN
                // submitted for retransmission; in every case, include a poll in
                // the next AMD PDU, which restarts the timer (§5.3.3.2). With
                // new data queued, that next PDU is new data.
                if self.am_buffers_empty() || self.am_window_stalled() {
                    let highest = self
                        .am_tx_highest_sn
                        .filter(|sn| self.am_unacked.contains_key(sn))
                        .or_else(|| self.am_highest_unacked());
                    if let Some(sn) = highest {
                        debug!(sn, "RLC AM: t-PollRetransmit expired, re-offering PDU");
                        self.am_consider_for_retransmission(sn, (0, usize::MAX));
                    }
                }
                self.am_poll_pending = true;
            }
        }

        if let Some(deadline) = self.t_reassembly_deadline {
            if now >= deadline {
                self.t_reassembly_deadline = None;
                expired = true;
                // §5.2.3.2.4: RX_Highest_Status moves to the first SDU at or
                // after RX_Next_Status_Trigger that is not fully received, so the
                // report that follows names every gap below it. §5.3.4 then
                // triggers that report -- in this order, per its NOTE 2.
                self.am_rx_highest_status =
                    self.am_first_not_received_after(self.am_rx_next_status_trigger);
                self.am_status_triggered = true;
                debug!(
                    rx_highest_status = self.am_rx_highest_status,
                    "RLC AM: t-Reassembly expired, STATUS report triggered"
                );
                self.am_update_reassembly_timer();
            }
        }

        expired
    }

    /// The unacknowledged SN furthest from `TX_Next_Ack`. Not the largest key:
    /// the SNs outstanding can lie on both sides of the wrap.
    fn am_highest_unacked(&self) -> Option<u32> {
        self.am_unacked
            .keys()
            .copied()
            .max_by_key(|sn| self.am_sn_distance(self.tx_next_ack, *sn))
    }

    /// `RX_Next` (TS 38.322 §7.1): the SN of the next AM SDU awaited in
    /// sequence.
    pub fn am_rx_next(&self) -> u32 {
        self.am_rx_next
    }

    /// `TX_Next_Ack` (TS 38.322 §7.1): the lowest SN still awaiting
    /// acknowledgement.
    pub fn tx_next_ack(&self) -> u32 {
        self.tx_next_ack
    }

    /// SDUs dropped because [`AM_TX_QUEUE_SDUS`] were already waiting.
    pub fn am_sdus_dropped(&self) -> u64 {
        self.am_sdus_dropped
    }

    /// Number of AM PDUs sent and not yet acknowledged.
    pub fn unacked_len(&self) -> usize {
        self.am_unacked.len()
    }

    /// Configure `t-PollRetransmit` (TS 38.331 `t-PollRetransmit`); `None`
    /// disables it, leaving a lost STATUS report unrecovered.
    pub fn set_t_poll_retransmit(&mut self, duration: Option<Duration>) {
        self.t_poll_retransmit = duration;
        if duration.is_none() {
            self.t_poll_retransmit_deadline = None;
        }
    }

    /// Configure `t-StatusProhibit` (TS 38.331 `t-StatusProhibit`); `None`
    /// sends a STATUS report for every trigger.
    pub fn set_t_status_prohibit(&mut self, duration: Option<Duration>) {
        self.t_status_prohibit = duration;
        if duration.is_none() {
            self.t_status_prohibit_deadline = None;
        }
    }

    /// Request retransmission of a specific SN.
    ///
    /// Retransmission is normally driven by the NACK list of a received STATUS
    /// PDU; this is the manual entry point for a caller that has its own reason
    /// to resend (and the pre-#15 behaviour, when nothing else did). It counts
    /// towards `RETX_COUNT` like a NACK (TS 38.322 §5.3.2).
    pub fn request_retransmit(&mut self, sn: u32) {
        if self.am_unacked.contains_key(&sn) {
            debug!(sn, "RLC AM: scheduling retransmission");
            self.am_consider_for_retransmission(sn, (0, usize::MAX));
        }
    }

    /// Applies the AM parameters RRC configured (TS 38.331 `RLC-Config`).
    ///
    /// Timers take effect as [`set_t_poll_retransmit`], [`set_t_reassembly`] and
    /// [`set_t_status_prohibit`] do. `pollPDU` and `pollByte` apply from the
    /// next new AMD PDU, against the counters as they stand; `maxRetxThreshold`
    /// applies from the next time an SN is considered for retransmission.
    ///
    /// [`set_t_poll_retransmit`]: RlcEntity::set_t_poll_retransmit
    /// [`set_t_reassembly`]: RlcEntity::set_t_reassembly
    /// [`set_t_status_prohibit`]: RlcEntity::set_t_status_prohibit
    pub fn apply_am_config(&mut self, config: RlcAmConfig) {
        self.set_t_poll_retransmit(config.t_poll_retransmit);
        self.set_t_reassembly(config.t_reassembly);
        self.set_t_status_prohibit(config.t_status_prohibit);
        self.poll_pdu = config.poll_pdu;
        self.poll_byte = config.poll_byte;
        self.max_retx_threshold = config.max_retx_threshold;
    }

    /// The AM parameters in force (see [`RlcEntity::apply_am_config`]).
    pub fn am_config(&self) -> RlcAmConfig {
        RlcAmConfig {
            t_poll_retransmit: self.t_poll_retransmit,
            poll_pdu: self.poll_pdu,
            poll_byte: self.poll_byte,
            max_retx_threshold: self.max_retx_threshold,
            t_reassembly: self.t_reassembly,
            t_status_prohibit: self.t_status_prohibit,
        }
    }

    /// Takes the next "max retransmission reached" indication (TS 38.322
    /// §5.3.2): the SN of an RLC SDU whose `RETX_COUNT` reached
    /// `maxRetxThreshold`, oldest first, or `None`.
    ///
    /// The upper layer acts on it: a UE's RRC treats it as a radio link failure
    /// (TS 38.331 §5.3.10.3). The entity keeps retransmitting meanwhile; each
    /// SDU is indicated once.
    pub fn take_max_retx_reached(&mut self) -> Option<u32> {
        self.am_max_retx_reached.pop_front()
    }

    /// `RETX_COUNT` of `sn` (TS 38.322 §5.3.2), `None` if it has not been
    /// considered for retransmission since it was sent, or is acknowledged.
    pub fn retx_count(&self, sn: u32) -> Option<u32> {
        self.am_retx_count.get(&sn).copied()
    }

    /// `POLL_SN` (TS 38.322 §7.1).
    pub fn poll_sn(&self) -> u32 {
        self.am_poll_sn
    }

    /// Whether `t-PollRetransmit` is running.
    pub fn t_poll_retransmit_running(&self) -> bool {
        self.t_poll_retransmit_deadline.is_some()
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── TM mode ───────────────────────────────────────────────────────────────

    #[test]
    fn tm_passthrough_small_sdu() {
        let mut e = RlcEntity::new(RlcMode::TransparentMode, SnSize::Sn12);
        let sdu = vec![1u8, 2, 3, 4, 5];
        e.submit_sdu(sdu.clone());
        let pdu = e.build_pdu(64).expect("should produce a PDU");
        assert_eq!(pdu, sdu, "TM must return SDU verbatim");
        assert!(e.build_pdu(64).is_none(), "no more PDUs");
    }

    #[test]
    fn tm_oversized_sdu_dropped() {
        let mut e = RlcEntity::new(RlcMode::TransparentMode, SnSize::Sn12);
        e.submit_sdu(vec![0u8; 200]);
        // MAC only grants 100 bytes — TM cannot segment, so PDU is dropped
        let pdu = e.build_pdu(100);
        assert!(pdu.is_none(), "oversized TM SDU must be dropped");
    }

    #[test]
    fn tm_receive_passthrough() {
        let mut e = RlcEntity::new(RlcMode::TransparentMode, SnSize::Sn12);
        let raw = vec![0xAA, 0xBB, 0xCC];
        e.receive_pdu(&raw);
        let out = e.poll_reassembled().expect("must have data");
        assert_eq!(out, raw);
        assert!(e.poll_reassembled().is_none());
    }

    #[test]
    fn tm_multiple_sdus_fifo_order() {
        let mut tx = RlcEntity::new(RlcMode::TransparentMode, SnSize::Sn12);
        tx.submit_sdu(vec![1, 2]);
        tx.submit_sdu(vec![3, 4]);
        assert_eq!(tx.build_pdu(64).unwrap(), vec![1, 2]);
        assert_eq!(tx.build_pdu(64).unwrap(), vec![3, 4]);
        assert!(tx.build_pdu(64).is_none());
    }

    // ── UM mode (SN12) ────────────────────────────────────────────────────────

    #[test]
    fn um_small_sdu_fits_in_one_pdu() {
        let mut tx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        let mut rx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        let sdu = b"hello world".to_vec();
        tx.submit_sdu(sdu.clone());

        let pdu = tx.build_pdu(256).expect("PDU");
        assert!(tx.build_pdu(256).is_none(), "only one PDU for small SDU");

        rx.receive_pdu(&pdu);
        let out = rx.poll_reassembled().expect("reassembled");
        assert_eq!(out, sdu);
    }

    #[test]
    fn um_segmentation_and_reassembly() {
        let mut tx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        let mut rx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);

        let sdu = vec![0xABu8; 100];
        tx.submit_sdu(sdu.clone());

        // Pull PDUs with 40-byte MAC grants (2-byte UM header)
        let mut pdus = Vec::new();
        while let Some(pdu) = tx.build_pdu(40) {
            pdus.push(pdu);
        }
        // 100 bytes / 38 bytes payload = 3 PDUs (38 + 38 + 24)
        assert!(pdus.len() >= 2, "must produce multiple segments");
        assert!(tx.build_pdu(40).is_none(), "all segments sent");

        for pdu in &pdus {
            rx.receive_pdu(pdu);
        }
        let out = rx.poll_reassembled().expect("reassembled");
        assert_eq!(out, sdu, "reassembled SDU must match original");
    }

    #[test]
    fn um_out_of_order_reassembly() {
        let mut tx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        let mut rx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);

        let sdu = vec![0x55u8; 60];
        tx.submit_sdu(sdu.clone());

        let pdu1 = tx.build_pdu(30).unwrap();
        let pdu2 = tx.build_pdu(30).unwrap();
        let pdu3 = tx.build_pdu(30).unwrap();
        assert!(tx.build_pdu(30).is_none());

        // Deliver out-of-order: last first, then middle, then first
        rx.receive_pdu(&pdu3);
        assert!(rx.poll_reassembled().is_none(), "not yet complete");
        rx.receive_pdu(&pdu2);
        assert!(rx.poll_reassembled().is_none(), "still not complete");
        rx.receive_pdu(&pdu1);
        let out = rx.poll_reassembled().expect("complete after all segments");
        assert_eq!(out, sdu);
    }

    #[test]
    fn um_multiple_sdus_sequential() {
        let mut tx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        let mut rx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);

        for i in 0u8..4 {
            tx.submit_sdu(vec![i; 10]);
        }
        while let Some(pdu) = tx.build_pdu(64) {
            rx.receive_pdu(&pdu);
        }
        for i in 0u8..4 {
            let sdu = rx.poll_reassembled().unwrap_or_else(|| panic!("sdu {i}"));
            assert_eq!(sdu, vec![i; 10]);
        }
        assert!(rx.poll_reassembled().is_none());
    }

    #[test]
    fn um_sn6_segmentation_reassembly() {
        let mut tx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn6);
        let mut rx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn6);

        let sdu = vec![0xCCu8; 50];
        tx.submit_sdu(sdu.clone());

        let mut pdus = Vec::new();
        while let Some(p) = tx.build_pdu(20) {
            pdus.push(p);
        }
        assert!(!pdus.is_empty());
        for p in &pdus {
            rx.receive_pdu(p);
        }
        let out = rx.poll_reassembled().expect("reassembled");
        assert_eq!(out, sdu);
    }

    // ── AM mode (SN12) ────────────────────────────────────────────────────────

    #[test]
    fn am_small_sdu_fits_in_one_pdu() {
        let mut tx = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn12);
        let mut rx = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn12);

        let sdu = vec![0x42u8; 20];
        tx.submit_sdu(sdu.clone());

        let pdu = tx.build_pdu(64).expect("PDU");
        assert!(tx.build_pdu(64).is_none());

        rx.receive_pdu(&pdu);
        let out = rx.poll_reassembled().expect("reassembled");
        assert_eq!(out, sdu);
    }

    #[test]
    fn am_segmentation_and_reassembly() {
        let mut tx = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn12);
        let mut rx = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn12);

        let sdu = vec![0xBBu8; 80];
        tx.submit_sdu(sdu.clone());

        let mut pdus = Vec::new();
        while let Some(p) = tx.build_pdu(30) {
            pdus.push(p);
        }
        assert!(pdus.len() >= 3);

        for p in &pdus {
            rx.receive_pdu(p);
        }
        let out = rx.poll_reassembled().expect("reassembled");
        assert_eq!(out, sdu);
    }

    #[test]
    fn am_retransmission_on_request() {
        let mut tx = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn12);
        let mut rx = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn12);

        let sdu = vec![0x77u8; 10];
        tx.submit_sdu(sdu.clone());

        // Transmit — store the PDU
        let pdu = tx.build_pdu(64).expect("original PDU");
        assert!(tx.build_pdu(64).is_none());

        // Simulate loss: don't deliver the PDU.
        // Sender schedules retransmission for SN 0
        tx.request_retransmit(0);

        // Second grant: should get the retransmitted PDU
        let retx_pdu = tx.build_pdu(64).expect("retransmitted PDU");
        assert_eq!(pdu, retx_pdu, "retransmit must equal original");

        // Now deliver to receiver
        rx.receive_pdu(&retx_pdu);
        let out = rx.poll_reassembled().expect("reassembled");
        assert_eq!(out, sdu);
    }

    #[test]
    fn am_status_pdu_clears_unacked() {
        let mut tx = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn12);

        tx.submit_sdu(vec![0x01u8; 10]);
        tx.submit_sdu(vec![0x02u8; 10]);

        // Build PDUs for both SDUs
        let _p0 = tx.build_pdu(64).unwrap();
        let _p1 = tx.build_pdu(64).unwrap();

        assert_eq!(tx.am_unacked.len(), 2);

        // Receiver sends STATUS PDU acking SN 2 (both SNs 0 and 1 received)
        let status = RlcStatusPdu::new(2);
        let status_bytes = status.encode_sn12();
        tx.receive_pdu(&status_bytes);

        assert_eq!(tx.am_unacked.len(), 0, "all SNs should be cleared on ACK");
    }

    #[test]
    fn am_sn18_roundtrip() {
        let mut tx = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn18);
        let mut rx = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn18);

        let sdu = vec![0xEEu8; 50];
        tx.submit_sdu(sdu.clone());

        let mut pdus = Vec::new();
        while let Some(p) = tx.build_pdu(20) {
            pdus.push(p);
        }
        for p in &pdus {
            rx.receive_pdu(p);
        }
        let out = rx.poll_reassembled().expect("reassembled");
        assert_eq!(out, sdu);
    }

    // ── General ───────────────────────────────────────────────────────────────

    #[test]
    fn has_data_reflects_buffer_state() {
        let mut e = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        assert!(!e.has_data());
        e.submit_sdu(vec![1, 2, 3]);
        assert!(e.has_data());
        e.build_pdu(64);
        assert!(!e.has_data());
    }

    #[test]
    fn empty_sdu_is_dropped() {
        let mut e = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        e.submit_sdu(vec![]);
        assert!(!e.has_data(), "empty SDU should be dropped silently");
    }

    // ── UM receive window, state variables and t-Reassembly (#34) ─────────────

    /// A UM entity whose `t-Reassembly` fires the moment it is polled, so expiry
    /// is deterministic without sleeping.
    fn um_rx_with_instant_timer() -> RlcEntity {
        let mut rx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        rx.set_t_reassembly(Some(Duration::ZERO));
        rx
    }

    /// Encodes a UMD PDU directly, so a test can choose the SN and SI rather
    /// than only what a transmitter happens to produce.
    fn umd(si: SegmentationInfo, sn: u16, so: Option<u16>, data: &[u8]) -> Vec<u8> {
        RlcUmPdu {
            si,
            sn,
            so,
            data: data.to_vec(),
        }
        .encode_sn12()
    }

    /// FLIPPED by issue #103. This asserted that a complete SDU advances
    /// `RX_Next_Highest` and `RX_Next_Reassembly`, which was true only while the
    /// PDU carried an SN in violation of TS 38.322 §6.2.2.3. It has no SN now, so
    /// §5.2.2.2.2's first branch delivers it immediately and there is nothing to
    /// place in the reception buffer -- the state variables must NOT move.
    #[test]
    fn a_complete_sdu_is_delivered_without_touching_the_um_state_variables() {
        let mut rx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        rx.receive_pdu(&umd(SegmentationInfo::FullSdu, 0, None, &[1, 2, 3]));

        assert_eq!(rx.poll_reassembled(), Some(vec![1, 2, 3]));
        assert_eq!(
            rx.rx_next_highest(),
            0,
            "a PDU with no SN cannot advance RX_Next_Highest"
        );
        assert_eq!(
            rx.rx_next_reassembly(),
            0,
            "nor RX_Next_Reassembly: there is no SN to have reassembled"
        );
        assert!(!rx.t_reassembly_running(), "nothing is outstanding");
        assert_eq!(
            rx.reassembly_buffer_len(),
            0,
            "a complete SDU is never buffered"
        );
    }

    /// CRITERION 4 (issue #103): the transmitter's size accounting follows the
    /// SHORTER complete-SDU header, so an SDU that fits only with a 1-octet header
    /// goes out whole instead of being segmented.
    ///
    /// This is the boundary the old accounting got wrong: it always reserved two
    /// octets, so a grant of `len + 1` was one short and the SDU was split into two
    /// PDUs — costing an extra PDU and, worse, making a complete SDU look segmented
    /// to a peer.
    #[test]
    fn an_sdu_that_fits_only_under_the_short_header_is_sent_whole() {
        let payload = vec![0x42u8; 20];

        // A grant of exactly payload + 1: room for the complete-SDU header and not a
        // byte more.
        let mut tx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        tx.submit_sdu(payload.clone());
        let pdu = tx.build_pdu(payload.len() + 1).expect("it must fit");
        assert_eq!(
            pdu.len(),
            payload.len() + 1,
            "the whole SDU plus a one-octet header"
        );
        let decoded = RlcUmPdu::decode_sn12(&pdu).expect("decodable");
        assert_eq!(
            decoded.si,
            SegmentationInfo::FullSdu,
            "it must go out as a COMPLETE SDU, not as a first segment"
        );
        assert_eq!(decoded.data, payload);
        assert!(
            tx.build_pdu(64).is_none(),
            "nothing may be left over -- the SDU was sent whole"
        );

        // One octet less and it genuinely does not fit whole: the SDU is segmented,
        // the header grows to two octets, and the first segment carries an SN.
        let mut tx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        tx.submit_sdu(payload.clone());
        let first = tx.build_pdu(payload.len()).expect("a first segment");
        let decoded = RlcUmPdu::decode_sn12(&first).expect("decodable");
        assert_eq!(decoded.si, SegmentationInfo::FirstSegment);
        assert_eq!(
            first.len(),
            payload.len(),
            "two octets of header, so two bytes fewer of payload"
        );
        assert_eq!(decoded.data.len(), payload.len() - 2);

        // And the remainder arrives, so the boundary case loses nothing.
        let rest = tx.build_pdu(64).expect("the last segment");
        let rest_decoded = RlcUmPdu::decode_sn12(&rest).expect("decodable");
        assert_eq!(rest_decoded.si, SegmentationInfo::LastSegment);
        assert_eq!(
            [decoded.data, rest_decoded.data].concat(),
            payload,
            "the two segments must reassemble to the original"
        );
    }

    /// A complete SDU produced by the transmitter round-trips through the receiver
    /// with no SN anywhere in between -- the two halves of the change agreeing.
    #[test]
    fn a_transmitted_complete_sdu_is_received_without_an_sn() {
        let payload = vec![0x7Eu8; 30];
        let mut tx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        tx.submit_sdu(payload.clone());
        let pdu = tx.build_pdu(1500).expect("a complete-SDU PDU");
        assert_eq!(pdu.len(), payload.len() + 1);

        let mut rx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        rx.receive_pdu(&pdu);
        assert_eq!(rx.poll_reassembled(), Some(payload));
    }

    /// And a SEGMENTED SDU still does advance them, which is what stops the
    /// assertion above from being satisfied by an entity that tracks nothing.
    #[test]
    fn a_segmented_sdu_still_advances_the_um_state_variables() {
        let mut rx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        rx.receive_pdu(&umd(SegmentationInfo::FirstSegment, 0, None, &[1, 2]));
        rx.receive_pdu(&umd(SegmentationInfo::LastSegment, 0, Some(2), &[3, 4]));

        assert_eq!(rx.poll_reassembled(), Some(vec![1, 2, 3, 4]));
        assert_eq!(rx.rx_next_highest(), 1, "RX_Next_Highest is one past SN 0");
        assert_eq!(rx.rx_next_reassembly(), 1);
    }

    /// FLIPPED by issue #103. This asserted that RLC suppresses a replayed complete
    /// SDU, which it could do only because the PDU carried an SN it should not have.
    ///
    /// A conformant complete-SDU PDU has nothing to recognise a replay by, so
    /// TS 38.322 §5.2.2.2.2 delivers BOTH copies and duplicate detection belongs to
    /// PDCP, keyed on the PDCP SN (TS 38.323 §5.2.2.1). That is why #103 was ordered
    /// after #33: removing the SN before PDCP existed would have reintroduced
    /// duplicate delivery with nothing to catch it.
    #[test]
    fn a_replayed_complete_sdu_is_delivered_twice_because_rlc_cannot_tell() {
        let mut rx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        let pdu = umd(SegmentationInfo::FullSdu, 0, None, &[0xAA; 8]);

        rx.receive_pdu(&pdu);
        assert_eq!(rx.poll_reassembled(), Some(vec![0xAA; 8]));

        rx.receive_pdu(&pdu);
        assert_eq!(
            rx.poll_reassembled(),
            Some(vec![0xAA; 8]),
            "RLC has no SN on a complete SDU, so it cannot suppress the replay -- \
             PDCP does, and `nextgsim-pdcp` has the test that proves it"
        );
    }

    /// A replayed SEGMENT is still suppressed by RLC, because a segment does carry
    /// an SN. Without this, the test above would read as "RLC dedupes nothing".
    #[test]
    fn a_replayed_segment_is_still_suppressed_by_rlc() {
        let mut rx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        rx.receive_pdu(&umd(SegmentationInfo::FirstSegment, 0, None, &[1, 2]));
        rx.receive_pdu(&umd(SegmentationInfo::LastSegment, 0, Some(2), &[3, 4]));
        assert_eq!(rx.poll_reassembled(), Some(vec![1, 2, 3, 4]));

        // The same segments again: SN 0 is now below RX_Next_Reassembly.
        let err = rx
            .receive_pdu_checked(&umd(SegmentationInfo::FirstSegment, 0, None, &[1, 2]))
            .expect_err("a replayed segment must be refused");
        assert!(
            matches!(err, RlcError::SnOutsideWindow { sn: 0 }),
            "expected SnOutsideWindow, got {err:?}"
        );
        assert_eq!(rx.poll_reassembled(), None);
    }

    #[test]
    fn a_stale_sn_is_reported_as_outside_the_reassembly_window() {
        let mut rx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        // Driven with SEGMENTS, not complete SDUs: after issue #103 a complete SDU
        // has no SN and advances no state, so it cannot make an SN stale.
        rx.receive_pdu(&umd(SegmentationInfo::FirstSegment, 0, None, &[1]));
        rx.receive_pdu(&umd(SegmentationInfo::LastSegment, 0, Some(1), &[2]));
        rx.receive_pdu(&umd(SegmentationInfo::FirstSegment, 1, None, &[3]));
        rx.receive_pdu(&umd(SegmentationInfo::LastSegment, 1, Some(1), &[4]));
        while rx.poll_reassembled().is_some() {}

        // SN 0 has been delivered; a segment for it must not be buffered.
        let err = rx
            .receive_pdu_checked(&umd(SegmentationInfo::FirstSegment, 0, None, &[9, 9]))
            .expect_err("a stale SN must be refused");
        assert!(
            matches!(err, RlcError::SnOutsideWindow { sn: 0 }),
            "expected SnOutsideWindow, got {err:?}"
        );
        assert_eq!(
            rx.reassembly_buffer_len(),
            0,
            "a refused PDU must not occupy the reassembly buffer"
        );
    }

    /// The other direction is NOT a drop: TS 38.322 §5.2.2.2.3 advances
    /// `RX_Next_Highest` to admit an SN ahead of the window. Dropping it would
    /// stall the receiver permanently after a burst loss.
    #[test]
    fn an_sn_ahead_of_the_window_advances_it_instead_of_being_dropped() {
        let mut rx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        rx.receive_pdu(&umd(SegmentationInfo::FirstSegment, 100, None, &[1, 2]));

        assert_eq!(rx.rx_next_highest(), 101);
        assert_eq!(
            rx.reassembly_buffer_len(),
            1,
            "the segment is buffered, not discarded"
        );
    }

    /// TS 38.322 §5.2.2.2.4: on expiry `RX_Next_Reassembly` advances past the
    /// SDU under reassembly and every segment below it is discarded — otherwise
    /// one lost middle segment strands the SDU and leaks the buffer forever.
    #[test]
    fn t_reassembly_expiry_discards_the_stranded_sdu_and_advances_the_pointer() {
        let mut rx = um_rx_with_instant_timer();

        // SDU 0 arrives as first + last with the middle segment lost.
        rx.receive_pdu(&umd(SegmentationInfo::FirstSegment, 0, None, &[1, 2, 3, 4]));
        rx.receive_pdu(&umd(SegmentationInfo::LastSegment, 0, Some(8), &[9, 9]));
        assert_eq!(rx.reassembly_buffer_len(), 1, "partial SDU is buffered");
        assert!(rx.t_reassembly_running(), "t-Reassembly must be running");
        assert!(rx.poll_reassembled().is_none(), "nothing to deliver yet");

        assert!(
            rx.poll_t_reassembly(Instant::now()),
            "the timer must report the expiry it handled"
        );

        assert_eq!(
            rx.reassembly_buffer_len(),
            0,
            "the stranded segments must be discarded"
        );
        assert_eq!(
            rx.rx_next_reassembly(),
            1,
            "RX_Next_Reassembly must advance past the abandoned SN"
        );
        assert!(
            rx.poll_reassembled().is_none(),
            "a partial SDU must never be delivered"
        );
        assert!(
            !rx.t_reassembly_running(),
            "nothing is outstanding, so the timer must not restart"
        );
    }

    /// After the abandoned SN, the next SDU still gets through: expiry must move
    /// the receiver on rather than wedge it.
    #[test]
    fn reception_continues_after_a_t_reassembly_expiry() {
        let mut rx = um_rx_with_instant_timer();
        rx.receive_pdu(&umd(SegmentationInfo::FirstSegment, 0, None, &[1, 2, 3, 4]));
        rx.poll_t_reassembly(Instant::now());

        rx.receive_pdu(&umd(SegmentationInfo::FullSdu, 1, None, &[7, 7, 7]));
        assert_eq!(rx.poll_reassembled(), Some(vec![7, 7, 7]));
    }

    /// A completed SDU stops the timer: nothing is missing any more.
    #[test]
    fn completing_the_awaited_sdu_stops_t_reassembly() {
        let mut rx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        rx.receive_pdu(&umd(SegmentationInfo::FirstSegment, 0, None, &[1, 2]));
        assert!(rx.t_reassembly_running());

        rx.receive_pdu(&umd(SegmentationInfo::LastSegment, 0, Some(2), &[3, 4]));
        assert_eq!(rx.poll_reassembled(), Some(vec![1, 2, 3, 4]));
        assert!(
            !rx.t_reassembly_running(),
            "the SDU is complete, so t-Reassembly must stop"
        );
    }

    /// With `t-Reassembly` disabled the entity keeps the pre-#34 behaviour: the
    /// partial SDU waits indefinitely. Configurable rather than removed, because
    /// a bearer configured without the timer is a legal RRC configuration.
    #[test]
    fn a_disabled_t_reassembly_never_discards() {
        let mut rx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        rx.set_t_reassembly(None);
        rx.receive_pdu(&umd(SegmentationInfo::FirstSegment, 0, None, &[1, 2]));

        assert!(!rx.t_reassembly_running());
        assert!(!rx.poll_t_reassembly(Instant::now()));
        assert_eq!(rx.reassembly_buffer_len(), 1);
    }

    /// A repeated byte segment must be refused rather than inserted twice: the
    /// reassembly buffer is keyed by offset, and accepting a second copy of one
    /// offset would either overwrite the first or corrupt the length bookkeeping.
    /// Pinned here because the revert pass showed nothing covered it.
    #[test]
    fn a_duplicate_byte_segment_is_refused() {
        let mut rx = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        let first = umd(SegmentationInfo::FirstSegment, 0, None, &[1, 2, 3, 4]);

        rx.receive_pdu_checked(&first).expect("first copy accepted");
        let err = rx
            .receive_pdu_checked(&first)
            .expect_err("the duplicate must be refused");
        assert!(
            matches!(err, RlcError::DuplicateSegment { sn: 0, so: 0 }),
            "expected DuplicateSegment{{sn: 0, so: 0}}, got {err:?}"
        );

        // And the SDU still completes from the remaining segment, so the refusal
        // did not damage what was already buffered.
        rx.receive_pdu(&umd(SegmentationInfo::LastSegment, 0, Some(4), &[5, 6]));
        assert_eq!(rx.poll_reassembled(), Some(vec![1, 2, 3, 4, 5, 6]));
    }

    // ── AM ARQ: STATUS, auto-retransmission and timers (#15) ─────────────────

    /// `pdu` with its P field set.
    fn with_poll(pdu: &[u8]) -> Vec<u8> {
        let mut polled = pdu.to_vec();
        polled[0] |= 0x40;
        polled
    }

    /// Whether an encoded AMD PDU carries a poll.
    fn polled(pdu: &[u8]) -> bool {
        pdu[0] & 0x40 != 0
    }

    /// An AM transmitter with `poll_pdu`, `poll_byte` and `max_retx_threshold`,
    /// and every other parameter at its default.
    fn am_tx_680(
        poll_pdu: Option<u32>,
        poll_byte: Option<u64>,
        max_retx_threshold: u8,
    ) -> RlcEntity {
        let mut tx = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn12);
        tx.apply_am_config(RlcAmConfig {
            poll_pdu: poll_pdu.and_then(NonZeroU32::new),
            poll_byte: poll_byte.and_then(NonZeroU64::new),
            max_retx_threshold: NonZeroU8::new(max_retx_threshold).unwrap(),
            t_poll_retransmit: Some(Duration::from_secs(60)),
            ..RlcAmConfig::default()
        });
        tx
    }

    /// The indexes of the polled PDUs among `n` SDUs of `len` bytes, each sent
    /// whole in its own PDU.
    fn polled_indexes_680(tx: &mut RlcEntity, n: u8, len: usize) -> Vec<usize> {
        for i in 0..n {
            tx.submit_sdu(vec![i; len]);
        }
        let pdus: Vec<Vec<u8>> = std::iter::from_fn(|| tx.build_pdu(len + 2)).collect();
        assert_eq!(pdus.len(), usize::from(n), "one PDU per SDU");
        (0..pdus.len()).filter(|i| polled(&pdus[*i])).collect()
    }

    /// TS 38.322 §5.3.3.2: a poll every `pollPDU` new PDUs, and on the PDU that
    /// empties the buffers. Before #680 every SDU was polled.
    #[test]
    fn poll_pdu_polls_every_n_new_pdus_680() {
        let mut tx = am_tx_680(Some(4), None, 32);
        assert_eq!(polled_indexes_680(&mut tx, 10, 8), vec![3, 7, 9]);
        assert_eq!(tx.poll_sn(), 9, "POLL_SN is the highest SN submitted");
    }

    /// TS 38.322 §5.3.3.2: a poll once `pollByte` new data bytes (headers not
    /// counted) have been sent since the last one.
    #[test]
    fn poll_byte_polls_after_n_new_data_bytes_680() {
        let mut tx = am_tx_680(None, Some(100), 32);
        // 40 data bytes a PDU: 40, 80, 120 >= 100 polls, and the count restarts.
        assert_eq!(polled_indexes_680(&mut tx, 9, 40), vec![2, 5, 8]);

        // A segment counts only its own new bytes: an SDU of 150 bytes in
        // 50-byte grants is 48 + 46 + 46 + 10 data bytes, so the third segment
        // reaches 140 and polls, and the last empties the buffers.
        let mut tx = am_tx_680(None, Some(140), 32);
        tx.submit_sdu(vec![7u8; 150]);
        let pdus: Vec<Vec<u8>> = std::iter::from_fn(|| tx.build_pdu(50)).collect();
        assert_eq!(
            pdus.iter().map(|p| polled(p)).collect::<Vec<_>>(),
            vec![false, false, true, true]
        );
    }

    /// `infinity` for both: only the PDU that empties the buffers polls.
    #[test]
    fn infinite_poll_pdu_and_poll_byte_poll_only_on_empty_buffers_680() {
        let mut tx = am_tx_680(None, None, 32);
        assert_eq!(polled_indexes_680(&mut tx, 10, 200), vec![9]);
    }

    /// TS 38.322 §5.3.3.4: t-PollRetransmit expiry with new data queued sends no
    /// retransmission; the next new PDU carries the poll instead.
    #[test]
    fn t_poll_retransmit_expiry_with_data_queued_polls_the_next_new_pdu_680() {
        let mut tx = am_tx_680(None, None, 32);
        tx.set_t_poll_retransmit(Some(Duration::ZERO));
        tx.submit_sdu(vec![1u8; 8]);
        assert!(polled(&tx.build_pdu(64).unwrap()), "it empties the buffers");

        tx.submit_sdu(vec![2u8; 8]);
        tx.submit_sdu(vec![3u8; 8]);
        assert!(
            tx.poll_am_timers(Instant::now()),
            "t-PollRetransmit expired"
        );
        let next = tx.build_pdu(64).unwrap();
        assert_eq!(
            RlcAmPdu::decode_sn12(&next).unwrap().sn,
            1,
            "new data, not a retransmission"
        );
        assert!(polled(&next), "the expiry's poll goes in the next PDU");
        assert_eq!(
            tx.retx_count(0),
            None,
            "SN 0 was not considered for retransmission"
        );
    }

    /// TS 38.322 §5.3.3.3: t-PollRetransmit stops only on a STATUS report that
    /// acknowledges POLL_SN, positively or negatively.
    #[test]
    fn t_poll_retransmit_stops_only_when_poll_sn_is_reported_680() {
        let mut tx = am_tx_680(None, None, 32);
        for i in 0..3u8 {
            tx.submit_sdu(vec![i; 8]);
        }
        let _: Vec<Vec<u8>> = std::iter::from_fn(|| tx.build_pdu(64)).collect();
        assert_eq!(tx.poll_sn(), 2);
        assert!(tx.t_poll_retransmit_running());

        // ACK_SN 2: SNs 0 and 1 only. POLL_SN is not reported on.
        tx.receive_pdu(&RlcStatusPdu::with_nacks(2, vec![]).encode_sn12());
        assert!(
            tx.t_poll_retransmit_running(),
            "a report short of POLL_SN leaves the poll outstanding"
        );

        // ACK_SN 3 with SN 2 NACKed: POLL_SN is reported on (negatively).
        tx.receive_pdu(&RlcStatusPdu::with_nacks(3, vec![RlcStatusNack::sdu(2)]).encode_sn12());
        assert!(!tx.t_poll_retransmit_running());
    }

    /// TS 38.322 §5.3.2: RETX_COUNT is 0 on the first NACK and counts each later
    /// one; reaching maxRetxThreshold is indicated to upper layers, once.
    #[test]
    fn max_retx_threshold_is_indicated_once_680() {
        let mut tx = am_tx_680(None, None, 2);
        tx.submit_sdu(vec![9u8; 8]);
        tx.build_pdu(64).unwrap();
        let nack0 = RlcStatusPdu::with_nacks(1, vec![RlcStatusNack::sdu(0)]).encode_sn12();

        for (round, expected_count) in [0u32, 1, 2, 3].into_iter().enumerate() {
            tx.receive_pdu(&nack0);
            assert_eq!(tx.retx_count(0), Some(expected_count), "NACK {round}");
            let indicated = tx.take_max_retx_reached();
            if expected_count == 2 {
                assert_eq!(indicated, Some(0), "RETX_COUNT = maxRetxThreshold");
            } else {
                assert_eq!(indicated, None, "RETX_COUNT {expected_count}");
            }
            assert!(tx.build_pdu(64).is_some(), "still retransmitted");
        }

        // An acknowledgement ends the SDU's count.
        tx.receive_pdu(&RlcStatusPdu::with_nacks(1, vec![]).encode_sn12());
        assert_eq!(tx.retx_count(0), None);
        assert_eq!(tx.unacked_len(), 0);
    }

    /// TS 38.322 §5.3.2: an SN already pending retransmission is not counted
    /// again, so two NACKed segments of one SDU in one STATUS PDU, or a NACK
    /// before the queued retransmission went out, add nothing.
    #[test]
    fn a_pending_retransmission_is_counted_once_680() {
        let mut tx = am_tx_680(None, None, 1);
        tx.submit_sdu(vec![9u8; 8]);
        tx.build_pdu(64).unwrap();
        let nack0 = RlcStatusPdu::with_nacks(1, vec![RlcStatusNack::sdu(0)]).encode_sn12();
        tx.receive_pdu(&nack0);
        assert_eq!(tx.retx_count(0), Some(0));
        tx.build_pdu(64).unwrap();

        let two_segments = RlcStatusPdu::with_nacks(
            1,
            vec![
                RlcStatusNack {
                    nack_sn: 0,
                    so_range: Some((0, 3)),
                    nack_range: None,
                },
                RlcStatusNack {
                    nack_sn: 0,
                    so_range: Some((4, 7)),
                    nack_range: None,
                },
            ],
        )
        .encode_sn12();
        tx.receive_pdu(&two_segments);
        assert_eq!(
            tx.retx_count(0),
            Some(1),
            "one increment for the STATUS PDU"
        );
        assert_eq!(tx.take_max_retx_reached(), Some(0), "t1 is reached");

        // Not sent yet, so NACKed again it is still pending: no increment.
        tx.receive_pdu(&nack0);
        assert_eq!(tx.retx_count(0), Some(1));
        assert_eq!(tx.take_max_retx_reached(), None);
    }

    /// A retransmission is polled only when it empties the buffers (or a
    /// t-PollRetransmit expiry asked for a poll): of two NACKed SNs, only the
    /// second retransmission polls.
    #[test]
    fn a_retransmission_polls_only_when_it_empties_the_buffers_680() {
        let mut tx = am_tx_680(None, None, 32);
        for i in 0..3u8 {
            tx.submit_sdu(vec![i; 8]);
        }
        let _: Vec<Vec<u8>> = std::iter::from_fn(|| tx.build_pdu(64)).collect();
        tx.receive_pdu(
            &RlcStatusPdu::with_nacks(3, vec![RlcStatusNack::sdu(0), RlcStatusNack::sdu(1)])
                .encode_sn12(),
        );
        let first = tx.build_pdu(64).unwrap();
        let second = tx.build_pdu(64).unwrap();
        assert!(!polled(&first), "SN 1 is still queued behind it");
        assert!(polled(&second));
        assert_eq!(RlcAmPdu::decode_sn12(&second).unwrap().sn, 1);
    }

    /// The configuration #681 applies from RRC reads back as applied, and an
    /// entity starts with the `DEFAULT_*` values.
    #[test]
    fn am_config_applies_and_reads_back_680() {
        let mut tx = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn18);
        assert_eq!(tx.am_config(), RlcAmConfig::default());
        assert_eq!(
            RlcAmConfig::default(),
            RlcAmConfig {
                t_poll_retransmit: Some(Duration::from_millis(45)),
                poll_pdu: NonZeroU32::new(4),
                poll_byte: NonZeroU64::new(1000),
                max_retx_threshold: NonZeroU8::new(32).unwrap(),
                t_reassembly: Some(Duration::from_millis(50)),
                t_status_prohibit: Some(Duration::from_millis(10)),
            }
        );
        let config = RlcAmConfig {
            t_poll_retransmit: Some(Duration::from_millis(5)),
            poll_pdu: None,
            poll_byte: NonZeroU64::new(25_000),
            max_retx_threshold: NonZeroU8::new(8).unwrap(),
            t_reassembly: None,
            t_status_prohibit: Some(Duration::ZERO),
        };
        tx.apply_am_config(config);
        assert_eq!(tx.am_config(), config);
    }

    /// A 150-byte SDU with distinct bytes, so a segment's place shows in its data.
    fn sdu_717() -> Vec<u8> {
        (0..150u8).collect()
    }

    /// `(SO, SI, data)` of an encoded 12-bit-SN AMD PDU.
    fn segment_717(pdu: &[u8]) -> (u16, SegmentationInfo, Vec<u8>) {
        let decoded = RlcAmPdu::decode_sn12(pdu).unwrap();
        (decoded.so.unwrap_or(0), decoded.si, decoded.data)
    }

    /// #717: a middle segment lost on the air is retransmitted, and the SDU is
    /// delivered. Before, the store kept only the last segment, so the NACK
    /// resent that and the SDU never completed.
    #[test]
    fn a_lost_middle_segment_is_retransmitted_and_the_sdu_delivered_717() {
        let (mut tx, mut rx) = am_pair();
        let sdu = sdu_717();
        tx.submit_sdu(sdu.clone());
        let pdus: Vec<Vec<u8>> = std::iter::from_fn(|| tx.build_pdu(50)).collect();
        assert_eq!(
            pdus.iter().map(|p| segment_717(p).0).collect::<Vec<_>>(),
            vec![0, 48, 94, 140]
        );

        // The segment at SO 48 is lost.
        for i in [0, 2, 3] {
            rx.receive_pdu(&pdus[i]);
        }
        assert_eq!(rx.poll_reassembled(), None);
        let _ack_only = rx.build_status_pdu();
        assert!(rx.poll_am_timers(Instant::now()), "t-Reassembly expires");
        let status = rx.build_status_pdu().expect("a report NACKing SN 0");
        tx.receive_pdu(&status);

        let retx: Vec<Vec<u8>> = std::iter::from_fn(|| tx.build_pdu(50)).collect();
        assert!(
            retx.iter()
                .map(|p| segment_717(p))
                .any(|(so, _, data)| so == 48 && data == sdu[48..94]),
            "the lost middle segment is among the retransmissions"
        );
        for pdu in &retx {
            rx.receive_pdu(pdu);
        }
        assert_eq!(
            rx.poll_reassembled(),
            Some(sdu),
            "the SDU is delivered whole"
        );
    }

    /// #717: a NACK with SOstart/SOend resends only that byte range, as a
    /// segment with its SO; SOend 0xFFFF means to the last byte (TS 38.322
    /// §6.2.3.15).
    #[test]
    fn an_so_range_nack_resends_only_that_range_717() {
        let (mut tx, _rx) = am_pair();
        let sdu = sdu_717();
        tx.submit_sdu(sdu.clone());
        let _: Vec<Vec<u8>> = std::iter::from_fn(|| tx.build_pdu(50)).collect();

        let nack = |so_range| {
            RlcStatusPdu::with_nacks(
                1,
                vec![RlcStatusNack {
                    nack_sn: 0,
                    so_range: Some(so_range),
                    nack_range: None,
                }],
            )
            .encode_sn12()
        };
        tx.receive_pdu(&nack((48, 93)));
        let retx: Vec<Vec<u8>> = std::iter::from_fn(|| tx.build_pdu(64)).collect();
        assert_eq!(retx.len(), 1);
        assert_eq!(
            segment_717(&retx[0]),
            (48, SegmentationInfo::MiddleSegment, sdu[48..94].to_vec())
        );

        tx.receive_pdu(&nack((94, u16::MAX)));
        let retx: Vec<Vec<u8>> = std::iter::from_fn(|| tx.build_pdu(64)).collect();
        assert_eq!(retx.len(), 1);
        assert_eq!(
            segment_717(&retx[0]),
            (94, SegmentationInfo::LastSegment, sdu[94..].to_vec())
        );
    }

    /// #717: a retransmission is re-segmented to the grant at that moment
    /// (TS 38.322 §5.3.2), so a grant smaller than the original PDU no longer
    /// holds it back, and a receiver reassembles the pieces.
    #[test]
    fn a_retransmission_is_resegmented_to_a_smaller_grant_717() {
        let (mut tx, _rx) = am_pair();
        let sdu: Vec<u8> = (0..40u8).collect();
        tx.submit_sdu(sdu.clone());
        tx.build_pdu(64).expect("sent whole");
        tx.receive_pdu(&RlcStatusPdu::with_nacks(1, vec![RlcStatusNack::sdu(0)]).encode_sn12());

        let retx: Vec<Vec<u8>> = std::iter::from_fn(|| tx.build_pdu(20)).collect();
        assert_eq!(
            retx.iter()
                .map(|p| {
                    let (so, si, data) = segment_717(p);
                    (so, si, data.len(), polled(p))
                })
                .collect::<Vec<_>>(),
            vec![
                (0, SegmentationInfo::FirstSegment, 18, false),
                (18, SegmentationInfo::MiddleSegment, 16, false),
                (34, SegmentationInfo::LastSegment, 6, true),
            ]
        );
        let mut rx = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn12);
        for pdu in &retx {
            rx.receive_pdu(pdu);
        }
        assert_eq!(rx.poll_reassembled(), Some(sdu));
    }

    /// #717: segments whose boundaries overlap (an original and a retransmission
    /// cut to another grant) reassemble, each byte taken once; a segment
    /// bringing no new byte is a duplicate (TS 38.322 §5.2.3.2.2).
    #[test]
    fn overlapping_segments_reassemble_once_717() {
        let sdu = sdu_717();
        let segment = |so: usize, len: usize| {
            let si = match (so == 0, so + len == sdu.len()) {
                (true, true) => SegmentationInfo::FullSdu,
                (true, false) => SegmentationInfo::FirstSegment,
                (false, true) => SegmentationInfo::LastSegment,
                (false, false) => SegmentationInfo::MiddleSegment,
            };
            RlcAmPdu {
                dc: true,
                p: false,
                si,
                sn: 0,
                so: (so > 0).then_some(so as u16),
                data: sdu[so..so + len].to_vec(),
            }
            .encode_sn12()
        };
        let mut rx = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn12);
        // The original transmission, without its middle segment.
        rx.receive_pdu_checked(&segment(0, 48)).unwrap();
        rx.receive_pdu_checked(&segment(94, 46)).unwrap();
        rx.receive_pdu_checked(&segment(140, 10)).unwrap();
        // A retransmission cut differently.
        assert!(matches!(
            rx.receive_pdu_checked(&segment(0, 30)),
            Err(RlcError::DuplicateSegment { sn: 0, so: 0 })
        ));
        rx.receive_pdu_checked(&segment(30, 50)).unwrap();
        assert_eq!(
            rx.poll_reassembled(),
            None,
            "bytes 80..94 are still missing"
        );
        rx.receive_pdu_checked(&segment(80, 40)).unwrap();
        assert_eq!(rx.poll_reassembled(), Some(sdu));
    }

    /// A pair of AM entities with instant timers, so expiry is deterministic
    /// without sleeping, and no STATUS prohibit in the way of a report.
    fn am_pair() -> (RlcEntity, RlcEntity) {
        let mut tx = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn12);
        let mut rx = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn12);
        tx.set_t_poll_retransmit(Some(Duration::ZERO));
        rx.set_t_status_prohibit(None);
        rx.set_t_reassembly(Some(Duration::ZERO));
        (tx, rx)
    }

    /// The whole point of AM: a dropped PDU is recovered **without any manual
    /// `request_retransmit` call**. The receiver NACKs it, the sender resends it,
    /// and the SDUs are delivered in order.
    #[test]
    fn a_dropped_am_pdu_is_recovered_by_status_and_retransmission() {
        let (mut tx, mut rx) = am_pair();
        let sdus: Vec<Vec<u8>> = (0..3u8).map(|i| vec![0xA0 + i; 12]).collect();
        for sdu in &sdus {
            tx.submit_sdu(sdu.clone());
        }

        let pdus: Vec<Vec<u8>> = std::iter::from_fn(|| tx.build_pdu(64)).collect();
        assert_eq!(pdus.len(), 3, "one PDU per SDU at this grant size");

        // SN 1 is lost on the air.
        rx.receive_pdu(&pdus[0]);
        rx.receive_pdu(&pdus[2]);

        assert_eq!(
            rx.poll_reassembled(),
            Some(sdus[0].clone()),
            "SN 0 is delivered"
        );
        assert_eq!(
            rx.poll_reassembled(),
            Some(sdus[2].clone()),
            "SN 2 is delivered as it completes: AM does not reorder in RLC \
             (TS 38.322 §5.2.3.2.3), PDCP does"
        );

        // The poll on SN 2 triggers a report, but RX_Highest_Status has not moved
        // past the gap yet, so this first report only ACKs SN 0
        // (TS 38.322 §5.2.3.2.3: RX_Highest_Status advances only over SDUs that
        // ARE received). Reporting SN 1 missing this early would be a guess.
        let acked_only = RlcStatusPdu::decode_sn12(
            &rx.build_status_pdu()
                .expect("the poll must be answered with a report"),
        )
        .unwrap();
        assert_eq!(acked_only.ack_sn, 1);
        assert!(
            acked_only.nacks.is_empty(),
            "the gap is not reported until t-Reassembly says it is lost"
        );

        // t-Reassembly is what declares SN 1 lost (§5.2.3.2.4) and triggers the
        // report that NACKs it (§5.3.4).
        assert!(
            rx.poll_am_timers(Instant::now()),
            "t-Reassembly must expire over the gap"
        );
        let status = rx
            .build_status_pdu()
            .expect("the expiry must trigger a second report");
        let decoded = RlcStatusPdu::decode_sn12(&status).unwrap();
        assert_eq!(
            decoded.nacks.iter().map(|n| n.nack_sn).collect::<Vec<_>>(),
            vec![1],
            "exactly the missing SN is NACKed"
        );
        assert_eq!(decoded.ack_sn, 3, "everything reported on, up to SN 3");

        // The sender acts on the NACK by itself.
        tx.receive_pdu(&status);
        assert_eq!(
            tx.unacked_len(),
            1,
            "SN 0 and SN 2 are acknowledged; only the NACKed SN remains"
        );
        let retx = tx
            .build_pdu(64)
            .expect("the NACK alone must schedule the retransmission");
        assert_eq!(
            retx,
            with_poll(&pdus[1]),
            "the retransmission is the lost PDU, polled because it empties the \
             buffers (TS 38.322 §5.3.3.2)"
        );

        rx.receive_pdu(&retx);
        assert_eq!(rx.poll_reassembled(), Some(sdus[1].clone()));
        assert_eq!(rx.am_rx_next(), 3, "RX_Next is past all three SDUs");
    }

    /// An ACK_SN above a NACKed SN must not clear that SN: the NACK is the
    /// exception ACK_SN carries (TS 38.322 §6.2.3.10). Clearing it would drop
    /// exactly the PDU that has to be resent.
    #[test]
    fn a_nacked_sn_survives_an_ack_sn_above_it() {
        let (mut tx, _rx) = am_pair();
        for i in 0..3u8 {
            tx.submit_sdu(vec![i; 8]);
        }
        let pdus: Vec<Vec<u8>> = std::iter::from_fn(|| tx.build_pdu(64)).collect();
        assert_eq!(tx.unacked_len(), 3);

        // ACK up to 3 (i.e. 0, 1 and 2 reported on) but NACK SN 1.
        let status = RlcStatusPdu::with_nacks(3, vec![RlcStatusNack::sdu(1)]).encode_sn12();
        tx.receive_pdu(&status);

        assert_eq!(tx.unacked_len(), 1, "only the NACKed SN stays unacked");
        let retx = tx.build_pdu(64).expect("the NACKed SN is retransmitted");
        assert_eq!(retx, with_poll(&pdus[1]));
    }

    /// TS 38.322 §5.3.3.4: if no STATUS comes back, `t-PollRetransmit` expiry
    /// re-offers an unacknowledged PDU. Without it a lost STATUS report stalls
    /// the bearer, because the receiver has nothing left to answer.
    #[test]
    fn t_poll_retransmit_expiry_re_offers_the_unacknowledged_pdu() {
        let (mut tx, _rx) = am_pair();
        tx.submit_sdu(vec![0x5Au8; 16]);
        let original = tx.build_pdu(64).expect("original PDU");
        assert!(
            tx.build_pdu(64).is_none(),
            "nothing more to send until a timer fires"
        );

        assert!(
            tx.poll_am_timers(Instant::now()),
            "t-PollRetransmit must have expired"
        );

        let retx = tx
            .build_pdu(64)
            .expect("the expiry must re-offer the unacknowledged PDU");
        assert_eq!(retx, original);
    }

    /// `t-StatusProhibit` bounds the report rate: two triggers while it runs
    /// produce one report, not two.
    #[test]
    fn t_status_prohibit_collapses_repeated_triggers_into_one_report() {
        let mut tx = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn12);
        let mut rx = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn12);
        // Long enough that it is still running for the second poll.
        rx.set_t_status_prohibit(Some(Duration::from_secs(60)));
        // A poll in every PDU, so both PDUs trigger a report.
        tx.apply_am_config(RlcAmConfig {
            poll_pdu: NonZeroU32::new(1),
            ..RlcAmConfig::default()
        });

        tx.submit_sdu(vec![1u8; 8]);
        tx.submit_sdu(vec![2u8; 8]);
        let first = tx.build_pdu(64).unwrap();
        let second = tx.build_pdu(64).unwrap();

        rx.receive_pdu(&first);
        assert!(
            rx.build_status_pdu().is_some(),
            "the first poll is answered"
        );

        rx.receive_pdu(&second);
        assert!(
            rx.status_report_pending(),
            "the second poll still triggers a report"
        );
        assert!(
            rx.build_status_pdu().is_none(),
            "but t-StatusProhibit holds it back"
        );
    }

    /// An AM `t-Reassembly` expiry reports on the missing SDU instead of waiting
    /// for a poll that may never come (TS 38.322 §5.2.3.2.4, §5.3.4).
    #[test]
    fn am_t_reassembly_expiry_triggers_a_status_report() {
        let mut rx = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn12);
        rx.set_t_status_prohibit(None);
        rx.set_t_reassembly(Some(Duration::ZERO));

        // SN 1 arrives with no poll; SN 0 is missing.
        let pdu = RlcAmPdu {
            dc: true,
            p: false,
            si: SegmentationInfo::FullSdu,
            sn: 1,
            so: None,
            data: vec![7, 7, 7],
        }
        .encode_sn12();
        rx.receive_pdu(&pdu);
        assert!(
            !rx.status_report_pending(),
            "no poll, so nothing is triggered yet"
        );

        assert!(
            rx.poll_am_timers(Instant::now()),
            "t-Reassembly must expire"
        );
        assert!(rx.status_report_pending());

        let status = RlcStatusPdu::decode_sn12(&rx.build_status_pdu().unwrap()).unwrap();
        assert_eq!(
            status.nacks.iter().map(|n| n.nack_sn).collect::<Vec<_>>(),
            vec![0],
            "the report names the missing SDU"
        );
    }

    /// A UM entity has no STATUS PDU at all, and an AM entity's timers must not
    /// be driven by the UM helper — they advance different state variables.
    #[test]
    fn a_um_entity_never_produces_a_status_report() {
        let mut um = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        um.receive_pdu(&umd(SegmentationInfo::FullSdu, 0, None, &[1, 2]));
        assert!(um.build_status_pdu().is_none());
        assert!(!um.poll_am_timers(Instant::now()));
    }

    /// Sends SDUs `0..count` (each its own number) from `tx` to `rx`, one at a
    /// time and with every STATUS report carried back, and loses the first
    /// transmission of those in `lost`. Returns the numbers delivered, sorted.
    fn run_am_917(tx: &mut RlcEntity, rx: &mut RlcEntity, count: u32, lost: &[u32]) -> Vec<u32> {
        let mut delivered = Vec::new();
        for number in 0..count {
            tx.submit_sdu(number.to_be_bytes().to_vec());
            let mut first = lost.contains(&number);
            // The first round sends the new SDU, the second what was NACKed.
            for _ in 0..2 {
                while let Some(pdu) = tx.build_pdu(64) {
                    if std::mem::take(&mut first) {
                        continue;
                    }
                    rx.receive_pdu(&pdu);
                }
                rx.poll_timers(Instant::now());
                while let Some(status) = rx.build_status_pdu() {
                    tx.receive_pdu(&status);
                }
            }
            while let Some(sdu) = rx.poll_reassembled() {
                delivered.push(u32::from_be_bytes(sdu.try_into().unwrap()));
            }
        }
        delivered.sort_unstable();
        delivered
    }

    /// #917: an SDU lost just before, at and after the SN wrap is NACKed and
    /// comes back, for both AM SN sizes. The store was keyed by a number that
    /// never wrapped, so no NACK matched after the first 4096 SDUs.
    #[test]
    fn lost_sdus_around_the_sn_wrap_are_recovered_917() {
        for sn_size in [SnSize::Sn12, SnSize::Sn18] {
            let mut tx = RlcEntity::new(RlcMode::AcknowledgedMode, sn_size);
            let mut rx = RlcEntity::new(RlcMode::AcknowledgedMode, sn_size);
            rx.set_t_status_prohibit(None);
            rx.set_t_reassembly(Some(Duration::ZERO));
            let modulus = sn_size.modulus();
            let count = modulus + 20;

            let lost = [modulus - 1, modulus, modulus + 7];
            let delivered = run_am_917(&mut tx, &mut rx, count, &lost);

            assert!(
                delivered.iter().copied().eq(0..count),
                "{sn_size:?}: every SDU is delivered once, got {} of {count}",
                delivered.len()
            );
            assert_eq!(tx.unacked_len(), 0, "{sn_size:?}: all acknowledged");
            assert_eq!(tx.tx_next, 20, "{sn_size:?}: TX_Next wrapped");
            assert_eq!(tx.tx_next_ack(), 20, "{sn_size:?}: and TX_Next_Ack");
        }
    }

    /// Every PDU `tx` has to send now.
    fn drain_919(tx: &mut RlcEntity) -> Vec<RlcAmPdu> {
        std::iter::from_fn(|| tx.build_pdu(64))
            .map(|pdu| RlcAmPdu::decode_sn12(&pdu).unwrap())
            .collect()
    }

    /// An AM sender that has sent a full window with `waiting` SDUs behind it.
    fn stalled_919(waiting: u32) -> RlcEntity {
        let mut tx = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn12);
        tx.set_t_poll_retransmit(Some(Duration::ZERO));
        let window = SnSize::Sn12.am_window_size();
        for number in 0..window {
            tx.submit_sdu(number.to_be_bytes().to_vec());
            assert_eq!(drain_919(&mut tx).len(), 1, "SN {number} is in the window");
        }
        for number in 0..waiting {
            tx.submit_sdu(number.to_be_bytes().to_vec());
        }
        tx
    }

    /// #919, TS 38.322 §5.2.3.1.1: without acknowledgements exactly
    /// `AM_Window_Size` SDUs go out, and an acknowledgement of ten opens the
    /// window for ten.
    #[test]
    fn no_sn_outside_the_transmitting_window_is_sent_919() {
        let window = SnSize::Sn12.am_window_size();
        let mut tx = stalled_919(100);
        assert!(tx.build_pdu(64).is_none(), "the window is full");
        assert_eq!(tx.unacked_len(), window as usize);

        tx.receive_pdu(&RlcStatusPdu::with_nacks(10, vec![]).encode_sn12());
        let sent = drain_919(&mut tx);
        assert_eq!(
            sent.iter().map(|pdu| pdu.sn).collect::<Vec<_>>(),
            (window..window + 10).collect::<Vec<_>>()
        );
        assert_eq!(tx.unacked_len(), window as usize);
    }

    /// #919, TS 38.322 §5.3.3.2: the PDU that fills the window has a poll even
    /// with more data waiting, or nothing would ask for the report that opens it.
    #[test]
    fn the_pdu_that_fills_the_window_polls_919() {
        let window = SnSize::Sn12.am_window_size();
        let mut tx = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn12);
        tx.apply_am_config(RlcAmConfig {
            poll_pdu: None,
            poll_byte: None,
            ..RlcAmConfig::default()
        });
        // One more than fits, so no PDU empties the buffers.
        tx.submit_sdu(vec![0; 4]);
        for _ in 0..window - 1 {
            tx.submit_sdu(vec![0; 4]);
            let pdu = RlcAmPdu::decode_sn12(&tx.build_pdu(64).unwrap()).unwrap();
            assert!(!pdu.p, "SN {} leaves room in the window", pdu.sn);
        }
        tx.submit_sdu(vec![0; 4]);
        let last = drain_919(&mut tx);
        assert_eq!(last.len(), 1);
        assert_eq!((last[0].sn, last[0].p), (window - 1, true));
    }

    /// #919, TS 38.322 §5.3.3.4: with the window full and data waiting, a lost
    /// report is asked for again, and a NACKed SDU is still resent.
    #[test]
    fn a_stalled_sender_polls_again_and_retransmits_919() {
        let window = SnSize::Sn12.am_window_size();
        let mut tx = stalled_919(5);
        assert!(tx.poll_timers(Instant::now()), "t-PollRetransmit expired");
        let polls = drain_919(&mut tx);
        assert_eq!(polls.len(), 1);
        assert_eq!((polls[0].sn, polls[0].p), (window - 1, true));

        // SN 0 is missing, the rest arrived: TX_Next_Ack stays, so only SN 0 goes.
        let status = RlcStatusPdu::with_nacks(window, vec![RlcStatusNack::sdu(0)]);
        tx.receive_pdu(&status.encode_sn12());
        assert_eq!(tx.tx_next_ack(), 0);
        let resent = drain_919(&mut tx);
        assert_eq!(resent.iter().map(|pdu| pdu.sn).collect::<Vec<_>>(), [0]);
        assert!(resent[0].p, "the window is still full");
    }

    /// #919: what waits behind the window is bounded, and drops are counted.
    #[test]
    fn the_queue_behind_the_window_is_bounded_919() {
        let mut tx = stalled_919(AM_TX_QUEUE_SDUS as u32 + 7);
        assert_eq!(tx.tx_buffer.len(), AM_TX_QUEUE_SDUS);
        assert_eq!(tx.am_sdus_dropped(), 7);
        // The ones kept are the oldest.
        assert_eq!(tx.tx_buffer.pop_front(), Some(0u32.to_be_bytes().to_vec()));
    }

    /// #919: a STATUS PDU overtaken by a newer one acknowledges nothing. Its
    /// ACK_SN is behind `TX_Next_Ack`, which modulo the SN space is far ahead.
    #[test]
    fn an_overtaken_status_report_acknowledges_nothing_919() {
        let (mut tx, _rx) = am_pair();
        for _ in 0..5 {
            tx.submit_sdu(vec![1; 8]);
        }
        assert_eq!(drain_919(&mut tx).len(), 5);
        tx.receive_pdu(&RlcStatusPdu::with_nacks(3, vec![]).encode_sn12());
        assert_eq!(tx.unacked_len(), 2);

        for ack_sn in [1, 6] {
            let status = RlcStatusPdu::with_nacks(ack_sn, vec![]).encode_sn12();
            assert!(
                matches!(
                    tx.receive_pdu_checked(&status),
                    Err(RlcError::SnOutsideWindow { sn }) if sn == ack_sn
                ),
                "ACK_SN {ack_sn} with 3 and 4 outstanding"
            );
            assert_eq!(tx.unacked_len(), 2);
            assert_eq!(tx.tx_next_ack(), 3);
        }
    }

    /// #919: an acknowledgement of an SDU whose last segment has not been sent
    /// does not move `TX_Next_Ack` past `TX_Next`, which would close the window.
    #[test]
    fn a_partly_sent_sdu_cannot_be_acknowledged_919() {
        let (mut tx, _rx) = am_pair();
        tx.submit_sdu(vec![1; 100]);
        tx.build_pdu(60).expect("the first segment");
        tx.receive_pdu(&RlcStatusPdu::with_nacks(1, vec![]).encode_sn12());
        assert_eq!((tx.unacked_len(), tx.tx_next_ack()), (1, 0));
        tx.submit_sdu(vec![2; 10]);
        assert_eq!(
            drain_919(&mut tx).iter().map(|p| p.sn).collect::<Vec<_>>(),
            [0, 1]
        );
    }

    /// A 12-bit-SN AMD PDU.
    fn amd_918(sn: u32, si: SegmentationInfo, so: Option<u16>, p: bool) -> Vec<u8> {
        RlcAmPdu {
            dc: true,
            p,
            si,
            sn,
            so,
            data: vec![sn as u8; 4],
        }
        .encode_sn12()
    }

    /// #918, TS 38.322 §5.2.3.2.2: an SDU that comes twice is delivered once,
    /// below `RX_Next` and above it, and the poll in the copy is answered.
    #[test]
    fn a_repeated_sdu_is_delivered_once_918() {
        let (_tx, mut rx) = am_pair();
        // SN 0 moves RX_Next to 1; SN 2 is held above the gap at 1.
        for sn in [0, 2] {
            let pdu = amd_918(sn, SegmentationInfo::FullSdu, None, false);
            rx.receive_pdu_checked(&pdu).unwrap();
            assert_eq!(rx.poll_reassembled(), Some(vec![sn as u8; 4]));

            let copy = amd_918(sn, SegmentationInfo::FullSdu, None, true);
            assert!(rx.receive_pdu_checked(&copy).is_err(), "SN {sn} again");
            assert_eq!(
                rx.poll_reassembled(),
                None,
                "SN {sn} is not delivered twice"
            );
            assert!(rx.build_status_pdu().is_some(), "the poll is answered");
        }
    }

    /// #918: a segment of an SDU already delivered leaves nothing in the
    /// reassembly buffer, where it could never complete.
    #[test]
    fn a_repeated_segment_of_a_delivered_sdu_is_not_buffered_918() {
        let (_tx, mut rx) = am_pair();
        for sn in [0, 2] {
            let first = amd_918(sn, SegmentationInfo::FirstSegment, None, false);
            let last = amd_918(sn, SegmentationInfo::LastSegment, Some(4), false);
            rx.receive_pdu_checked(&first).unwrap();
            rx.receive_pdu_checked(&last).unwrap();
            assert_eq!(rx.poll_reassembled(), Some(vec![sn as u8; 8]));
            assert!(rx.receive_pdu_checked(&first).is_err());
            assert_eq!(rx.reassembly_buffer_len(), 0, "SN {sn}");
        }
    }

    /// #918: the same after the SN wrap, where the copy has the SN of an SDU of
    /// the round before too.
    #[test]
    fn a_repeated_sdu_is_delivered_once_after_the_sn_wrap_918() {
        let (mut tx, mut rx) = am_pair();
        let count = SnSize::Sn12.modulus() + 3;
        assert_eq!(
            run_am_917(&mut tx, &mut rx, count, &[]).len(),
            count as usize
        );
        assert_eq!(rx.am_rx_next(), 3);
        for sn in [2, 1, 4095] {
            let copy = amd_918(sn, SegmentationInfo::FullSdu, None, false);
            assert!(rx.receive_pdu_checked(&copy).is_err(), "SN {sn} again");
        }
        assert_eq!(rx.poll_reassembled(), None);
    }

    /// #918: the receiving window is `RX_Next <= SN < RX_Next + AM_Window_Size`.
    #[test]
    fn an_sn_outside_the_receiving_window_is_discarded_918() {
        let (_tx, mut rx) = am_pair();
        let window = SnSize::Sn12.am_window_size();
        let beyond = amd_918(window, SegmentationInfo::FullSdu, None, true);
        assert!(matches!(
            rx.receive_pdu_checked(&beyond),
            Err(RlcError::SnOutsideWindow { sn }) if sn == window
        ));
        assert_eq!(rx.poll_reassembled(), None);
        assert!(rx.status_report_pending(), "the poll is answered");

        let highest = amd_918(window - 1, SegmentationInfo::FullSdu, None, false);
        rx.receive_pdu_checked(&highest).unwrap();
        assert!(rx.poll_reassembled().is_some());
    }

    /// #918, TS 38.322 §5.2.3.2.3: `t-Reassembly` stops when `RX_Next` goes past
    /// the SN it waited for. Left running, its expiry put `RX_Highest_Status`
    /// behind `RX_Next`, and the report NACKed nearly the whole SN space.
    #[test]
    fn t_reassembly_stops_when_rx_next_passes_its_trigger_918() {
        let (_tx, mut rx) = am_pair();
        // SN 0 is late: the timer starts at SN 1 with 2 as its trigger.
        for sn in [1, 2, 3, 0] {
            rx.receive_pdu(&amd_918(sn, SegmentationInfo::FullSdu, None, sn == 0));
        }
        assert_eq!(rx.am_rx_next(), 4);
        assert!(!rx.t_reassembly_running(), "nothing is missing");
        rx.poll_timers(Instant::now());
        let status = RlcStatusPdu::decode_sn12(&rx.build_status_pdu().unwrap()).unwrap();
        assert_eq!((status.ack_sn, status.nacks.len()), (4, 0));
    }

    /// #920, TS 38.322 §5.2.2.1.1: SDUs sent whole do not use up SNs, so any
    /// number of them between two segmented SDUs leaves the second one in the
    /// receiver's window, and starts no `t-Reassembly`.
    #[test]
    fn whole_um_sdus_do_not_advance_tx_next_920() {
        for (sn_size, between) in [(SnSize::Sn6, 5), (SnSize::Sn6, 48), (SnSize::Sn12, 3000)] {
            let mut tx = RlcEntity::new(RlcMode::UnacknowledgedMode, sn_size);
            let mut rx = RlcEntity::new(RlcMode::UnacknowledgedMode, sn_size);
            let large = vec![0x5A; 100];
            let small = vec![0xA5; 10];

            let mut sdus = vec![large.clone()];
            sdus.extend(std::iter::repeat_n(small, between));
            sdus.push(large);
            for (index, sdu) in sdus.iter().enumerate() {
                tx.submit_sdu(sdu.clone());
                while let Some(pdu) = tx.build_pdu(64) {
                    rx.receive_pdu_checked(&pdu)
                        .unwrap_or_else(|e| panic!("{sn_size:?} SDU {index}: {e}"));
                }
                assert_eq!(rx.poll_reassembled().as_ref(), Some(sdu));
                assert!(!rx.t_reassembly_running(), "{sn_size:?} SDU {index}");
            }
            assert_eq!(tx.tx_next, 2, "{sn_size:?}: two SDUs were segmented");
        }
    }

    #[test]
    fn am_window_size_is_half_the_sn_space() {
        assert_eq!(SnSize::Sn12.am_window_size(), 2048);
        assert_eq!(SnSize::Sn18.am_window_size(), 131072);
    }

    #[test]
    fn um_window_size_is_half_the_sn_space() {
        assert_eq!(SnSize::Sn6.um_window_size(), 32);
        assert_eq!(SnSize::Sn12.um_window_size(), 2048);
    }
}
