//! RRC UE Context Management
//!
//! This module manages UE contexts within the RRC task. Each UE has an associated
//! context that tracks:
//! - UE identity (initial ID, S-TMSI)
//! - RRC establishment cause
//! - RRC connection state
//!
//! # Reference
//!
//! Based on UERANSIM's `RrcUeContext` from `src/gnb/types.hpp` and
//! UE management functions from `src/gnb/rrc/ues.cpp`.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use super::redcap::RedCapProcessor;
use super::task::{PDCP_DIRECTION_DOWNLINK, SRB1_PDCP_BEARER, SRB2_PDCP_BEARER};
use super::transaction::RrcTransactionAllocator;
use nextgsim_common::OctetString;
use nextgsim_pdcp::srb_security::SrbSecurity;
use nextgsim_rls::RrcChannel;
use nextgsim_rrc::procedures::suspend_config::{short_i_rnti_of, RanNotificationArea};

/// RRC connection state
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RrcState {
    /// Initial state - no RRC connection
    #[default]
    Idle,
    /// RRC Setup Request received, waiting for setup
    SetupRequest,
    /// RRC Setup sent, waiting for completion
    SetupSent,
    /// RRC connection established
    Connected,
    /// RRC connection being released
    Releasing,
}

impl std::fmt::Display for RrcState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RrcState::Idle => write!(f, "Idle"),
            RrcState::SetupRequest => write!(f, "SetupRequest"),
            RrcState::SetupSent => write!(f, "SetupSent"),
            RrcState::Connected => write!(f, "Connected"),
            RrcState::Releasing => write!(f, "Releasing"),
        }
    }
}

/// What the RRC task needs of the AS security context to verify a
/// re-establishment (TS 38.331 §5.3.7.2).
///
/// The full AS context lives on the NGAP task, which derives it from the
/// `SecurityKey` of the InitialContextSetupRequest. The RRC task is handed this
/// subset over `RrcMessage::AsSecurityForReestablishment` because verifying a
/// `shortMAC-I` needs `K_RRCint`, and answering with an `RRCReestablishment`
/// needs the `nextHopChainingCount` — neither of which the RRC task could reach
/// before.
#[derive(Clone)]
pub struct ReestablishmentSecurity {
    /// K_RRCint (128-bit) of this UE's source PCell — what the `shortMAC-I` and
    /// the SRB PDCP MAC-I are computed with.
    pub k_rrc_int: [u8; 16],
    /// K_RRCenc (128-bit) — SRB PDCP ciphering (issue #31).
    ///
    /// Added alongside `k_rrc_int` because the RRC plane is where SRB1 PDUs are
    /// sent and received, so it is the plane that has to cipher and decipher them.
    /// Before this the RRC task could verify a `shortMAC-I` and could not protect a
    /// single PDU.
    pub k_rrc_enc: [u8; 16],
    /// Selected NR integrity algorithm identity (0 = NIA0 … 3 = NIA3). Must be
    /// the same identity the UE used, or the MAC-I will not match.
    pub integrity_alg_id: u8,
    /// Selected NR ciphering algorithm identity (0 = NEA0 … 3 = NEA3). Must be the
    /// same identity the UE used, or the keystreams diverge and every PDU fails
    /// integrity for the wrong reason.
    pub ciphering_alg_id: u8,
    /// The C-RNTI the UE will present in an `RRCReestablishmentRequest`.
    ///
    /// This simulator has no MAC layer and therefore no C-RNTI allocation, so
    /// both ends use the same well-known constant. The consequence, stated here
    /// because it matters: `(C-RNTI, PCI)` does **not** distinguish two UEs on
    /// one cell, so the lookup returns *candidates* and the `shortMAC-I`
    /// verification is what resolves them — which it can, because each UE has a
    /// different `K_RRCint`.
    pub c_rnti: u16,
    /// Physical cell identity of the PCell this context belongs to.
    pub phys_cell_id: u16,
    /// `nextHopChainingCount` of the current AS security context (0-7).
    ///
    /// TS 33.501 §6.8.2.1.1: the initial `KgNB` established at Initial Context
    /// Setup has NCC 0. It changes with the key: see [`Self::next_hop`].
    pub next_hop_chaining_count: u8,
    /// The {NH, NCC} pair of the last Path Switch Request Acknowledge while it is
    /// unused. The next key of the UE is derived from it (TS 33.501 §6.9.2.3.2, #897).
    pub next_hop: Option<NextHop>,
    /// `KgNB` the RRC keys derive from (#285 review): a re-establishment re-keys
    /// from it (TS 38.331 §5.3.7.5).
    pub kgnb: [u8; 32],
}

impl ReestablishmentSecurity {
    /// The NCC to signal with the next key of the UE: of the unused {NH, NCC} pair, or
    /// of the current key when there is none (TS 33.501 §6.9.2.3.2, §6.11).
    #[must_use]
    pub fn next_key_ncc(&self) -> u8 {
        self.next_hop
            .map_or(self.next_hop_chaining_count, |pair| pair.ncc)
    }
}

/// A {NH, NCC} pair of the AMF (TS 33.501 §6.9.2.1.1).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct NextHop {
    /// The Next Hop key
    pub nh: [u8; 32],
    /// Its `nextHopChainingCount` (0-7)
    pub ncc: u8,
}

impl std::fmt::Debug for NextHop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print key material.
        f.debug_struct("NextHop")
            .field("ncc", &self.ncc)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for ReestablishmentSecurity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print key material.
        f.debug_struct("ReestablishmentSecurity")
            .field("integrity_alg_id", &self.integrity_alg_id)
            .field("c_rnti", &self.c_rnti)
            .field("phys_cell_id", &self.phys_cell_id)
            .field("next_hop_chaining_count", &self.next_hop_chaining_count)
            .field("next_hop", &self.next_hop)
            .finish_non_exhaustive()
    }
}

/// A verified RRCReestablishmentRequest waiting for its
/// RRCReestablishmentComplete (#414).
///
/// The request proves the UE only by its shortMAC-I, which a replayed request
/// carries too (TS 33.501 §6.11), and the first message under the re-derived
/// keys is the Complete (TS 38.331 §5.3.7.5). So the context's keys, SRB1
/// COUNTs and state stay as they are; the re-derived keys wait here and are
/// taken into use only when a Complete verifies under them.
#[derive(Debug, Clone)]
pub struct PendingReestablishment {
    /// The keys re-derived from the context's KgNB for this cell; `None` when
    /// AS security is not active, so there is nothing to re-key.
    pub security: Option<ReestablishmentSecurity>,
    /// The RRCReestablishment's `rrc-TransactionIdentifier`: a later request
    /// for the same context is answered with the same one, so a replay landing
    /// mid-procedure cannot make the genuine Complete's echo stale.
    pub transaction_id: u8,
    /// When the first RRCReestablishment went out.
    pub since: std::time::Instant,
}

/// A new K_gNB of the AMF (TS 33.501 §6.9.4.4) that the UE was not told of yet.
#[derive(Clone, Copy)]
pub(crate) struct NewKgnb {
    /// The `RrcMessage::ChangeKgnb` it came in
    pub(crate) change: u32,
    pub(crate) kgnb: [u8; 32],
}

/// A key sent to the UE in a reconfiguration with sync (#994). It is taken into use
/// when the RRCReconfigurationComplete verifies under it, the first message of the UE
/// on it (TS 38.331 §5.3.5.8.3). A UE that fails goes back to the key of before and
/// re-establishes with that, so until then the context keeps it.
#[derive(Clone)]
pub(crate) struct PendingKeyChange {
    pub(crate) security: ReestablishmentSecurity,
    /// The `rrc-TransactionIdentifier` of the command
    pub(crate) transaction_id: u8,
    /// The [`NewKgnb`] it is for, `None` for a handover of this gNB
    pub(crate) change: Option<u32>,
}

macro_rules! debug_without_key {
    ($($name:ident),*) => {$(
        impl std::fmt::Debug for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct(stringify!($name))
                    .field("change", &self.change)
                    .finish_non_exhaustive()
            }
        }
    )*};
}
debug_without_key!(NewKgnb, PendingKeyChange);

/// RRC UE context
///
/// Tracks RRC-specific information for a UE, including identity and connection state.
/// Based on UERANSIM's `RrcUeContext` from `src/gnb/types.hpp`.
#[derive(Debug, Clone)]
pub struct RrcUeContext {
    /// UE ID (internal identifier)
    pub ue_id: i32,
    /// Initial UE identity (39-bit value, or None if not set)
    /// This is either a random value or TMSI-part-1 from 5G-S-TMSI
    pub initial_id: Option<i64>,
    /// Whether the initial ID is from S-TMSI (true) or random (false)
    pub is_initial_id_s_tmsi: bool,
    /// RRC establishment cause (from `RRCSetupRequest`)
    pub establishment_cause: i64,
    /// Current RRC connection state
    pub state: RrcState,
    /// Whether the UE set up its connection on the channel of a RedCap UE (#943);
    /// `None` for a UE that did not set it up in this cell
    pub(crate) redcap_indicated: Option<bool>,
    /// RedCap processor for this UE (Rel-17)
    pub redcap: RedCapProcessor,
    /// UPER-encoded UE-NR-Capability container from UECapabilityInformation
    pub nr_capability: Option<Vec<u8>>,
    /// Per-UE RRC transaction-identifier allocator (TS 38.331 §6.3.2, Wave-6
    /// C4-final). Cycles 0..3 for THIS UE and records the outstanding tid per
    /// procedure so the gNB can verify the UE's echoed tid — replaces the
    /// former gNB-global counter.
    pub transactions: RrcTransactionAllocator,
    /// AS security material for verifying an `RRCReestablishmentRequest`
    /// (TS 38.331 §5.3.7.2). `None` until AS security is activated, and a
    /// re-establishment then falls back to `RRCSetup` — a context the network
    /// cannot verify is a context it must not restore.
    pub reestablishment_security: Option<ReestablishmentSecurity>,
    pub(crate) new_kgnb: Option<NewKgnb>,
    pub(crate) pending_key_change: Option<PendingKeyChange>,
    /// Whether AS security is ACTIVE for this UE, i.e. the UE has answered the
    /// SecurityModeCommand with a SecurityModeComplete (TS 38.331 §5.3.4.3,
    /// issue #31).
    ///
    /// Distinct from `reestablishment_security.is_some()`, which only means the
    /// keys arrived. The gNB must not protect a PDU before the UE has confirmed it
    /// can verify one, and must not accept a protected PDU before it has sent the
    /// command — so this is the state that gates both directions.
    as_security_active: bool,
    /// The next PDCP COUNT for a DOWNLINK protected SRB1 PDU.
    ///
    /// Starts at 1 because the SecurityModeCommand consumed COUNT 0
    /// (`SMC_PDCP_COUNT`). Both ends count the same PDUs in the same order, which
    /// is what lets them agree without signalling the COUNT — see the ceiling note
    /// in the spec.
    dl_pdcp_count: u32,
    /// The next PDCP COUNT expected on an UPLINK protected SRB1 PDU.
    ///
    /// Starts at 0: the UE's first protected uplink PDU is the
    /// SecurityModeComplete.
    ul_pdcp_count: u32,
    /// SRB2, once the UE was told to set it up with its first DRB (TS 38.331
    /// §5.3.1.1, #937): from then on NAS messages go on it, at COUNTs of its own.
    pub(crate) srb2: Option<Srb2Counts>,
    /// Uplink SRB1 and SRB2 PDUs that failed their integrity check (#924).
    pub(crate) ul_integrity_failures: u64,
    /// An integrity-protected SecurityModeCommand went out and no answer has
    /// arrived: the next UL-DCCH PDU is a SecurityModeComplete integrity
    /// protected at UL COUNT 0, or an unprotected SecurityModeFailure (#285).
    pub(crate) smc_awaiting_answer: bool,
    /// Downlink SRB1 protection is on: from the moment a protected
    /// SecurityModeCommand is sent (TS 33.501 §6.7.4: "RRC downlink ciphering
    /// (encryption) at the gNB/ng-eNB shall start after sending the AS security
    /// mode command message"), before the
    /// SecurityModeComplete turns on the uplink (`as_security_active`). Cleared by a
    /// SecurityModeFailure, after which the UE keeps its old configuration (#285).
    pub(crate) dl_protection_active: bool,
    /// The SecurityModeComplete's MAC-I verified (TS 38.331 §5.3.4.3). AS
    /// security is activated only on a verified Complete (#285).
    pub(crate) smc_complete_verified: bool,
    /// The next DL-DCCH PDU is integrity protected but NOT ciphered: the
    /// RRCReestablishment (TS 38.331 §5.3.7.5 resumes ciphering only after it).
    pub(crate) dl_next_integrity_only: bool,
    /// The RRCReconfigurations (plain) sent after a protected
    /// SecurityModeCommand and before its answer (#700). TS 38.331 §5.3.1.2 lets
    /// the network establish DRBs "prior to receiving the confirmation of the
    /// initial AS security activation", so they go protected with the new keys.
    /// A SecurityModeComplete that activates AS security drops them; a
    /// SecurityModeFailure means the UE could not read them, and their NAS PDUs
    /// are passed on in the clear, as for any refused reconfiguration (#627).
    pub(crate) reconfigurations_before_smc_answer: Vec<OctetString>,
    /// When the protected SecurityModeCommand still waiting for its answer went
    /// out (#704). `None` when no command is outstanding. A command that is not
    /// answered with a verified SecurityModeComplete within
    /// `SECURITY_MODE_ANSWER_GUARD` is a failed AS security activation, as a
    /// SecurityModeFailure or an unverified Complete is.
    pub(crate) smc_sent_at: Option<std::time::Instant>,
    /// When the RRCSetup or RRCResume went out that the UE has not answered yet (#916).
    pub(crate) setup_sent_at: Option<std::time::Instant>,
    /// Since when the cell no longer hears the UE (#915). `None` while it does, and
    /// once the release was requested.
    pub(crate) radio_lost_since: Option<std::time::Instant>,
    /// A re-establishment waiting for its RRCReestablishmentComplete (#414).
    pub pending_reestablishment: Option<PendingReestablishment>,
    /// DL-DCCH messages (plain) held while a change of key waits for its
    /// Complete, or a secured re-establishment for its own: the re-establishing UE runs SRB1 on the re-derived
    /// keys from the RRCReestablishment on, and the context's current keys
    /// are kept until the Complete proves it (#414), so nothing sent in
    /// between could verify at that UE. Sent once the Complete commits the
    /// keys, or under the current keys when the re-establishment expires.
    pub(crate) held_downlink: Vec<(RrcChannel, OctetString)>,
    /// The DRBs this gNB told the UE it has (#671): restated in an RRCResume,
    /// which carries `fullConfig`, so a suspend and resume keeps them.
    pub drb_mirror: super::drb_mirror::DrbMirror,
    /// The counter check that runs (TS 38.331 §5.3.6, #938)
    pub(crate) counter_check: Option<super::counter_check::CounterCheckState>,
}

/// The PDCP COUNTs of SRB2 next to be used. Its first PDU has COUNT 0: unlike on SRB1,
/// no SecurityModeCommand goes before.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Srb2Counts {
    pub(crate) dl: u32,
    pub(crate) ul: u32,
}

impl RrcUeContext {
    /// Creates a new RRC UE context with the given UE ID
    pub fn new(ue_id: i32) -> Self {
        Self {
            ue_id,
            initial_id: None,
            is_initial_id_s_tmsi: false,
            establishment_cause: 0,
            redcap_indicated: None,
            state: RrcState::Idle,
            redcap: RedCapProcessor::new(),
            nr_capability: None,
            transactions: RrcTransactionAllocator::new(),
            reestablishment_security: None,
            new_kgnb: None,
            pending_key_change: None,
            as_security_active: false,
            dl_pdcp_count: 1,
            ul_pdcp_count: 0,
            srb2: None,
            ul_integrity_failures: 0,
            smc_awaiting_answer: false,
            dl_protection_active: false,
            smc_complete_verified: false,
            dl_next_integrity_only: false,
            reconfigurations_before_smc_answer: Vec::new(),
            smc_sent_at: None,
            setup_sent_at: None,
            radio_lost_since: None,
            pending_reestablishment: None,
            held_downlink: Vec::new(),
            drb_mirror: Default::default(),
            counter_check: None,
        }
    }

    /// PDCP for SRB1 is (re-)established (TS 38.331 §5.3.7.4, §5.3.13.3,
    /// §5.3.5.8.3): both COUNTs restart at 0 (#285). The UE resets at the same
    /// points. So do those of SRB2, which has the same keys (#937), and those of the
    /// DRBs, so a counter check ends (#938).
    pub fn reestablish_srb1_pdcp(&mut self) {
        self.dl_pdcp_count = 0;
        self.ul_pdcp_count = 0;
        self.counter_check = None;
        if let Some(srb2) = self.srb2.as_mut() {
            *srb2 = Srb2Counts::default();
        }
    }

    /// SRB2 and DRB 1 of PDU session 5, as after the first DRB setup (#937).
    #[cfg(test)]
    pub(crate) fn give_srb2_and_a_drb(&mut self) {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            DrbIntegrityProtection, DrbRlcMode, DrbSpec, HandoverBearerSession,
        };
        self.srb2 = Some(Default::default());
        self.drb_mirror = super::drb_mirror::DrbMirror::from_sessions(&[HandoverBearerSession {
            pdu_session_id: 5,
            specs: vec![DrbSpec {
                drb_id: 1,
                lcid: 4,
                qfis: vec![9],
                default_drb: true,
                sdap_header: true,
                integrity_protection: DrbIntegrityProtection::Disabled,
            }],
            rlc_mode: DrbRlcMode::Unacknowledged,
        }]);
    }

    /// Whether the UE has got past its RRCSetup, so that NGAP may have an N2 connection
    /// for it (#916). A resumed UE has the AS security context it was suspended with.
    pub fn was_connected(&self) -> bool {
        self.is_connected() || self.reestablishment_security.is_some()
    }

    /// Whether an RRCResume went out that the UE has not answered yet.
    pub(crate) fn is_resuming(&self) -> bool {
        self.setup_sent_at.is_some() && self.was_connected()
    }

    /// Records the AS security material a re-establishment is verified against,
    /// and which SRB PDCP protection uses (issue #31).
    pub fn set_reestablishment_security(&mut self, security: ReestablishmentSecurity) {
        self.reestablishment_security = Some(security);
    }

    /// Stores a {NH, NCC} pair of the AMF for the next key of the UE, in the place of
    /// an older one (TS 33.501 §6.9.2.3.2, #897). A change of key that runs was started
    /// without it, so it is unused after that one too. Returns whether the UE has keys.
    pub(crate) fn store_next_hop(&mut self, next_hop: NextHop) -> bool {
        let Some(security) = self.reestablishment_security.as_mut() else {
            return false;
        };
        security.next_hop = Some(next_hop);
        if let Some(change) = self.pending_key_change.as_mut() {
            change.security.next_hop = Some(next_hop);
        }
        if let Some(security) = self
            .pending_reestablishment
            .as_mut()
            .and_then(|pending| pending.security.as_mut())
        {
            security.next_hop = Some(next_hop);
        }
        true
    }

    /// Marks AS security ACTIVE, on the UE's SecurityModeComplete
    /// (TS 38.331 §5.3.4.3).
    pub fn on_as_security_activated(&mut self) {
        self.as_security_active = true;
        self.dl_protection_active = true;
        self.smc_awaiting_answer = false;
        self.smc_sent_at = None;
        // The UE verified the command, so it reads what followed it (#700).
        self.reconfigurations_before_smc_answer.clear();
    }

    /// The initial AS security activation failed (#704): the UE refused the
    /// SecurityModeCommand, answered it with a Complete that did not verify, or
    /// did not answer in time. The UE keeps its previous configuration
    /// (TS 38.331 §5.3.4.4), so downlink protection goes back off, and no answer
    /// is awaited any more. Returns the reconfigurations sent behind the command,
    /// which the UE could not read (#700).
    ///
    /// `None`, with nothing changed, when there was no activation in progress
    /// to fail: no protected command outstanding, or AS security already active.
    /// A second or late answer is then not a second failure.
    pub fn on_as_security_activation_failed(&mut self) -> Option<Vec<OctetString>> {
        if self.as_security_active || self.smc_sent_at.is_none() {
            return None;
        }
        self.smc_sent_at = None;
        self.smc_awaiting_answer = false;
        self.smc_complete_verified = false;
        self.dl_protection_active = false;
        // The UE could not read the message that set it up
        self.srb2 = None;
        Some(std::mem::take(&mut self.reconfigurations_before_smc_answer))
    }

    /// Whether AS security is active for this UE.
    pub fn as_security_active(&self) -> bool {
        self.as_security_active
    }

    /// Whether the initial AS security activation has been initiated: a
    /// protected SecurityModeCommand went out (downlink protection is on), or
    /// AS security is already active. From then on a DRB may be configured
    /// (TS 38.331 §5.3.1.2: "prior to receiving the confirmation of the initial
    /// AS security activation"), protected with the new keys, and the UE
    /// processes it after the SecurityModeCommand (§5.3.4, §5.3.5) (#700).
    pub fn as_security_activation_initiated(&self) -> bool {
        self.as_security_active || self.dl_protection_active
    }

    /// The shared SRB PDCP security state, once the keys have arrived.
    ///
    /// `None` before the NGAP plane hands over the keys, and `None` for an
    /// algorithm identity the shared layer refuses — fail-closed in both cases, so
    /// a caller cannot protect a PDU with a half-built state.
    pub fn srb_security(&self) -> Option<SrbSecurity> {
        let s = self.reestablishment_security.as_ref()?;
        SrbSecurity::new(
            s.k_rrc_enc,
            s.k_rrc_int,
            s.ciphering_alg_id,
            s.integrity_alg_id,
        )
        .ok()
    }

    /// The (DL, UL) SRB1 PDCP COUNTs next to be used (test hook, #325).
    #[cfg(test)]
    pub(crate) fn pdcp_counts(&self) -> (u32, u32) {
        (self.dl_pdcp_count, self.ul_pdcp_count)
    }

    /// Takes the next downlink PDCP COUNT.
    pub fn next_dl_pdcp_count(&mut self) -> u32 {
        let c = self.dl_pdcp_count;
        self.dl_pdcp_count = self.dl_pdcp_count.wrapping_add(1);
        c
    }

    /// Protects a DL-DCCH message at the next downlink COUNT (TS 38.323 §5.8, §5.9).
    /// It stays as it is while downlink protection is off: the SecurityModeCommand
    /// has its own path, and what precedes it goes in the clear. `None` when
    /// protection is on but the security state is unusable.
    pub(crate) fn protect_dl_dcch(&mut self, data: OctetString) -> Option<OctetString> {
        if !self.dl_protection_active {
            return Some(data);
        }
        let security = self.srb_security()?;
        let count = self.next_dl_pdcp_count();
        // TS 38.331 §5.3.7.5: the RRCReestablishment is integrity protected and NOT
        // ciphered; ciphering resumes after it (#285).
        let pdu = if std::mem::take(&mut self.dl_next_integrity_only) {
            security.protect_integrity_only(
                count,
                SRB1_PDCP_BEARER,
                PDCP_DIRECTION_DOWNLINK,
                data.data(),
            )
        } else {
            security.protect(
                count,
                SRB1_PDCP_BEARER,
                PDCP_DIRECTION_DOWNLINK,
                data.data(),
            )
        };
        Some(OctetString::from_slice(&pdu))
    }

    /// [`Self::protect_dl_dcch`] for a message on SRB2 (#937). `None` when the UE has
    /// no SRB2, too.
    pub(crate) fn protect_dl_srb2(&mut self, data: OctetString) -> Option<OctetString> {
        let security = self.srb_security();
        let srb2 = self.srb2.as_mut()?;
        if !self.dl_protection_active {
            return Some(data);
        }
        let pdu = security?.protect(
            srb2.dl,
            SRB2_PDCP_BEARER,
            PDCP_DIRECTION_DOWNLINK,
            data.data(),
        );
        srb2.dl = srb2.dl.wrapping_add(1);
        Some(OctetString::from_slice(&pdu))
    }

    /// The next expected uplink PDCP COUNT, without taking it (#406).
    pub fn peek_ul_pdcp_count(&self) -> u32 {
        self.ul_pdcp_count
    }

    /// An uplink PDU with this COUNT has verified; the one after it is expected.
    pub fn ul_pdcp_received(&mut self, count: u32) {
        self.ul_pdcp_count = count.wrapping_add(1);
    }

    /// Stores the UE-NR-Capability container received in UECapabilityInformation
    pub fn set_nr_capability(&mut self, container: Vec<u8>) {
        self.nr_capability = Some(container);
    }

    /// Sets the initial UE identity
    ///
    /// # Arguments
    /// * `initial_id` - 39-bit initial UE identity
    /// * `is_s_tmsi` - true if the ID is from S-TMSI, false if random
    pub fn set_initial_id(&mut self, initial_id: i64, is_s_tmsi: bool) {
        self.initial_id = Some(initial_id);
        self.is_initial_id_s_tmsi = is_s_tmsi;
    }

    /// Sets the RRC establishment cause
    pub fn set_establishment_cause(&mut self, cause: i64) {
        self.establishment_cause = cause;
    }

    /// Transitions to `SetupRequest` state (`RRCSetupRequest` received)
    pub fn on_setup_request(&mut self) {
        self.state = RrcState::SetupRequest;
    }

    /// Transitions to `SetupSent` state (`RRCSetup` sent)
    pub fn on_setup_sent(&mut self) {
        self.state = RrcState::SetupSent;
        self.setup_sent_at = Some(std::time::Instant::now());
    }

    /// Transitions to Connected state (`RRCSetupComplete` received)
    pub fn on_setup_complete(&mut self) {
        self.state = RrcState::Connected;
        self.setup_sent_at = None;
    }

    /// Transitions to Releasing state (`RRCRelease` being sent)
    pub fn on_release(&mut self) {
        self.state = RrcState::Releasing;
        self.setup_sent_at = None;
    }

    /// Returns true if the UE has an established RRC connection
    pub fn is_connected(&self) -> bool {
        self.state == RrcState::Connected
    }

    /// Returns true if the UE is in idle state
    pub fn is_idle(&self) -> bool {
        self.state == RrcState::Idle
    }
}

/// The identity an `RRCResumeRequest` presents (TS 38.331 §5.3.13.3).
///
/// Two forms of one identity, not two identities — see
/// [`RrcUeContextManager::find_suspended`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SuspendedIdentity {
    /// Short 24-bit I-RNTI, from `RRCResumeRequest` on UL-CCCH.
    Short(u32),
    /// Full 40-bit I-RNTI, from `RRCResumeRequest1` on UL-CCCH1.
    Full(u64),
}

/// How much longer than `t380` the gNB waits for the UE: TS 23.501 §5.3.3.2.5 wants "a
/// guard timer with a value longer than the RAN Notification Area Update timer value".
const RNA_UPDATE_GUARD_MARGIN: Duration = Duration::from_secs(60);

/// The longest `t380` (TS 38.331 §6.3.2, `PeriodicRNAU-TimerValue`). It bounds the life of a
/// suspended context when the UE has no `t380` and so makes no periodic update.
const LONGEST_T380_MINUTES: u16 = 720;

/// How long after its suspend a UE with this `t380` is given up.
pub(crate) fn rna_update_guard(t380_minutes: Option<u16>) -> Duration {
    let minutes = t380_minutes.unwrap_or(LONGEST_T380_MINUTES);
    Duration::from_secs(u64::from(minutes) * 60) + RNA_UPDATE_GUARD_MARGIN
}

/// A UE context retained across suspension to RRC_INACTIVE (TS 38.331 §5.3.8.3).
///
/// This is what makes RRC_INACTIVE a *state* rather than a message: before issue #38
/// the gNB called `delete_ue` on every release, so an `RRCResumeRequest` had nothing
/// to be resolved against and the resume handler fabricated a fresh context —
/// accepting, unauthenticated, any UE that asked.
///
/// It ends with a resume, with the release of the UE, or at [`Self::expires_at`].
#[derive(Debug, Clone)]
pub struct SuspendedUeContext {
    /// The `ue_id` the UE had while connected. Retained for logging and for
    /// re-keying the restored context; the *lookup* key is the I-RNTI.
    pub previous_ue_id: i32,
    /// Full 40-bit I-RNTI, the key this context is stored under.
    pub full_i_rnti: u64,
    /// The AS security context of the source PCell, which is what lets the gNB
    /// recompute the `resumeMAC-I` the UE will present (TS 38.331 §5.3.13.3).
    ///
    /// Carries `c_rnti` and `phys_cell_id` too, and those are exactly the values the
    /// MAC covers — taking them from the *resuming* cell instead would fail every
    /// verification.
    pub security: ReestablishmentSecurity,
    /// The RAN Notification Area the UE was given, so the gNB can tell whether an
    /// arriving RNAU was one it configured (TS 38.304 §5.5).
    pub ran_notification_area: Option<RanNotificationArea>,
    /// `t380` in minutes, as signalled.
    pub t380_minutes: Option<u16>,
    /// When the periodic RAN Notification Area Update of the UE is overdue, so that it is
    /// released (TS 23.501 §5.3.3.2.5).
    pub expires_at: Instant,
    /// Whether SRB1 was protected (AS security active) when the UE was
    /// suspended: a resume brings that back, on a re-established SRB1 (#285).
    pub srb1_protected: bool,
    /// The UE's DRBs when it was suspended (#671). The RRCResume still carries
    /// `fullConfig` (issue #107's decision), and restates these beside SRB1, so
    /// the UE sets them up again rather than losing them: TS 38.331 §5.3.5.11
    /// releases every DRB, and NOTE 3 has the DRBs named set up as new.
    pub drb_mirror: super::drb_mirror::DrbMirror,
}

/// RRC UE context manager
///
/// Manages all UE contexts within the RRC task. Provides methods to create,
/// find, and delete UE contexts, plus the I-RNTI-keyed store of UEs suspended to
/// RRC_INACTIVE (issue #38).
///
/// Based on UERANSIM's UE management from `src/gnb/rrc/ues.cpp`.
#[derive(Debug, Default)]
pub struct RrcUeContextManager {
    /// UE contexts indexed by UE ID
    contexts: HashMap<i32, RrcUeContext>,
    /// Suspended UE contexts, keyed by **full** I-RNTI (issue #38).
    ///
    /// A separate map, not a state flag on `contexts`, because a suspended UE has no
    /// `ue_id` the network can use: the transport-level id belonged to the RRC
    /// connection that has just gone away, and the next `RRCResumeRequest` may arrive
    /// under a different one. The I-RNTI is the only identity that survives
    /// suspension (TS 38.331 §5.3.8.3), so it has to be the key.
    suspended: HashMap<u64, SuspendedUeContext>,
}

impl RrcUeContextManager {
    /// Creates a new empty UE context manager
    pub fn new() -> Self {
        Self {
            contexts: HashMap::new(),
            suspended: HashMap::new(),
        }
    }

    /// Creates a new UE context with the given ID
    ///
    /// Returns a mutable reference to the created context.
    /// If a context with the same ID already exists, it will be replaced.
    pub fn create_ue(&mut self, ue_id: i32) -> &mut RrcUeContext {
        let ctx = RrcUeContext::new(ue_id);
        self.contexts.insert(ue_id, ctx);
        self.contexts.get_mut(&ue_id).expect("value expected")
    }

    /// Tries to find a UE context by ID
    ///
    /// Returns `Some(&RrcUeContext)` if found, `None` otherwise.
    pub fn try_find_ue(&self, ue_id: i32) -> Option<&RrcUeContext> {
        self.contexts.get(&ue_id)
    }

    /// Tries to find a mutable UE context by ID
    ///
    /// Returns `Some(&mut RrcUeContext)` if found, `None` otherwise.
    pub fn try_find_ue_mut(&mut self, ue_id: i32) -> Option<&mut RrcUeContext> {
        self.contexts.get_mut(&ue_id)
    }

    /// Finds a UE context by ID, creating it if it doesn't exist
    ///
    /// This is useful when receiving messages from a UE that may or may not
    /// have an existing context.
    pub fn find_or_create_ue(&mut self, ue_id: i32) -> &mut RrcUeContext {
        if !self.contexts.contains_key(&ue_id) {
            self.create_ue(ue_id);
        }
        self.contexts.get_mut(&ue_id).expect("value expected")
    }

    /// Deletes a UE context by ID
    ///
    /// Returns the removed context if it existed.
    pub fn delete_ue(&mut self, ue_id: i32) -> Option<RrcUeContext> {
        self.contexts.remove(&ue_id)
    }

    /// Returns the number of UE contexts
    pub fn count(&self) -> usize {
        self.contexts.len()
    }

    /// Returns true if there are no UE contexts
    pub fn is_empty(&self) -> bool {
        self.contexts.is_empty()
    }

    /// Returns an iterator over all UE contexts
    pub fn iter(&self) -> impl Iterator<Item = (&i32, &RrcUeContext)> {
        self.contexts.iter()
    }

    /// Returns a mutable iterator over all UE contexts
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&i32, &mut RrcUeContext)> {
        self.contexts.iter_mut()
    }

    /// Returns all UE IDs
    pub fn ue_ids(&self) -> Vec<i32> {
        self.contexts.keys().copied().collect()
    }

    /// Returns all connected UE IDs
    pub fn connected_ue_ids(&self) -> Vec<i32> {
        self.contexts
            .iter()
            .filter(|(_, ctx)| ctx.is_connected())
            .map(|(id, _)| *id)
            .collect()
    }

    /// Suspend a connected UE to RRC_INACTIVE: move its context out of the active
    /// map and into the I-RNTI-keyed suspended store (TS 38.331 §5.3.8.3).
    ///
    /// `security` is passed in rather than read from the context here, and that is
    /// deliberate: the caller must already have it to put the `nextHopChainingCount`
    /// in the `suspendConfig`, so reading it again would make **two** places decide
    /// whether a UE may be suspended. A revert round proved the second one could not
    /// fail — breaking it changed nothing, because the caller had already refused —
    /// and a guard that cannot fail is worse than none: it reads as protection.
    ///
    /// Refusing a UE with no AS security context is therefore the *caller's* job, and
    /// [`RrcConnectionManager::initiate_rrc_suspend`](crate::rrc::connection::RrcConnectionManager::initiate_rrc_suspend)
    /// does it — without `K_RRCint` the gNB could never verify the `resumeMAC-I`, so
    /// suspending would create exactly the unauthenticatable resume issue #38 reports.
    ///
    /// Returns `None` when the UE is unknown.
    pub fn suspend_ue(
        &mut self,
        ue_id: i32,
        full_i_rnti: u64,
        security: ReestablishmentSecurity,
        ran_notification_area: Option<RanNotificationArea>,
        t380_minutes: Option<u16>,
    ) -> Option<&SuspendedUeContext> {
        let ctx = self.contexts.get(&ue_id)?;
        let srb1_protected = ctx.as_security_active();
        let drb_mirror = ctx.drb_mirror.clone();
        // Removed from the active map, not merely flagged: the UE is no longer
        // reachable by `ue_id`, and leaving it there would let a downlink send path
        // address a UE that is not listening.
        self.contexts.remove(&ue_id);
        self.suspended.insert(
            full_i_rnti,
            SuspendedUeContext {
                previous_ue_id: ue_id,
                full_i_rnti,
                security,
                ran_notification_area,
                t380_minutes,
                expires_at: Instant::now() + rna_update_guard(t380_minutes),
                srb1_protected,
                drb_mirror,
            },
        );
        self.suspended.get(&full_i_rnti)
    }

    /// Look a suspended context up by the identity an `RRCResumeRequest` presented.
    ///
    /// Both forms resolve to the same context: the short I-RNTI is the low 24 bits of
    /// the full one ([`short_i_rnti_of`]), and which form the UE sends depends on
    /// SIB1's `useFullResumeID`, not on the network's preference. A gNB that only
    /// indexed one form would fail to find its own context half the time.
    pub fn find_suspended(&self, identity: SuspendedIdentity) -> Option<&SuspendedUeContext> {
        match identity {
            SuspendedIdentity::Full(full) => self.suspended.get(&full),
            SuspendedIdentity::Short(short) => self
                .suspended
                .values()
                .find(|ctx| short_i_rnti_of(ctx.full_i_rnti) == short),
        }
    }

    /// Take a suspended context out of the store, as a resume does.
    ///
    /// Removal is the point: an I-RNTI is single-use (TS 38.331 §5.3.13.3 — the
    /// network assigns a new one if it suspends the UE again), so leaving it in place
    /// would let the same `RRCResumeRequest` be replayed for as long as the context
    /// lived.
    pub fn take_suspended(&mut self, identity: SuspendedIdentity) -> Option<SuspendedUeContext> {
        let full = self.find_suspended(identity)?.full_i_rnti;
        self.suspended.remove(&full)
    }

    /// Whether `ue_id` was suspended and has not resumed.
    pub fn is_suspended(&self, ue_id: i32) -> bool {
        self.suspended
            .values()
            .any(|ctx| ctx.previous_ue_id == ue_id)
    }

    /// The full I-RNTI of `ue_id`, if it is suspended.
    pub fn i_rnti_of(&self, ue_id: i32) -> Option<u64> {
        self.suspended
            .iter()
            .find(|(_, ctx)| ctx.previous_ue_id == ue_id)
            .map(|(i_rnti, _)| *i_rnti)
    }

    /// Drops the suspended contexts that have expired at `now`, and returns the ids their
    /// UEs had.
    pub fn take_expired_suspended(&mut self, now: Instant) -> Vec<i32> {
        let mut expired = Vec::new();
        self.suspended.retain(|_, ctx| {
            let keep = now < ctx.expires_at;
            if !keep {
                expired.push(ctx.previous_ue_id);
            }
            keep
        });
        expired.sort_unstable();
        expired
    }

    /// How many UEs are suspended in RRC_INACTIVE.
    pub fn suspended_count(&self) -> usize {
        self.suspended.len()
    }

    /// Discard every suspended context belonging to `ue_id`, returning the I-RNTIs
    /// dropped (issue #201).
    ///
    /// Distinct from [`Self::take_suspended`], which a *verified* resume calls to
    /// restore a context. This throws one away, because the UE has told the network it
    /// no longer holds it — see
    /// [`RrcConnectionManager::process_rrc_setup_request`](crate::rrc::connection::RrcConnectionManager::process_rrc_setup_request),
    /// the sole caller, for why a fresh `RRCSetupRequest` is that statement.
    ///
    /// Returns a `Vec` rather than an `Option` so the caller can report each casualty,
    /// and because more than one is genuinely possible: `initiate_rrc_suspend` allocates
    /// a fresh I-RNTI each time, so a UE that was suspended, failed to resume,
    /// re-established and was suspended again left one entry per round before this
    /// existed. Normally empty — a UE that has never been suspended is the common case,
    /// and this has to be silent for it.
    pub fn discard_suspended_for_ue(&mut self, ue_id: i32) -> Vec<u64> {
        let mut dropped: Vec<u64> = self
            .suspended
            .values()
            .filter(|ctx| ctx.previous_ue_id == ue_id)
            .map(|ctx| ctx.full_i_rnti)
            .collect();
        // Ascending so the caller's log and any assertion over it are deterministic,
        // matching `suspended_i_rntis`.
        dropped.sort_unstable();
        for i_rnti in &dropped {
            self.suspended.remove(i_rnti);
        }
        dropped
    }

    /// The full I-RNTIs of every suspended UE, ascending, for status reporting.
    pub fn suspended_i_rntis(&self) -> Vec<u64> {
        let mut ids: Vec<u64> = self.suspended.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    /// UE contexts whose stored AS security context matches the `(C-RNTI, PCI)`
    /// a UE presents in an `RRCReestablishmentRequest` (TS 38.331 §5.3.7.2).
    ///
    /// Returns **candidates**, not one context, and in ascending `ue_id` order so
    /// the caller's verification is deterministic. Two reasons it can be more than
    /// one: the simulator has no C-RNTI allocation, so every UE presents the same
    /// well-known constant (see [`ReestablishmentSecurity::c_rnti`]). The
    /// `shortMAC-I` verification is what resolves the set — each UE has a
    /// different `K_RRCint`, so at most one candidate can produce the presented
    /// MAC.
    ///
    /// A context with no stored AS security is not a candidate: it cannot be
    /// verified, and §5.3.3.1 says an unverifiable context means `RRCSetup`.
    pub fn candidates_for_reestablishment(&self, c_rnti: u16, phys_cell_id: u16) -> Vec<i32> {
        let mut ids: Vec<i32> = self
            .contexts
            .iter()
            .filter(|(_, ctx)| {
                ctx.reestablishment_security
                    .as_ref()
                    .is_some_and(|s| s.c_rnti == c_rnti && s.phys_cell_id == phys_cell_id)
            })
            .map(|(id, _)| *id)
            .collect();
        ids.sort_unstable();
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rrc_state_default() {
        let state = RrcState::default();
        assert_eq!(state, RrcState::Idle);
    }

    #[test]
    fn test_rrc_state_display() {
        assert_eq!(format!("{}", RrcState::Idle), "Idle");
        assert_eq!(format!("{}", RrcState::SetupRequest), "SetupRequest");
        assert_eq!(format!("{}", RrcState::SetupSent), "SetupSent");
        assert_eq!(format!("{}", RrcState::Connected), "Connected");
        assert_eq!(format!("{}", RrcState::Releasing), "Releasing");
    }

    #[test]
    fn test_rrc_ue_context_new() {
        let ctx = RrcUeContext::new(1);
        assert_eq!(ctx.ue_id, 1);
        assert!(ctx.initial_id.is_none());
        assert!(!ctx.is_initial_id_s_tmsi);
        assert_eq!(ctx.establishment_cause, 0);
        assert_eq!(ctx.state, RrcState::Idle);
        assert!(ctx.is_idle());
        assert!(!ctx.is_connected());
    }

    #[test]
    fn test_rrc_ue_context_set_initial_id() {
        let mut ctx = RrcUeContext::new(1);

        // Set random initial ID
        ctx.set_initial_id(0x123456789, false);
        assert_eq!(ctx.initial_id, Some(0x123456789));
        assert!(!ctx.is_initial_id_s_tmsi);

        // Set S-TMSI initial ID
        ctx.set_initial_id(0x987654321, true);
        assert_eq!(ctx.initial_id, Some(0x987654321));
        assert!(ctx.is_initial_id_s_tmsi);
    }

    #[test]
    fn test_rrc_ue_context_set_establishment_cause() {
        let mut ctx = RrcUeContext::new(1);
        ctx.set_establishment_cause(3); // e.g., mo-Data
        assert_eq!(ctx.establishment_cause, 3);
    }

    #[test]
    fn test_rrc_ue_context_state_transitions() {
        let mut ctx = RrcUeContext::new(1);
        assert!(ctx.is_idle());

        ctx.on_setup_request();
        assert_eq!(ctx.state, RrcState::SetupRequest);
        assert!(!ctx.is_idle());
        assert!(!ctx.is_connected());

        ctx.on_setup_sent();
        assert_eq!(ctx.state, RrcState::SetupSent);

        ctx.on_setup_complete();
        assert_eq!(ctx.state, RrcState::Connected);
        assert!(ctx.is_connected());

        ctx.on_release();
        assert_eq!(ctx.state, RrcState::Releasing);
        assert!(!ctx.is_connected());
    }

    #[test]
    fn test_rrc_ue_context_manager_new() {
        let manager = RrcUeContextManager::new();
        assert_eq!(manager.count(), 0);
        assert!(manager.is_empty());
    }

    #[test]
    fn test_rrc_ue_context_manager_create_ue() {
        let mut manager = RrcUeContextManager::new();

        let ctx = manager.create_ue(1);
        assert_eq!(ctx.ue_id, 1);
        assert_eq!(manager.count(), 1);
        assert!(!manager.is_empty());

        // Creating with same ID replaces
        let ctx = manager.create_ue(1);
        ctx.set_establishment_cause(5);
        assert_eq!(manager.count(), 1);
        assert_eq!(manager.try_find_ue(1).unwrap().establishment_cause, 5);
    }

    #[test]
    fn test_rrc_ue_context_manager_try_find_ue() {
        let mut manager = RrcUeContextManager::new();

        assert!(manager.try_find_ue(1).is_none());

        manager.create_ue(1);
        assert!(manager.try_find_ue(1).is_some());
        assert_eq!(manager.try_find_ue(1).unwrap().ue_id, 1);
    }

    #[test]
    fn test_rrc_ue_context_manager_try_find_ue_mut() {
        let mut manager = RrcUeContextManager::new();
        manager.create_ue(1);

        let ctx = manager.try_find_ue_mut(1).unwrap();
        ctx.set_establishment_cause(7);

        assert_eq!(manager.try_find_ue(1).unwrap().establishment_cause, 7);
    }

    #[test]
    fn test_rrc_ue_context_manager_find_or_create_ue() {
        let mut manager = RrcUeContextManager::new();

        // Creates new context
        let ctx = manager.find_or_create_ue(1);
        ctx.set_establishment_cause(3);
        assert_eq!(manager.count(), 1);

        // Returns existing context
        let ctx = manager.find_or_create_ue(1);
        assert_eq!(ctx.establishment_cause, 3);
        assert_eq!(manager.count(), 1);
    }

    #[test]
    fn test_rrc_ue_context_manager_delete_ue() {
        let mut manager = RrcUeContextManager::new();
        manager.create_ue(1);
        manager.create_ue(2);
        assert_eq!(manager.count(), 2);

        let removed = manager.delete_ue(1);
        assert!(removed.is_some());
        assert_eq!(removed.unwrap().ue_id, 1);
        assert_eq!(manager.count(), 1);

        // Deleting non-existent returns None
        let removed = manager.delete_ue(1);
        assert!(removed.is_none());
    }

    #[test]
    fn test_rrc_ue_context_manager_ue_ids() {
        let mut manager = RrcUeContextManager::new();
        manager.create_ue(1);
        manager.create_ue(2);
        manager.create_ue(3);

        let mut ids = manager.ue_ids();
        ids.sort();
        assert_eq!(ids, vec![1, 2, 3]);
    }

    #[test]
    fn test_rrc_ue_context_manager_connected_ue_ids() {
        let mut manager = RrcUeContextManager::new();

        manager.create_ue(1);
        manager.try_find_ue_mut(1).unwrap().on_setup_complete();

        manager.create_ue(2);
        // UE 2 stays in Idle

        manager.create_ue(3);
        manager.try_find_ue_mut(3).unwrap().on_setup_complete();

        let mut connected = manager.connected_ue_ids();
        connected.sort();
        assert_eq!(connected, vec![1, 3]);
    }

    #[test]
    fn test_rrc_ue_context_manager_iter() {
        let mut manager = RrcUeContextManager::new();
        manager.create_ue(1);
        manager.create_ue(2);

        let count = manager.iter().count();
        assert_eq!(count, 2);
    }
}
