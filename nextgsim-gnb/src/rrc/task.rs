//! RRC Task Implementation

use std::time::Duration;

use tokio::sync::mpsc;
use tokio::time::interval;
use tracing::{debug, error, info, warn};

use crate::tasks::{
    GnbTaskBase, HandoverInitiation, HandoverTrigger, IsacMessage, NgapMessage, NkefMessage,
    RegisteredAmf, RlsMessage, RrcMessage, SheMessage, Task, TaskMessage, UeReleaseRequestCause,
    CAUSE_NOT_AVAILABLE,
};
use nextgsim_common::config::HandoverNeighbourConfig;
use nextgsim_common::frame_clock;
use nextgsim_common::OctetString;
use nextgsim_common::Plmn;
use nextgsim_common::SNssai;
use nextgsim_rls::RrcChannel;
use nextgsim_rrc::procedures::conditional_handover::{
    encode_cho_config, A3Offset, ChoCandidateCell, ChoCondition, ChoConfig, ChoTargetCellConfig,
    EventA3Condition, Hysteresis, TimeToTrigger,
};
use nextgsim_rrc::procedures::counter_check::{
    encode_counter_check, CountInfo, CounterCheckData, CounterCheckResponseData,
};
use nextgsim_rrc::procedures::dcch_dispatch::{
    dispatch_ul_dcch, UlDcchMessage, SIM_RECONFIGURATION_WITH_CHO, SIM_RECONFIGURATION_WITH_SCELL,
};
use nextgsim_rrc::procedures::information_transfer::{
    encode_dl_information_transfer, DlInformationTransferParams,
};
use nextgsim_rrc::procedures::measurement_report::MeasurementReportData;
// The sidelink resource-request answer (issue #141).
use nextgsim_rrc::procedures::extended_drx::{ExtendedDrx, PagingFrames};
use nextgsim_rrc::procedures::paging::{
    encode_paging, PagedUeIdentity, PagingRecordParams, FIVE_G_S_TMSI_LEN,
};
use nextgsim_rrc::procedures::paging_occasion::{self, ue_id_from_s_tmsi, PagingCycleConfig};
use nextgsim_rrc::procedures::rrc_reconfiguration::{
    encode_rrc_reconfiguration, read_dedicated_nas_message_list, RrcReconfigurationError,
    RrcReconfigurationParams,
};
use nextgsim_rrc::procedures::rrc_reestablishment::{
    decode_rrc_reestablishment_request, phys_cell_id_from_nci, RrcReestablishmentRequestData,
};
use nextgsim_rrc::procedures::rrc_resume::{
    decode_rrc_resume_request, decode_rrc_resume_request1, RrcResumeCompleteData,
};
use nextgsim_rrc::procedures::rrc_setup::{
    decode_rrc_setup_complete, decode_rrc_setup_request, Ng5gSTmsiValue,
    RrcEstablishmentCause as AsnEstablishmentCause, RrcSetupCompleteData, UeIdentity,
};
use nextgsim_rrc::procedures::scell_config::{encode_scell_config, ScellConfig};
use nextgsim_rrc::procedures::sidelink_ue_information::{SidelinkUeInformationParams, SlUeType};
use nextgsim_rrc::procedures::ue_capability::{
    decode_ue_radio_access_capability_information, encode_ue_capability_enquiry,
    encode_ue_radio_access_capability_information, parse_nr_capability_bands,
    parse_nr_capability_redcap, RatType, UeCapabilityEnquiryParams, UeCapabilityInformationData,
    UeCapabilityRatContainer,
};

// The `0x06` UE-capability envelope and the `0x0E` secondary-cell envelope used to
// be declared here, duplicating the UE's own copies of the same two wire
// constants. The secondary-cell code now lives once, beside the dispatch that has
// to keep clear of it (`nextgsim_rrc::procedures::dcch_dispatch::
// SIM_RECONFIGURATION_WITH_SCELL`); the UE-capability envelope is gone, because
// `0x06` is also a conformant RRCReconfiguration at tid 3 (issue #151).

/// `sCellIndex` used for the one secondary cell this gNB can be configured with.
/// `SCellIndex` is `INTEGER (1..31)` and 1 is its first value.
const DEFAULT_SCELL_INDEX: u8 = 1;

/// Period the system-information timer is parked at when the broadcast is
/// disabled (`si_broadcast_period_ms == 0`). An hour: long enough never to matter,
/// finite so the select! arm stays well-formed.
const SI_PARKED_PERIOD_MS: u64 = 3_600_000;

/// The cell's default paging cycle in radio frames when neither the AMF's
/// `(default)PagingDRX` nor the configuration supplies one.
///
/// 128 frames (1.28 s) is the middle of `PCCH-Config.defaultPagingCycle`'s range
/// and matches the `PagingDrx::V128` this gNB already advertises in its NG Setup.
pub const DEFAULT_PAGING_CYCLE_FRAMES: u16 = 128;

/// When a paged UE's paging frame falls (TS 38.304 §7.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagingSchedule {
    /// `UE_ID` = 5G-S-TMSI mod 1024.
    pub ue_id: u16,
    /// The DRX cycle actually used, in radio frames.
    pub t: u16,
    /// The SFN the PCCH Paging will be transmitted in.
    pub paging_frame: u16,
    /// The same with the Hyper-SFN in it: the frame since the start of the GPS time.
    pub paging_frame_number: u64,
    /// How long from now until that frame.
    pub delay: std::time::Duration,
}

/// Octets per serialised TAI in an `RrcMessage::Paging` TAI list: a 3-octet
/// PLMN identity followed by a 3-octet TAC (TS 38.413 §9.3.3.11).
const TAI_OCTETS: usize = 6;

use super::connection::{
    ReestablishmentRequest, ResumeRejection, ResumeRequestPresented, RrcConnectionManager,
    SuspendParams,
};
use super::counter_check::{counts_to_check, judge, CounterCheckState};
use super::handover::{measurement_report_from, GnbHandoverManager, HandoverDecision};
use super::meas::a3_meas_config_params;
use super::sidelink::{
    log_refusal, relay_configs_for_remote_ue, sl_config_for_relay, sl_config_for_request,
    sl_rnti_for_ue, LocalRemoteUeIdAllocator, DEFAULT_SRAP_BEARER, SL_T400_MS,
};
use super::system_info::{
    cell_sib19, encode_cell_mib, encode_cell_sib1, encode_cell_system_information,
    release_cell_reselection_priorities,
};
use super::transaction::{RrcProcedure, TidVerification, C5_TYPED_DCCH_DISPATCH};
use super::ue_context::{
    NewKgnb, NextHop, PendingKeyChange, PendingReestablishment, ReestablishmentSecurity,
    RrcUeContext, RrcUeContextManager, Srb2Counts, SuspendedIdentity,
};
use super::warning::{WarningBroadcasts, WarningCell};
use nextgsim_ngap::procedures::warning::{
    CancelledCell, PwsCancelRequestData, WriteReplaceWarningRequestData,
};
use nextgsim_pdcp::srb_security::{SrbSecurity, SrbSecurityError};
use nextgsim_rrc::procedures::srb2::{add_srb2, encode_bearers_after_reestablishment};

/// Short Message with etwsAndCmasIndication, bit 2 of 8 counted from the most
/// significant one (TS 38.331 table 6.5-1).
const ETWS_AND_CMAS_INDICATION: u8 = 0x40;

/// How long a re-establishment heard under a new RLS id waits for its
/// RRCReestablishmentComplete before the pending binding is dropped (#406).
/// The UE sends the Complete as soon as the RRCReestablishment arrives
/// (TS 38.331 §5.3.7.5), so the wait is one round trip, which no timer of
/// the UE bounds once T301 has stopped. This is a gNB choice: 2 s, the
/// longest T301 (§7.1.1, ms2000), is ample for that round trip.
pub const REESTABLISHMENT_BIND_TIMEOUT: std::time::Duration =
    std::time::Duration::from_millis(2000);

/// The log text for a refused resume. It has no resumeMAC-I: the stored context stays, so the
/// right value would let a reader of the log resume as that UE (#939).
fn refused_resume(
    ue_id: i32,
    presented: &ResumeRequestPresented,
    rejection: ResumeRejection,
) -> String {
    let identity = match presented.identity {
        SuspendedIdentity::Short(short) => format!("short I-RNTI {short:#x}"),
        SuspendedIdentity::Full(full) => format!("I-RNTI {full:#x}"),
    };
    format!("RRC Resume of UE[{ue_id}] with {identity} refused: {rejection}")
}

/// The establishment cause of a UE whose resume with this `ResumeCause` index falls back to
/// a new connection. The two lists agree but for rna-Update (8), which has no value in NGAP
/// (TS 38.331 §6.2.2, TS 38.413 §9.3.1.111).
fn establishment_cause_of_resume(resume_cause: u8) -> i64 {
    match resume_cause {
        0..=7 => i64::from(resume_cause),
        9 | 10 => i64::from(resume_cause) - 1,
        _ => CAUSE_NOT_AVAILABLE,
    }
}

/// The warning for a UE whose capabilities do not agree with the channel it set up its
/// connection on (TS 38.300 §16.13.3); `None` when they agree.
fn redcap_mismatch(ue_id: i32, indicated: bool, declared: bool) -> Option<String> {
    let (channel, capability) = match (indicated, declared) {
        (true, false) => ("as a RedCap UE", "does not declare"),
        (false, true) => ("as a normal UE", "declares"),
        _ => return None,
    };
    Some(format!(
        "UE[{ue_id}] set up its connection {channel}, but its capability {capability} \
         supportOfRedCap-r17; the AMF was told what the setup said"
    ))
}

/// `sec` re-keyed for the cell `pci`: KgNB* = KDF(key, PCI, ARFCN-DL) (TS 33.501
/// Annex A.11) and new K_RRCint / K_RRCenc from it with the same algorithms (§6.11:
/// "derive new RRC keys ... based on the K_(gNB) and the AS algorithms used in source
/// cell"). With an unused {NH, NCC} pair the key is its NH, which is used up then
/// (vertical); without one it is the KgNB, and the NCC stays (horizontal).
fn rekeyed_security(
    sec: &ReestablishmentSecurity,
    pci: u16,
    arfcn: u32,
) -> ReestablishmentSecurity {
    use nextgsim_crypto::kdf::{derive_kgnb_star, derive_rrc_up_key, AlgorithmTypeDistinguisher};
    let key = sec.next_hop.map_or(sec.kgnb, |pair| pair.nh);
    let kgnb_star = derive_kgnb_star(&key, pci, arfcn);
    ReestablishmentSecurity {
        kgnb: kgnb_star,
        next_hop_chaining_count: sec.next_key_ncc(),
        next_hop: None,
        k_rrc_int: derive_rrc_up_key(
            &kgnb_star,
            AlgorithmTypeDistinguisher::RrcInt,
            sec.integrity_alg_id,
        ),
        k_rrc_enc: derive_rrc_up_key(
            &kgnb_star,
            AlgorithmTypeDistinguisher::RrcEnc,
            sec.ciphering_alg_id,
        ),
        phys_cell_id: pci,
        ..sec.clone()
    }
}

/// How often expired pending re-establishments are swept, releasing the
/// DL-DCCH messages they held (#421, #422 review).
const REESTABLISHMENT_SWEEP_PERIOD: Duration = Duration::from_millis(100);

/// How long a protected SecurityModeCommand waits for its answer before the
/// initial AS security activation is taken as failed (#704).
///
/// TS 38.331 defines no network-side timer for the SecurityModeCommand: the UE
/// answers it at once (§5.3.4.3, §5.3.4.4), and §5.3.1.2 only says the network
/// "should release the RRC connection if the initial AS security activation ...
/// fails". Without a bound, a UE that never answers would hold its context, the
/// downlink protection and the DRB setups sent behind the command forever. Five
/// seconds is far longer than any answer takes here, even on a loaded host, and
/// short enough that a silent UE is released well before an AMF's NAS timers
/// (T3550, 6 s) would retry around it.
const SECURITY_MODE_ANSWER_GUARD: Duration = Duration::from_secs(5);

/// How long the gNB waits for the RRCSetupComplete or RRCResumeComplete (#916). No timer
/// of the network is defined for it. The longest T300 and T319 are 2 s (TS 38.331
/// §7.1.1), after which the UE does not send one any more.
const SETUP_COMPLETE_GUARD: Duration = Duration::from_secs(5);

/// RRC Task for managing UE RRC connections
pub struct RrcTask {
    task_base: GnbTaskBase,
    /// UEs admitted by a load-balancing handover, each with the source PCI it is
    /// held against an A3 handback and until when (nextgsim#483). Empty unless an
    /// arbitrating demo admitted one.
    handback_holds: std::collections::HashMap<i32, (i32, std::time::Instant)>,
    /// The configured neighbours a UE may not be handed over to (#1022), by NR Cell
    /// Identity.
    forbidden_neighbours: std::collections::HashMap<i32, Vec<u64>>,
    /// The connected-UE set last reported to the Agent task
    /// (`AgentMessage::ConnectedUes`, nextgsim#483). `None` until the first
    /// report; never set unless the D446A demo is active.
    reported_connected_ues: Option<Vec<i32>>,
    /// The process's demo state, read for D441D's mode at each A3 decision
    /// (nextgsim#467). The installed one; a test passes its own.
    #[cfg(feature = "demo-d441d-predictive-ho")]
    d441d_demo: Option<&'static nextgsim_demo::DemoRuntime>,
    /// The served-UE set last reported to the NWDAF task
    /// (`NwdafMessage::ServedUes`, D441D). `None` until the first report.
    #[cfg(feature = "demo-d441d-predictive-ho")]
    reported_served_ues: Option<Vec<i32>>,
    /// D441D: UEs this source gNB has sent a HANDOVER COMMAND to and still
    /// holds (until the UE Context Release), so neither the predictor nor the
    /// A3 fallback starts a second handover for them.
    #[cfg(feature = "demo-d441d-predictive-ho")]
    d441d_executing: std::collections::HashSet<i32>,
    /// Demo D442S's state (nextgsim#451): the installed one, or a test's own.
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    d442s_demo: Option<&'static nextgsim_demo::DemoRuntime>,
    /// D442S: when the linkable set was last refreshed.
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    d442s_linkable_at: Option<tokio::time::Instant>,
    /// D441D: when the predictor last started a handover of each UE.
    #[cfg(feature = "demo-d441d-predictive-ho")]
    d441d_predictive_at: std::collections::HashMap<i32, std::time::Instant>,
    /// D441D: shadowed A3 reports awaiting the fallback decision:
    /// `(PCI, first report)`.
    #[cfg(feature = "demo-d441d-predictive-ho")]
    d441d_a3_pending: std::collections::HashMap<i32, (u16, std::time::Instant)>,
    /// D441D: A3 fallbacks acted on.
    #[cfg(feature = "demo-d441d-predictive-ho")]
    d441d_fallbacks: u64,
    ue_manager: RrcUeContextManager,
    connection_manager: RrcConnectionManager,
    pdu_id_counter: u32,
    /// Public warnings being broadcast (TS 38.413 §8.9)
    warnings: WarningBroadcasts,
    /// UEs that have already been sent the configured secondary cell
    /// (`GnbConfig::scell_phys_cell_id`). `sCellToAddModList` is an add/modify
    /// list, so resending is harmless, but a UE acknowledges each one and the
    /// acknowledgement is what triggers the next reconfiguration — sending it
    /// once per UE keeps that from becoming a loop.
    scell_configured_ues: std::collections::HashSet<i32>,
    /// Mobility state per UE (issue #39).
    ///
    /// Instantiated here because `GnbHandoverManager` had no owner at all: it was
    /// exported from `rrc/mod.rs` and exercised only by a unit test, so an
    /// NWDAF-recommended handover could log success and reach no handover machinery.
    handover_manager: GnbHandoverManager,
    /// UEs that have already been armed with conditional-handover candidates
    /// (issue #160). Same reason as `scell_configured_ues`: the UE acknowledges each
    /// reconfiguration, and the acknowledgement is what triggers the next one.
    cho_configured_ues: std::collections::HashSet<i32>,
    /// UEs admitted on a handover-in whose arrival has not yet been reported to the
    /// AMF (TS 38.413 §8.4.3, issue #156).
    ///
    /// A set rather than a flag on `RrcUeContext`, because the admission happens in
    /// the NGAP task before this task has any context for the UE at all -- the
    /// arriving UE's first message to the target IS the RRCReconfigurationComplete.
    pending_handover_arrivals: std::collections::HashMap<i32, u16>,
    /// The SRB keys of each pending handover arrival (#325): with
    /// `as_security_enabled` the arriving RRCReconfigurationComplete is verified
    /// with them at UL COUNT 0, and SRB1 protection then runs on them.
    pending_handover_security: std::collections::HashMap<i32, ReestablishmentSecurity>,
    /// The DRBs of each pending handover arrival, as its command stated them
    /// (#626): the arriving context's DRB mirror (#671).
    pending_handover_drbs: std::collections::HashMap<i32, super::drb_mirror::DrbMirror>,
    /// Re-establishments heard under an RLS id other than the context's (#397),
    /// by that RLS id: the context's id and when the RRCReestablishment went
    /// out (#406). The RRCReestablishmentRequest proves the UE only by its
    /// shortMAC-I, which a replayed request carries too (TS 33.501 §6.11), so
    /// the context's downlink is NOT moved on it. The RRCReestablishment goes
    /// to the new id directly, and RLS rebinds the new id only once an
    /// RRCReestablishmentComplete verifies on it, the first message protected
    /// with the re-derived keys (TS 38.331 §5.3.7.5). Dropped on
    /// [`REESTABLISHMENT_BIND_TIMEOUT`], on another request for the context,
    /// and with the context.
    pending_reestablishment_binds: std::collections::HashMap<i32, (i32, std::time::Instant)>,
    /// The UEs that RLS was asked to report under another id, by the id before, until it says
    /// that it does (`RrcMessage::UeRebound`). What it had handed over by then has the id before
    /// (#1121).
    rebinding: std::collections::HashMap<i32, i32>,
    /// The local Remote UE IDs assigned per relay UE, for L2 UE-to-Network relay
    /// (TS 38.300 §16.12.2.1; issue #190).
    ///
    /// Keyed by the **relay** UE's `ue_id`, because the identity space is per relay:
    /// §16.12.2.1 scopes the local Remote UE ID to the SRAP header between one relay and
    /// the gNB, so two relays may each use ID 0 for different remote UEs. One shared
    /// allocator would refuse the second relay's first remote UE for no reason.
    ///
    /// §16.12.2.1 makes collision avoidance the gNB's responsibility, which is why the
    /// allocator lives on the network side and not on the relay.
    relay_local_ue_ids: std::collections::HashMap<i32, LocalRemoteUeIdAllocator>,
    /// The UEs in RRC_INACTIVE that downlink signalling or user data waits for (#929).
    ran_paging: super::ran_paging::RanPaging,
}

/// The `condReconfigId` this gNB uses. One configuration per UE, so a fixed value is
/// enough; a counter would imply the UE can hold several, which #114's runtime cannot.
const CHO_CONFIG_ID: u8 = 1;

/// How many neighbours may be nominated as CHO candidates.
///
/// TS 38.331 allows 8 (`maxNrofCondCells-r16`). The container encoder is the binding
/// limit in practice, and nominating more than the UE can hold would have it drop the
/// tail silently.
const MAX_CHO_CANDIDATES: u8 = 8;

/// SSB subcarrier spacing advertised for a CHO candidate, in kHz.
///
/// 30 kHz: FR1 numerology µ=1, matching the value the rest of this tree assumes for the
/// n78 band it defaults to. There is no PHY here to read it from.
const CHO_SSB_SCS_KHZ: u16 = 30;

/// PDCP BEARER for SRB1 (TS 38.323 §5.9: the SRB identity minus one, so 0).
pub(super) const SRB1_PDCP_BEARER: u8 = 0;

/// PDCP BEARER for SRB2 (#937).
pub(super) const SRB2_PDCP_BEARER: u8 = 1;

/// The confidence below which an NWDAF handover recommendation is ignored.
///
/// Named because it is a policy the operator would want to see, and because a literal
/// buried in a comparison reads as arbitrary.
const NWDAF_HANDOVER_CONFIDENCE_THRESHOLD: f32 = 0.7;

/// PDCP DIRECTION for downlink (TS 33.501 Annex D: 1).
pub(super) const PDCP_DIRECTION_DOWNLINK: u8 = 1;

/// PDCP DIRECTION for uplink (0).
const PDCP_DIRECTION_UPLINK: u8 = 0;

/// The PDCP COUNT the SecurityModeCommand is integrity-protected with.
///
/// Zero, matching the UE's `SMC_PDCP_COUNT`. The downlink sequence therefore
/// continues at 1, which is why `RrcUeContext::dl_pdcp_count` starts there.
const GNB_SMC_PDCP_COUNT: u32 = 0;

/// Re-exported for the tests, which assert the appended MAC-I's length.
#[cfg(test)]
const MAC_I_LEN_GNB: usize = nextgsim_pdcp::srb_security::MAC_I_LEN;
#[cfg(test)]
use nextgsim_pdcp::srb_security::SRB_HEADER_LEN;

impl RrcTask {
    pub fn new(task_base: GnbTaskBase) -> Self {
        // Keyed on this cell's own identity, which is what an intra-gNB handover
        // decision compares a recommended target against. Read before `task_base` moves.
        let own_cell = (task_base.config.nci & 0xF_FFFF_FFFF) as i32;
        // Read before `task_base` moves, same as `own_cell`.
        let task_base_config = task_base.config.clone();
        Self {
            handback_holds: std::collections::HashMap::new(),
            forbidden_neighbours: std::collections::HashMap::new(),
            reported_connected_ues: None,
            #[cfg(feature = "demo-d441d-predictive-ho")]
            d441d_demo: nextgsim_demo::installed(),
            #[cfg(feature = "demo-d441d-predictive-ho")]
            reported_served_ues: None,
            #[cfg(feature = "demo-d441d-predictive-ho")]
            d441d_executing: std::collections::HashSet::new(),
            #[cfg(feature = "demo-d442s-sense-to-connect")]
            d442s_demo: nextgsim_demo::installed(),
            #[cfg(feature = "demo-d442s-sense-to-connect")]
            d442s_linkable_at: None,
            #[cfg(feature = "demo-d441d-predictive-ho")]
            d441d_predictive_at: std::collections::HashMap::new(),
            #[cfg(feature = "demo-d441d-predictive-ho")]
            d441d_a3_pending: std::collections::HashMap::new(),
            #[cfg(feature = "demo-d441d-predictive-ho")]
            d441d_fallbacks: 0,
            task_base,
            ue_manager: RrcUeContextManager::new(),
            connection_manager: RrcConnectionManager::new(),
            pdu_id_counter: 0,
            warnings: WarningBroadcasts::default(),
            scell_configured_ues: std::collections::HashSet::new(),
            cho_configured_ues: std::collections::HashSet::new(),
            pending_handover_arrivals: std::collections::HashMap::new(),
            pending_handover_security: std::collections::HashMap::new(),
            pending_handover_drbs: std::collections::HashMap::new(),
            pending_reestablishment_binds: std::collections::HashMap::new(),
            rebinding: std::collections::HashMap::new(),
            relay_local_ue_ids: std::collections::HashMap::new(),
            ran_paging: super::ran_paging::RanPaging::default(),
            handover_manager: {
                // The decision margin is the one the UE's A3 measurement
                // configuration carries (#324); it was a fixed 3/1 dB.
                let mut manager = GnbHandoverManager::new(own_cell);
                manager.set_config(crate::rrc::handover::HandoverConfig {
                    a3_offset: task_base_config.cho_a3_offset_db,
                    hysteresis: task_base_config.cho_hysteresis_db,
                    ..Default::default()
                });
                manager
            },
        }
    }

    /// Arm conditional handover at a UE, once (TS 38.331 §5.3.5.13, issue #160).
    ///
    /// No-op unless `GnbConfig::conditional_handover` is set and at least one
    /// intra-frequency neighbour is configured. The candidates are exactly the
    /// neighbours this gNB broadcasts in SIB3 (`reselection.intra_freq_neighbours`):
    /// a second CHO-only list would let the two disagree about which neighbours exist,
    /// and the UE measures the ones it was told about.
    ///
    /// One `condEventA3` per candidate, from the configured offset and hysteresis, so
    /// the condition the UE evaluates is the one a measurement report would use.
    /// `condEventA5` is not offered: it needs two absolute thresholds this gNB has no
    /// configuration for, and inventing them would arm a condition nobody chose.
    /// Predictive and AI-assisted conditions are not offered either -- the container
    /// encoder rejects them.
    ///
    /// The envelope is the simulator's hand-rolled DL-DCCH framing. That was
    /// originally because `conditionalReconfiguration` is a Rel-16 IE and the
    /// vendored schema was Rel-15; #105 has upgraded the schema to Rel-19, so the IE
    /// now exists and the envelope is legacy rather than forced (issues #107, #105).
    /// Public because the in-process gNB<->UE harness drives it directly
    /// (`tests/src/conditional_handover_e2e.rs`, issue #165), the same reason
    /// `handle_radio_power_on` and `handle_uplink_rrc` are.
    pub async fn send_conditional_handover_configuration(&mut self, ue_id: i32) {
        if !self.task_base.config.conditional_handover {
            return;
        }
        let neighbours: Vec<_> = self
            .task_base
            .config
            .reselection
            .intra_freq_neighbours
            .iter()
            .filter(|n| !self.is_forbidden_neighbour(ue_id, u32::from(n.phys_cell_id)))
            .collect();
        // Not the binding guard -- `encode_cho_config` refuses an empty candidate list
        // and is what actually stops the send (pinned by
        // `the_cho_encoder_refuses_an_empty_candidate_list`). This early return exists
        // for the LOG: "no neighbour configured" is actionable and "the container failed
        // to encode" is not. A revert round proved it cannot be verified on its own,
        // which is why the codec fact is pinned instead of an assertion about this
        // branch.
        if neighbours.is_empty() {
            debug!(
                "Conditional handover is armed but no intra-frequency neighbour that UE[{}] \
                 may go to is configured, so it gets no candidates",
                ue_id
            );
            return;
        }
        // Once per UE, for the reason `scell_configured_ues` records: the UE
        // acknowledges each reconfiguration and the acknowledgement is what triggers
        // the next one.
        if !self.cho_configured_ues.insert(ue_id) {
            return;
        }

        let (Ok(a3_offset), Ok(hysteresis)) = (
            A3Offset::new(self.task_base.config.cho_a3_offset_db),
            Hysteresis::new(self.task_base.config.cho_hysteresis_db),
        ) else {
            warn!(
                "Not arming conditional handover for UE[{}]: a3Offset {} dB or \
                 hysteresis {} dB is outside what TS 38.331 §6.3.2 allows",
                ue_id,
                self.task_base.config.cho_a3_offset_db,
                self.task_base.config.cho_hysteresis_db
            );
            // Un-mark it: the configuration is wrong, not spent, so a corrected
            // config on a later UE is not skipped.
            self.cho_configured_ues.remove(&ue_id);
            return;
        };

        let candidate_cells: Vec<ChoCandidateCell> = neighbours
            .iter()
            .enumerate()
            .take(usize::from(MAX_CHO_CANDIDATES))
            .map(|(index, neighbour)| ChoCandidateCell {
                candidate_index: index as u8,
                condition: ChoCondition::EventA3(EventA3Condition {
                    a3_offset,
                    hysteresis,
                    // The UE executes as soon as the condition holds. A
                    // time-to-trigger would need a timer per candidate at the UE,
                    // which #114's runtime does not have.
                    time_to_trigger: TimeToTrigger::Ms0,
                    use_rsrp: true,
                }),
                target_cell: ChoTargetCellConfig {
                    phys_cell_id: neighbour.phys_cell_id,
                    ssb_frequency_arfcn: self.task_base.config.dl_arfcn,
                    ssb_subcarrier_spacing_khz: CHO_SSB_SCS_KHZ,
                    // Absent rather than derived: this gNB knows the neighbour's PCI
                    // and nothing else about it, and a fabricated NCI or PLMN would
                    // name a cell that may not exist.
                    nr_cell_identity: None,
                    plmn_identity: None,
                    rrc_reconfiguration: None,
                },
                // Ranked by configuration order, which is also SIB3's order.
                priority: index as u8,
            })
            .collect();
        if neighbours.len() > usize::from(MAX_CHO_CANDIDATES) {
            warn!(
                "Nominating only the first {} of {} configured neighbours as CHO \
                 candidates for UE[{}]",
                MAX_CHO_CANDIDATES,
                neighbours.len(),
                ue_id
            );
        }

        let config = ChoConfig {
            config_id: CHO_CONFIG_ID,
            candidate_cells,
            max_candidate_cells: None,
            // Not requested: the UE's runtime has no CHO-execution report to send, so
            // asking for one would await a message that never comes.
            report_cho_execution: false,
            predictive_ho_enabled: false,
            ai_model_id: None,
        };
        let container = match encode_cho_config(&config) {
            Ok(bytes) => bytes,
            Err(e) => {
                warn!("Not arming conditional handover for UE[{}]: {}", ue_id, e);
                self.cho_configured_ues.remove(&ue_id);
                return;
            }
        };

        let transaction_id = self
            .ue_manager
            .try_find_ue_mut(ue_id)
            .map(|ctx| ctx.transactions.allocate(RrcProcedure::Reconfiguration))
            .unwrap_or(0);
        let mut pdu = Vec::with_capacity(container.len() + 2);
        pdu.push(SIM_RECONFIGURATION_WITH_CHO);
        pdu.push(transaction_id);
        pdu.extend_from_slice(&container);

        info!(
            "Arming conditional handover at UE[{}]: {} candidate(s), a3Offset={} dB, \
             hysteresis={} dB, tid={}",
            ue_id,
            config.candidate_cells.len(),
            self.task_base.config.cho_a3_offset_db,
            self.task_base.config.cho_hysteresis_db,
            transaction_id
        );
        self.send_rrc_message(ue_id, RrcChannel::DlDcch, OctetString::from_slice(&pdu))
            .await;
    }

    /// Send the configured secondary cell to a UE, once (TS 38.331 §5.3.5.5.9).
    ///
    /// No-op unless `GnbConfig::scell_phys_cell_id` is set. The envelope is the
    /// simulator's hand-rolled DL-DCCH framing (issue #107); the container is a
    /// real UPER `CellGroupConfig`, because `sCellToAddModList` is a Rel-15 IE.
    async fn send_scell_configuration(&mut self, ue_id: i32) {
        let Some(phys_cell_id) = self.task_base.config.scell_phys_cell_id else {
            return;
        };
        if !self.scell_configured_ues.insert(ue_id) {
            return;
        }

        let config = ScellConfig::add_one(DEFAULT_SCELL_INDEX, phys_cell_id);
        let container = match encode_scell_config(&config) {
            Ok(bytes) => bytes,
            Err(e) => {
                warn!(
                    "Not sending SCell configuration to UE[{}]: {} (scell_phys_cell_id={})",
                    ue_id, e, phys_cell_id
                );
                self.scell_configured_ues.remove(&ue_id);
                return;
            }
        };

        let transaction_id = self.connection_manager.next_tid();
        let mut pdu = Vec::with_capacity(container.len() + 2);
        pdu.push(SIM_RECONFIGURATION_WITH_SCELL);
        pdu.push(transaction_id);
        pdu.extend_from_slice(&container);

        info!(
            "Sending SCell configuration to UE[{}]: sCellIndex={}, physCellId={}, tid={}",
            ue_id, DEFAULT_SCELL_INDEX, phys_cell_id, transaction_id
        );
        self.send_rrc_message(ue_id, RrcChannel::DlDcch, OctetString::from_slice(&pdu))
            .await;
    }

    fn next_pdu_id(&mut self) -> u32 {
        self.pdu_id_counter = self.pdu_id_counter.wrapping_add(1);
        if self.pdu_id_counter == 0 {
            self.pdu_id_counter = 1;
        }
        self.pdu_id_counter
    }

    /// Handles `RrcMessage::RadioPowerOn`: activates (unbars) the cell.
    ///
    /// Public because it is a real message-handler entry point also driven
    /// directly by the in-process strict-peer harness
    /// (`tests/src/rrc_handshake.rs`, Wave-6 C3).
    pub fn handle_radio_power_on(&mut self) {
        info!("Radio power on - cell is now active");
        self.connection_manager.set_barred(false);
    }

    /// Handles `RrcMessage::RadioPowerOff`: no AMF can serve the cell any more,
    /// so the radio goes off until the next `RadioPowerOn` (#336): new RRC
    /// connections are refused, and no MIB or SIB1 is broadcast
    /// ([`Self::on_system_information_period`]).
    ///
    /// Off the air rather than `cellBarred` in the MIB: a UE that reads a barred
    /// MIB "shall exclude the barred cell as a candidate for cell
    /// selection/reselection for 300 seconds" (TS 38.304 §5.3.1), so a cell back
    /// after a short AMF outage would be shunned for five minutes. A cell whose
    /// MIB cannot be acquired is one the UE "may" exclude, for "up to" 300 s.
    pub fn handle_radio_power_off(&mut self) {
        warn!("Radio power off - no AMF is ready; the cell is off the air");
        self.connection_manager.set_barred(true);
    }

    /// One system-information period: broadcast the MIB (and SIB1 when
    /// `with_sib1`) unless the radio is off -- before the first NG Setup and
    /// whenever no AMF is ready (#336).
    pub async fn on_system_information_period(&mut self, with_sib1: bool) {
        if self.connection_manager.is_barred() {
            debug!("Radio off (no AMF ready): no system information broadcast");
            return;
        }
        self.broadcast_system_information(with_sib1).await;
    }

    /// WRITE-REPLACE WARNING REQUEST (TS 38.413 §8.9.1.2). The answer lists this
    /// cell when the message is being broadcast in it.
    async fn handle_write_replace_warning(
        &mut self,
        amf_id: i32,
        request: &WriteReplaceWarningRequestData,
    ) {
        let cell = WarningCell::from_config(&self.task_base.config);
        let completed = if self.connection_manager.is_barred() {
            None
        } else {
            cell.served(request.area.as_ref(), cell.cell.clone())
                .filter(|_| self.warnings.start(request, tokio::time::Instant::now()))
        };
        let id = request.id;
        info!(
            "Warning message {:#06x}/{:#06x}: {}",
            id.message_identifier,
            id.serial_number,
            if completed.is_some() {
                "being broadcast"
            } else {
                "not broadcast in this cell"
            }
        );
        self.send_warning_answer(NgapMessage::WarningBroadcast {
            amf_id,
            id,
            completed,
        })
        .await;
    }

    /// PWS CANCEL REQUEST (TS 38.413 §8.9.2.2).
    async fn handle_cancel_warning(&mut self, amf_id: i32, request: &PwsCancelRequestData) {
        let here = WarningCell::from_config(&self.task_base.config);
        // A cell outside the area has nothing to stop.
        let cancelled = here.served(request.area.as_ref(), ()).and_then(|_| {
            let broadcasts = self.warnings.cancel(request)?;
            let cell = here.cell.clone();
            here.served(request.area.as_ref(), CancelledCell { cell, broadcasts })
        });
        let id = request.id;
        info!(
            "Cancel of {} {:#06x}/{:#06x}: {}",
            if request.cancel_all {
                "all warning messages, named"
            } else {
                "warning message"
            },
            id.message_identifier,
            id.serial_number,
            if cancelled.is_some() {
                "stopped"
            } else {
                "nothing to stop in this cell"
            }
        );
        self.send_warning_answer(NgapMessage::WarningCancelled {
            amf_id,
            id,
            cancelled,
        })
        .await;
    }

    async fn send_warning_answer(&self, answer: NgapMessage) {
        if let Err(e) = self.task_base.ngap_tx.send(answer).await {
            error!("Failed to send a warning answer to NGAP: {e}");
        }
    }

    /// Sends the warning SIBs due now, after the Short Message that tells UEs to
    /// read them (TS 38.331 §5.2.2.2.2, §6.5).
    async fn broadcast_due_warnings(&mut self) {
        let pdus = self.warnings.take_due(tokio::time::Instant::now());
        if pdus.is_empty() {
            return;
        }
        self.broadcast_rrc_message(
            RrcChannel::ShortMessage,
            OctetString::from_slice(&[ETWS_AND_CMAS_INDICATION]),
        )
        .await;
        for pdu in pdus {
            self.broadcast_rrc_message(RrcChannel::BcchDlSch, OctetString::from_slice(&pdu))
                .await;
        }
    }

    fn handle_signal_detected(&mut self, ue_id: i32) {
        debug!("Signal detected from UE[{}]", ue_id);
    }

    /// `RrcMessage::SignalLost`: the cell no longer hears `ue_id`. A UE with an RRC
    /// connection here gets `radio_link_loss_guard_secs` to come back (#915).
    ///
    /// RLS reports every UE that was in range. One without a context has nothing to
    /// release, and neither has one in RRC_INACTIVE: it may leave the cell, and its
    /// context has moved to the suspended store.
    async fn handle_signal_lost(&mut self, ue_id: i32, now: std::time::Instant) {
        let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) else {
            debug!("UE[{ue_id}] is out of range; it has no RRC connection here");
            self.forget_lost_ue(ue_id).await;
            return;
        };
        if ctx.radio_lost_since.is_some() {
            // Heard for a moment, but it did not use its connection: the time it has
            // still runs from the first loss.
            return;
        }
        ctx.radio_lost_since = Some(now);
        info!(
            "UE[{ue_id}]: radio link lost; its release is requested in {} s unless it returns",
            self.task_base.config.radio_link_loss_guard_secs
        );
    }

    /// `RrcMessage::MaxRetransmissions`: a bearer of `ue_id` does not deliver any more
    /// (#921). The UE has the time of a lost UE to re-establish its connection; then its
    /// release is requested. One without a connection has nothing to release.
    async fn handle_max_retransmissions(&mut self, ue_id: i32, now: std::time::Instant) {
        if self.ue_manager.try_find_ue(ue_id).is_some() {
            self.handle_signal_lost(ue_id, now).await;
        }
    }

    /// Tells RLS that lost UE `ue_id` is not awaited any more: heard again, it is a
    /// new UE.
    async fn forget_lost_ue(&self, ue_id: i32) {
        let msg = RlsMessage::ForgetLostUe { ue_id };
        if let Err(e) = self.task_base.rls_tx.send(msg).await {
            warn!("UE[{ue_id}]: could not tell RLS that it is not awaited: {e}");
        }
    }

    /// Ends `ue_id`'s radio link guard because of `reason`; `false` if none ran.
    fn cancel_radio_link_guard(&mut self, ue_id: i32, reason: &str) -> bool {
        let lost = self
            .ue_manager
            .try_find_ue_mut(ue_id)
            .and_then(|ctx| ctx.radio_lost_since.take());
        if let Some(since) = lost {
            info!(
                "UE[{ue_id}]: radio link guard cancelled after {:.1} s: {reason}",
                since.elapsed().as_secs_f64()
            );
        }
        lost.is_some()
    }

    /// Hands every UE whose guard has run out at `now` to the NGAP task, which
    /// requests its release (TS 23.502 §4.2.6 step 1). A re-establishment that waits
    /// for its Complete is given the time to end. Run from the RRC task's sweep.
    async fn expire_radio_link_guards(&mut self, now: std::time::Instant) {
        let guard = Duration::from_secs(self.task_base.config.radio_link_loss_guard_secs);
        let expired: Vec<i32> = self
            .ue_manager
            .iter_mut()
            .filter(|(_, ctx)| ctx.pending_reestablishment.is_none())
            .filter_map(|(id, ctx)| {
                ctx.radio_lost_since
                    .take_if(|since| now.saturating_duration_since(*since) >= guard)
                    .map(|_| *id)
            })
            .collect();
        for ue_id in expired {
            self.forget_lost_ue(ue_id).await;
            let msg = NgapMessage::RadioLinkFailure { ue_id };
            if let Err(e) = self.task_base.ngap_tx.send(msg).await {
                error!("UE[{ue_id}]: could not ask NGAP for the release: {e}");
            }
        }
    }

    /// Whether NGAP may have an N2 connection for `ue_id`.
    fn has_connection(&self, ue_id: i32) -> bool {
        self.ue_manager
            .try_find_ue(ue_id)
            .is_some_and(RrcUeContext::was_connected)
            || self.ue_manager.is_suspended(ue_id)
    }

    /// Sends RRCSetup to `ue_id` for the UL-CCCH message `data`: an RRCSetupRequest, or a
    /// request that falls back to it (TS 38.331 §5.3.3.1).
    ///
    /// The network does not always see how a connection ends: a UE goes to RRC_IDLE by
    /// itself after a radio link failure without AS security (§5.3.7.1) or when it
    /// misses the RRCSetup. So a UE may have a context here (#916). When it has an N2
    /// connection too, the UE gets a new id, because the old id stands for that
    /// connection until the AMF has released it.
    async fn start_rrc_setup(
        &mut self,
        ue_id: i32,
        initial_id: i64,
        is_stmsi: bool,
        establishment_cause: i64,
        redcap: bool,
        data: &OctetString,
    ) {
        if !self.connection_manager.is_barred() {
            if self.has_connection(ue_id) {
                info!("UE[{ue_id}] starts a new RRC connection; the old one is released");
                self.end_lost_connection(ue_id).await;
                self.ask_for_a_new_id(ue_id, redcap, data).await;
                return;
            }
            if self.ue_manager.delete_ue(ue_id).is_some() {
                info!("UE[{ue_id}] asks again before its RRCSetupComplete; sending RRCSetup again");
                self.forget_connection(ue_id);
            }
        }
        if let Some(result) = self.connection_manager.process_rrc_setup_request(
            &mut self.ue_manager,
            ue_id,
            initial_id,
            is_stmsi,
            establishment_cause,
        ) {
            if let Some(ctx) = self.ue_manager.try_find_ue_mut(result.ue_id) {
                ctx.redcap_indicated = Some(redcap);
            }
            self.release_ue_drbs(result.ue_id).await;
            self.send_rrc_message(result.ue_id, result.channel, result.rrc_setup_pdu)
                .await;
        }
    }

    /// Has RLS deliver the UL-CCCH message `data` of `ue_id` again under a new id.
    async fn ask_for_a_new_id(&self, ue_id: i32, redcap: bool, data: &OctetString) {
        let msg = RlsMessage::UeStartsAnew {
            ue_id,
            rrc_channel: if redcap {
                RrcChannel::UlCcchRedCap
            } else {
                RrcChannel::UlCcch
            },
            pdu: data.clone(),
        };
        if let Err(e) = self.task_base.rls_tx.send(msg).await {
            error!("UE[{ue_id}]: could not ask RLS for a new id: {e}");
        }
    }

    /// Ends the connection of `ue_id`, which the UE has left without a release: RRC and RLS
    /// forget it, and NGAP asks the AMF for the release (TS 23.502 §4.2.6 step 1).
    async fn end_lost_connection(&mut self, ue_id: i32) {
        let held = self.ran_paging.take(ue_id);
        self.report_undelivered(ue_id, held, UeReleaseRequestCause::RadioLinkFailure)
            .await;
        self.drop_key_changes(ue_id).await;
        self.forget_connection(ue_id);
        self.ue_manager.delete_ue(ue_id);
        self.ue_manager.discard_suspended_for_ue(ue_id);
        self.release_ue_drbs(ue_id).await;
        let msg = NgapMessage::RadioLinkFailure { ue_id };
        if let Err(e) = self.task_base.ngap_tx.send(msg).await {
            error!("UE[{ue_id}]: could not ask NGAP for the release: {e}");
        }
    }

    /// Gives up every UE in RRC_INACTIVE whose periodic RNA update is overdue at `now`:
    /// NGAP asks the AMF for the release (TS 23.501 §5.3.3.2.5). Run from the RRC task's
    /// sweep.
    async fn expire_suspended(&mut self, now: std::time::Instant) {
        for ue_id in self.ue_manager.take_expired_suspended(now) {
            info!("UE[{ue_id}] in RRC_INACTIVE has missed its RNA update");
            self.end_lost_connection(ue_id).await;
        }
    }

    /// Ends every connection whose RRCSetupComplete or RRCResumeComplete has not come
    /// within [`SETUP_COMPLETE_GUARD`] at `now` (#916). Run from the RRC task's sweep.
    async fn expire_setups(&mut self, now: std::time::Instant) {
        let expired: Vec<i32> = self
            .ue_manager
            .iter()
            .filter(|(_, ctx)| {
                ctx.setup_sent_at
                    .is_some_and(|at| now.saturating_duration_since(at) >= SETUP_COMPLETE_GUARD)
            })
            .map(|(id, _)| *id)
            .collect();
        for ue_id in expired {
            info!("UE[{ue_id}] has not completed its RRC setup or resume in time");
            if self.has_connection(ue_id) {
                self.end_lost_connection(ue_id).await;
            } else {
                self.forget_connection(ue_id);
                self.ue_manager.delete_ue(ue_id);
            }
        }
    }

    /// Have RLS report and address the UE that it knows as `from` as `to`. Until it does, an
    /// uplink message with `from` is one of `to` ([`Self::rebinding`]).
    async fn rebind_ue(&mut self, from: i32, to: i32) -> bool {
        let message = RlsMessage::RebindUe { from, to };
        if let Err(e) = self.task_base.rls_tx.send(message).await {
            error!("Failed to rebind UE[{from}] as UE[{to}]: {e}");
            return false;
        }
        if from != to {
            self.rebinding.insert(from, to);
        }
        true
    }

    /// Handles `RrcMessage::UplinkRrc`: dispatches an uplink RRC PDU by
    /// logical channel (UL-CCCH / UL-DCCH).
    ///
    /// Public because it is a real message-handler entry point also driven
    /// directly by the in-process strict-peer harness
    /// (`tests/src/rrc_handshake.rs`, Wave-6 C3).
    pub async fn handle_uplink_rrc(&mut self, ue_id: i32, channel: RrcChannel, data: OctetString) {
        self.handle_uplink_rrc_with_c_rnti(ue_id, channel, data, None)
            .await;
    }

    /// [`Self::handle_uplink_rrc`] for a PDU that carried the UE's C-RNTI on RLS
    /// (#355 review): it is what binds a handover arrival to its admission
    /// (`bind_handover_arrival`).
    pub async fn handle_uplink_rrc_with_c_rnti(
        &mut self,
        ue_id: i32,
        channel: RrcChannel,
        data: OctetString,
        c_rnti: Option<u16>,
    ) {
        let ue_id = self.rebinding.get(&ue_id).copied().unwrap_or(ue_id);
        debug!(
            "Uplink RRC: ue_id={}, channel={:?}, len={}",
            ue_id,
            channel,
            data.len()
        );

        match channel {
            _ if channel.is_ul_ccch() => {
                self.handle_ul_ccch_message(ue_id, &data, channel.is_redcap())
                    .await;
            }
            RrcChannel::UlDcch => {
                // So does a change of key (#994)
                if let Some(plain) = self.complete_key_change(ue_id, data.data()).await {
                    self.release_held_downlink(ue_id).await;
                    self.handle_ul_dcch_plain(ue_id, &plain).await;
                    return;
                }
                // A re-establishment of this very context waits for its Complete
                // (#414): a PDU that verifies as one under the re-derived keys
                // completes it; anything else is the context's own traffic under
                // its current keys.
                if let Some(plain) = self.complete_reestablishment(ue_id, data.data()).await {
                    self.pending_reestablishment_binds
                        .retain(|_, (context, _)| *context != ue_id);
                    self.resume_radio_bearers(ue_id).await;
                    self.release_held_downlink(ue_id).await;
                    self.handle_ul_dcch_plain(ue_id, &plain).await;
                    return;
                }
                if let Some(bound) = self.bind_reestablishment(ue_id, data.data()).await {
                    if let Some((context, plain)) = bound {
                        self.handle_ul_dcch_plain(context, &plain).await;
                    }
                    return;
                }
                let (ue_id, verified) =
                    self.bind_handover_arrival(ue_id, c_rnti, data.data()).await;
                match verified {
                    // A secured arrival was unprotected while binding (#325)
                    Some(plain) => self.handle_ul_dcch_plain(ue_id, &plain).await,
                    None => self.handle_ul_dcch_message(ue_id, &data).await,
                }
            }
            RrcChannel::UlDcchSrb2 => self.handle_ul_srb2_message(ue_id, &data).await,
            _ => warn!("Unexpected uplink channel: {:?}", channel),
        }
    }

    /// `redcap`: the message came on the channel of a RedCap UE.
    async fn handle_ul_ccch_message(&mut self, ue_id: i32, data: &OctetString, redcap: bool) {
        if data.len() < 2 {
            warn!("UL-CCCH message too short: {} bytes", data.len());
            return;
        }

        let bytes = data.data();

        // RRCReestablishmentRequest is tried FIRST, and the order is load-bearing
        // for the legacy fallback below rather than for the ASN.1 decoders (which
        // discriminate on the UL-CCCH c1 index and so reject each other's PDUs).
        if let Ok(request) = decode_rrc_reestablishment_request(bytes) {
            self.handle_rrc_reestablishment_request(ue_id, &request, data, redcap)
                .await;
            return;
        }

        // A real UPER RRCResumeRequest / RRCResumeRequest1, recognised HERE rather
        // than in the byte-fallback ladder below (TS 38.331 §5.3.13.3, issue #201).
        //
        // This is a second, independent reason RRC_INACTIVE could not be resumed,
        // and it survives even once the UE has a `resumeMAC-I` to present. The
        // ladder routes on `bytes[0] & 0x3F` and reaches
        // `handle_rrc_resume_request` only for `0x28` — but a conformant
        // `RRCResumeRequest1` is `UL-CCCH1` c1 index 0, so its leading byte is
        // `0x00`, which falls in the ladder's own `0x00..=0x1F` **RRCSetupRequest**
        // arm. A resume therefore answered with an `RRCSetup` built on a fabricated
        // context: the I-RNTI was never looked up, the `resumeMAC-I` was never
        // verified, and the UE's NGAP context was replaced instead of reused. (The
        // short form encodes to `0x20`, which the ladder silently dropped as an
        // unknown type; `0x28` was the pre-#151 bespoke framing that no longer
        // exists.)
        //
        // Safe to try before `decode_rrc_setup_request` because the four UL-CCCH
        // decoders are mutually exclusive on the c1 index — each rejects the other
        // three's PDUs — so this cannot capture a setup or a re-establishment. The
        // message-level decode of both forms, and the choice between them, stays in
        // `handle_rrc_resume_request`, which already tries the full identity first.
        if decode_rrc_resume_request1(bytes).is_ok() || decode_rrc_resume_request(bytes).is_ok() {
            self.handle_rrc_resume_request(ue_id, data, redcap).await;
            return;
        }

        // Try ASN.1 UPER decoding first (proper 3GPP encoding)
        if let Ok(setup_req) = decode_rrc_setup_request(bytes) {
            let (initial_id, is_stmsi) = match setup_req.ue_identity {
                UeIdentity::Ng5gSTmsiPart1(v) => (v as i64, true),
                UeIdentity::RandomValue(v) => (v as i64, false),
            };
            let establishment_cause = match setup_req.establishment_cause {
                AsnEstablishmentCause::Emergency => 0,
                AsnEstablishmentCause::HighPriorityAccess => 1,
                AsnEstablishmentCause::MtAccess => 2,
                AsnEstablishmentCause::MoSignalling => 3,
                AsnEstablishmentCause::MoData => 4,
                AsnEstablishmentCause::MoVoiceCall => 5,
                AsnEstablishmentCause::MoVideoCall => 6,
                AsnEstablishmentCause::MoSms => 7,
                AsnEstablishmentCause::MpsPriorityAccess => 8,
                AsnEstablishmentCause::McsPriorityAccess => 9,
            };

            debug!(
                "Decoded ASN.1 RRCSetupRequest: initial_id={:x}, is_stmsi={}, cause={}",
                initial_id, is_stmsi, establishment_cause
            );

            self.start_rrc_setup(
                ue_id,
                initial_id,
                is_stmsi,
                establishment_cause,
                redcap,
                data,
            )
            .await;
            return;
        }

        // Fallback: simplified byte-level parsing for backwards compatibility
        let msg_type = bytes[0] & 0x3F;

        match msg_type {
            // RRC Setup Request (simplified encoding)
            0x00..=0x1F => {
                if data.len() < 6 {
                    warn!("RRC Setup Request too short: {} bytes", data.len());
                    return;
                }
                let initial_id = i64::from_be_bytes([
                    0,
                    0,
                    0,
                    bytes.get(1).copied().unwrap_or(0),
                    bytes.get(2).copied().unwrap_or(0),
                    bytes.get(3).copied().unwrap_or(0),
                    bytes.get(4).copied().unwrap_or(0),
                    bytes.get(5).copied().unwrap_or(0),
                ]) & 0x7FFFFFFFFF;

                let is_stmsi = (bytes[0] & 0x80) != 0;
                let establishment_cause = bytes.get(6).copied().unwrap_or(3) as i64;

                self.start_rrc_setup(
                    ue_id,
                    initial_id,
                    is_stmsi,
                    establishment_cause,
                    redcap,
                    data,
                )
                .await;
            }
            // No legacy arm for an RRCReestablishmentRequest. There was one, on
            // 0x24, and nothing ever reached it: the UE's bespoke framing put
            // 0x05 in the first byte, which falls in the 0x00..=0x1F RRCSetupRequest
            // range above — and worse, that bespoke PDU *decodes* as a UPER
            // RRCSetupRequest, so a re-establishment was answered with an
            // RRCSetup built on a fabricated context. Both ends now use the real
            // UPER encoding, handled before this fallback ladder.
            // No legacy arm for an RRCResumeRequest either. There was one, on 0x28,
            // and nothing ever reached it: 0x28 was the pre-#151 bespoke framing,
            // and a REAL RRCResumeRequest1 leads with 0x00 (UL-CCCH1 c1 index 0) —
            // so it fell into the RRCSetupRequest range above and a resume was
            // answered with an RRCSetup on a fabricated context, the exact
            // mirror of the re-establishment defect noted just above (issue #201).
            // Both real forms are now decoded before this fallback ladder.
            _ => {
                debug!("Unknown UL-CCCH message type: 0x{:02x}", msg_type);
            }
        }
    }

    async fn handle_ul_dcch_message(&mut self, ue_id: i32, data: &OctetString) {
        if data.is_empty() {
            warn!("Empty UL-DCCH message");
            return;
        }

        // PDCP-unprotect BEFORE any dispatch (TS 38.323 §5.8/§5.9, issue #31). It
        // has to be before: every dispatcher below reads the PDU's leading bytes,
        // and a ciphered PDU has no meaningful leading nibble. A PDU that fails
        // integrity is DISCARDED here and never reaches a handler (TS 33.501 §6.5).
        let Some(data) = self.unprotect_ul_dcch(ue_id, data) else {
            return;
        };
        self.handle_ul_dcch_plain(ue_id, &data).await;
    }

    /// Handles an UL-DCCH PDU on SRB2 (#937). It holds a NAS message: every other message
    /// that this gNB reads comes on SRB1 (TS 38.331 §6.2.2).
    async fn handle_ul_srb2_message(&mut self, ue_id: i32, data: &OctetString) {
        let Some(plain) = self.unprotect_ul_srb2(ue_id, data) else {
            return;
        };
        if matches!(
            dispatch_ul_dcch(plain.data()),
            Ok(UlDcchMessage::UlInformationTransfer(_))
        ) {
            self.handle_ul_dcch_plain(ue_id, &plain).await;
        } else {
            warn!("UE[{ue_id}]: a message on SRB2 that does not belong there; discarded");
        }
    }

    /// Resumes SRB2 and the DRBs of a UE that has re-established, with the first
    /// RRCReconfiguration after it (TS 38.331 §5.3.7.1, #937). It goes before everything
    /// that was held: the UE keeps SRB2 suspended until it has it.
    async fn resume_radio_bearers(&mut self, ue_id: i32) {
        let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) else {
            return;
        };
        if ctx.srb2.is_none() {
            return;
        }
        let transaction_id = ctx.transactions.allocate(RrcProcedure::Reconfiguration);
        match encode_bearers_after_reestablishment(transaction_id, &ctx.drb_mirror.drb_ids()) {
            Ok(pdu) => {
                let pdu = OctetString::from_slice(&pdu);
                self.send_rrc_now(ue_id, ue_id, RrcChannel::DlDcch, pdu)
                    .await;
            }
            Err(e) => error!("UE[{ue_id}]: its radio bearers are not resumed: {e}"),
        }
    }

    /// `pdu` with SRB2 in it when it gives the UE its first DRB (TS 38.331 §5.3.1.1,
    /// #937): "configured with SRB2 and at least one DRB in the same message". NGAP
    /// builds the message, but only this task knows what the UE has.
    fn with_srb2(&mut self, ue_id: i32, pdu: OctetString) -> OctetString {
        let Some(ctx) = self
            .ue_manager
            .try_find_ue_mut(ue_id)
            .filter(|ctx| ctx.srb2.is_none())
        else {
            return pdu;
        };
        match add_srb2(pdu.data()) {
            Ok(Some(with)) => {
                info!("UE[{ue_id}]: SRB2 is set up with the first DRB");
                ctx.srb2 = Some(Default::default());
                OctetString::from_slice(&with)
            }
            Ok(None) => pdu,
            Err(e) => {
                warn!("UE[{ue_id}]: no SRB2 with this RRCReconfiguration: {e}");
                pdu
            }
        }
    }

    /// Dispatches an UL-DCCH PDU that is already PDCP-unprotected.
    async fn handle_ul_dcch_plain(&mut self, ue_id: i32, data: &OctetString) {
        if data.is_empty() {
            // A discarded PDU (an arrival that failed integrity, #325)
            return;
        }
        let bytes = data.data();

        // ASN.1-first UL-DCCH dispatch (TS 38.331 §6.2.2, Wave-6 C3): a
        // conformant UE encodes RRCSetupComplete as a real UPER
        // UL-DCCH-Message (c1 CHOICE index 2 → leading byte 0x10..=0x17,
        // low nibble 0x0 for tid 0), which matches NO arm of the legacy
        // nibble dispatcher below and was previously dropped — losing the
        // registration NAS. This narrow RrcSetupComplete-only decode is
        // collision-free against the matched-sim UE's bespoke framing, so it
        // is always on. The BROAD typed dispatch (all c1 variants) is gated
        // separately below.
        if let Ok(complete) = decode_rrc_setup_complete(bytes) {
            self.handle_rrc_setup_complete_asn1(ue_id, complete).await;
            return;
        }

        // Wave-6 C5: full typed UL-DCCH-Message dispatch (TS 38.331 §6.2.1). The
        // UE is now a conformant typed peer -- every message it sends is a real
        // UL-DCCH-Message, and the bespoke framing whose leading bytes collided
        // with real UPER is gone (issue #151), so this is no longer gated.
        if C5_TYPED_DCCH_DISPATCH && self.try_dispatch_typed_ul_dcch(ue_id, bytes).await {
            return;
        }

        // What is left is NOT a decodable UL-DCCH-Message. Two payloads reach
        // here, and neither is nibble-routed any more:
        //
        //   * the UE's hand-built RRCSetupComplete fallback, emitted only when its
        //     own UPER encode fails (`[0x04, 0x00, 0x01, NAS…]`), and
        //   * a bare NAS PDU from a UE that skipped the establishment handshake,
        //     which is refused unless `accept_raw_nas_on_dcch` is set.
        //
        // The 0x05 / 0x08 / 0x09 / 0x06 nibble arms that used to sit here are
        // gone: each was written for a bespoke framing the UE no longer emits, and
        // each ALSO matched a conformant message that belongs elsewhere -- 0x08 is
        // the nibble of a real SecurityModeComplete at tid 0, which this arm would
        // have handed to the UL-information-transfer slicer.
        match bytes[0] {
            0x04 if bytes.len() > 3 => self.handle_rrc_setup_complete(ue_id, data).await,
            _ => {
                // A raw NAS PDU on UL-DCCH, from a UE that never sent an
                // RRCSetupComplete. EPD 0x7E is 5GMM, 0x2E is 5GSM.
                //
                // GATED, AND STRICT BY DEFAULT (issue #30, criterion 6). TS 38.331
                // §5.3.3 carries the initial NAS inside RRCSetupComplete, so a UE
                // that skips the establishment handshake must fail to attach
                // rather than be helped along. This leniency existed because this
                // gNB's own UE used to smuggle the initial NAS as raw DCCH; #30
                // wired the conformant library RrcTask into the UE binary, so the
                // matched pair no longer needs it and all it can do now is hide a
                // non-conformant peer -- which is the opposite of what a
                // conformance simulator is for.
                let is_nas_pdu = bytes.len() >= 3 && (bytes[0] == 0x7E || bytes[0] == 0x2E);
                if is_nas_pdu && !self.task_base.config.accept_raw_nas_on_dcch {
                    warn!(
                        "Discarding raw NAS PDU on UL-DCCH from UE[{}] (epd=0x{:02x}): \
                         TS 38.331 §5.3.3 requires the initial NAS inside \
                         RRCSetupComplete. Set accept_raw_nas_on_dcch to interop \
                         with a UE that sends bare NAS on DCCH.",
                        ue_id, bytes[0]
                    );
                    return;
                }
                if is_nas_pdu {
                    // Check if UE context already exists (meaning Initial UE Message was already sent)
                    if let Some(ctx) = self.ue_manager.try_find_ue(ue_id) {
                        if ctx.is_connected() {
                            // UE is already connected, send as Uplink NAS Transport
                            info!("Received raw NAS PDU on UL-DCCH from connected UE, sending as Uplink NAS (ue_id={}, epd=0x{:02x})", ue_id, bytes[0]);
                            self.send_uplink_nas_delivery(ue_id, data.clone()).await;
                            return;
                        }
                    }

                    // First message - send as Initial UE Message
                    info!("Received raw NAS PDU on UL-DCCH, forwarding to NGAP as Initial UE (ue_id={})", ue_id);
                    // Create or get UE context
                    if self.ue_manager.try_find_ue(ue_id).is_none() {
                        // Auto-create UE context for this UE
                        let ctx = self.ue_manager.create_ue(ue_id);
                        ctx.on_setup_complete(); // Mark as connected
                    }
                    // Forward as Initial NAS (bespoke UL-DCCH fallback: no
                    // s-NSSAI-List is carried on this path).
                    self.send_initial_nas_delivery(ue_id, data.clone(), 3, None, Vec::new())
                        .await; // cause=3 (mo-Data)
                } else {
                    debug!(
                        "Unhandled UL-DCCH payload from UE[{}] (leading byte {:#04x}): \
                         not a decodable UL-DCCH-Message and not a bare NAS PDU",
                        ue_id, bytes[0]
                    );
                }
            }
        }
    }

    /// Wave-6 C5: fully-typed UL-DCCH-Message dispatch (TS 38.331 §6.2.1).
    ///
    /// Decodes the UL-DCCH-Message once (nextgsim-rrc `dispatch_ul_dcch`) and
    /// routes each concrete c1 message type by its typed fields — no
    /// `bytes[0] & 0x0F` nibble matching, no `bytes[N..]` NAS slicing. Returns
    /// `true` if the message was recognised and handled, `false` otherwise (so
    /// the caller can fall through to the legacy path). Enabled on the wire
    /// only behind `C5_TYPED_DCCH_DISPATCH`; unit tests call it directly.
    async fn try_dispatch_typed_ul_dcch(&mut self, ue_id: i32, bytes: &[u8]) -> bool {
        match dispatch_ul_dcch(bytes) {
            Ok(UlDcchMessage::RrcSetupComplete(complete)) => {
                self.handle_rrc_setup_complete_asn1(ue_id, complete).await;
                true
            }
            Ok(UlDcchMessage::SecurityModeComplete(complete)) => {
                self.handle_security_mode_complete(ue_id, complete.rrc_transaction_id)
                    .await;
                true
            }
            Ok(UlDcchMessage::RrcReconfigurationComplete(complete)) => {
                self.handle_rrc_reconfiguration_complete_asn1(ue_id, complete.rrc_transaction_id)
                    .await;
                true
            }
            Ok(UlDcchMessage::UlInformationTransfer(transfer)) => {
                if let Some(nas) = transfer.dedicated_nas_message {
                    info!(
                        "UL InformationTransfer (ASN.1) from UE[{}]: forwarding {} NAS bytes",
                        ue_id,
                        nas.len()
                    );
                    self.send_uplink_nas_delivery(ue_id, OctetString::from_slice(&nas))
                        .await;
                }
                true
            }
            Ok(UlDcchMessage::UeCapabilityInformation(info)) => {
                self.process_ue_capability_information(ue_id, info).await;
                true
            }
            Ok(UlDcchMessage::RrcReestablishmentComplete(complete)) => {
                self.handle_rrc_reestablishment_complete(ue_id, complete.rrc_transaction_id)
                    .await;
                true
            }
            Ok(UlDcchMessage::RrcResumeComplete(complete)) => {
                self.handle_rrc_resume_complete(ue_id, &complete).await;
                true
            }
            Ok(UlDcchMessage::MeasurementReport(data)) => {
                self.handle_measurement_report(ue_id, &data).await;
                true
            }
            Ok(UlDcchMessage::SecurityModeFailure { rrc_transaction_id }) => {
                self.handle_security_mode_failure(ue_id, rrc_transaction_id)
                    .await;
                true
            }
            Ok(UlDcchMessage::SidelinkUeInformation(request)) => {
                self.handle_sidelink_ue_information(ue_id, &request).await;
                true
            }
            Ok(UlDcchMessage::CounterCheckResponse(response)) => {
                self.handle_counter_check_response(ue_id, response).await;
                true
            }
            Ok(UlDcchMessage::Unsupported) => false,
            Err(e) => {
                debug!("UL-DCCH typed decode failed for UE[{}]: {}", ue_id, e);
                false
            }
        }
    }

    /// Answers a UE's `SidelinkUEInformation` with a dedicated sidelink configuration
    /// (TS 38.331 §5.8.3, §5.3.5.3; issue #141).
    ///
    /// Before this, no `SidelinkUEInformation` was ever produced or consumed anywhere in
    /// the tree, and `RRCReconfiguration` had no `sl-ConfigDedicatedNR` field to answer
    /// one with — so a UE using PC5 did so with no network grant and the gNB never knew.
    /// This is the network half of that exchange.
    ///
    /// The answer is a real `RRCReconfiguration` carrying an `sl-ConfigDedicatedNR-r16`
    /// `setup`, sent on the same DL-DCCH path every other reconfiguration uses — so it
    /// picks up SRB PDCP protection and transaction-identifier allocation without a
    /// second copy of either.
    ///
    /// A request this cell cannot honour is logged and **not** answered. Not answered
    /// rather than answered with an empty grant: TS 38.331 §5.3.5.3 has the UE apply an
    /// `sl-ConfigDedicatedNR` it receives, so sending one the cell cannot back would tell
    /// the UE it may transmit sidelink the network has not allocated. §5.8.3 places no
    /// obligation on the network to answer at all.
    async fn handle_sidelink_ue_information(
        &mut self,
        ue_id: i32,
        request: &SidelinkUeInformationParams,
    ) {
        info!(
            "SidelinkUEInformation from UE[{}]: {} receive carrier(s) {:?}, {} transmit \
             destination(s)",
            ue_id,
            request.rx_interested_freqs.len(),
            request.rx_interested_freqs,
            request.tx_resource_requests.len()
        );

        // An unknown UE is reported and not acted on, for the same reason
        // `handle_measurement_report` does it: granting resources to a context this gNB
        // does not hold would allocate against nothing.
        if self.ue_manager.try_find_ue(ue_id).is_none() {
            debug!("Ignoring SidelinkUEInformation for unknown UE[{}]", ue_id);
            return;
        }

        // **The L2 UE-to-Network relay branch** (issue #190). A UE that declared
        // `ue-Type-r17` is asking for relay resources, not just PC5 ones, and the grant it
        // gets differs in three ways: a Mode-1 SL-RNTI, a relay RLC channel, and — for a
        // relay — the per-remote-UE SRAP bearer mapping of TS 38.300 §16.12.2.1.
        //
        // This is the **production caller** of `sl_config_for_relay` and
        // `relay_configs_for_remote_ue`: the trigger is the UE's own declared role on the
        // wire, so nothing here needs a network-side configuration flag naming which UE is
        // a relay.
        let (sl_config, sl_l2_relay_ue_config, sl_l2_remote_ue_config) = match request.ue_type {
            None => {
                // A plain PC5 UE: Mode 2, exactly as issue #141 granted.
                match sl_config_for_request(request) {
                    Ok(config) => (config, None, None),
                    Err(refusal) => {
                        log_refusal(ue_id, &refusal);
                        return;
                    }
                }
            }
            Some(ue_type) => {
                // The SL-RNTI this gNB schedules the relay's sidelink with. Derived from
                // the UE id rather than allocated from a pool: this simulator has one RNTI
                // space per UE already, and inventing a second allocator would let the two
                // disagree about which UE a grant is for.
                let sl_rnti = sl_rnti_for_ue(ue_id);
                let sl_config = match sl_config_for_relay(request, sl_rnti) {
                    Ok(config) => config,
                    Err(refusal) => {
                        log_refusal(ue_id, &refusal);
                        return;
                    }
                };

                // The remote UE this relay is serving is the destination it asked for
                // transmission resources to: TS 38.331 §5.8.3.3's `sl-TxResourceReqList`
                // names the peers, and for a relay UE the peer IS the remote UE.
                //
                // A declared relay with no destination has nobody to relay for, and a
                // relay whose local-ID space is exhausted must not be given a colliding ID
                // — §16.12.2.1 makes collision avoidance the gNB's job, and two remote UEs
                // sharing an ID are indistinguishable in the SRAP header. Both cases still
                // get the Mode-1 grant they asked for, with no mapping.
                let assignment = request
                    .tx_resource_requests
                    .first()
                    .copied()
                    .and_then(|remote| {
                        let allocator = self.relay_local_ue_ids.entry(ue_id).or_default();
                        match allocator.assign(remote.destination_l2_id) {
                            Some(local_id) => Some((remote.destination_l2_id, local_id)),
                            None => {
                                warn!(
                                    "UE[{ue_id}] has no free local Remote UE ID for remote UE \
                                     {:#08x}; granting no SRAP mapping",
                                    remote.destination_l2_id
                                );
                                None
                            }
                        }
                    });

                match assignment {
                    Some((remote_l2_id, local_remote_ue_id)) => {
                        let (relay_config, remote_config) = relay_configs_for_remote_ue(
                            remote_l2_id,
                            local_remote_ue_id,
                            // The end-to-end bearer being relayed: the default SRAP bearer
                            // of TS 38.331 §9.2.5 (SRB1), because that is what the spec
                            // names as the default and this gNB configures no other
                            // end-to-end bearer for a remote UE.
                            DEFAULT_SRAP_BEARER,
                            sl_rnti,
                        );
                        info!(
                            "UE[{ue_id}] declared {ue_type:?}: assigned local Remote UE ID \
                             {local_remote_ue_id} for remote UE {remote_l2_id:#08x}"
                        );
                        // A relay is told the mapping to apply; a remote UE is told the
                        // local ID to write. Which of the two IEs goes out is decided by
                        // the role the UE declared, because sending both would tell one UE
                        // it was simultaneously a relay and a remote UE.
                        match ue_type {
                            SlUeType::RelayUe => (sl_config, Some(relay_config), None),
                            SlUeType::RemoteUe => (sl_config, None, Some(remote_config)),
                        }
                    }
                    None => (sl_config, None, None),
                }
            }
        };

        // A sidelink-only reconfiguration: no bearers, no cell group, no measurement
        // configuration. Every other field stays absent, because §5.3.5.3 has the UE act
        // only on IEs that are present — so this changes the UE's sidelink grant and
        // nothing else.
        let rrc_transaction_id = self
            .ue_manager
            .try_find_ue_mut(ue_id)
            .map(|ctx| ctx.transactions.allocate(RrcProcedure::Reconfiguration))
            .unwrap_or(0);
        let params = RrcReconfigurationParams {
            rrc_transaction_id,
            radio_bearer_config: None,
            secondary_cell_group: None,
            master_cell_group: None,
            full_config: false,
            master_key_update: None,
            meas_config: None,
            ntn_config: None,
            sl_config: Some(sl_config),
            sl_l2_relay_ue_config,
            sl_l2_remote_ue_config,
            dedicated_nas_message_list: Vec::new(),
        };

        match encode_rrc_reconfiguration(&params) {
            Ok(pdu) => {
                self.send_rrc_message(ue_id, RrcChannel::DlDcch, OctetString::from_slice(&pdu))
                    .await;
                info!(
                    "Granted UE[{}] a dedicated sidelink configuration (t400={}ms, tid={})",
                    ue_id, SL_T400_MS, rrc_transaction_id
                );
            }
            Err(e) => {
                // The grant this gNB chose is not encodable. Logged rather than
                // panicking, and the UE simply gets no grant -- which is the same
                // outcome as a refusal, and better than taking the RRC task down.
                warn!(
                    "Could not encode the sidelink grant for UE[{}]: {}",
                    ue_id, e
                );
            }
        }
    }

    /// Handles a typed SecurityModeComplete (TS 38.331 §5.3.4).
    ///
    /// Verifies the echoed tid against the UE's outstanding SecurityMode
    /// transaction on the RRC context. NOTE: AS security is established on the
    /// gNB NGAP task's UE context (the SMC tid is allocated there), so the RRC
    /// context typically reports `NoOutstanding` and this handler confirms
    /// framing/plumbing only. Full cross-task AS-security completion (notifying
    /// the NGAP/AMF side and enforcing PDCP) is the paired UE-AS-security item
    /// (residue I5) and is NOT claimed here.
    ///
    /// With `as_security_enabled`, a Complete whose MAC-I did not verify, while
    /// a protected command is outstanding, is a failed AS security activation
    /// (#704): see [`Self::fail_as_security_activation`]. One with no command
    /// outstanding (a replay, or a second answer) is discarded and fails nothing.
    async fn handle_security_mode_complete(&mut self, ue_id: i32, echoed_tid: u8) {
        if let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) {
            match ctx
                .transactions
                .verify(RrcProcedure::SecurityMode, echoed_tid)
            {
                TidVerification::Mismatch { expected } => {
                    warn!(
                        "Discarding SecurityModeComplete from UE[{}]: echoed tid {} != \
                         outstanding {} (TS 38.331 §5.3.4)",
                        ue_id, echoed_tid, expected
                    );
                    return;
                }
                TidVerification::Match | TidVerification::NoOutstanding => {}
            }
        }
        // TS 38.331 §5.3.4.3: the UE has confirmed it can verify the command, so
        // AS security is ACTIVE. From here the gNB protects DL-DCCH and verifies
        // UL-DCCH (issue #31). Before this the log claimed activation "at RRC
        // framing level" and nothing was protected in either direction.
        if self.task_base.config.as_security_enabled {
            if let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) {
                // Only a Complete whose MAC-I verified activates (§5.3.4.3, #285):
                // an unprotected one proves nothing about the keys.
                if !std::mem::take(&mut ctx.smc_complete_verified) {
                    if ctx.smc_sent_at.is_some() && !ctx.as_security_active() {
                        // The answer to the outstanding command, and it does not
                        // verify: the activation failed (#704). Left alone, the
                        // context would wait for a Complete that is not coming.
                        self.fail_as_security_activation(
                            ue_id,
                            "its SecurityModeComplete carries no valid MAC-I \
                             (TS 38.331 §5.3.4.3)",
                        )
                        .await;
                    } else {
                        warn!(
                            "Discarding SecurityModeComplete from UE[{ue_id}]: it carries \
                             no valid MAC-I (TS 38.331 §5.3.4.3) and answers no outstanding \
                             SecurityModeCommand"
                        );
                    }
                    return;
                }
                ctx.on_as_security_activated();
            }
        }
        info!(
            "SecurityModeComplete from UE[{}], tid={} — AS security {}",
            ue_id,
            echoed_tid,
            if self.task_base.config.as_security_enabled {
                "ACTIVE: SRB1 is now integrity protected and ciphered in both directions"
            } else {
                "confirmed at RRC framing level only (as_security_enabled is off, so \
                 nothing is protected)"
            }
        );
    }

    /// Handles a `SecurityModeFailure` (TS 38.331 §5.3.4.4): the UE could not
    /// comply with the SecurityModeCommand and is continuing with its previous
    /// configuration.
    ///
    /// AS security is explicitly NOT marked active, and the outstanding transaction
    /// is cleared so a later Complete for the same tid cannot be paired to a
    /// procedure the UE already refused. With `as_security_enabled`, the initial
    /// AS security activation has failed, and the gNB asks the AMF to release the
    /// UE (TS 38.331 §5.3.1.2, #704): see [`Self::fail_as_security_activation`].
    /// It used to keep the connection, unprotected.
    ///
    /// Before issue #151 a `SecurityModeFailure` could not reach here at all — its
    /// leading byte's low nibble was read as an unhandled type and it was dropped
    /// at debug level, so a refusing UE looked identical to a silent one.
    async fn handle_security_mode_failure(&mut self, ue_id: i32, echoed_tid: u8) {
        if let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) {
            match ctx
                .transactions
                .verify(RrcProcedure::SecurityMode, echoed_tid)
            {
                TidVerification::Mismatch { expected } => {
                    warn!(
                        "Discarding SecurityModeFailure from UE[{}]: refused tid {} != \
                         outstanding {} (TS 38.331 §5.3.4.4)",
                        ue_id, echoed_tid, expected
                    );
                    return;
                }
                TidVerification::Match | TidVerification::NoOutstanding => {}
            }
        }
        warn!(
            "SecurityModeFailure from UE[{}], tid={}: the UE refused AS security and \
             keeps its previous configuration (TS 38.331 §5.3.4.4)",
            ue_id, echoed_tid
        );
        self.fail_as_security_activation(ue_id, "it answered with a SecurityModeFailure")
            .await;
    }

    /// The initial AS security activation of `ue_id` failed (#704): the UE
    /// refused the SecurityModeCommand, answered it with a Complete that did not
    /// verify, or did not answer within [`SECURITY_MODE_ANSWER_GUARD`].
    ///
    /// The UE keeps its previous configuration (TS 38.331 §5.3.4.4), so the
    /// downlink protection the command turned on goes back off (#285). The DRB
    /// setups sent behind the command went protected with keys the UE does not
    /// use, so it could not read them (#700): their NAS PDUs are passed on in the
    /// clear, as for a reconfiguration refused outright (#627). Then, with
    /// `as_security_enabled`, the gNB asks the AMF to release the UE: §5.3.1.2,
    /// "The network should release the RRC connection if the initial AS security
    /// activation and/ or the radio bearer establishment fails". The INITIAL
    /// CONTEXT SETUP RESPONSE has already gone by then (the NGAP task answers the
    /// request when it hands the command over), so TS 38.413 §8.3.1.3's FAILURE
    /// is no longer open; a UE CONTEXT RELEASE REQUEST (§8.3.2) with cause
    /// "failure in the radio interface procedure" is, and the AMF's UE CONTEXT
    /// RELEASE COMMAND then releases the RRC connection.
    ///
    /// Does nothing when no activation is in progress (no protected command
    /// outstanding, or AS security already active), so a second or late answer,
    /// or one an attacker replays, fails nothing a second time.
    async fn fail_as_security_activation(&mut self, ue_id: i32, why: &str) {
        let Some(unread) = self
            .ue_manager
            .try_find_ue_mut(ue_id)
            .and_then(super::ue_context::RrcUeContext::on_as_security_activation_failed)
        else {
            return;
        };
        for pdu in unread {
            warn!(
                "UE[{ue_id}]: a DRB reconfiguration sent behind the SecurityModeCommand \
                 was not readable by the UE; passing its NAS PDUs on (TS 38.331 §5.3.1.2)"
            );
            let _ = self
                .pass_on_refused_reconfigurations_nas_pdus(ue_id, pdu.data())
                .await;
        }
        if !self.task_base.config.as_security_enabled {
            return;
        }
        warn!(
            "UE[{ue_id}]: the initial AS security activation failed: {why}. Asking the \
             AMF to release the UE (TS 38.331 §5.3.1.2, TS 38.413 §8.3.2)"
        );
        if let Err(e) = self
            .task_base
            .ngap_tx
            .send(NgapMessage::UeContextReleaseRequest {
                ue_id,
                cause: UeReleaseRequestCause::AsSecurityActivationFailure,
            })
            .await
        {
            error!("UE[{ue_id}]: could not ask NGAP for the release: {e}");
        }
    }

    /// Fails the AS security activation of every UE whose protected
    /// SecurityModeCommand has waited [`SECURITY_MODE_ANSWER_GUARD`] or longer
    /// at `now` without a verified answer (#704). Run from the RRC task's sweep.
    async fn expire_security_mode_answers(&mut self, now: std::time::Instant) {
        let expired: Vec<i32> = self
            .ue_manager
            .ue_ids()
            .into_iter()
            .filter(|id| {
                self.ue_manager
                    .try_find_ue(*id)
                    .and_then(|ctx| ctx.smc_sent_at)
                    .is_some_and(|sent| {
                        now.saturating_duration_since(sent) >= SECURITY_MODE_ANSWER_GUARD
                    })
            })
            .collect();
        for ue_id in expired {
            self.fail_as_security_activation(
                ue_id,
                "its SecurityModeCommand was not answered in time",
            )
            .await;
        }
    }

    /// The UEs with an RRC context on this cell, lowest id first: every UE
    /// context (RRC-connected or being set up) and every admitted handover
    /// arrival not bound yet. A UE silent on its bearer is in it.
    fn connected_ue_ids(&self) -> Vec<i32> {
        let mut ids = self.ue_manager.ue_ids();
        ids.extend(self.pending_handover_arrivals.keys().copied());
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    /// Reports the connected-UE set to the Agent task when it changed since the
    /// last report (nextgsim#483: the energy agent's `SwitchOffWithConnectedUes`
    /// guardrail). Only while the D446A demo is active, without waiting: a full
    /// Agent inbox leaves the report pending for the next sweep.
    fn report_connected_ues_to_agent(&mut self) {
        if !crate::demo::d446a_active() {
            return;
        }
        let Some(sixg) = self.task_base.sixg.as_ref() else {
            return;
        };
        let ue_ids = self.connected_ue_ids();
        if self.reported_connected_ues.as_ref() == Some(&ue_ids) {
            return;
        }
        if sixg
            .agent_tx
            .try_send(crate::tasks::AgentMessage::ConnectedUes {
                ue_ids: ue_ids.clone(),
            })
            .is_ok()
        {
            self.reported_connected_ues = Some(ue_ids);
        }
    }

    /// D441D's mode, if the demo is active (nextgsim#467).
    #[cfg(feature = "demo-d441d-predictive-ho")]
    fn d441d_mode(&self) -> Option<String> {
        self.d441d_demo.and_then(|d| d.mode(crate::demo::D441D_KEY))
    }

    /// Whether A3 is evaluated in shadow only: D441D active in a predictive
    /// mode (`lsq`, `onnx`). In mode `a3`, and with the demo off, A3 acts.
    #[cfg(feature = "demo-d441d-predictive-ho")]
    fn a3_in_shadow(&self) -> Option<String> {
        self.d441d_mode().filter(|m| m != "a3")
    }

    /// An A3 report naming neighbour `pci`, in D441D's predictive modes: not
    /// acted on now (the predictor decides), but remembered, so that if no
    /// predictive handover starts within [`A3_FALLBACK_GRACE_MS`] of it the
    /// sweep acts on A3 after all (`fallback=a3`) rather than leaving the UE on
    /// a cell A3 says to leave. Returns whether the report is shadowed.
    ///
    /// [`A3_FALLBACK_GRACE_MS`]: crate::nwdaf::d441d::A3_FALLBACK_GRACE_MS
    #[cfg(feature = "demo-d441d-predictive-ho")]
    fn d441d_shadow_a3_report(&mut self, ue_id: i32, pci: u16) -> bool {
        let Some(mode) = self.a3_in_shadow() else {
            return false;
        };
        let grace = crate::nwdaf::d441d::A3_FALLBACK_GRACE_MS;
        let pending = self
            .d441d_a3_pending
            .entry(ue_id)
            .or_insert((pci, std::time::Instant::now()));
        pending.0 = pci;
        info!(
            "[demo:{}] A3 MeasurementReport of UE[{ue_id}] for PCI {pci} not acted on \
             (a3_mode=shadow, mode={mode}): the predictor decides; A3 acts (fallback=a3) if no \
             predictive handover starts within {grace} ms of the first report",
            crate::demo::D441D_KEY
        );
        true
    }

    /// Called from `complete_reestablishment`, the one place a re-establishment
    /// is committed (every accepted request leaves a pending one, so every
    /// verified Complete passes there; a Complete reaching only the connection
    /// manager is one whose re-establishment expired, which commits nothing).
    ///
    /// D441D: `context` re-established here (TS 38.331 §5.3.7), for example
    /// after a handover that failed at the target after the HANDOVER COMMAND
    /// (T304). It is this gNB's UE again: no longer executing a handover, and
    /// any A3 report held from before is stale. Without this it would drop out
    /// of the served set and the fallback for the rest of the context's life.
    #[cfg(feature = "demo-d441d-predictive-ho")]
    fn d441d_reestablished(&mut self, context: i32) {
        let was_executing = self.d441d_executing.remove(&context);
        self.d441d_a3_pending.remove(&context);
        if was_executing {
            info!(
                "[demo:{}] UE[{context}] re-established after its HANDOVER COMMAND: the \
                 handover failed, so the UE is served here again",
                crate::demo::D441D_KEY
            );
        }
    }

    /// D441D's A3 fallback sweep (from the 100 ms sweep): each shadowed A3
    /// report whose grace has run out is acted on, unless a predictive handover
    /// started within the grace of it or the UE is already handing over or
    /// gone. Each fallback is logged with its count and reported to the NWDAF
    /// scorecard.
    #[cfg(feature = "demo-d441d-predictive-ho")]
    async fn d441d_a3_fallback_sweep(&mut self) {
        use crate::nwdaf::d441d::A3_FALLBACK_GRACE_MS;
        use std::time::{Duration, Instant};
        let now = Instant::now();
        let grace = Duration::from_millis(A3_FALLBACK_GRACE_MS);
        // Forget what no longer has a context.
        let live: std::collections::HashSet<i32> = self.ue_manager.ue_ids().into_iter().collect();
        self.d441d_executing.retain(|id| live.contains(id));
        self.d441d_predictive_at
            .retain(|id, t| live.contains(id) && now.duration_since(*t) < Duration::from_secs(60));
        let due: Vec<(i32, u16, Instant)> = self
            .d441d_a3_pending
            .iter()
            .filter(|(_, (_, first))| now.duration_since(*first) >= grace)
            .map(|(id, (pci, first))| (*id, *pci, *first))
            .collect();
        for (ue_id, pci, first) in due {
            self.d441d_a3_pending.remove(&ue_id);
            if !live.contains(&ue_id) || self.d441d_executing.contains(&ue_id) {
                continue;
            }
            let predicted = self
                .d441d_predictive_at
                .get(&ue_id)
                .is_some_and(|t| *t + grace >= first);
            if predicted {
                debug!(
                    "[demo:{}] UE[{ue_id}]: a predictive handover started within the grace of \
                     its A3 report; no fallback",
                    crate::demo::D441D_KEY
                );
                continue;
            }
            self.d441d_fallbacks += 1;
            warn!(
                "[demo:{}] A3 fallback=a3 n={} UE[{ue_id}] PCI {pci}: no predictive handover \
                 within {A3_FALLBACK_GRACE_MS} ms of its A3 report; acting on A3",
                crate::demo::D441D_KEY,
                self.d441d_fallbacks
            );
            if let Some(sixg) = self.task_base.sixg.as_ref() {
                let _ = sixg
                    .nwdaf_tx
                    .try_send(crate::tasks::NwdafMessage::A3Fallback { ue_id });
            }
            self.a3_handover_to_neighbour(ue_id, pci).await;
        }
    }

    /// Reports the served-UE set to the NWDAF task when it changed since the
    /// last report (D441D, nextgsim#467): the UEs its predictor may move. Only
    /// while the demo is active, without waiting: a full inbox leaves the report
    /// pending for the next sweep.
    #[cfg(feature = "demo-d441d-predictive-ho")]
    fn report_served_ues_to_nwdaf(&mut self) {
        if self.d441d_mode().is_none() {
            return;
        }
        let Some(sixg) = self.task_base.sixg.as_ref() else {
            return;
        };
        // Connected UEs only (a context in setup, or one created for a
        // handover-in that has not arrived, is not the predictor's to move),
        // and not one already handing over.
        let mut ue_ids: Vec<i32> = self
            .ue_manager
            .connected_ue_ids()
            .into_iter()
            .filter(|id| !self.d441d_executing.contains(id))
            .collect();
        ue_ids.sort_unstable();
        if self.reported_served_ues.as_ref() == Some(&ue_ids) {
            return;
        }
        if sixg
            .nwdaf_tx
            .try_send(crate::tasks::NwdafMessage::ServedUes {
                ue_ids: ue_ids.clone(),
            })
            .is_ok()
        {
            self.reported_served_ues = Some(ue_ids);
        }
    }

    /// Handles `RrcMessage::ExpectHandoverArrival` (TS 38.413 §8.4.3, issue #156):
    /// records that this UE was admitted on a handover-in with C-RNTI `c_rnti`, so
    /// the next `RRCReconfigurationComplete` from it is an ARRIVAL.
    ///
    /// Public because it is a real message-handler entry point, like the others the
    /// in-process tests drive directly.
    pub fn handle_expect_handover_arrival(&mut self, ue_id: i32, c_rnti: u16) {
        info!(
            "Expecting a handover arrival for UE[{}] (C-RNTI {:#06x}): its next \
             RRCReconfigurationComplete will be reported to the AMF",
            ue_id, c_rnti
        );
        self.pending_handover_arrivals.insert(ue_id, c_rnti);
        self.pending_handover_security.remove(&ue_id);
        self.pending_handover_drbs.remove(&ue_id);
    }

    /// [`Self::handle_expect_handover_arrival`] with the SRB keys the target
    /// derived from `KgNB*` at admission (#325, TS 38.331 §5.3.5.8.3). With
    /// `as_security_enabled` the arrival is bound only by an
    /// RRCReconfigurationComplete that verifies with them at UL COUNT 0.
    pub fn handle_expect_secured_handover_arrival(
        &mut self,
        ue_id: i32,
        c_rnti: u16,
        security: Option<ReestablishmentSecurity>,
    ) {
        self.handle_expect_handover_arrival(ue_id, c_rnti);
        if let Some(security) = security {
            self.pending_handover_security.insert(ue_id, security);
        }
    }

    /// The source side of an N2 handover (#324): send the target's
    /// RRCReconfiguration with reconfigurationWithSync to the UE on SRB1.
    pub async fn handle_send_handover_command(&mut self, ue_id: i32, pdu: OctetString) {
        info!(
            "RRC: sending the N2 handover command to UE[{ue_id}] ({} bytes)",
            pdu.len()
        );
        self.send_rrc_message(ue_id, RrcChannel::DlDcch, pdu).await;
        // After the command, in the same queue (TS 38.413 §8.4.6.2)
        let freeze = RlsMessage::FreezeDrbs { ue_id };
        if let Err(e) = self.task_base.rls_tx.send(freeze).await {
            error!("RLS not told that UE[{ue_id}] leaves: {e}");
        }
        self.handover_manager.mark_executing(ue_id);
        // D441D: executing until the UE Context Release removes the context.
        #[cfg(feature = "demo-d441d-predictive-ho")]
        if self.d441d_mode().is_some() {
            self.d441d_executing.insert(ue_id);
        }
    }

    /// The UL-DCCH PDU of an RLS id with a pending re-establishment binding
    /// (#406): `None` when there is none, so the PDU takes the usual path.
    /// A binding that has expired, or whose RLS id has a context of its own
    /// again (a fresh RRCSetup there), is dropped with `None` too.
    /// Otherwise the PDU is checked against the context's re-derived SRB1 keys
    /// at the context's next UL COUNT, without spending it unless it verifies.
    /// Only a verified RRCReestablishmentComplete binds: RLS is told to rebind
    /// the RLS id to the context, and `Some((context, plaintext))` is returned
    /// for dispatch under the context. Anything else is discarded
    /// (`Some(None)`), and the binding stays pending until it times out.
    async fn bind_reestablishment(
        &mut self,
        rls_id: i32,
        data: &[u8],
    ) -> Option<Option<(i32, OctetString)>> {
        let (context, since) = *self.pending_reestablishment_binds.get(&rls_id)?;
        if self.ue_manager.try_find_ue(rls_id).is_some() {
            // The UE gave up the re-establishment and set up afresh on this id
            // (an RRCSetupRequest made a context here): its UL-DCCH is that
            // context's (#412 review).
            self.pending_reestablishment_binds.remove(&rls_id);
            debug!(
                "UE[{rls_id}]: a context of its own replaces the pending \
                 re-establishment of UE[{context}]"
            );
            return None;
        }
        if since.elapsed() > REESTABLISHMENT_BIND_TIMEOUT {
            self.pending_reestablishment_binds.remove(&rls_id);
            info!(
                "UE[{rls_id}]: the re-establishment of UE[{context}] was not completed in \
                 {REESTABLISHMENT_BIND_TIMEOUT:?}; the pending binding is dropped"
            );
            return None;
        }
        if self.ue_manager.try_find_ue(context).is_none() {
            self.pending_reestablishment_binds.remove(&rls_id);
            return Some(None);
        }
        let Some(plain) = self.complete_reestablishment(context, data).await else {
            debug!(
                "UE[{rls_id}]: not a verified RRCReestablishmentComplete of UE[{context}]; \
                 not bound, discarded"
            );
            return Some(None);
        };
        // Every binding of the context goes: the one that completed is rebound,
        // and the others were replays or abandoned attempts (#414).
        self.pending_reestablishment_binds
            .retain(|_, (c, _)| *c != context);
        info!("UE[{rls_id}]: RRCReestablishmentComplete verified; rebinding to UE[{context}]");
        self.rebind_ue(rls_id, context).await;
        // After the rebind, so they reach the UE where it is now
        self.resume_radio_bearers(context).await;
        self.release_held_downlink(context).await;
        Some(Some((context, plain)))
    }

    /// The RRCReestablishmentComplete of `context`'s pending re-establishment
    /// (#414), if `data` is one: the plaintext, with the re-establishment
    /// committed. `None` when there is no pending re-establishment (or it has
    /// expired, which drops it), or `data` is not a Complete that verifies under
    /// the re-derived keys at UL COUNT 0; nothing changes then.
    ///
    /// TS 38.331 §5.3.7.5: the Complete is the first message protected with the
    /// keys re-derived from KgNB*, so only it proves the UE (TS 33.501 §6.11).
    /// Committing takes the re-derived keys into use, re-establishes SRB1's
    /// PDCP with the RRCReestablishment's DL COUNT 0 and the Complete's UL
    /// COUNT 0 spent, and tells the NGAP task (the AS context and the DRBs).
    async fn complete_reestablishment(&mut self, context: i32, data: &[u8]) -> Option<OctetString> {
        let secured = self.task_base.config.as_security_enabled;
        let ctx = self.ue_manager.try_find_ue_mut(context)?;
        let pending = ctx.pending_reestablishment.as_ref()?;
        if pending.since.elapsed() > REESTABLISHMENT_BIND_TIMEOUT {
            info!(
                "UE[{context}]: the re-establishment was not completed in \
                 {REESTABLISHMENT_BIND_TIMEOUT:?}; its re-derived keys are dropped"
            );
            ctx.pending_reestablishment = None;
            self.release_held_downlink(context).await;
            return None;
        }
        let plain = match (&pending.security, secured) {
            (Some(sec), true) => {
                let srb = nextgsim_pdcp::SrbSecurity::new(
                    sec.k_rrc_enc,
                    sec.k_rrc_int,
                    sec.ciphering_alg_id,
                    sec.integrity_alg_id,
                )
                .ok()?;
                srb.unprotect(0, SRB1_PDCP_BEARER, PDCP_DIRECTION_UPLINK, data)
                    .ok()?
            }
            _ => data.to_vec(),
        };
        if !matches!(
            dispatch_ul_dcch(&plain),
            Ok(UlDcchMessage::RrcReestablishmentComplete(_))
        ) {
            return None;
        }
        let pending = ctx.pending_reestablishment.take()?;
        // The UE came back on the key of before
        let refused = ctx.pending_key_change.take();
        let lost = ctx.radio_lost_since.take();
        let rekeyed = pending.security.map(|sec| {
            let kgnb = sec.kgnb;
            ctx.set_reestablishment_security(sec);
            // §5.3.7.4/§5.3.7.5: SRB1's PDCP is re-established; the
            // RRCReestablishment spent DL COUNT 0 and the Complete UL COUNT 0.
            ctx.reestablish_srb1_pdcp();
            let _ = ctx.next_dl_pdcp_count();
            ctx.ul_pdcp_received(0);
            kgnb
        });
        info!(
            "UE[{context}]: RRCReestablishmentComplete verified; the re-establishment is committed"
        );
        if let Some(since) = lost {
            info!(
                "UE[{context}]: radio link guard cancelled after {:.1} s: the UE re-established",
                since.elapsed().as_secs_f64()
            );
        }
        #[cfg(feature = "demo-d441d-predictive-ho")]
        self.d441d_reestablished(context);
        // The UE is served here again: a source holding TNGRELOCoverall for it
        // stops the timer (TS 38.413 §8.3.3.4, #538). Sent on every committed
        // re-establishment, not only after a HANDOVER COMMAND: RRC does not know
        // whether NGAP holds the timer, and with none pending the cancel is a no-op.
        let _ = self
            .task_base
            .ngap_tx
            .send(NgapMessage::UeReestablished { ue_id: context })
            .await;
        if let Some(kgnb) = rekeyed {
            let _ = self
                .task_base
                .ngap_tx
                .send(NgapMessage::AsKeyRefreshed {
                    ue_id: context,
                    kgnb,
                })
                .await;
        }
        if let Some(refused) = refused {
            warn!("UE[{context}] has re-established instead of taking the new key");
            self.report_key_change(context, refused.change, None).await;
        }
        Some(OctetString::from_slice(&plain))
    }

    /// The RRCReconfigurationComplete that ends the change of key of `ue_id`, if `data`
    /// is it: the plaintext, with the new key in use (TS 38.331 §5.3.5.8.3, #994).
    /// `None` when no change runs or `data` is something else, which changes nothing.
    async fn complete_key_change(&mut self, ue_id: i32, data: &[u8]) -> Option<OctetString> {
        let ctx = self.ue_manager.try_find_ue_mut(ue_id)?;
        let pending = ctx.pending_key_change.as_ref()?;
        let sec = &pending.security;
        let plain = nextgsim_pdcp::SrbSecurity::new(
            sec.k_rrc_enc,
            sec.k_rrc_int,
            sec.ciphering_alg_id,
            sec.integrity_alg_id,
        )
        .ok()?
        .unprotect(0, SRB1_PDCP_BEARER, PDCP_DIRECTION_UPLINK, data)
        .ok()?;
        match dispatch_ul_dcch(&plain) {
            Ok(UlDcchMessage::RrcReconfigurationComplete(complete))
                if complete.rrc_transaction_id == pending.transaction_id => {}
            _ => return None,
        }
        let done = ctx.pending_key_change.take()?;
        let kgnb = done.security.kgnb;
        ctx.set_reestablishment_security(done.security);
        // SRB1's PDCP is re-established, and the Complete spent UL COUNT 0
        ctx.reestablish_srb1_pdcp();
        ctx.ul_pdcp_received(0);
        // One that was asked for with the key of before is not of this UE
        ctx.pending_reestablishment = None;
        self.pending_reestablishment_binds
            .retain(|_, (context, _)| *context != ue_id);
        info!("UE[{ue_id}]: the UE has the new key, which is in use now");
        self.report_key_change(ue_id, done.change, Some(kgnb)).await;
        Some(OctetString::from_slice(&plain))
    }

    /// Tells NGAP how a change of key has ended.
    async fn report_key_change(&self, ue_id: i32, change: Option<u32>, kgnb: Option<[u8; 32]>) {
        let msg = NgapMessage::KeyChangeEnded {
            ue_id,
            change,
            kgnb,
        };
        if let Err(e) = self.task_base.ngap_tx.send(msg).await {
            error!("NGAP not told how the key change of UE[{ue_id}] ended: {e}");
        }
    }

    /// Ends the changes of key of `ue_id`, the one that runs and the one that waits:
    /// nothing will take them into use any more. NGAP has to know, as its later answers
    /// to the AMF and its N2 handovers of the UE wait for them.
    async fn drop_key_changes(&mut self, ue_id: i32) {
        let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) else {
            return;
        };
        let (pending, new) = (ctx.pending_key_change.take(), ctx.new_kgnb.take());
        if let Some(pending) = pending {
            self.report_key_change(ue_id, pending.change, None).await;
        }
        if let Some(new) = new {
            self.report_key_change(ue_id, Some(new.change), None).await;
        }
    }

    /// The AS security of an Initial Context Setup: a key that came before it is not used
    /// any more.
    async fn take_new_as_security(&mut self, ue_id: i32, security: ReestablishmentSecurity) {
        self.drop_key_changes(ue_id).await;
        self.handle_as_security_for_reestablishment(ue_id, security);
    }

    /// Ends the changes of key that the UE has not completed: the key of before stays
    /// (TS 38.331 §5.3.5.8.3).
    async fn expire_key_changes(&mut self) {
        for ue_id in self.ue_manager.ue_ids() {
            if self.handover_manager.is_in_progress(ue_id) {
                continue;
            }
            let Some(failed) = self
                .ue_manager
                .try_find_ue_mut(ue_id)
                .and_then(|ctx| ctx.pending_key_change.take())
            else {
                continue;
            };
            warn!("UE[{ue_id}] has not taken the new key; the key of before stays");
            self.report_key_change(ue_id, failed.change, None).await;
            self.release_held_downlink(ue_id).await;
        }
    }

    /// Binds an N2 handover arrival to its admission (#324, #355 review).
    ///
    /// RLS assigns UE ids by what it hears, and the NGAP admission allocated its
    /// own, so the arriving UE speaks first under an id with no RRC context. It is
    /// tied to the admission by the C-RNTI the target allocated in the
    /// reconfigurationWithSync, which the UE presents with its uplink. That is the
    /// RLS equivalent of the C-RNTI MAC CE (TS 38.321 §6.1.3.2) in the msg3 of the
    /// random access that completes a handover.
    ///
    /// Only an RRCReconfigurationComplete carrying the C-RNTI of a pending
    /// admission binds. On a bind, RLS is told to use the admitted id from now on,
    /// and the PDU is handled under it. Anything else is left alone, never guessed:
    /// two concurrent arrivals must not be able to take each other's NGAP context,
    /// sessions and tunnels.
    ///
    /// Under `as_security_enabled` with keys from the admission (#325), the
    /// RRCReconfigurationComplete is the first protected UL PDU on this cell
    /// (TS 38.331 §5.3.5.8.3): SRB1's PDCP was re-established, so it is
    /// verified and deciphered with the `KgNB*` keys at UL COUNT 0 before it may
    /// bind, and SRB1 protection is then active on those keys with the COUNTs
    /// restarted. Returns the bound id and, for such an arrival, the plaintext.
    async fn bind_handover_arrival(
        &mut self,
        ue_id: i32,
        c_rnti: Option<u16>,
        data: &[u8],
    ) -> (i32, Option<OctetString>) {
        if self.ue_manager.try_find_ue(ue_id).is_some()
            || self.pending_handover_arrivals.contains_key(&ue_id)
        {
            return (ue_id, None);
        }
        let Some(c_rnti) = c_rnti else {
            return (ue_id, None);
        };
        let Some(admitted) = self
            .pending_handover_arrivals
            .iter()
            .find(|(_, pending)| **pending == c_rnti)
            .map(|(id, _)| *id)
        else {
            debug!("UE[{ue_id}] presents C-RNTI {c_rnti:#06x}, which no pending handover-in holds");
            return (ue_id, None);
        };
        let secured = if self.task_base.config.as_security_enabled {
            self.pending_handover_security.get(&admitted).cloned()
        } else {
            None
        };
        let plain = match &secured {
            Some(security) => {
                let Some(sec) = SrbSecurity::new(
                    security.k_rrc_enc,
                    security.k_rrc_int,
                    security.ciphering_alg_id,
                    security.integrity_alg_id,
                )
                .ok() else {
                    error!("UE[{ue_id}]: the handover-in's AS security state is unusable");
                    return (ue_id, None);
                };
                match sec.unprotect(0, SRB1_PDCP_BEARER, PDCP_DIRECTION_UPLINK, data) {
                    Ok(plain) => plain,
                    Err(e) => {
                        warn!(
                            "UE[{ue_id}] with handover C-RNTI {c_rnti:#06x}: UL-DCCH PDU fails \
                             integrity with the KgNB* keys ({e}); discarded, not bound \
                             (TS 33.501 §6.5)"
                        );
                        return (ue_id, Some(OctetString::from_slice(&[])));
                    }
                }
            }
            None => data.to_vec(),
        };
        if !matches!(
            dispatch_ul_dcch(&plain),
            Ok(UlDcchMessage::RrcReconfigurationComplete(_))
        ) {
            debug!(
                "UE[{ue_id}] with handover C-RNTI {c_rnti:#06x}: not an \
                 RRCReconfigurationComplete, not bound yet"
            );
            return (ue_id, None);
        }
        info!(
            "UE[{ue_id}] arrives with C-RNTI {c_rnti:#06x}: the handover admission UE[{admitted}]"
        );
        if !self.rebind_ue(ue_id, admitted).await {
            return (ue_id, None);
        }
        let ctx = self.ue_manager.find_or_create_ue(admitted);
        ctx.on_setup_complete();
        match secured {
            Some(security) => {
                self.pending_handover_security.remove(&admitted);
                // TS 38.331 §5.3.5.8.3 / TS 33.501 §6.9.2.3: SRB1 runs on the
                // KgNB* keys from now on, both COUNTs restarted at 0, and UL COUNT 0
                // is spent on this Complete.
                ctx.set_reestablishment_security(security);
                ctx.on_as_security_activated();
                ctx.reestablish_srb1_pdcp();
                ctx.ul_pdcp_received(0);
                info!(
                    "UE[{admitted}]: handover arrival verified with KgNB*; SRB1 integrity \
                     protection and ciphering active on this cell"
                );
                (admitted, Some(OctetString::from_slice(&plain)))
            }
            None => (admitted, None),
        }
    }

    /// Whether a handover arrival is still expected for `ue_id`.
    pub fn expects_handover_arrival(&self, ue_id: i32) -> bool {
        self.pending_handover_arrivals.contains_key(&ue_id)
    }

    /// Handles a typed RRCReconfigurationComplete (TS 38.331 §5.3.5).
    ///
    /// Verifies the echoed tid against the UE's outstanding Reconfiguration
    /// transaction. Like SecurityModeComplete, the Reconfiguration tid is
    /// allocated on the NGAP task context, so the RRC context typically reports
    /// `NoOutstanding` (framing/plumbing confirmation only).
    async fn handle_rrc_reconfiguration_complete_asn1(&mut self, ue_id: i32, echoed_tid: u8) {
        // The handover command has a transaction id of its own (#932).
        self.handover_manager.complete_handover(ue_id, echoed_tid);
        if let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) {
            match ctx
                .transactions
                .verify(RrcProcedure::Reconfiguration, echoed_tid)
            {
                TidVerification::Mismatch { expected } => {
                    warn!(
                        "Discarding RRCReconfigurationComplete from UE[{}]: echoed tid {} != \
                         outstanding {} (TS 38.331 §5.3.5)",
                        ue_id, echoed_tid, expected
                    );
                    return;
                }
                TidVerification::Match | TidVerification::NoOutstanding => {}
            }
        }
        info!(
            "RRCReconfigurationComplete (ASN.1) from UE[{}], tid={}",
            ue_id, echoed_tid
        );

        // A handover ARRIVAL, not an ordinary acknowledgement (TS 38.413 §8.4.3,
        // issue #156). `remove` rather than `contains`: an arrival is reported ONCE,
        // and a later reconfiguration of the same UE must not notify again.
        if self.pending_handover_arrivals.remove(&ue_id).is_some() {
            info!(
                "UE[{}] has accessed this target cell; reporting HANDOVER NOTIFY",
                ue_id
            );
            // The DRBs the handover command stated are the UE's now (#626, #671).
            let drb_mirror = self
                .pending_handover_drbs
                .remove(&ue_id)
                .unwrap_or_default();
            if let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) {
                ctx.srb2 = (!drb_mirror.is_empty()).then(Default::default);
                ctx.drb_mirror = drb_mirror;
            }
            if let Err(e) = self
                .task_base
                .ngap_tx
                .send(NgapMessage::HandoverAccessCompleted { ue_id })
                .await
            {
                error!("Could not report the handover arrival for UE[{ue_id}]: {e}");
            }
        }
    }

    /// Handles a typed, ASN.1-decoded RRCSetupComplete (TS 38.331 §5.3.3.4).
    ///
    /// This is the primary path (Wave-6 C3): the UE's real UPER UL-DCCH
    /// encoding carries the transaction id, the dedicated NAS message, and
    /// the RedCap indication as typed fields — no byte-offset extraction.
    async fn handle_rrc_setup_complete_asn1(&mut self, ue_id: i32, complete: RrcSetupCompleteData) {
        // Requested S-NSSAI(s) the UE carried in RRCSetupComplete (TS 38.331
        // §6.2.2), used downstream for slice-aware AMF selection. The RRC codec
        // models SD as a u32; convert to the common S-NSSAI (3-byte SD).
        let s_nssai_list: Vec<SNssai> = complete
            .s_nssai_list
            .as_ref()
            .map(|list| {
                list.iter()
                    .map(|s| match s.sd {
                        Some(sd) => SNssai::with_sd_u32(s.sst, sd),
                        None => SNssai::new(s.sst),
                    })
                    .collect()
            })
            .unwrap_or_default();

        info!(
            "RRC Setup Complete (ASN.1 UL-DCCH) from UE[{}]: tid={}, nas_len={}, s_nssai_count={}",
            ue_id,
            complete.rrc_transaction_id,
            complete.dedicated_nas_message.len(),
            s_nssai_list.len()
        );

        let registered_amf = self.registered_amf(ue_id, &complete);
        let nas_pdu = OctetString::from_slice(&complete.dedicated_nas_message);
        self.finish_rrc_setup_complete(
            ue_id,
            complete.rrc_transaction_id,
            nas_pdu,
            registered_amf,
            s_nssai_list,
            "ASN.1",
        )
        .await;
    }

    /// The AMF that the UE is registered with, from its RRCSetupComplete
    /// (TS 38.331 §5.3.3.4). `ng-5G-S-TMSI-Part2` is completed with the Part1 that
    /// the RRCSetupRequest carried.
    fn registered_amf(&self, ue_id: i32, complete: &RrcSetupCompleteData) -> Option<RegisteredAmf> {
        match complete.ng_5g_s_tmsi_value {
            Some(Ng5gSTmsiValue::Full(s_tmsi)) => return Some(RegisteredAmf::from_s_tmsi(s_tmsi)),
            Some(Ng5gSTmsiValue::Part2(part2)) => {
                let part1 = self
                    .ue_manager
                    .try_find_ue(ue_id)
                    .filter(|ctx| ctx.is_initial_id_s_tmsi)
                    .and_then(|ctx| ctx.initial_id);
                if let Some(part1) = part1 {
                    let s_tmsi = (u64::from(part2) << 39) | part1 as u64;
                    return Some(RegisteredAmf::from_s_tmsi(s_tmsi));
                }
                warn!("UE[{ue_id}]: ng-5G-S-TMSI-Part2 ignored: the RRCSetupRequest had no Part1");
            }
            None => {}
        }
        let amf = complete.registered_amf.as_ref()?;
        // What is left out of the PLMN is that of the selected PLMN
        // (TS 38.331 §6.2.2, §6.3.2)
        let serving = self.task_base.config.plmn;
        let number = |digits: &[u8]| digits.iter().fold(0, |n, d| n * 10 + u16::from(*d));
        let plmn = amf.plmn.as_ref().map_or(serving, |plmn| {
            Plmn::new(
                plmn.mcc.as_ref().map_or(serving.mcc, |mcc| number(mcc)),
                number(&plmn.mnc),
                plmn.mnc.len() == 3,
            )
        });
        Some(RegisteredAmf {
            plmn: Some(plmn.to_ran_octets()),
            amf_region_id: Some(amf.amf_region_id),
            amf_set_id: amf.amf_set_id,
            amf_pointer: amf.amf_pointer,
            tmsi: None,
        })
    }

    /// Handles a bespoke (non-ASN.1) RRCSetupComplete. Only reached when the
    /// ASN.1-first decode in `handle_ul_dcch_message` failed — i.e. for the
    /// UE's legacy fallback framing `[0x04, tid, 0x01, NAS...]` (retired in C6).
    async fn handle_rrc_setup_complete(&mut self, ue_id: i32, data: &OctetString) {
        let bytes = data.data();
        if bytes.len() < 3 {
            warn!("RRC Setup Complete too short");
            return;
        }

        let transaction_id = bytes[1];
        let nas_pdu = if bytes.len() > 3 {
            OctetString::from_slice(&bytes[3..])
        } else {
            OctetString::new()
        };

        // No RedCap recovery here any more. It used to best-effort ASN.1-decode the
        // PDU to pull a private 0xFE marker TLV out of `lateNonCriticalExtension`;
        // #105 retired that marker, because TS 38.331 has no `redCapIndication` IE
        // in any release and the conformant declaration is `supportOfRedCap-r17`
        // in UE capability transfer, handled in `process_ue_capability_information`.
        info!(
            "RRC Setup Complete (bespoke fallback) from UE[{}]: tid={}, nas_len={}",
            ue_id,
            transaction_id,
            nas_pdu.len()
        );

        self.finish_rrc_setup_complete(
            ue_id,
            transaction_id,
            nas_pdu,
            // The bespoke framing carries no s-NSSAI-List and no identity;
            // selection by them is only available on the ASN.1 path.
            None,
            Vec::new(),
            "bespoke-fallback",
        )
        .await;
    }

    /// Common tail for both RRCSetupComplete decode paths: transitions the UE
    /// context to Connected, forwards the NAS PDU to NGAP as an Initial UE
    /// Message, and enquires UE capabilities. `via` names the decode path in
    /// the log line so the ASN.1 and bespoke-fallback paths are
    /// distinguishable in an E2E log (Wave-6 C3 acceptance).
    async fn finish_rrc_setup_complete(
        &mut self,
        ue_id: i32,
        transaction_id: u8,
        nas_pdu: OctetString,
        registered_amf: Option<RegisteredAmf>,
        s_nssai_list: Vec<SNssai>,
        via: &str,
    ) {
        // RedCap restrictions are NOT applied here. They used to be, off a
        // sim-internal flag smuggled through `lateNonCriticalExtension`; #105 moved
        // them onto `supportOfRedCap-r17` in UE capability transfer, which is the
        // IE TS 38.331 actually defines. `send_ue_capability_enquiry` below starts
        // that exchange, and `process_ue_capability_information` applies them.
        if let Some(result) = self.connection_manager.process_rrc_setup_complete(
            &mut self.ue_manager,
            ue_id,
            transaction_id,
            nas_pdu,
            registered_amf,
        ) {
            info!(
                "Initial UE Message via {} RRCSetupComplete path (ue_id={}, nas_len={})",
                via,
                result.ue_id,
                result.nas_pdu.len()
            );
            self.send_initial_nas_delivery(
                result.ue_id,
                result.nas_pdu,
                result.establishment_cause,
                result.registered_amf,
                s_nssai_list,
            )
            .await;

            // UE capability transfer is no longer started here. TS 38.331 §5.6.1.1:
            // "the network should retrieve UE capabilities only after AS security
            // activation", and with RACS the AMF may already hold the capability (or
            // an ID for it). The NGAP task asks for an enquiry at Initial Context
            // Setup when the request carried neither (TS 38.413 §8.3.1.2).
        }
    }

    /// Configures the UE's RedCap processor and reports the RedCap restrictions in force
    /// (Rel-17, TS 38.306 §4.2.21.1 / TS 38.331).
    ///
    /// The cell's serving bandwidth is clamped to the RedCap maximum (20 MHz for Rel-17)
    /// and the equivalent PRB ceiling derived from it, so a reader can see what a RedCap
    /// UE's narrowband RF would bound it to.
    ///
    /// # What is enforced, and what is only reported (issue #57)
    ///
    /// The bandwidth ratio is **enforced** on the UE's MAC grants: the derived PRB ceiling
    /// is turned into a proportional grant ceiling in octets and sent to the RLS task as
    /// [`RlsMessage::SetUeGrantCeiling`], which applies it at every
    /// `RlcEntity::build_pdu` call for this UE. That is the only per-UE resource quantity
    /// this simulator allocates, so it is where the 20 MHz FR1 limit of
    /// TS 38.306 §4.2.21.1 can bite. Before #57 the ceiling was computed and stored with
    /// no reader at all.
    ///
    /// Still **only reported**, and #164 is the decision that says so: there is no PRB
    /// resource grid, so the PRB numbers in the log line name a ratio rather than an
    /// allocation, and the wire field a conformance peer would read the restriction from
    /// (`locationAndBandwidth`, inside the `spCellConfig` that
    /// `build_srb1_cell_group_config` deliberately omits) is still not emitted. The MIMO
    /// layer cap, the HD-FDD gaps and the HARQ timing offset are likewise reported only —
    /// nothing in this tree models layers, duplex gaps or HARQ timing.
    /// See [`super::redcap::RedCapRestrictions`] for the full reasoning.
    async fn apply_redcap_restrictions(&mut self, ue_id: i32) {
        // Cell serving bandwidth (FR1 normal UE baseline: 100 MHz / 273 PRB at
        // 30 kHz SCS, TS 38.101-1 Table 5.3.2-1).
        const CELL_BANDWIDTH_MHZ: u8 = 100;
        const CELL_MAX_PRB: u32 = 273;

        let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) else {
            return;
        };

        // Configure the RedCap processor with Rel-17 capabilities (20 MHz,
        // single-layer, HD-FDD).
        ctx.redcap
            .configure(super::redcap::RedCapUeCapabilities::rel17());

        // #164: take the WHOLE restriction set, not the two ceilings this used to ask for.
        // `get_restrictions` also carries the MIMO layer cap and the HARQ timing offset,
        // both of which the RedCap config derives and both of which used to be computed and
        // dropped on the floor -- the same "computed and never reported" defect #164 was
        // filed about, one level further down.
        let Some(restrictions) = ctx.redcap.get_restrictions() else {
            // `configure` above installed a config, so this is unreachable; reported rather
            // than unwrapped so a future change to `configure` cannot panic the RRC task.
            warn!("RedCap UE[{ue_id}]: processor configured but reports no restrictions");
            return;
        };

        // The clamp is against the CELL's bandwidth, which the restriction set does not
        // know about -- it carries the UE's ceiling, not the minimum of the two.
        let enforced_bw_mhz = ctx.redcap.restrict_bandwidth(CELL_BANDWIDTH_MHZ);

        info!(
            "RedCap UE[{ue_id}]: {}",
            Self::redcap_restriction_report(
                CELL_BANDWIDTH_MHZ,
                CELL_MAX_PRB,
                enforced_bw_mhz,
                &restrictions,
            )
        );

        // #57: the ceiling leaves this function. Before, it was computed here and stored
        // behind a getter with zero callers, so a RedCap UE was handed the whole cell
        // grant regardless -- the defect the issue is about. The RLS task owns the grants,
        // so it is the one that can refuse them.
        let grant_octets = Self::redcap_grant_ceiling_octets(
            CELL_MAX_PRB,
            Self::redcap_prb_ceiling(CELL_MAX_PRB, CELL_BANDWIDTH_MHZ, enforced_bw_mhz),
        );
        if let Err(e) = self
            .task_base
            .rls_tx
            .send(RlsMessage::SetUeGrantCeiling {
                ue_id,
                grant_octets: Some(grant_octets),
            })
            .await
        {
            // Reported, not fatal: losing the ceiling leaves the UE over-granted, which is
            // exactly the pre-#57 behaviour, so it must be visible rather than silent.
            error!(
                "Failed to install the RedCap MAC grant ceiling for UE[{ue_id}]: {e}. \
                 The UE keeps the full cell grant, which is the over-allocation #57 fixed"
            );
        }
    }

    /// The MAC grant ceiling in octets equivalent to `prb_ceiling` of the cell's
    /// `cell_max_prb` budget.
    ///
    /// Scales [`crate::rls::task::MAC_GRANT_BYTES`] — the grant an unrestricted UE gets —
    /// by the PRB ratio, because the bits carried in one transmission are proportional to
    /// the bandwidth occupied (TS 38.214 §5.1.3.2 sizes a transport block from the number
    /// of allocated PRBs). That proportionality is the honest translation from the
    /// TS 38.306 §4.2.21.1 bandwidth limit into the one per-UE resource quantity this
    /// simulator actually allocates.
    ///
    /// Floors, for the same reason [`Self::redcap_prb_ceiling`] does, and never returns 0:
    /// a zero grant would stop the bearer rather than narrow it, and the RLS task refuses
    /// one anyway.
    fn redcap_grant_ceiling_octets(cell_max_prb: u32, prb_ceiling: u32) -> usize {
        let full = crate::rls::task::MAC_GRANT_BYTES;
        (full * prb_ceiling as usize / cell_max_prb.max(1) as usize).max(1)
    }

    /// The PRB ceiling equivalent to `bw_mhz` of the cell's serving bandwidth.
    ///
    /// Floors rather than rounds — a ceiling that rounded up would permit one PRB more than
    /// the UE's RF supports — and never returns 0, because a bandwidth this small still
    /// admits one PRB and a ceiling of zero would read as "no resources at all".
    fn redcap_prb_ceiling(cell_max_prb: u32, cell_bw_mhz: u8, bw_mhz: u8) -> u32 {
        (cell_max_prb * bw_mhz as u32 / cell_bw_mhz.max(1) as u32).max(1)
    }

    /// Render the RedCap restrictions in force as the line the operator sees.
    ///
    /// A pure function returning the text, rather than an `info!` buried in
    /// [`Self::apply_redcap_restrictions`], for one reason: the claim #164 turns on is that
    /// **all four** ceilings are reported, and a test of `get_restrictions` alone proves
    /// only that the bundle *can* be obtained — the recorded trap where the helper is tested
    /// and the wiring is not. Asserting this string is what pins the composition, so a
    /// future edit cannot quietly drop the MIMO cap or the HARQ offset again.
    ///
    /// The line separates the one restriction that bites from the three that do not, which
    /// is #57's requirement on it: a single "not enforced" tail would now be false of the
    /// bandwidth (the grant ceiling IS applied), and a single "enforced" would be false of
    /// the MIMO, duplex and HARQ ceilings, which nothing in this tree consumes.
    fn redcap_restriction_report(
        cell_bw_mhz: u8,
        cell_max_prb: u32,
        enforced_bw_mhz: u8,
        restrictions: &super::redcap::RedCapRestrictions,
    ) -> String {
        let prb_ceiling = Self::redcap_prb_ceiling(cell_max_prb, cell_bw_mhz, enforced_bw_mhz);
        format!(
            "serving bandwidth restricted to {} MHz ({} PRB max, was {} MHz / {} PRB), \
             enforced as a {}-octet MAC grant ceiling (was {}); MIMO layers <= {}, \
             HD-FDD gaps={}, HARQ timing offset {} slot(s) -- these three reported, not \
             enforced: nothing models layers, duplex gaps or HARQ timing (see #164)",
            enforced_bw_mhz,
            prb_ceiling,
            cell_bw_mhz,
            cell_max_prb,
            Self::redcap_grant_ceiling_octets(cell_max_prb, prb_ceiling),
            crate::rls::task::MAC_GRANT_BYTES,
            restrictions.max_mimo_layers,
            restrictions.half_duplex_fdd,
            restrictions.harq_timing_offset,
        )
    }

    /// Sends a UECapabilityEnquiry to the UE (TS 38.331 §5.6.1)
    async fn send_ue_capability_enquiry(&mut self, ue_id: i32) {
        // Wave-6 C4-final: allocate the UECapabilityEnquiry tid from THIS UE's
        // per-context allocator (TS 38.331 §5.6.1 / §6.3.2), recorded as
        // outstanding so the tid echoed in UECapabilityInformation is verified.
        // The wire value is pinned to 0 while C5_TYPED_DCCH_DISPATCH is off (the
        // UE DL-DCCH dispatcher is still the legacy nibble matcher); it becomes
        // the full per-UE 0..3 cycle when C5 lands.
        let rrc_transaction_id = self
            .ue_manager
            .try_find_ue_mut(ue_id)
            .map(|ctx| ctx.transactions.allocate(RrcProcedure::UeCapability))
            .unwrap_or(0);
        let params = UeCapabilityEnquiryParams {
            rrc_transaction_id,
            rat_types: vec![RatType::Nr],
        };
        match encode_ue_capability_enquiry(&params) {
            // `uper` is already a complete UPER DL-DCCH-Message (c1 =
            // ueCapabilityEnquiry, TS 38.331 §6.2.1), sent raw. The `0x06` envelope
            // byte this used to prepend is gone with issue #151: the UE dispatches
            // on the decoded message, and `0x06` is itself a conformant
            // RRCReconfiguration at tid 3.
            Ok(uper) => {
                info!(
                    "Sending UECapabilityEnquiry to UE[{}] (tid {})",
                    ue_id, rrc_transaction_id
                );
                self.send_rrc_message(ue_id, RrcChannel::DlDcch, OctetString::from_slice(&uper))
                    .await;
            }
            Err(e) => {
                error!("Failed to encode UECapabilityEnquiry: {}", e);
            }
        }
    }

    /// Handles a decoded UECapabilityInformation (TS 38.331 §5.6.1): verifies the
    /// echoed tid, parses the NR capability bands, and stores the container.
    ///
    /// Reached from the typed UL-DCCH dispatch. The `0x06`-envelope wrapper that
    /// used to feed it as well is gone with issue #151 -- that envelope byte is
    /// also a conformant RRCReconfiguration at tid 3.
    /// `async` since issue #57: applying the RedCap restrictions now sends the derived MAC
    /// grant ceiling to the RLS task, and that send is what makes the ceiling enforced
    /// rather than stored.
    async fn process_ue_capability_information(
        &mut self,
        ue_id: i32,
        information: UeCapabilityInformationData,
    ) {
        // Wave-6 C4-final: verify the tid the UE echoed against the outstanding
        // UECapabilityEnquiry transaction (TS 38.331 §5.6.1). Fail-closed on a
        // mismatch; tolerate NoOutstanding (no enquiry recorded for this UE).
        if let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) {
            match ctx
                .transactions
                .verify(RrcProcedure::UeCapability, information.rrc_transaction_id)
            {
                TidVerification::Mismatch { expected } => {
                    warn!(
                        "Discarding UECapabilityInformation from UE[{}]: echoed tid \
                         {} != outstanding {} (TS 38.331 §5.6.1)",
                        ue_id, information.rrc_transaction_id, expected
                    );
                    return;
                }
                TidVerification::Match | TidVerification::NoOutstanding => {}
            }
        }

        self.apply_ue_capability_containers(ue_id, &information.containers)
            .await;

        if information.containers.is_empty() {
            info!("UE[{}] reported no radio access capabilities", ue_id);
        }

        // TS 38.413 §8.14.1: the capability the UE reported goes to the AMF in a UE
        // RADIO CAPABILITY INFO INDICATION, carried as a TS 38.331
        // `UERadioAccessCapabilityInformation` (§9.3.1.74).
        match encode_ue_radio_access_capability_information(&information.containers) {
            Ok(ue_radio_capability) => {
                let _ = self
                    .task_base
                    .ngap_tx
                    .send(NgapMessage::UeRadioCapabilityInformation {
                        ue_id,
                        ue_radio_capability,
                    })
                    .await;
            }
            Err(e) => warn!("UE[{ue_id}]: cannot encode UERadioAccessCapabilityInformation: {e}"),
        }
    }

    /// Apply UE capability containers, however they reached the gNB: from the UE
    /// (`UECapabilityInformation`) or from the core network (UE Radio Capability IE,
    /// or a RACS-resolved UE Radio Capability ID).
    async fn apply_ue_capability_containers(
        &mut self,
        ue_id: i32,
        containers: &[UeCapabilityRatContainer],
    ) {
        for container in containers {
            if container.rat_type == RatType::Nr {
                match parse_nr_capability_bands(&container.container) {
                    Ok(bands) => {
                        info!(
                            "UE[{}] NR capability received: supported bands {:?}",
                            ue_id, bands
                        );
                    }
                    Err(e) => {
                        warn!(
                            "UE[{}] sent an undecodable UE-NR-Capability container: {}",
                            ue_id, e
                        );
                    }
                }
                // `supportOfRedCap-r17` in `UE-NR-Capability-v1700` is the IE TS
                // 38.331 actually defines for declaring a RedCap UE -- there is no
                // `redCapIndication` anywhere in the spec (#105). So this is the
                // wire-conformant point at which the gNB learns a UE is RedCap,
                // and the restrictions are applied from here.
                let redcap = parse_nr_capability_redcap(&container.container);
                let indicated = self
                    .ue_manager
                    .try_find_ue(ue_id)
                    .and_then(|ctx| ctx.redcap_indicated);
                if let (Ok(declared), Some(indicated)) = (&redcap, indicated) {
                    if let Some(warning) = redcap_mismatch(ue_id, indicated, *declared) {
                        warn!("{warning}");
                    }
                }
                match redcap {
                    Ok(true) => {
                        info!(
                            "UE[{}] declared supportOfRedCap-r17 in UE-NR-Capability-v1700 \
                             (TS 38.331 §6.3.3); applying RedCap restrictions",
                            ue_id
                        );
                        self.apply_redcap_restrictions(ue_id).await;
                    }
                    Ok(false) => {}
                    Err(e) => {
                        warn!(
                            "UE[{}] capability container: could not read supportOfRedCap-r17: {}",
                            ue_id, e
                        );
                    }
                }
                if let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) {
                    ctx.set_nr_capability(container.container.clone());
                }
            }
        }
    }

    /// A UE radio capability from the core network (TS 38.413 §9.3.1.74), already
    /// in `UERadioAccessCapabilityInformation` form: decode and apply it.
    async fn apply_core_network_ue_radio_capability(&mut self, ue_id: i32, bytes: &[u8]) {
        match decode_ue_radio_access_capability_information(bytes) {
            Ok(containers) => {
                info!(
                    "UE[{}] radio capability from the core network: {} container(s)",
                    ue_id,
                    containers.len()
                );
                self.apply_ue_capability_containers(ue_id, &containers)
                    .await;
            }
            Err(e) => {
                warn!("UE[{ue_id}]: undecodable UE Radio Capability from the core network: {e}")
            }
        }
    }

    // `handle_ul_information_transfer` used to live here and recovered the NAS by
    // slicing `bytes[2..]` off the UE's bespoke `[0x08, 0x00, NAS…]` framing. The
    // UE now sends a real ULInformationTransfer and the typed dispatch reads its
    // `dedicatedNAS-Message`, so the slice -- which would have mangled any
    // conformant peer's NAS -- is gone (issue #151).

    /// Deliver an RRCReconfiguration from the NGAP plane (a DRB setup, modify or
    /// release) on SRB1 (TS 38.331 §5.3.5.6).
    ///
    /// TS 33.501 §6.5 / §6.6.1: a DRB carries user data, and user data must not
    /// flow unprotected. Gated here rather than at the NGAP plane, because this
    /// is the point where the configuration reaches the air (issue #31,
    /// criterion 5). The gate opens when the initial AS security activation has
    /// been INITIATED, not when it is confirmed (#700): TS 38.331 §5.3.1.2,
    /// "the network may do this prior to receiving the confirmation of the
    /// initial AS security activation from the UE. In any case, the network will
    /// apply both ciphering and integrity protection for the RRC reconfiguration
    /// messages used to establish SRB2, DRBs". The reconfiguration goes protected
    /// with the new keys,
    /// behind the SecurityModeCommand on the same FIFO, and the UE processes it
    /// after the command (§5.3.4, §5.3.5). Gating on the SecurityModeComplete
    /// instead refused the DRB of every session an Initial Context Setup carried,
    /// since that DRB setup goes right behind the command (#700).
    ///
    /// Still refused when no protected SecurityModeCommand went out: its NAS
    /// PDUs are passed on (#627). Only gated when the switch is on: with it off
    /// no UE ever activates AS security, so gating would block every DRB and
    /// take the data plane down.
    ///
    /// Public because it is a real message-handler entry point the in-process
    /// cross-end test drives (`tests/src/rrc_handshake.rs`).
    pub async fn handle_rrc_reconfiguration(&mut self, ue_id: i32, pdu: OctetString) {
        if self.task_base.config.as_security_enabled {
            let Some(ctx) = self
                .ue_manager
                .try_find_ue_mut(ue_id)
                .filter(|c| c.as_security_activation_initiated())
            else {
                warn!(
                    "Refusing to establish a DRB for UE {ue_id}: AS security activation \
                     has not been initiated, so user data would cross the radio \
                     unprotected (TS 33.501 §6.6.1, TS 38.331 §5.3.1.2)"
                );
                // The NAS-PDUs it carried still go (#627). An unreadable list is
                // logged inside.
                let _ = self
                    .pass_on_refused_reconfigurations_nas_pdus(ue_id, pdu.data())
                    .await;
                return;
            };
            if !ctx.as_security_active() {
                // Kept until the SecurityModeCommand is answered: on a
                // SecurityModeFailure the UE could not read it (#700).
                ctx.reconfigurations_before_smc_answer.push(pdu.clone());
                info!(
                    "UE {ue_id}: configuring a DRB after the SecurityModeCommand, before \
                     its Complete, protected with the new keys (TS 38.331 §5.3.1.2)"
                );
            }
        }
        info!(
            "Sending RRC Reconfiguration to UE {} ({} bytes)",
            ue_id,
            pdu.len()
        );
        let pdu = self.with_srb2(ue_id, pdu);
        // What the UE is told its DRBs are, for a resume to restate (#671).
        let config = &self.task_base.config;
        if let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) {
            ctx.drb_mirror.apply_reconfiguration(pdu.data(), |psi| {
                crate::rls::task::drb_rlc_mode(config, psi)
            });
            // It can set up a DRB again, at COUNT 0
            if ctx.counter_check.take().is_some() {
                info!("UE[{ue_id}]: the counter check ends, its DRBs are reconfigured");
            }
        }
        self.send_rrc_message(ue_id, RrcChannel::DlDcch, pdu).await;
        // §5.3.5.5.9: a secondary cell is added by a reconfiguration too, and only
        // makes sense once the UE has a DRB-bearing configuration to add it to.
        // No-op unless one is configured.
        self.send_scell_configuration(ue_id).await;
        // §5.3.5.13: candidates are configured by a reconfiguration too, and the
        // UE needs a serving configuration to compare them against. No-op unless
        // armed (issue #160).
        self.send_conditional_handover_configuration(ue_id).await;
    }

    /// Passes on the NAS PDUs of an RRCReconfiguration refused before AS security
    /// (nextgsim #627), each in a DLInformationTransfer, in the order listed, as
    /// they went before they rode the reconfiguration: TS 38.413 §8.2.2.2 has the
    /// NG-RAN node "pass it to the UE" whatever happens to the bearers.
    ///
    /// Only the `dedicatedNAS-MessageList` is read, so what can be delivered is
    /// not lost to the parse of some other field. When the list cannot be read
    /// at all (the bytes do not decode), nothing can be passed on: that is
    /// logged, with the UE and the codec error and no key material, and
    /// returned. Returns how many NAS PDUs were passed on.
    async fn pass_on_refused_reconfigurations_nas_pdus(
        &mut self,
        ue_id: i32,
        pdu: &[u8],
    ) -> Result<usize, RrcReconfigurationError> {
        let nas_pdus = read_dedicated_nas_message_list(pdu).inspect_err(|e| {
            warn!(
                "UE {ue_id}: the refused RRCReconfiguration does not decode, so \
                 the NAS PDUs it may carry cannot be passed to the UE: {e}"
            );
        })?;
        let passed = nas_pdus.len();
        for nas in nas_pdus {
            self.handle_nas_delivery(ue_id, OctetString::from(nas))
                .await;
        }
        Ok(passed)
    }

    /// Deliver a NAS PDU to the UE in a DLInformationTransfer.
    ///
    /// Public because it is a real message-handler entry point the in-process
    /// cross-end test drives (`tests/src/rrc_handshake.rs`).
    pub async fn handle_nas_delivery(&mut self, ue_id: i32, nas_pdu: OctetString) {
        let ctx = match self.ue_manager.try_find_ue(ue_id) {
            Some(c) => c,
            None => {
                warn!("NAS delivery for unknown UE[{}]", ue_id);
                return;
            }
        };

        if !ctx.is_connected() {
            warn!("NAS delivery for non-connected UE[{}]", ue_id);
            return;
        }

        let Some(dl_info_transfer) = Self::build_dl_information_transfer(&nas_pdu) else {
            error!(
                "Not delivering {} NAS octets to UE[{}]: the DLInformationTransfer \
                 could not be encoded",
                nas_pdu.len(),
                ue_id
            );
            return;
        };
        // On SRB1 while the UE has no SRB2, see `send_rrc_now`
        self.send_rrc_message(
            ue_id,
            RrcChannel::DlDcchSrb2,
            OctetString::from_slice(&dl_info_transfer),
        )
        .await;
    }

    /// Builds the downlink NAS transport PDU delivered to the UE: a real
    /// UPER DL-DCCH `DLInformationTransfer` (TS 38.331 §5.7.1 / §6.2.1).
    ///
    /// Returns `None` when the encode fails. The legacy bespoke
    /// `[0x04, 0x00, 0x00, NAS…]` fallback is gone with issue #151: the UE now
    /// dispatches on the decoded message, so that framing would be delivered to
    /// nothing — and a NAS PDU that silently reaches no handler is worse than a
    /// delivery the caller can report.
    fn build_dl_information_transfer(nas_pdu: &OctetString) -> Option<Vec<u8>> {
        match encode_dl_information_transfer(&DlInformationTransferParams {
            rrc_transaction_id: 0,
            dedicated_nas_message: Some(nas_pdu.data().to_vec()),
        }) {
            Ok(bytes) => Some(bytes),
            Err(e) => {
                error!("Failed to encode typed DLInformationTransfer: {}", e);
                None
            }
        }
    }

    /// Handles a decoded `RRCReestablishmentRequest` (TS 38.331 §5.3.7.2).
    ///
    /// The identity and `shortMAC-I` come from the ASN.1 decode. On a failed or
    /// unresolvable verification the gNB answers with an `RRCSetup` per §5.3.3.1
    /// rather than reestablishing a UE it cannot authenticate.
    async fn handle_rrc_reestablishment_request(
        &mut self,
        ue_id: i32,
        request: &RrcReestablishmentRequestData,
        data: &OctetString,
        redcap: bool,
    ) {
        info!(
            "RRC Reestablishment Request on UE[{}]: c_rnti={:#06x}, pci={}, \
             shortMAC-I={:#06x}, cause={:?}",
            ue_id,
            request.ue_identity.c_rnti,
            request.ue_identity.phys_cell_id,
            request.ue_identity.short_mac_i,
            request.reestablishment_cause
        );

        let presented = ReestablishmentRequest {
            c_rnti: request.ue_identity.c_rnti,
            phys_cell_id: request.ue_identity.phys_cell_id,
            short_mac_i: request.ue_identity.short_mac_i,
            cause: request.reestablishment_cause,
            target_cell_identity: self.cell_identity(),
        };

        match self
            .connection_manager
            .process_rrc_reestablishment_request(&mut self.ue_manager, &presented)
        {
            Ok(result) => {
                // The request can arrive under an RLS id other than the context's:
                // a UE that lost its RLS context (a pause, or a gNB that dropped it
                // on a heartbeat timeout) is heard again under a new id. The reply
                // and everything after must reach the UE where it is now, so RLS
                // rebinds the new id to the context's (the #324 mechanism).
                // Answering on the old id sent the RRCReestablishment to an
                // address the UE no longer had (#285 run).
                // Bindings an earlier request left pending stay: one of them may
                // be the genuine UE's, and a replay must not displace it. The
                // first id whose Complete verifies wins (#414).
                let reply_to = if result.ue_id != ue_id {
                    info!(
                        "RRC Reestablishment of UE[{}] heard under RLS UE[{}]: answered there, \
                         bound on a verified RRCReestablishmentComplete",
                        result.ue_id, ue_id
                    );
                    if self.ue_manager.delete_ue(ue_id).is_some() {
                        debug!("Discarded the transient context on UE[{ue_id}]");
                    }
                    self.pending_reestablishment_binds
                        .insert(ue_id, (result.ue_id, std::time::Instant::now()));
                    ue_id
                } else {
                    result.ue_id
                };
                // #414: nothing of the context changes on the request. The keys
                // are re-derived into a pending slot (the same ones again for a
                // later request: the derivation is from the unchanged KgNB);
                // the context's keys, SRB1 COUNTs and state wait for a Complete
                // that verifies under them (TS 38.331 §5.3.7.5, TS 33.501 §6.11).
                let pci = phys_cell_id_from_nci(self.task_base.config.nci);
                let arfcn = self.task_base.config.dl_arfcn;
                let Some(ctx) = self.ue_manager.try_find_ue_mut(result.ue_id) else {
                    return;
                };
                let fresh = ctx
                    .pending_reestablishment
                    .as_ref()
                    .is_none_or(|p| p.since.elapsed() > REESTABLISHMENT_BIND_TIMEOUT);
                if fresh {
                    let security = ctx
                        .reestablishment_security
                        .as_ref()
                        .filter(|_| ctx.as_security_active())
                        .map(|sec| rekeyed_security(sec, pci, arfcn));
                    ctx.pending_reestablishment = Some(PendingReestablishment {
                        security,
                        transaction_id: result.transaction_id,
                        since: std::time::Instant::now(),
                    });
                }
                // §5.3.7.5: the RRCReestablishment is integrity protected with the
                // re-derived K_RRCint at the re-established SRB1's DL COUNT 0, and
                // NOT ciphered (#285).
                let pdu = match ctx
                    .pending_reestablishment
                    .as_ref()
                    .and_then(|p| p.security.as_ref())
                    .filter(|_| self.task_base.config.as_security_enabled)
                {
                    Some(sec) => {
                        let Ok(srb) = nextgsim_pdcp::SrbSecurity::new(
                            sec.k_rrc_enc,
                            sec.k_rrc_int,
                            sec.ciphering_alg_id,
                            sec.integrity_alg_id,
                        ) else {
                            error!(
                                "RRCReestablishment for UE[{}] not sent: its re-derived \
                                 security state is unusable",
                                result.ue_id
                            );
                            return;
                        };
                        OctetString::from_slice(&srb.protect_integrity_only(
                            0,
                            SRB1_PDCP_BEARER,
                            PDCP_DIRECTION_DOWNLINK,
                            result.rrc_reestablishment_pdu.data(),
                        ))
                    }
                    None => result.rrc_reestablishment_pdu,
                };
                self.send_rrc_pdu(reply_to, result.channel, pdu).await;
            }
            Err(rejection) if rejection.falls_back_to_setup() => {
                // §5.3.3.1: the network falls back to RRCSetup. The transport-level
                // ue_id is the only identity available for a UE whose stored
                // context could not be resolved, so the setup runs on that.
                //
                // An old context on that ue_id goes: §5.3.7.5 has the UE start a new
                // connection.
                info!("RRCSetup fallback for UE[{ue_id}] after {rejection:?} (TS 38.331 §5.3.3.1)");
                self.start_rrc_setup(ue_id, 0, false, CAUSE_NOT_AVAILABLE, redcap, data)
                    .await;
            }
            Err(rejection) => {
                warn!(
                    "RRC Reestablishment Request from UE[{}] answered with nothing: {:?}",
                    ue_id, rejection
                );
            }
        }
    }

    /// Deliver the SecurityModeCommand on SRB1 (TS 38.331 §5.3.4): integrity
    /// protected and NOT ciphered (§5.3.4.2), so the UE can verify it with the
    /// keys it is about to derive (issue #31).
    ///
    /// When it went out protected, the answer is a SecurityModeComplete integrity
    /// protected at UL COUNT 0 or a SecurityModeFailure, and DOWNLINK protection
    /// starts now: TS 33.501 §6.7.4, "RRC downlink ciphering (encryption) at the
    /// gNB/ng-eNB shall start after sending the AS security mode command message"
    /// (#285). The Registration Accept the AMF sends right behind the command must
    /// already be protected.
    ///
    /// Public because it is a real message-handler entry point the in-process
    /// cross-end test drives (`tests/src/rrc_handshake.rs`).
    pub async fn handle_security_mode_command(&mut self, ue_id: i32, pdu: OctetString) {
        info!(
            "Sending RRC SecurityModeCommand to UE {} ({} bytes)",
            ue_id,
            pdu.len()
        );
        let original_len = pdu.len();
        let pdu = self.protect_security_mode_command(ue_id, pdu);
        if pdu.len() > original_len {
            if let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) {
                ctx.smc_awaiting_answer = true;
                ctx.smc_complete_verified = false;
                // The answer is awaited from now, for SECURITY_MODE_ANSWER_GUARD (#704)
                ctx.smc_sent_at = Some(std::time::Instant::now());
            }
            // Sent first, unprotected by the DL path (the command carries its own
            // MAC-I at DL COUNT 0); every later DL-DCCH PDU is protected.
            self.send_rrc_message(ue_id, RrcChannel::DlDcch, pdu).await;
            if let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) {
                ctx.dl_protection_active = true;
            }
        } else {
            self.send_rrc_message(ue_id, RrcChannel::DlDcch, pdu).await;
        }
    }

    /// Re-keys SRB1 to KgNB* ([`rekeyed_security`]) and tells the NGAP task, which re-keys the AS
    /// context and the DRBs (#325).
    async fn rekey_srb1(&mut self, ue_id: i32, pci: u16, why: &str) {
        let arfcn = self.task_base.config.dl_arfcn;
        let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) else {
            return;
        };
        let Some(sec) = ctx.reestablishment_security.as_mut() else {
            return;
        };
        *sec = rekeyed_security(sec, pci, arfcn);
        let kgnb_star = sec.kgnb;
        info!(
            "UE[{ue_id}]: {why} re-keyed SRB1 from KgNB* (PCI {pci}, ARFCN-DL {arfcn}, NCC \
             {})",
            sec.next_hop_chaining_count
        );
        let _ = self
            .task_base
            .ngap_tx
            .send(NgapMessage::AsKeyRefreshed {
                ue_id,
                kgnb: kgnb_star,
            })
            .await;
    }

    /// Records the AS security material a re-establishment is verified against
    /// (TS 38.331 §5.3.7.2), handed over by the NGAP task when it derives the AS
    /// keys at Initial Context Setup.
    ///
    /// A UE with no context yet is skipped rather than given a fresh one: the
    /// material belongs to a connection the RRC task already knows about, and
    /// inventing a context around it would be a context nothing established.
    ///
    /// Public because it is a real message-handler entry point the in-process
    /// cross-end test drives (`tests/src/rrc_handshake.rs`).
    pub fn handle_as_security_for_reestablishment(
        &mut self,
        ue_id: i32,
        security: ReestablishmentSecurity,
    ) {
        match self.ue_manager.try_find_ue_mut(ue_id) {
            Some(ctx) => {
                debug!(
                    "Recorded re-establishment security for UE[{}]: c_rnti={:#06x}, \
                     pci={}, ncc={}",
                    ue_id, security.c_rnti, security.phys_cell_id, security.next_hop_chaining_count
                );
                ctx.set_reestablishment_security(security);
            }
            None => warn!(
                "Dropping re-establishment security for UE[{}]: no RRC context",
                ue_id
            ),
        }
    }

    /// Stores the {NH, NCC} pair of a Path Switch Request Acknowledge for the next key
    /// of the UE (TS 33.501 §6.9.2.3.2, #897).
    ///
    /// Not for a UE that was suspended before it came: the UE has the NCC for its resume
    /// already. The AMF counts on, so its next pair serves as well.
    ///
    /// Public because it is a real message-handler entry point the in-process
    /// cross-end test drives (`tests/src/rrc_handshake.rs`).
    pub fn store_next_hop(&mut self, ue_id: i32, next_hop: NextHop) {
        let stored = self
            .ue_manager
            .try_find_ue_mut(ue_id)
            .is_some_and(|ctx| ctx.store_next_hop(next_hop));
        if stored {
            info!(
                "UE[{ue_id}]: the NH of NCC {} is stored for its next key",
                next_hop.ncc
            );
        } else {
            info!("UE[{ue_id}] has no connection with keys: its new NH is not stored");
        }
    }

    /// The 36-bit NR Cell Identity of this gNB's cell, the third input of the
    /// `VarShortMAC-Input` (TS 38.331 §5.3.7.4). `nci` is the 36-bit NR Cell
    /// Identity from the configuration.
    fn cell_identity(&self) -> u64 {
        self.task_base.config.nci & 0xF_FFFF_FFFF
    }

    /// Handles an `RRCReestablishmentComplete` (TS 38.331 §5.3.7.4).
    ///
    /// `transaction_id` comes from the typed dispatch. The bespoke-framing
    /// fallback that read it from `bytes[1]` is gone: that byte is
    /// `RRCReestablishmentComplete-IEs` content, not the tid (issue #151).
    async fn handle_rrc_reestablishment_complete(&mut self, ue_id: i32, transaction_id: u8) {
        info!(
            "RRC Reestablishment Complete from UE[{}], tid={}",
            ue_id, transaction_id
        );

        if let Some(result) = self
            .connection_manager
            .process_rrc_reestablishment_complete(&mut self.ue_manager, ue_id, transaction_id)
        {
            self.forget_mobility_configuration(ue_id);
            // If there's a NAS PDU, forward it to NGAP
            if let Some(nas_pdu) = result.nas_pdu {
                self.send_uplink_nas_delivery(result.ue_id, nas_pdu).await;
            }
        }
    }

    /// Handles an `RRCResumeRequest` (UL-CCCH) or `RRCResumeRequest1` (UL-CCCH1).
    ///
    /// The request is **decoded**, not sampled: before issue #38 this read
    /// `bytes.get(1)` as a resume cause and ignored the `I-RNTI` and `resumeMAC-I`
    /// entirely, so the gNB fabricated a context for whatever asked. Now the I-RNTI
    /// selects a stored context and the `resumeMAC-I` authenticates it
    /// (TS 38.331 §5.3.13.3).
    ///
    /// Both message forms are accepted because which one the UE sends depends on
    /// SIB1's `useFullResumeID`, not on the network: `RRCResumeRequest1` carries the
    /// full 40-bit identity and is tried first, because a UL-CCCH1 message decoded as
    /// UL-CCCH would yield a plausible-looking but wrong short identity.
    ///
    /// A UE whose context is not found or not verified gets an RRCSetup (§5.3.3.1).
    async fn handle_rrc_resume_request(&mut self, ue_id: i32, data: &OctetString, redcap: bool) {
        let bytes = data.data();
        let presented = if let Ok(full) = decode_rrc_resume_request1(bytes) {
            Some(ResumeRequestPresented {
                identity: SuspendedIdentity::Full(full.resume_identity),
                resume_mac_i: full.resume_mac_i,
                cause: full.resume_cause as u8,
                resuming_cell_identity: self.cell_identity(),
            })
        } else if let Ok(short) = decode_rrc_resume_request(bytes) {
            Some(ResumeRequestPresented {
                identity: SuspendedIdentity::Short(short.resume_identity),
                resume_mac_i: short.resume_mac_i,
                cause: short.resume_cause as u8,
                resuming_cell_identity: self.cell_identity(),
            })
        } else {
            None
        };

        let Some(presented) = presented else {
            // Not decodable at all. Refused rather than guessed at: the old
            // byte-sampling path is exactly what let an unauthenticated resume
            // through, and a UE whose request we cannot read has to fall back to
            // `RRCSetup` (§5.3.13.3).
            warn!(
                "Discarding an undecodable RRCResumeRequest from UE[{ue_id}] ({} bytes); \
                 the UE must fall back to RRCSetup",
                bytes.len()
            );
            return;
        };

        info!(
            "RRC Resume Request from UE[{ue_id}]: identity={:?}, cause={}",
            presented.identity, presented.cause
        );

        // The resumed UE's A3 reporting configuration (issue #170): its `RRCResume`
        // sets `fullConfig`, which releases whatever measurement configuration it
        // had, so the resume has to supply one or the UE resumes measuring nothing.
        let meas_config = a3_meas_config_params(&self.task_base.config);
        match self.connection_manager.process_rrc_resume_request(
            &mut self.ue_manager,
            presented,
            meas_config,
        ) {
            Ok(result) => {
                // Before the RRCResume, so that it reaches the UE where it is now (#928)
                if result.ue_id != ue_id {
                    info!("UE[{ue_id}] resumes the connection of UE[{}]", result.ue_id);
                    self.rebind_ue(ue_id, result.ue_id).await;
                }
                self.ran_paging.answered(result.ue_id);
                if let Some(ctx) = self.ue_manager.try_find_ue_mut(result.ue_id) {
                    ctx.redcap_indicated = Some(redcap);
                }
                // The resumeMAC-I verified with the old key. The RRCResume and all
                // after it run on the keys of a new KgNB (TS 33.501 §6.8.2.1.3,
                // #922).
                let pci = phys_cell_id_from_nci(self.cell_identity());
                self.rekey_srb1(result.ue_id, pci, "the RRC resume").await;
                self.send_rrc_message(result.ue_id, result.channel, result.rrc_resume_pdu)
                    .await;
            }
            Err(rejection @ ResumeRejection::CellBarred) => {
                // The cell is off the air, so it sends nothing, RRCReject included (#336).
                warn!(
                    "{}; not answered",
                    refused_resume(ue_id, &presented, rejection)
                );
            }
            Err(
                rejection @ (ResumeRejection::MacIMismatch | ResumeRejection::MacIUncomputable(_)),
            ) if self.ue_manager.is_suspended(ue_id) => {
                // The context under this id stays for the UE that can prove itself, so
                // the sender of this request gets another id and its RRCSetup there.
                warn!(
                    "{}; that id is of a suspended UE",
                    refused_resume(ue_id, &presented, rejection)
                );
                self.ask_for_a_new_id(ue_id, redcap, data).await;
            }
            Err(rejection) => {
                warn!(
                    "{}; sending RRCSetup",
                    refused_resume(ue_id, &presented, rejection)
                );
                let cause = establishment_cause_of_resume(presented.cause);
                self.start_rrc_setup(ue_id, 0, false, cause, redcap, data)
                    .await;
            }
        }
    }

    /// Suspends a UE to RRC_INACTIVE (TS 38.331 §5.3.8.3, issue #38).
    ///
    /// A UE that cannot be suspended safely is released through the AMF (TS 23.502
    /// §4.2.6) — see [`RrcConnectionManager::initiate_rrc_suspend`] for what "safely"
    /// excludes.
    async fn handle_suspend_ue(&mut self, ue_id: i32, params: SuspendParams) {
        if self
            .ue_manager
            .try_find_ue(ue_id)
            .is_some_and(|ctx| ctx.new_kgnb.is_some() || ctx.pending_key_change.is_some())
        {
            warn!("UE[{ue_id}]: its key is being changed, so it is not suspended now");
            return;
        }
        // In RRC_INACTIVE the UE may be out of range; it returns with a resume.
        if self.cancel_radio_link_guard(ue_id, "the UE is suspended") {
            self.forget_lost_ue(ue_id).await;
        }
        let cell_identity = self.cell_identity();
        if let Some(result) = self.connection_manager.initiate_rrc_suspend(
            &mut self.ue_manager,
            ue_id,
            cell_identity,
            params,
        ) {
            // Protected already, with the context that is now in the suspended store
            self.send_rrc_pdu(result.ue_id, result.channel, result.rrc_release_pdu)
                .await;
            // The RRCResume carries fullConfig, which releases both (#933).
            self.forget_mobility_configuration(ue_id);
            // After the RRCRelease, so that no packet follows it.
            let msg = RlsMessage::UeInactivity {
                ue_id,
                inactive: true,
            };
            if let Err(e) = self.task_base.rls_tx.send(msg).await {
                error!("RLS not told that UE[{ue_id}] is in RRC_INACTIVE: {e}");
            }
            self.tell_ngap_inactivity(ue_id, true).await;
            return;
        }
        if !self
            .ue_manager
            .try_find_ue(ue_id)
            .is_some_and(RrcUeContext::is_connected)
        {
            warn!("UE[{ue_id}] is not in RRC_CONNECTED, so it is not suspended");
            return;
        }
        // The AMF has to know: it would go on with a UE that is in RRC_IDLE (#931).
        warn!("UE[{ue_id}] could not be suspended; asking the AMF for its release instead");
        let msg = NgapMessage::UeContextReleaseRequest {
            ue_id,
            cause: UeReleaseRequestCause::RanOriginated,
        };
        if let Err(e) = self.task_base.ngap_tx.send(msg).await {
            error!("UE[{ue_id}]: could not ask NGAP for the release: {e}");
        }
    }

    /// Handles an `RRCResumeComplete` (TS 38.331 §5.3.13.4).
    ///
    /// Both the transaction identifier and the piggybacked NAS come from the
    /// decoded message. They used to be sliced out of the bespoke framing as
    /// `bytes[1]` and `bytes[3..]` -- offsets that hold IE content in a real
    /// message, so a conformant peer's resume delivered a mangled NAS PDU and a
    /// transaction identifier that was never the tid (issue #151).
    async fn handle_rrc_resume_complete(&mut self, ue_id: i32, complete: &RrcResumeCompleteData) {
        let transaction_id = complete.rrc_transaction_id;
        let nas_pdu = complete
            .dedicated_nas_message
            .as_ref()
            .map(|nas| OctetString::from_slice(nas));

        info!(
            "RRC Resume Complete from UE[{}], tid={}, nas={}",
            ue_id,
            transaction_id,
            nas_pdu.as_ref().map_or(0, OctetString::len)
        );

        if let Some(result) = self.connection_manager.process_rrc_resume_complete(
            &mut self.ue_manager,
            ue_id,
            transaction_id,
            nas_pdu,
        ) {
            self.tell_ngap_inactivity(result.ue_id, false).await;
            // If there's a NAS PDU, forward it to NGAP as uplink NAS
            if let Some(nas_pdu) = result.nas_pdu {
                self.send_uplink_nas_delivery(result.ue_id, nas_pdu).await;
            }
            for msg in self.ran_paging.take(result.ue_id) {
                self.deliver_signalling(msg).await;
            }
            // After all of them: of two new keys the UE has the second
            Box::pin(self.change_waiting_keys()).await;
        }
    }

    /// Signalling of the AMF for a UE: a UE in RRC_INACTIVE is paged, and gets it once it
    /// has resumed (TS 38.300 §9.2.2.1).
    pub async fn handle_ue_signalling(&mut self, msg: RrcMessage) {
        let (RrcMessage::NasDelivery { ue_id, .. }
        | RrcMessage::RrcReconfiguration { ue_id, .. }
        | RrcMessage::UeCapabilityEnquiry { ue_id }
        | RrcMessage::UeRadioCapability { ue_id, .. }
        | RrcMessage::ChangeKgnb { ue_id, .. }) = &msg
        else {
            error!("Not signalling for a UE; dropped");
            return;
        };
        let ue_id = *ue_id;
        let resuming = self
            .ue_manager
            .try_find_ue(ue_id)
            .is_some_and(RrcUeContext::is_resuming);
        if !resuming && !self.ue_manager.is_suspended(ue_id) {
            self.deliver_signalling(msg).await;
            Box::pin(self.change_waiting_keys()).await;
            return;
        }
        if let Err(msg) = self.ran_paging.hold(ue_id, msg) {
            warn!("UE[{ue_id}] in RRC_INACTIVE: a downlink message is dropped, not held");
            self.report_undelivered(ue_id, vec![msg], UeReleaseRequestCause::RanPagingFailure)
                .await;
            return;
        }
        self.page_in_ran(ue_id);
    }

    /// Sends the UE what [`Self::handle_ue_signalling`] takes.
    async fn deliver_signalling(&mut self, msg: RrcMessage) {
        match msg {
            RrcMessage::NasDelivery { ue_id, pdu } => self.handle_nas_delivery(ue_id, pdu).await,
            RrcMessage::RrcReconfiguration { ue_id, pdu } => {
                self.handle_rrc_reconfiguration(ue_id, pdu).await;
            }
            RrcMessage::UeCapabilityEnquiry { ue_id } => {
                self.send_ue_capability_enquiry(ue_id).await;
            }
            RrcMessage::UeRadioCapability {
                ue_id,
                ue_radio_capability,
            } => {
                self.apply_core_network_ue_radio_capability(ue_id, &ue_radio_capability)
                    .await;
            }
            RrcMessage::ChangeKgnb {
                ue_id,
                change,
                kgnb,
            } => {
                let not_used = match self.ue_manager.try_find_ue_mut(ue_id) {
                    Some(ctx) => ctx.new_kgnb.replace(NewKgnb { change, kgnb }),
                    None => Some(NewKgnb { change, kgnb }),
                };
                if let Some(old) = not_used {
                    self.report_key_change(ue_id, Some(old.change), None).await;
                }
            }
            _ => {}
        }
    }

    /// Pages `ue_id` by its I-RNTI, if it is in RRC_INACTIVE and not paged already.
    fn page_in_ran(&mut self, ue_id: i32) {
        let Some(i_rnti) = self.ue_manager.i_rnti_of(ue_id) else {
            return;
        };
        if !self.ran_paging.is_page_due(ue_id) {
            return;
        }
        let [_, _, _, i_rnti @ ..] = i_rnti.to_be_bytes();
        let record = PagingRecordParams {
            ue_identity: PagedUeIdentity::FullIRnti(i_rnti),
            ..PagingRecordParams::five_g_s_tmsi([0; FIVE_G_S_TMSI_LEN])
        };
        let pdu = match encode_paging(&[record]) {
            Ok(pdu) => pdu,
            Err(e) => {
                error!("UE[{ue_id}]: could not encode the RAN Paging: {e}");
                return;
            }
        };
        info!("UE[{ue_id}] is in RRC_INACTIVE and has downlink waiting; paging it");
        let cycle = self.paging_cycle(None).t();
        self.ran_paging
            .page(ue_id, pdu, cycle, self.task_base.rls_tx.clone());
    }

    /// Gives up every UE that has not answered its RAN paging at `now`. What waited is
    /// reported to the AMF, and NGAP asks for the release (TS 23.501 §5.3.3.2.5; with only
    /// user data waiting, that is this gNB's choice). Run from the RRC task's sweep.
    async fn expire_ran_paging(&mut self, now: std::time::Instant) {
        for (ue_id, held) in self.ran_paging.take_unanswered(now) {
            info!("UE[{ue_id}] in RRC_INACTIVE does not answer the RAN paging");
            let cause = UeReleaseRequestCause::RanPagingFailure;
            self.report_undelivered(ue_id, held, cause).await;
            let msg = NgapMessage::UeContextReleaseRequest { ue_id, cause };
            if let Err(e) = self.task_base.ngap_tx.send(msg).await {
                error!("UE[{ue_id}]: could not ask NGAP for the release: {e}");
            }
        }
    }

    /// Reports the NAS PDUs and new keys in `held`, which the UE did not get, to NGAP.
    async fn report_undelivered(
        &self,
        ue_id: i32,
        held: Vec<RrcMessage>,
        cause: UeReleaseRequestCause,
    ) {
        for msg in held {
            let nas_pdus = match msg {
                RrcMessage::NasDelivery { pdu, .. } => vec![pdu],
                RrcMessage::RrcReconfiguration { pdu, .. } => {
                    read_dedicated_nas_message_list(pdu.data())
                        .unwrap_or_default()
                        .into_iter()
                        .map(OctetString::from)
                        .collect()
                }
                RrcMessage::ChangeKgnb { change, .. } => {
                    self.report_key_change(ue_id, Some(change), None).await;
                    Vec::new()
                }
                _ => Vec::new(),
            };
            for pdu in nas_pdus {
                let msg = NgapMessage::NasNotDelivered { ue_id, pdu, cause };
                if let Err(e) = self.task_base.ngap_tx.send(msg).await {
                    error!("UE[{ue_id}]: a NAS non-delivery is not reported: {e}");
                }
            }
        }
    }

    /// Tells NGAP that the UE went to RRC_INACTIVE or came back.
    async fn tell_ngap_inactivity(&self, ue_id: i32, inactive: bool) {
        let msg = NgapMessage::UeInactivity { ue_id, inactive };
        if let Err(e) = self.task_base.ngap_tx.send(msg).await {
            warn!("NGAP not told of the RRC state of UE[{ue_id}]: {e}");
        }
    }

    /// Tell RLS to release `ue_id`'s DRB L2 entities (#315): a new RRC connection
    /// and a released one both leave no DRB behind (TS 38.331 §5.3.3.4,
    /// §5.3.11), so the next DRB starts at COUNT 0 on both ends.
    async fn release_ue_drbs(&self, ue_id: i32) {
        if let Err(e) = self
            .task_base
            .rls_tx
            .send(RlsMessage::ReleaseUeDrbs { ue_id })
            .await
        {
            warn!("Failed to release UE[{ue_id}]'s DRB entities on RLS: {e}");
        }
    }

    /// Releases the RRC connection of a UE. With `wait_time` the UE makes no new
    /// attempt for that many seconds (TS 38.331 §5.3.8.3).
    ///
    /// The context of a UE in RRC_INACTIVE is dropped too, so a later resume is answered as
    /// an unknown one. The UE is not paged for an RRCRelease (TS 38.300 §9.2.2.1: "may").
    async fn handle_an_release(&mut self, ue_id: i32, wait_time: Option<u8>) {
        self.forget_connection(ue_id);
        if !self.ue_manager.discard_suspended_for_ue(ue_id).is_empty() {
            info!("UE[{ue_id}] is released in RRC_INACTIVE");
        }
        // A pending re-establishment goes with the connection; the release is
        // sent, not held (#414 review)
        if let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) {
            // The command with the new key went out before, so the UE reads the
            // release with that key, unless it is re-establishing.
            let new = ctx.pending_key_change.take();
            if let (Some(new), None) = (new, &ctx.pending_reestablishment) {
                ctx.set_reestablishment_security(new.security);
                ctx.reestablish_srb1_pdcp();
            }
            ctx.pending_reestablishment = None;
            ctx.held_downlink.clear();
        }
        if let Some(result) = self.connection_manager.initiate_rrc_release(
            &mut self.ue_manager,
            ue_id,
            release_cell_reselection_priorities(&self.task_base.config),
            wait_time,
        ) {
            self.send_rrc_message(result.ue_id, result.channel, result.rrc_release_pdu)
                .await;
        }
        self.ue_manager.delete_ue(ue_id);
        self.release_ue_drbs(ue_id).await;
    }

    /// The UE has released its SCells and its conditional handover candidates, and a
    /// handover that was under way is over: at a re-establishment (TS 38.331 §5.3.7.2),
    /// and at a resume with `fullConfig`.
    fn forget_mobility_configuration(&mut self, ue_id: i32) {
        self.scell_configured_ues.remove(&ue_id);
        self.cho_configured_ues.remove(&ue_id);
        self.handover_manager.remove_ue(ue_id);
    }

    /// Forgets what this task holds for the connection of `ue_id` outside its context:
    /// a new one under the same id starts without (#915).
    fn forget_connection(&mut self, ue_id: i32) {
        // D442S (#451): ids are reused; a released UE's consent override,
        // hold-off and pending hint outcome go with it.
        #[cfg(feature = "demo-d442s-sense-to-connect")]
        self.task_base.sensing_hints.forget_ue(ue_id);
        // A released handover-in admission (cancelled, failed, or released before
        // the UE arrived) is no longer awaited, so nothing can be bound to it
        // (#355 review).
        if self.pending_handover_arrivals.remove(&ue_id).is_some() {
            info!("UE[{ue_id}]: the pending handover arrival is withdrawn by the release");
        }
        self.pending_handover_drbs.remove(&ue_id);
        self.pending_handover_security.remove(&ue_id);
        self.forget_mobility_configuration(ue_id);
        self.relay_local_ue_ids.remove(&ue_id);
        self.cancel_radio_link_guard(ue_id, "the connection has ended");
        self.ran_paging.take(ue_id);
        self.handback_holds.remove(&ue_id);
        self.forbidden_neighbours.remove(&ue_id);
        self.pending_reestablishment_binds
            .retain(|rls, (context, _)| *context != ue_id && *rls != ue_id);
    }

    /// Handles `RrcMessage::Paging`: builds the TS 38.331 §5.3.2.2 `Paging`
    /// message from the NGAP-supplied 5G-S-TMSI and broadcasts it on PCCH.
    ///
    /// `ue_paging_tmsi` is the 48-bit 5G-S-TMSI serialised by the NGAP task
    /// (TS 23.003 §2.10.1: AMF Set ID + AMF Pointer packed into two octets,
    /// then the 32-bit 5G-TMSI). `tai_list_for_paging` is the set of served
    /// TAIs the NGAP layer already matched against this gNB's own TAI — it is
    /// what authorises the transmission, and it is not carried on the air
    /// interface: the RRC `Paging` message has no TAI member, because a UE
    /// reading PCCH is by definition in the cell.
    ///
    /// PAGING OCCASION (issue #99): the PDU is transmitted at the paged UE's
    /// paging frame, derived per TS 38.304 §7.1 from its 5G-S-TMSI and the DRX
    /// cycle. `drx_cycle_frames` is the NGAP `(default)PagingDRX` when the AMF
    /// signalled one, otherwise the cell's configured default paging cycle.
    ///
    /// The wait is up to `T` radio frames (2.56 s at rf256), which is realistic
    /// MT latency and is why this changes the timing of anything that pages. It is
    /// spawned rather than awaited inline, because holding the RRC task for up to
    /// 2.5 s would stall every other UE's signalling behind one paging.
    ///
    /// Public because it is a real message-handler entry point also driven
    /// directly by the in-process strict-peer harness
    /// (`tests/src/paging_mt_service_request.rs`).
    ///
    /// Returns the schedule it actually used, or `None` when the paging was
    /// dropped (issue #299). The schedule is computed from a clock read made
    /// inside this call, so a caller that computes its own from a separate
    /// `current_sfn()` read can disagree with it by a whole DRX cycle whenever a
    /// 10 ms frame boundary falls between the two reads: the caller sees the
    /// occasion "now" while this call defers to the next one, T frames later.
    /// Anything that needs to know when the PCCH goes out must use this value.
    pub async fn handle_paging(
        &mut self,
        ue_paging_tmsi: Vec<u8>,
        tai_list_for_paging: Vec<u8>,
        drx_cycle_frames: Option<u16>,
        extended_drx: Option<ExtendedDrx>,
    ) -> Option<PagingSchedule> {
        let s_tmsi: [u8; FIVE_G_S_TMSI_LEN] = match ue_paging_tmsi.as_slice().try_into() {
            Ok(tmsi) => tmsi,
            Err(_) => {
                warn!(
                    "Paging dropped: 5G-S-TMSI is {} octets, expected {}",
                    ue_paging_tmsi.len(),
                    FIVE_G_S_TMSI_LEN
                );
                return None;
            }
        };

        let pdu = match encode_paging(&[PagingRecordParams::five_g_s_tmsi(s_tmsi)]) {
            Ok(pdu) => pdu,
            Err(e) => {
                error!("Failed to encode PCCH Paging: {e}");
                return None;
            }
        };

        // A cell that does not allow it in its SIB1 has no UE that uses it (TS 38.304 §7.4).
        let extended_drx = extended_drx.filter(|_| self.task_base.config.edrx_allowed_idle);
        let now = frame_clock::current_frame();
        let Some(schedule) = self.schedule_paging(&s_tmsi, drx_cycle_frames, extended_drx, now)
        else {
            warn!(
                "Paging dropped: the Paging Time Window has no paging frame ({})",
                extended_drx.map_or_else(String::new, |drx| drx.to_string())
            );
            return None;
        };
        if let Some(drx) = extended_drx {
            info!(
                "PCCH Paging in extended DRX: {drx}, waiting {} ms",
                schedule.delay.as_millis()
            );
        }

        info!(
            "PCCH Paging for 5G-S-TMSI {:02x?} ({} served TAI(s) matched): UE_ID {}, \
             paging frame SFN {} (T={}), waiting {} ms",
            s_tmsi,
            tai_list_for_paging.len() / TAI_OCTETS,
            schedule.ue_id,
            schedule.paging_frame,
            schedule.t,
            schedule.delay.as_millis()
        );

        if schedule.delay.is_zero() {
            // Already in the occasion: transmit now rather than spawning a task
            // to sleep for nothing.
            self.broadcast_rrc_message(RrcChannel::Pcch, OctetString::from_slice(&pdu))
                .await;
            return Some(schedule);
        }

        // Deferred on its own task so the RRC task keeps serving other UEs. The
        // handle is a channel clone, so a paging in flight at shutdown simply
        // fails to send rather than blocking the shutdown.
        let rls_tx = self.task_base.rls_tx.clone();
        let delay = schedule.delay;
        let target_frame = schedule.paging_frame;
        tokio::spawn(async move {
            tokio::time::sleep(delay).await;
            let msg = RlsMessage::BroadcastRrc {
                rrc_channel: RrcChannel::Pcch,
                pdu_id: 0,
                data: OctetString::from_slice(&pdu),
            };
            if let Err(e) = rls_tx.send(msg).await {
                error!("Failed to broadcast deferred PCCH Paging: {e}");
            } else {
                debug!(
                    "PCCH Paging transmitted at paging frame SFN {target_frame} \
                     (now SFN {})",
                    frame_clock::current_sfn()
                );
            }
        });
        Some(schedule)
    }

    /// Work out when a paged UE's next paging frame falls (TS 38.304 §7.1).
    ///
    /// Separated from the transmission so the decision is testable without a
    /// clock-dependent send: everything here is a pure function of the 5G-S-TMSI,
    /// the DRX cycles and the current frame. In extended DRX it waits for the Paging
    /// Time Window (TS 38.304 §7.4); `None` when that has no paging frame.
    /// `current_frame` is a parameter rather than read here so the whole mapping --
    /// identity and DRX cycle to paging frame and delay -- is deterministically
    /// testable. Reading the clock inside would make every assertion about it
    /// depend on when the test ran.
    pub fn schedule_paging(
        &self,
        s_tmsi: &[u8; FIVE_G_S_TMSI_LEN],
        drx_cycle_frames: Option<u16>,
        extended_drx: Option<ExtendedDrx>,
        current_frame: u64,
    ) -> Option<PagingSchedule> {
        let config = self.paging_cycle(drx_cycle_frames);
        let paging = PagingFrames::new(*s_tmsi, &config, extended_drx);
        let frame = paging.next_at_or_after(current_frame)?;
        // Frames ahead, not a clock difference: the delay has to follow from the
        // frame the caller passed, or the returned schedule would describe a
        // different instant from the frame it names.
        let frames_ahead = frame - current_frame;

        Some(PagingSchedule {
            ue_id: ue_id_from_s_tmsi(s_tmsi),
            t: paging.occasion().t(),
            paging_frame: (frame % u64::from(paging_occasion::SFN_CYCLE)) as u16,
            paging_frame_number: frame,
            delay: std::time::Duration::from_millis(frames_ahead * frame_clock::RADIO_FRAME_MS),
        })
    }

    /// The paging cycle in force: the one the AMF asked for, or the cell's default.
    fn paging_cycle(&self, drx_cycle_frames: Option<u16>) -> PagingCycleConfig {
        let t = drx_cycle_frames.unwrap_or(self.task_base.config.paging_default_cycle_frames);
        // An unusable T falls back to the cell default rather than dropping the
        // paging: a UE that is not paged at all is worse off than one paged on a
        // cycle the AMF did not ask for, and the mismatch is logged.
        PagingCycleConfig::with_default_spreading(t).unwrap_or_else(|e| {
            warn!(
                "Paging DRX cycle {t} unusable ({e}); falling back to {} frames",
                DEFAULT_PAGING_CYCLE_FRAMES
            );
            PagingCycleConfig::with_default_spreading(DEFAULT_PAGING_CYCLE_FRAMES)
                .expect("the built-in default paging cycle must be valid")
        })
    }

    // ====================================================================
    // SRB PDCP security inputs (TS 38.323 §5.8/§5.9, issue #31)
    //
    // These four values must match the UE's `SRB1_BEARER`, `DIRECTION_*` and
    // `SMC_PDCP_COUNT` exactly. A mismatch fails every MAC with no other symptom,
    // which is why they are named on both sides rather than inlined.
    // ====================================================================

    /// Integrity-protects a SecurityModeCommand (TS 38.331 §5.3.4.2, issue #31).
    ///
    /// Integrity only and COUNT 0: the command is not ciphered, because the UE has
    /// not yet confirmed it can decipher anything, and its COUNT is the first of
    /// the downlink sequence (`SMC_PDCP_COUNT` on the UE side — both ends must use
    /// the same value or the MAC fails with no other symptom).
    ///
    /// With AS security disabled, or before the keys arrive, the command goes out
    /// unprotected — which is the pre-#31 behaviour and what a UE with the switch
    /// off expects.
    fn protect_security_mode_command(&self, ue_id: i32, pdu: OctetString) -> OctetString {
        if !self.task_base.config.as_security_enabled {
            return pdu;
        }
        let Some(keys) = self
            .ue_manager
            .try_find_ue(ue_id)
            .and_then(|ctx| ctx.reestablishment_security.as_ref())
        else {
            warn!(
                "Sending SecurityModeCommand to UE[{ue_id}] UNPROTECTED: no AS \
                 security keys yet, so the UE cannot verify it"
            );
            return pdu;
        };
        // Integrity-only, so the ciphering key is irrelevant and the ciphering
        // identity is NEA0. Built explicitly rather than reusing the UE's full
        // state, because the command must NOT be ciphered (TS 38.331 §5.3.4.2).
        let Ok(integrity_only) =
            SrbSecurity::new([0u8; 16], keys.k_rrc_int, 0, keys.integrity_alg_id)
        else {
            warn!(
                "Sending SecurityModeCommand to UE[{ue_id}] UNPROTECTED: unusable \
                 integrity algorithm identity {}",
                keys.integrity_alg_id
            );
            return pdu;
        };
        OctetString::from_slice(&integrity_only.protect_integrity_only(
            GNB_SMC_PDCP_COUNT,
            SRB1_PDCP_BEARER,
            PDCP_DIRECTION_DOWNLINK,
            pdu.data(),
        ))
    }

    /// PDCP-protects a DL-DCCH PDU when AS security is active for the UE.
    ///
    /// Returns `None` only when the PDU must be DROPPED — an unusable security
    /// state for a UE whose security is active, or no context at all. Any other case returns the PDU,
    /// protected or not, so the pre-#31 path is byte-for-byte unchanged with the
    /// switch off.
    fn protect_dl_dcch(
        &mut self,
        ue_id: i32,
        channel: RrcChannel,
        data: OctetString,
    ) -> Option<OctetString> {
        if !self.task_base.config.as_security_enabled || !channel.is_dl_dcch() {
            return Some(data);
        }
        let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) else {
            warn!("Dropping DL-DCCH PDU for UE[{ue_id}]: it has no context to protect it with");
            return None;
        };
        let protected = if channel == RrcChannel::DlDcchSrb2 {
            ctx.protect_dl_srb2(data)
        } else {
            ctx.protect_dl_dcch(data)
        };
        if protected.is_none() {
            error!(
                "Dropping DL-DCCH PDU for UE[{ue_id}]: AS security is active but the \
                 security state is unusable"
            );
        }
        protected
    }

    /// PDCP-unprotects an UL-DCCH PDU when AS security is active for the UE.
    ///
    /// Returns `None` when the PDU must be **discarded**: a failed integrity check
    /// (TS 33.501 §6.5) or an unusable security state. The plaintext is never
    /// surfaced for a PDU that failed, so a caller cannot dispatch on it.
    ///
    /// This runs BEFORE dispatch, which it has to: the uplink dispatcher routes on
    /// `bytes[0] & 0x0F` of the PDU, and a ciphered PDU has no meaningful leading
    /// nibble.
    fn unprotect_ul_dcch(&mut self, ue_id: i32, data: &OctetString) -> Option<OctetString> {
        if !self.task_base.config.as_security_enabled {
            return Some(data.clone());
        }
        let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) else {
            return Some(data.clone());
        };
        if !ctx.as_security_active() {
            if ctx.smc_awaiting_answer {
                // TS 38.331 §5.3.4.3: the SecurityModeComplete is integrity
                // protected (UL COUNT 0) and NOT ciphered. A PDU whose trailing
                // MAC-I verifies is that Complete; anything else is passed on
                // unprotected -- a SecurityModeFailure is sent in the clear -- and
                // an unverified Complete fails the activation in its handler
                // (#285, #704). Only the verified Complete ends the wait: an
                // unprotected PDU the UE sent before it read the command is
                // passed on and leaves the Complete still to come (#704).
                if let Some(sec) = ctx.srb_security() {
                    if let Ok(body) = sec.verify_integrity_only(
                        0,
                        SRB1_PDCP_BEARER,
                        PDCP_DIRECTION_UPLINK,
                        data.data(),
                    ) {
                        ctx.smc_awaiting_answer = false;
                        ctx.smc_complete_verified = true;
                        // UL COUNT 0 is spent; the next protected UL PDU is COUNT 1.
                        ctx.ul_pdcp_received(0);
                        return Some(OctetString::from_slice(body));
                    }
                }
                // A Complete whose MAC-I is wrong: its handler fails the activation
                if let Some(body) = data.data().strip_prefix(&[0, 0]) {
                    if matches!(
                        dispatch_ul_dcch(body),
                        Ok(UlDcchMessage::SecurityModeComplete(_))
                    ) {
                        return Some(OctetString::from_slice(body));
                    }
                }
            }
            return Some(data.clone());
        }
        let Some(sec) = ctx.srb_security() else {
            error!(
                "Discarding UL-DCCH PDU from UE[{ue_id}]: AS security is active but \
                 the security state is unusable"
            );
            return None;
        };
        // The COUNT moves on only for a PDU that verifies: a damaged or forged
        // one is "considered as not received" (TS 38.323 §5.2.2.1, #924).
        let received = sec.receive(
            ctx.peek_ul_pdcp_count(),
            SRB1_PDCP_BEARER,
            PDCP_DIRECTION_UPLINK,
            data.data(),
        );
        if let Ok((count, _)) = &received {
            ctx.ul_pdcp_received(*count);
        }
        Self::verified_uplink(ctx, received)
    }

    /// [`Self::unprotect_ul_dcch`] for a PDU on SRB2 (#937). There is no SRB2 before AS
    /// security is active, so a PDU that comes then is discarded.
    fn unprotect_ul_srb2(&mut self, ue_id: i32, data: &OctetString) -> Option<OctetString> {
        let secured = self.task_base.config.as_security_enabled;
        let ctx = self.ue_manager.try_find_ue_mut(ue_id);
        let Some((ctx, srb2)) = ctx.and_then(|ctx| ctx.srb2.map(|srb2| (ctx, srb2))) else {
            warn!("Discarding a PDU on SRB2 from UE[{ue_id}], which has no SRB2");
            return None;
        };
        if !secured {
            return Some(data.clone());
        }
        let Some(sec) = ctx.srb_security().filter(|_| ctx.as_security_active()) else {
            warn!("Discarding a PDU on SRB2 from UE[{ue_id}]: no AS security is active");
            return None;
        };
        let received = sec.receive(
            srb2.ul,
            SRB2_PDCP_BEARER,
            PDCP_DIRECTION_UPLINK,
            data.data(),
        );
        if let Ok((count, _)) = &received {
            ctx.srb2 = Some(Srb2Counts {
                ul: count.wrapping_add(1),
                ..srb2
            });
        }
        Self::verified_uplink(ctx, received)
    }

    /// The plaintext of an uplink PDU on an SRB. One that fails integrity is counted.
    fn verified_uplink(
        ctx: &mut RrcUeContext,
        received: Result<(u32, Vec<u8>), SrbSecurityError>,
    ) -> Option<OctetString> {
        let ue_id = ctx.ue_id;
        match received {
            Ok((_, plain)) => Some(OctetString::from_slice(&plain)),
            Err(e @ SrbSecurityError::AlreadyReceived) => {
                debug!("Discarding UL-DCCH PDU from UE[{ue_id}]: {e}");
                None
            }
            Err(e) => {
                ctx.ul_integrity_failures += 1;
                warn!(
                    "Discarding UL-DCCH PDU from UE[{ue_id}]: integrity check failed \
                     ({e}), failure {} of this UE -- TS 33.501 §6.5",
                    ctx.ul_integrity_failures
                );
                None
            }
        }
    }

    async fn send_rrc_message(&mut self, ue_id: i32, channel: RrcChannel, data: OctetString) {
        self.send_rrc_message_to(ue_id, ue_id, channel, data).await;
    }

    /// Sends an RRC message protected with `context`'s SRB keys and COUNTs to
    /// the RLS id `rls_id`. They differ only for the RRCReestablishment to a UE
    /// heard under a new RLS id that is not bound yet (#406).
    async fn send_rrc_message_to(
        &mut self,
        context: i32,
        rls_id: i32,
        channel: RrcChannel,
        data: OctetString,
    ) {
        // A secured re-establishment of the context waits for its Complete:
        // the UE re-establishing runs SRB1 on the re-derived keys, and the
        // context keeps its current ones until the Complete proves the UE, so
        // the DL-DCCH message is held until then (#414 review, below).
        if channel.is_dl_dcch() {
            if self.hold_downlink(context, channel, &data) {
                return;
            }
            // Held messages of a re-establishment that has expired or
            // completed go first, in order: this one must not overtake them
            // (#422 review).
            for (channel, held) in self.take_stale_held_downlink(context) {
                self.send_rrc_now(context, context, channel, held).await;
            }
        }
        self.send_rrc_now(context, rls_id, channel, data).await;
    }

    /// Protects (DL-DCCH under AS security) and sends, with no hold. A message for SRB2
    /// goes on SRB1 when the UE has no SRB2 (TS 38.331 §6.2.2, DLInformationTransfer).
    async fn send_rrc_now(
        &mut self,
        context: i32,
        rls_id: i32,
        channel: RrcChannel,
        data: OctetString,
    ) {
        let has_srb2 = self
            .ue_manager
            .try_find_ue(context)
            .is_some_and(|ctx| ctx.srb2.is_some());
        let channel = match channel {
            RrcChannel::DlDcchSrb2 if !has_srb2 => RrcChannel::DlDcch,
            other => other,
        };
        // SRB PDCP protection on DL-DCCH once AS security is active for this UE
        // (TS 38.323 §5.8/§5.9, issue #31). Applied here because this is the single
        // downlink send point, so nothing can bypass it by calling a sibling.
        let data = match self.protect_dl_dcch(context, channel, data) {
            Some(protected) => protected,
            // The context vanished or the security state is unusable. Dropping is
            // the only safe answer: sending the PDU in the clear to a UE that is
            // deciphering would have it read plaintext as ciphertext, and it is a
            // security regression besides.
            None => return,
        };
        self.send_rrc_pdu(rls_id, channel, data).await;
    }

    /// Holds a DL-DCCH message for `context` while its key changes (#994), or while a
    /// secured re-establishment of it is pending and unexpired (#414 review); returns
    /// whether it did. What follows is on the second and holds for the first too.
    ///
    /// TS 38.331 §5.3.7.4: the re-establishing UE re-establishes SRB1's PDCP
    /// and expects the RRCReestablishment, integrity protected under the
    /// re-derived K_RRCint, as SRB1's next PDU (§5.3.7.5); after it, SRB1
    /// runs on the re-derived keys. The network's next DL in the procedure is
    /// after the RRCReestablishmentComplete (the RRCReconfiguration that
    /// resumes the radio bearers, §5.3.7.1). The context's current keys stay
    /// until the Complete verifies (TS 33.501 §6.11, #414), so a message sent
    /// in between, under them, could not verify at a genuinely re-establishing
    /// UE. The spec does not tell the network to hold; holding is what keeps
    /// both cases working: the genuine UE gets it under the new keys after
    /// the Complete, and a UE still on the old keys (a replayed request) gets
    /// it under those once the re-establishment expires, at most
    /// `REESTABLISHMENT_BIND_TIMEOUT` late.
    fn hold_downlink(&mut self, context: i32, channel: RrcChannel, data: &OctetString) -> bool {
        /// More would mean a stuck re-establishment; the expiry flushes them.
        const MAX_HELD: usize = 64;
        if !self.task_base.config.as_security_enabled {
            return false;
        }
        let Some(ctx) = self.ue_manager.try_find_ue_mut(context) else {
            return false;
        };
        let pending = ctx
            .pending_reestablishment
            .as_ref()
            .filter(|p| p.security.is_some() && p.since.elapsed() <= REESTABLISHMENT_BIND_TIMEOUT);
        if pending.is_none() && ctx.pending_key_change.is_none() {
            return false;
        }
        if ctx.held_downlink.len() >= MAX_HELD {
            warn!("UE[{context}]: {MAX_HELD} DL-DCCH messages held for the new key; the oldest is dropped");
            ctx.held_downlink.remove(0);
        }
        debug!("UE[{context}]: DL-DCCH message held until the UE has the new key");
        ctx.held_downlink.push((channel, data.clone()));
        true
    }

    /// Sends what was held for `context`'s re-establishment (#414 review),
    /// protected under the context's keys as they are now: the re-derived
    /// ones after a Complete, the current ones after an expiry.
    async fn release_held_downlink(&mut self, context: i32) {
        let held = match self.ue_manager.try_find_ue_mut(context) {
            Some(ctx) if ctx.pending_key_change.is_none() => std::mem::take(&mut ctx.held_downlink),
            _ => return,
        };
        if !held.is_empty() {
            info!("UE[{context}]: {} held DL-DCCH message(s) sent", held.len());
        }
        for (channel, data) in held {
            self.send_rrc_now(context, context, channel, data).await;
        }
    }

    /// The held DL-DCCH messages of `context` when no re-establishment is
    /// pending any more (an expired one is dropped here), for sending before
    /// anything newer (#422 review); empty while one still holds.
    fn take_stale_held_downlink(&mut self, context: i32) -> Vec<(RrcChannel, OctetString)> {
        let Some(ctx) = self.ue_manager.try_find_ue_mut(context) else {
            return Vec::new();
        };
        if ctx.held_downlink.is_empty() || ctx.pending_key_change.is_some() {
            return Vec::new();
        }
        if ctx
            .pending_reestablishment
            .as_ref()
            .is_some_and(|p| p.since.elapsed() <= REESTABLISHMENT_BIND_TIMEOUT)
        {
            return Vec::new();
        }
        ctx.pending_reestablishment = None;
        info!(
            "UE[{context}]: {} held DL-DCCH message(s) sent ahead of a newer one",
            ctx.held_downlink.len()
        );
        std::mem::take(&mut ctx.held_downlink)
    }

    /// Drops every pending re-establishment past `REESTABLISHMENT_BIND_TIMEOUT`
    /// and sends what it held under the current keys (#414 review).
    async fn expire_pending_reestablishments(&mut self) {
        let expired: Vec<i32> = self
            .ue_manager
            .iter_mut()
            .filter_map(|(id, ctx)| {
                let gone = ctx
                    .pending_reestablishment
                    .as_ref()
                    .is_some_and(|p| p.since.elapsed() > REESTABLISHMENT_BIND_TIMEOUT);
                if gone {
                    ctx.pending_reestablishment = None;
                }
                let held = ctx.pending_reestablishment.is_none()
                    && ctx.pending_key_change.is_none()
                    && !ctx.held_downlink.is_empty();
                (gone || held).then_some(*id)
            })
            .collect();
        for context in expired {
            info!("UE[{context}]: the re-establishment expired; its re-derived keys are dropped");
            self.release_held_downlink(context).await;
        }
    }

    /// Sends an RRC PDU, protected already where it has to be, to RLS id
    /// `rls_id`.
    async fn send_rrc_pdu(&mut self, rls_id: i32, channel: RrcChannel, data: OctetString) {
        let pdu_id = self.next_pdu_id();
        let msg = RlsMessage::DownlinkRrc {
            ue_id: rls_id,
            rrc_channel: channel,
            pdu_id,
            data,
        };
        if let Err(e) = self.task_base.rls_tx.send(msg).await {
            error!("Failed to send RRC message to RLS: {}", e);
        }
    }

    /// Broadcasts the cell's system information on BCCH (TS 38.331 §5.2.1): the
    /// MIB on BCCH-BCH every call, SIB1 on BCCH-DL-SCH when `with_sib1`.
    ///
    /// Before this the MIB and SIB1 encoders existed with no caller anywhere, so
    /// a UE never saw the cell's real PLMN, TAC or identity — it assumed them
    /// (`provide_simulated_system_info` on the UE side).
    /// Public since issue #56: the SIB19 end-to-end test
    /// (`tests/src/ntn_sib19_timing_e2e.rs`) drives the REAL broadcast to get the
    /// real bytes, rather than re-encoding them itself. A test that built its own
    /// SIB19 would pass whether or not the cell sends one.
    pub async fn broadcast_system_information(&mut self, with_sib1: bool) {
        match encode_cell_mib() {
            Ok(mib) => {
                self.broadcast_rrc_message(RrcChannel::BcchBch, OctetString::from_slice(&mib))
                    .await;
            }
            Err(e) => error!("Failed to encode MIB: {e}"),
        }
        if !with_sib1 {
            return;
        }
        match encode_cell_sib1(&self.task_base.config) {
            Ok(sib1) => {
                self.broadcast_rrc_message(RrcChannel::BcchDlSch, OctetString::from_slice(&sib1))
                    .await;
            }
            Err(e) => error!("Failed to encode SIB1: {e}"),
        }
        // SIB2/SIB3/SIB4 (issue #50), on the SAME channel as SIB1 but the other
        // arm of the BCCH-DL-SCH CHOICE. Scheduled with SIB1 rather than on their
        // own cadence: TS 38.331 §5.2.1 lets a cell choose, and a UE that has
        // just read SIB1 is exactly the UE that needs the reselection parameters.
        //
        // `None` means the operator turned the broadcast off and this is not an NTN
        // cell, which is not an error -- the UE falls back to its constants and logs
        // that it did.
        //
        // SIB19 rides the same message (issue #56), and says where the satellite is
        // now (#1066). Scheduled with
        // SIB1/SIB2 rather than on its own cadence for the same reason they are --
        // and a UE that has just read SIB1 is exactly the UE that cannot transmit
        // until it has the ephemeris (§16.14.2.2).
        if let Some(result) =
            encode_cell_system_information(&self.task_base.config, cell_sib19(&self.task_base.site))
        {
            match result {
                Ok(si) => {
                    self.broadcast_rrc_message(RrcChannel::BcchDlSch, OctetString::from_slice(&si))
                        .await;
                }
                Err(e) => error!("Failed to encode SIB2/3/4/19 SystemInformation: {e}"),
            }
        }
    }

    /// Broadcasts an RRC PDU on a downlink common channel (PCCH paging).
    ///
    /// `pdu_id` is 0: a broadcast has no addressee to acknowledge it, and a
    /// non-zero PDU ID would make every receiving UE queue an ack for a PDU the
    /// gNB is not tracking.
    async fn broadcast_rrc_message(&mut self, channel: RrcChannel, data: OctetString) {
        let msg = RlsMessage::BroadcastRrc {
            rrc_channel: channel,
            pdu_id: 0,
            data,
        };
        if let Err(e) = self.task_base.rls_tx.send(msg).await {
            error!("Failed to broadcast RRC message to RLS: {}", e);
        }
    }

    async fn send_initial_nas_delivery(
        &self,
        ue_id: i32,
        pdu: OctetString,
        rrc_establishment_cause: i64,
        registered_amf: Option<RegisteredAmf>,
        s_nssai_list: Vec<SNssai>,
    ) {
        let redcap = self
            .ue_manager
            .try_find_ue(ue_id)
            .is_some_and(|ctx| ctx.redcap_indicated == Some(true));
        let msg = NgapMessage::InitialNasDelivery {
            ue_id,
            pdu,
            redcap,
            rrc_establishment_cause,
            registered_amf,
            s_nssai_list,
        };
        if let Err(e) = self.task_base.ngap_tx.send(msg).await {
            error!("Failed to send Initial NAS to NGAP: {}", e);
        }
    }

    async fn send_uplink_nas_delivery(&self, ue_id: i32, pdu: OctetString) {
        let msg = NgapMessage::UplinkNasDelivery { ue_id, pdu };
        if let Err(e) = self.task_base.ngap_tx.send(msg).await {
            error!("Failed to send Uplink NAS to NGAP: {}", e);
        }
    }

    /// Route AI/ML inference request from UE to SHE task
    async fn route_6g_ai_ml(&self, ue_id: i32, model_id: String, input_data: Vec<f32>) {
        if let Some(ref sixg) = self.task_base.sixg {
            let request_id = ue_id as u64;
            let msg = SheMessage::InferenceRequest {
                model_id,
                request_id,
                input_data,
            };
            if let Err(e) = sixg.she_tx.send(msg).await {
                error!("Failed to route AI/ML inference to SHE: {}", e);
            }
        } else {
            warn!(
                "6G tasks not initialized, dropping AI/ML inference from UE[{}]",
                ue_id
            );
        }
    }

    /// Route ISAC sensing data from UE to ISAC task
    async fn route_6g_isac(&self, ue_id: i32, measurement_type: String, measurements: Vec<f32>) {
        if let Some(ref sixg) = self.task_base.sixg {
            let cell_id = ue_id; // Use ue_id as cell context
            let msg = IsacMessage::SensingData {
                cell_id,
                measurement_type,
                measurements,
            };
            if let Err(e) = sixg.isac_tx.send(msg).await {
                error!("Failed to route ISAC sensing data: {}", e);
            }
        } else {
            warn!(
                "6G tasks not initialized, dropping ISAC data from UE[{}]",
                ue_id
            );
        }
    }

    /// Route semantic communication message from UE to NKEF task
    async fn route_6g_semantic(&self, ue_id: i32, content_type: String, data: Vec<u8>) {
        if let Some(ref sixg) = self.task_base.sixg {
            let msg = NkefMessage::UpdateKnowledge {
                entity_type: content_type,
                entity_id: format!("ue-{ue_id}"),
                properties: vec![
                    ("source".to_string(), "semantic-comm".to_string()),
                    ("data_len".to_string(), data.len().to_string()),
                ],
            };
            if let Err(e) = sixg.nkef_tx.send(msg).await {
                error!("Failed to route semantic message to NKEF: {}", e);
            }
        } else {
            warn!(
                "6G tasks not initialized, dropping semantic message from UE[{}]",
                ue_id
            );
        }
    }

    /// Act on an NWDAF handover recommendation (issue #39).
    ///
    /// This used to validate the UE, check the confidence, log
    /// *"Initiating NWDAF-recommended handover"* and **return** — never touching the
    /// `GnbHandoverManager` and sending nothing. The log claimed a handover the code did
    /// not perform, which is worse than not having the feature.
    ///
    /// Now it does one of two real things, decided from this cell's own identity:
    ///
    /// - the recommended cell **is** this cell's neighbour on this gNB → an intra-gNB
    ///   handover: `GnbHandoverManager::initiate_handover` and an `RRCReconfiguration`
    ///   with `reconfigurationWithSync` (TS 38.331 §5.3.5.5.2);
    /// - the recommended cell is **not** one of ours → an inter-gNB handover:
    ///   `NgapMessage::InitiateHandover`, which sends HANDOVER REQUIRED
    ///   (TS 38.413 §8.4.1.1).
    ///
    /// The two are alternatives. Doing both would hand the UE over twice.
    async fn handle_nwdaf_handover(&mut self, ue_id: i32, target_cell: i32, confidence: f32) {
        if self.ue_manager.try_find_ue(ue_id).is_none() {
            debug!(
                "RRC: Ignoring NWDAF handover recommendation for unknown UE {}",
                ue_id
            );
            return;
        }
        // A confidence threshold of 0.7 is used to avoid spurious handovers.
        if confidence < NWDAF_HANDOVER_CONFIDENCE_THRESHOLD {
            debug!(
                "RRC: Ignoring low-confidence ({:.2}) handover recommendation for UE {} to cell {}",
                confidence, ue_id, target_cell
            );
            return;
        }
        let own_cell = (self.task_base.config.nci & 0xF_FFFF_FFFF) as i32;
        if target_cell == own_cell {
            debug!(
                "RRC: Ignoring NWDAF recommendation for UE {ue_id} to cell {target_cell}: \
                 it is already the serving cell"
            );
            return;
        }
        #[cfg(feature = "demo-d441d-predictive-ho")]
        if self.d441d_mode().is_some() {
            if self.d441d_executing.contains(&ue_id) {
                debug!(
                    "RRC: NWDAF recommendation for UE {ue_id} ignored: its handover is \
                     already executing"
                );
                return;
            }
            self.d441d_predictive_at
                .insert(ue_id, std::time::Instant::now());
        }
        info!(
            "RRC: NWDAF-recommended handover for UE {ue_id} to cell {target_cell} \
             (confidence {confidence:.2})"
        );
        self.execute_handover(ue_id, target_cell, HandoverTrigger::default())
            .await;
    }

    /// Demo D442S (nextgsim#451): every [`crate::sensing_hints::LINKABLE_PERIOD`],
    /// make the linkable set the UEs this gNB serves that consent. Only while
    /// the demo is active: with it off nothing reads consent.
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    fn d442s_refresh_linkable(&mut self, now: tokio::time::Instant) {
        if !crate::demo::d442s_active_in(self.d442s_demo) {
            return;
        }
        if self
            .d442s_linkable_at
            .is_some_and(|t| now.duration_since(t) < crate::sensing_hints::LINKABLE_PERIOD)
        {
            return;
        }
        self.d442s_linkable_at = Some(now);
        self.task_base
            .sensing_hints
            .refresh_linkable(self.ue_manager.ue_ids());
    }

    /// Demo D442S (nextgsim#451): act on senfd's HINT the SEN2 client linked
    /// to `ue_id` and checked. Not for a UE this gNB does not serve (a stale
    /// HINT after the UE moved), nor its own cell, nor a UE whose handover is
    /// already under way or that is in its hold-off; otherwise the same
    /// intra/inter choice as every other trigger, with the radio cause (TS
    /// 38.413 has no sensing one) and the object carried to NGAP for the
    /// outcome. The hold-off starts here.
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    async fn handle_sensing_hint(
        &mut self,
        ue_id: i32,
        target_cell: i32,
        object_id: String,
        crossing_in_ms: i64,
    ) {
        let hints = self.task_base.sensing_hints.clone();
        let own_cell = (self.task_base.config.nci & 0xF_FFFF_FFFF) as i32;
        let now = tokio::time::Instant::now();
        // Each ends the HINT in the ledger, so `isac-hints` never shows one
        // still waiting for an outcome no one will give.
        let not_started = if self.ue_manager.try_find_ue(ue_id).is_none() {
            Some("the UE is not served here".to_string())
        } else if target_cell == own_cell {
            Some("the target is the serving cell".to_string())
        } else if self.handover_manager.is_in_progress(ue_id) {
            Some("a handover of the UE is under way".to_string())
        } else {
            hints
                .holdoff(ue_id, now)
                .map(|held| format!("in the hold-off of obj {held}"))
        };
        if let Some(why) = not_started {
            debug!("RRC: sensing hint obj {object_id} for UE {ue_id} not acted on: {why}");
            hints.not_started(ue_id, &object_id, &why);
            return;
        }
        hints.start_holdoff(ue_id, &object_id, now);
        info!(
            "RRC: sensing-hinted handover for UE {ue_id} to cell {target_cell} (obj {object_id}, \
             crossing in {crossing_in_ms} ms)"
        );
        let trigger = HandoverTrigger {
            sensing_object_id: Some(object_id),
            ..HandoverTrigger::default()
        };
        self.execute_handover(ue_id, target_cell, trigger).await;
    }

    /// Act on an agent's handover intent (nextgsim#483): the same intra/inter
    /// choice as every other trigger, with the agent's cause and intent carried to
    /// the HANDOVER REQUIRED so the outcome can be reported back.
    async fn handle_agent_handover(
        &mut self,
        ue_id: i32,
        target_cell: i32,
        trigger: HandoverTrigger,
    ) {
        if self.ue_manager.try_find_ue(ue_id).is_none() {
            warn!("RRC: agent handover for unknown UE {ue_id} to cell {target_cell}; ignored");
            return;
        }
        info!(
            "RRC: agent handover for UE {ue_id} to cell {target_cell} (cause {:?}, intent {})",
            trigger.cause,
            trigger.agent_intent_id.as_deref().unwrap_or("-")
        );
        self.execute_handover(ue_id, target_cell, trigger).await;
    }

    /// Whether an A3 handback of `ue_id` to `pci` is held (nextgsim#483), logging
    /// the hold when it is. An expired hold is dropped.
    fn handback_held(&mut self, ue_id: i32, pci: i32) -> bool {
        let Some(&(cell, until)) = self.handback_holds.get(&ue_id) else {
            return false;
        };
        let now = std::time::Instant::now();
        if now >= until {
            self.handback_holds.remove(&ue_id);
            return false;
        }
        if cell != pci {
            return false;
        }
        info!(
            "[demo:d446a-agent-conflict] handback hold: A3 report of UE[{ue_id}] for its \
             source cell PCI {pci} not acted on ({} s of the hold left)",
            (until - now).as_secs()
        );
        true
    }

    /// Handles `RrcMessage::ForbiddenNeighbours`.
    fn handle_forbidden_neighbours(&mut self, ue_id: i32, cells: Vec<u64>) {
        self.forbidden_neighbours.insert(ue_id, cells);
    }

    /// Whether `pci` is a neighbour that the Mobility Restriction List of the UE forbids.
    /// A PCI without a configured neighbour is not: nothing tells its tracking area.
    fn is_forbidden_neighbour(&self, ue_id: i32, pci: u32) -> bool {
        let config = &self.task_base.config;
        let forbidden = self.forbidden_neighbours.get(&ue_id).is_some_and(|cells| {
            config
                .handover_neighbours
                .iter()
                .find(|n| u32::from(n.phys_cell_id()) == pci)
                .is_some_and(|n| cells.contains(&n.nci))
        }) && config.scell_phys_cell_id.map(u32::from) != Some(pci);
        if forbidden {
            info!("UE[{ue_id}] may not go to PCI {pci} (Mobility Restriction List)");
        }
        forbidden
    }

    /// Act on a UE's `MeasurementReport` (TS 38.331 §5.5.5, issue #162).
    ///
    /// This is the production caller `parse_measurement_report` and
    /// `GnbHandoverManager::process_measurement_report` never had: both existed, were
    /// tested, and were reached by nothing, so a UE reporting a neighbour 10 dB better
    /// than its serving cell was answered with silence. The report could not even be
    /// routed here until the typed UL-DCCH dispatch landed (issue #151) -- a real
    /// measurementReport is c1 index 0, whose leading byte the old nibble matcher read
    /// as something else.
    ///
    /// The A3 evaluation and the intra/inter split are both reused rather than
    /// reimplemented: `process_measurement_report` decides, and `execute_handover` moves
    /// the UE, which is the same path the NWDAF recommendation takes. A second decision
    /// site would let the two disagree about what "better" means.
    async fn handle_measurement_report(&mut self, ue_id: i32, data: &MeasurementReportData) {
        let (_meas_id, mut report) = measurement_report_from(data);
        info!(
            "MeasurementReport from UE[{}]: meas_id={}, serving={} dBm, {} neighbour(s)",
            ue_id,
            report.meas_id,
            report.serving_rsrp,
            report.neighbors.len()
        );

        // An unknown UE is reported and not acted on: handing over a context this gNB
        // does not hold would allocate against nothing.
        if self.ue_manager.try_find_ue(ue_id).is_none() {
            debug!("Ignoring MeasurementReport for unknown UE[{}]", ue_id);
            return;
        }
        // Tee of demo d447f-nkef-knowledge (nextgsim#491): a no-op otherwise.
        #[cfg(feature = "nextgsim-nkef")]
        crate::nkef::live::offer_a3_report(&self.task_base, ue_id, &report);
        // The best of the neighbours the UE may go to, not the best of all (#1022)
        report
            .neighbors
            .retain(|n| !self.is_forbidden_neighbour(ue_id, n.pci));

        match self
            .handover_manager
            .process_measurement_report(ue_id, &report)
        {
            HandoverDecision::NoHandover => {
                debug!(
                    "No neighbour beats UE[{}]'s serving cell by the A3 margin; staying",
                    ue_id
                );
            }
            HandoverDecision::IntraGnbHandover {
                target_cell_id: reported_pci,
            } => {
                self.handover_to_reported_pci(ue_id, reported_pci).await;
            }
            other => {
                // The manager models Xn and inter-gNB decisions its A3 evaluator does
                // not currently produce. Named rather than silently ignored, so a later
                // evaluator that does produce one is not lost here.
                debug!(
                    "Handover decision {:?} for UE[{}] is not driven from a measurement \
                     report yet",
                    other, ue_id
                );
            }
        }
    }

    /// Act on the A3 winner of a measurement report, named by the `physCellId` the
    /// UE reported (#324).
    ///
    /// - This gNB's configured SCell: intra-gNB, as before.
    /// - A configured `handover_neighbours` cell (`nci % 1008`): inter-gNB, HANDOVER
    ///   REQUIRED naming that neighbour's gNB ID, cell and TAC (TS 38.413 §8.4.1).
    /// - Anything else: not handed over to. The PCI used to be passed on as a cell
    ///   ID, and from there as the target gNB ID, so the AMF was asked to route to
    ///   a gNB whose ID was a PCI.
    async fn handover_to_reported_pci(&mut self, ue_id: i32, reported_pci: i32) {
        let Ok(pci) = u16::try_from(reported_pci) else {
            warn!("UE[{ue_id}] reported PCI {reported_pci}, out of range; staying");
            return;
        };
        if self.task_base.config.scell_phys_cell_id == Some(pci) {
            info!("UE[{ue_id}] measurement-triggered intra-gNB handover to PCI {pci}");
            self.execute_handover(ue_id, i32::from(pci), HandoverTrigger::default())
                .await;
            return;
        }
        #[cfg(feature = "demo-d441d-predictive-ho")]
        if self.d441d_shadow_a3_report(ue_id, pci) {
            return;
        }
        self.a3_handover_to_neighbour(ue_id, pci).await;
    }

    /// The A3 winner is not this gNB's SCell: an inter-gNB handover to the
    /// configured `handover_neighbours` cell with that PCI, unless a handback
    /// hold applies (#324, #483).
    async fn a3_handover_to_neighbour(&mut self, ue_id: i32, pci: u16) {
        if self.handback_held(ue_id, i32::from(pci)) {
            return;
        }
        let neighbour = self
            .task_base
            .config
            .handover_neighbours
            .iter()
            .find(|n| n.phys_cell_id() == pci)
            .copied();
        let Some(neighbour) = neighbour else {
            info!(
                "UE[{ue_id}] reports PCI {pci} better than its serving cell, but no \
                 configured handover neighbour has it; staying"
            );
            return;
        };
        let target_gnb_id = neighbour.gnb_id(self.task_base.config.gnb_id_length);
        info!(
            "UE[{ue_id}] measurement-triggered N2 handover to PCI {pci}: gNB {target_gnb_id}, \
             cell {:#x}, TAC {}",
            neighbour.nci, neighbour.tac
        );
        self.start_n2_handover(ue_id, target_gnb_id, &neighbour, HandoverTrigger::default())
            .await;
    }

    /// Hand a UE over to `target_cell`, intra-gNB or inter-gNB (issue #39).
    ///
    /// Shared by the NWDAF path and anything else that decides a UE should move, so the
    /// intra/inter choice is made in one place.
    async fn execute_handover(&mut self, ue_id: i32, target_cell: i32, trigger: HandoverTrigger) {
        let own_cell = (self.task_base.config.nci & 0xF_FFFF_FFFF) as i32;

        // Intra-gNB when the target is a cell this gNB configured as its secondary;
        // otherwise the target belongs to another node and the AMF has to be involved.
        // A single-cell gNB therefore always takes the inter-gNB path, which is the truth
        // rather than a fallback.
        let is_own_cell = self
            .task_base
            .config
            .scell_phys_cell_id
            .is_some_and(|pci| i32::from(pci) == target_cell)
            || target_cell == own_cell;

        if is_own_cell {
            if self.ue_manager.try_find_ue(ue_id).is_some_and(|c| {
                c.pending_key_change.is_some() || c.pending_reestablishment.is_some()
            }) {
                warn!("RRC: UE {ue_id} is getting a new key; no handover now");
                return;
            }
            let Some(command) =
                self.handover_manager
                    .initiate_handover(ue_id, own_cell, target_cell)
            else {
                warn!("RRC: the handover manager declined to prepare UE {ue_id}");
                return;
            };
            if self.send_intra_gnb_handover(ue_id, command, None).await {
                info!(
                    "RRC: sent an intra-gNB handover command to UE {ue_id} for cell {target_cell}"
                );
            }
            return;
        }

        // Inter-gNB. A configured neighbour names the target node (#324); a cell
        // that matches none falls back to the old stand-in, the cell's own identity
        // as the gNB ID, which an AMF can route only by coincidence.
        if let Some(neighbour) = self
            .task_base
            .config
            .handover_neighbours
            .iter()
            .find(|n| (n.nci & 0xF_FFFF_FFFF) as i32 == target_cell)
            .copied()
        {
            let gnb_id = neighbour.gnb_id(self.task_base.config.gnb_id_length);
            self.start_n2_handover(ue_id, gnb_id, &neighbour, trigger)
                .await;
            return;
        }
        let target = HandoverNeighbourConfig {
            nci: target_cell as u64,
            tac: self.task_base.config.tac,
            plmn: None,
            gnb_id_length: None,
            position: None,
        };
        self.start_n2_handover(ue_id, target_cell as u32, &target, trigger)
            .await;
    }

    /// Sends `command` to a UE that stays with this gNB. With AS security the UE gets a
    /// new key with it: of `new_kgnb`, a K_gNB from the AMF (TS 33.501 §6.9.4.4), or of
    /// the current one. This gNB takes it into use when the UE has
    /// ([`PendingKeyChange`]). `false` when nothing was sent.
    async fn send_intra_gnb_handover(
        &mut self,
        ue_id: i32,
        mut command: super::handover::HandoverCommand,
        new_kgnb: Option<NewKgnb>,
    ) -> bool {
        let arfcn = self.task_base.config.dl_arfcn;
        let pci = (command.target_pci % 1008) as u16;
        let mut pending = None;
        if let Some(ctx) = self.ue_manager.try_find_ue(ue_id) {
            // It keeps its C-RNTI
            let current = ctx.reestablishment_security.as_ref();
            command.new_ue_id = current.map(|s| i32::from(s.c_rnti));
            // The UE's DRBs, restated with the command's fullConfig so a UE applying
            // TS 38.331 §5.3.5.11 keeps them (#725): what this gNB told it, as a
            // resume restates them (#671). The target is a cell of this gNB, so the
            // layout is the same one.
            command.bearers = ctx.drb_mirror.sessions();
            if let Some(current) = current.filter(|_| ctx.as_security_active()) {
                let mut from = current.clone();
                if let Some(new) = new_kgnb {
                    from.kgnb = new.kgnb;
                    from.next_hop_chaining_count = 0;
                    // An unused pair is of the chain of the key before
                    from.next_hop = None;
                }
                pending = Some(PendingKeyChange {
                    security: rekeyed_security(&from, pci, arfcn),
                    transaction_id: command.transaction_id,
                    change: new_kgnb.map(|new| new.change),
                });
            }
        }
        command.key_set_change = new_kgnb.is_some();
        // The NCC of the key it is derived from (#325)
        command.next_hop_chaining_count = pending
            .as_ref()
            .map_or(0, |p| p.security.next_hop_chaining_count);
        let Some(pdu) = command.build_rrc_pdu() else {
            warn!("RRC: could not encode the handover command for UE {ue_id}");
            self.handover_manager.fail_handover(ue_id);
            if let Some(new) = new_kgnb {
                self.report_key_change(ue_id, Some(new.change), None).await;
            }
            return false;
        };
        // User data waits for the new key. Without one, the DRBs only start anew.
        if pending.is_some() {
            let msg = RlsMessage::UeKeyChange { ue_id, runs: true };
            if let Err(e) = self.task_base.rls_tx.send(msg).await {
                error!("RLS not told of the key change of UE[{ue_id}]: {e}");
            }
        }
        // The RRCReconfiguration with reconfigurationWithSync -- what actually moves
        // the UE (TS 38.331 §5.3.5.5.2). The old code emitted nothing at all.
        self.send_rrc_message(ue_id, RrcChannel::DlDcch, OctetString::from_slice(&pdu))
            .await;
        if pending.is_none() {
            let msg = RlsMessage::ReestablishUeDrbs { ue_id };
            if let Err(e) = self.task_base.rls_tx.send(msg).await {
                error!("UE[{ue_id}]: could not re-establish its DRBs: {e}");
            }
        }
        if let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) {
            ctx.pending_key_change = pending;
            // The command states SRB2 with the DRBs, and fullConfig releases it without
            ctx.srb2 = if ctx.drb_mirror.is_empty() {
                None
            } else {
                Some(ctx.srb2.unwrap_or_default())
            };
        }
        self.handover_manager.mark_executing(ue_id);
        true
    }

    /// Starts a counter check (TS 38.331 §5.3.6.2, #938). One whose CounterCheck the UE
    /// has not answered is replaced.
    async fn start_counter_check(&mut self, ue_id: i32) {
        // Only protected messages carry it (TS 33.501 §6.13), and the COUNTs restart in
        // a key change, a handover, a re-establishment and a resume.
        let secured = self.task_base.config.as_security_enabled;
        let moves = self.handover_manager.is_in_progress(ue_id);
        let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id).filter(|ctx| {
            secured
                && !moves
                && ctx.is_connected()
                && ctx.as_security_active()
                && ctx.pending_key_change.is_none()
                && ctx.pending_reestablishment.is_none()
                && !ctx.is_resuming()
        }) else {
            warn!(
                "UE[{ue_id}]: no counter check, it has no connection with AS security or \
                 its keys change"
            );
            return;
        };
        if !matches!(ctx.counter_check, None | Some(CounterCheckState::Sent(_))) {
            info!("UE[{ue_id}]: a counter check runs already");
            return;
        }
        ctx.counter_check = Some(CounterCheckState::Reading);
        self.read_drb_counts(ue_id).await;
    }

    /// Asks RLS for the COUNTs of the DRBs; [`Self::handle_drb_counts`] gets them.
    async fn read_drb_counts(&mut self, ue_id: i32) {
        let msg = RlsMessage::ReadDrbCounts { ue_id };
        if let Err(e) = self.task_base.rls_tx.send(msg).await {
            error!("UE[{ue_id}]: RLS not asked for the COUNTs: {e}");
        }
    }

    /// The COUNTs of the DRBs of `ue_id` are here: sends them to the UE, or compares its
    /// answer with them.
    async fn handle_drb_counts(&mut self, ue_id: i32, counts: Vec<CountInfo>) {
        let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) else {
            return;
        };
        match ctx.counter_check.take() {
            Some(CounterCheckState::Reading) => {
                let sessions = ctx.drb_mirror.sessions();
                let told = sessions
                    .iter()
                    .flat_map(|session| session.specs.iter().map(|spec| spec.drb_id));
                let counts = counts_to_check(told, &counts);
                if counts.is_empty() {
                    info!("UE[{ue_id}]: no counter check, it has no DRB");
                    return;
                }
                let check = CounterCheckData {
                    rrc_transaction_id: ctx.transactions.allocate(RrcProcedure::CounterCheck),
                    drbs: counts.iter().map(CountInfo::msb).collect(),
                };
                let pdu = match encode_counter_check(&check) {
                    Ok(pdu) => pdu,
                    Err(e) => {
                        error!("UE[{ue_id}]: failed to encode CounterCheck: {e}");
                        return;
                    }
                };
                info!("UE[{ue_id}]: CounterCheck for {} DRBs", counts.len());
                ctx.counter_check = Some(CounterCheckState::Sent(counts));
                self.send_rrc_message(ue_id, RrcChannel::DlDcch, OctetString::from_slice(&pdu))
                    .await;
            }
            Some(CounterCheckState::Comparing { sent, ue }) => {
                for drb in &ue {
                    let find = |counts: &[CountInfo]| {
                        counts.iter().copied().find(|c| c.drb_id == drb.drb_id)
                    };
                    let own = find(&counts).or_else(|| find(&sent));
                    warn!(
                        "UE[{ue_id}]: the COUNTs of DRB {} differ: UE uplink {} downlink {}, \
                         gNB uplink {:?} downlink {:?}; {}",
                        drb.drb_id,
                        drb.uplink,
                        drb.downlink,
                        own.map(|c| c.uplink),
                        own.map(|c| c.downlink),
                        judge(&sent, &counts, drb),
                    );
                }
            }
            // The check it was for has ended
            other => ctx.counter_check = other,
        }
    }

    /// CounterCheckResponse (TS 38.331 §5.3.6.3, #938): an empty list says that all
    /// COUNTs agree.
    async fn handle_counter_check_response(
        &mut self,
        ue_id: i32,
        response: CounterCheckResponseData,
    ) {
        let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) else {
            return;
        };
        let sent = match ctx.counter_check.take() {
            Some(CounterCheckState::Sent(sent)) => sent,
            other => {
                ctx.counter_check = other;
                warn!("UE[{ue_id}]: CounterCheckResponse ignored, no CounterCheck waits for one");
                return;
            }
        };
        let tid = response.rrc_transaction_id;
        if ctx.transactions.verify(RrcProcedure::CounterCheck, tid) != TidVerification::Match {
            ctx.counter_check = Some(CounterCheckState::Sent(sent));
            warn!("UE[{ue_id}]: CounterCheckResponse ignored, tid {tid} is of no CounterCheck");
            return;
        }
        if response.drbs.is_empty() {
            info!("UE[{ue_id}]: counter check done, all COUNTs agree");
            return;
        }
        ctx.counter_check = Some(CounterCheckState::Comparing {
            sent,
            ue: response.drbs,
        });
        self.read_drb_counts(ue_id).await;
    }

    /// Changes the key of each UE for which the AMF sent a new K_gNB: an intra-cell
    /// handover with keySetChangeIndicator true (TS 33.501 §6.9.4.4, #994).
    ///
    /// A UE waits while it cannot take one: its AS security is not active yet, or a
    /// handover, a re-establishment or a resume runs. Tried again in the periodic sweep.
    async fn change_waiting_keys(&mut self) {
        let pci = phys_cell_id_from_nci(self.task_base.config.nci);
        let own_cell = (self.task_base.config.nci & 0xF_FFFF_FFFF) as i32;
        for ue_id in self.ue_manager.ue_ids() {
            if self.handover_manager.is_in_progress(ue_id) {
                continue;
            }
            let Some(ctx) = self.ue_manager.try_find_ue_mut(ue_id) else {
                continue;
            };
            if !ctx.as_security_active()
                || ctx.pending_key_change.is_some()
                || ctx.pending_reestablishment.is_some()
                || ctx.is_resuming()
            {
                continue;
            }
            let Some(new) = ctx.new_kgnb.take() else {
                continue;
            };
            let Some(mut command) = self
                .handover_manager
                .initiate_handover(ue_id, own_cell, own_cell)
            else {
                continue;
            };
            command.target_pci = u32::from(pci);
            if self
                .send_intra_gnb_handover(ue_id, command, Some(new))
                .await
            {
                info!("UE[{ue_id}]: sent an intra-cell handover with the key change of the AMF");
            }
        }
    }

    /// Ask NGAP to send HANDOVER REQUIRED for `ue_id` toward the cell `target` of
    /// `target_gnb_id` (TS 38.413 §8.4.1), with the trigger's cause and intent
    /// (nextgsim#483).
    async fn start_n2_handover(
        &mut self,
        ue_id: i32,
        target_gnb_id: u32,
        target: &HandoverNeighbourConfig,
        trigger: HandoverTrigger,
    ) {
        // The UE's capability container comes from this context because the NGAP task
        // does not hold it, and the target needs it to configure the UE at all.
        let ue_nr_capability = self
            .ue_manager
            .try_find_ue(ue_id)
            .and_then(|ctx| ctx.nr_capability.clone());
        let msg = NgapMessage::InitiateHandover(Box::new(HandoverInitiation {
            ue_id,
            target_gnb_id,
            target_tac: target.tac,
            target_plmn: target.plmn,
            target_cell_identity: target.nci & 0xF_FFFF_FFFF,
            ue_nr_capability,
            // Time on the source cell is not tracked per UE, so 0 is reported: "no
            // measured dwell time" rather than an invented one.
            time_in_source_cell_s: 0,
            trigger,
        }));
        if let Err(e) = self.task_base.ngap_tx.send(msg).await {
            error!("RRC: failed to ask NGAP to start the handover: {e}");
        }
    }
}

#[async_trait::async_trait]
impl Task for RrcTask {
    type Message = RrcMessage;

    async fn run(&mut self, mut rx: mpsc::Receiver<TaskMessage<Self::Message>>) {
        info!("RRC task started");

        // System information broadcast (TS 38.331 §5.2.1): the MIB every period,
        // SIB1 every second period — the spec's default 80 ms / 160 ms cadence.
        // A configured period of 0 disables it, and the interval below is then a
        // parked timer whose arm returns immediately.
        let si_period_ms = self.task_base.config.si_broadcast_period_ms;
        let mut si_timer = interval(Duration::from_millis(if si_period_ms == 0 {
            SI_PARKED_PERIOD_MS
        } else {
            si_period_ms
        }));
        // `interval` fires its first tick immediately; broadcasting before any UE
        // has been discovered has nothing to reach, and consuming it keeps the
        // cadence at multiples of the period.
        si_timer.tick().await;
        let mut si_ticks: u64 = 0;
        // Expired re-establishments release what they held within this
        // (#421, #422 review)
        let mut reestablishment_timer = interval(REESTABLISHMENT_SWEEP_PERIOD);

        loop {
            // Nothing is sent while the cell is off the air (#336).
            let warning_due = self
                .warnings
                .next_due()
                .filter(|_| !self.connection_manager.is_barred());
            tokio::select! {
                () = async {
                    match warning_due {
                        Some(due) => tokio::time::sleep_until(due).await,
                        None => std::future::pending().await,
                    }
                } => self.broadcast_due_warnings().await,
                _ = reestablishment_timer.tick() => {
                    // Its own clock: the SI timer is parked for an hour when
                    // the broadcast is off (#422 review)
                    self.expire_pending_reestablishments().await;
                    self.expire_security_mode_answers(std::time::Instant::now()).await;
                    self.expire_radio_link_guards(std::time::Instant::now()).await;
                    self.expire_setups(std::time::Instant::now()).await;
                    self.expire_suspended(std::time::Instant::now()).await;
                    self.expire_ran_paging(std::time::Instant::now()).await;
                    self.handover_manager.check_timeouts(std::time::Instant::now());
                    Box::pin(self.expire_key_changes()).await;
                    Box::pin(self.change_waiting_keys()).await;
                    self.report_connected_ues_to_agent();
                    #[cfg(feature = "demo-d442s-sense-to-connect")]
                    self.d442s_refresh_linkable(tokio::time::Instant::now());
                    #[cfg(feature = "demo-d441d-predictive-ho")]
                    {
                        self.d441d_a3_fallback_sweep().await;
                        self.report_served_ues_to_nwdaf();
                    }
                }
                _ = si_timer.tick() => {
                    if si_period_ms > 0 {
                        si_ticks = si_ticks.wrapping_add(1);
                        self.on_system_information_period(si_ticks % 2 == 1).await;
                    }
                }
                Some(msg) = rx.recv() => {
                    match msg {
                        TaskMessage::Message(rrc_msg) => match rrc_msg {
                            RrcMessage::RadioPowerOn => self.handle_radio_power_on(),
                            RrcMessage::RadioPowerOff => self.handle_radio_power_off(),
                            RrcMessage::WriteReplaceWarning { amf_id, request } => {
                                self.handle_write_replace_warning(amf_id, &request).await;
                            }
                            RrcMessage::CancelWarning { amf_id, request } => {
                                self.handle_cancel_warning(amf_id, &request).await;
                            }
                            RrcMessage::SignalDetected { ue_id } => self.handle_signal_detected(ue_id),
                            RrcMessage::SignalLost { ue_id } => {
                                self.handle_signal_lost(ue_id, std::time::Instant::now()).await;
                            }
                            RrcMessage::MaxRetransmissions { ue_id } => {
                                self.handle_max_retransmissions(ue_id, std::time::Instant::now())
                                    .await;
                            }
                            RrcMessage::SignalRestored { ue_id } => {
                                self.cancel_radio_link_guard(ue_id, "the UE is heard again");
                            }
                            RrcMessage::UplinkRrc { ue_id, rrc_channel, data, c_rnti } => {
                                self.handle_uplink_rrc_with_c_rnti(ue_id, rrc_channel, data, c_rnti)
                                    .await;
                            }
                            RrcMessage::UeRebound { from } => {
                                self.rebinding.remove(&from);
                            }
                            msg @ (RrcMessage::NasDelivery { .. }
                            | RrcMessage::RrcReconfiguration { .. }
                            | RrcMessage::UeCapabilityEnquiry { .. }
                            | RrcMessage::UeRadioCapability { .. }
                            | RrcMessage::ChangeKgnb { .. }) => {
                                self.handle_ue_signalling(msg).await;
                            }
                            RrcMessage::StoreNextHop { ue_id, next_hop } => {
                                self.store_next_hop(ue_id, next_hop);
                            }
                            RrcMessage::DownlinkDataWaiting { ue_id } => self.page_in_ran(ue_id),
                            RrcMessage::SecurityModeCommand { ue_id, pdu } => {
                                self.handle_security_mode_command(ue_id, pdu).await;
                            }
                            RrcMessage::AsSecurityForReestablishment {
                                ue_id, k_rrc_int, k_rrc_enc, integrity_alg_id,
                                ciphering_alg_id, c_rnti, phys_cell_id,
                                next_hop_chaining_count, kgnb,
                            } => {
                                self.take_new_as_security(
                                    ue_id,
                                    ReestablishmentSecurity {
                                        k_rrc_int,
                                        k_rrc_enc,
                                        integrity_alg_id,
                                        ciphering_alg_id,
                                        c_rnti,
                                        phys_cell_id,
                                        next_hop_chaining_count,
                                        next_hop: None,
                                        kgnb,
                                    },
                                )
                                .await;
                            }
                            RrcMessage::ExpectHandoverArrival {
                                ue_id,
                                c_rnti,
                                security,
                                drbs,
                            } => {
                                self.handle_expect_secured_handover_arrival(
                                    ue_id,
                                    c_rnti,
                                    security.map(|s| *s),
                                );
                                self.pending_handover_drbs.insert(
                                    ue_id,
                                    super::drb_mirror::DrbMirror::from_sessions(&drbs),
                                );
                            }
                            RrcMessage::SendHandoverCommand { ue_id, pdu } => {
                                self.handle_send_handover_command(ue_id, pdu).await;
                            }
                            RrcMessage::AnRelease { ue_id, wait_time } => {
                                self.handle_an_release(ue_id, wait_time).await;
                            }
                            RrcMessage::SuspendUe { ue_id, t380_minutes } => {
                                self.handle_suspend_ue(
                                    ue_id,
                                    SuspendParams {
                                        t380_minutes,
                                        ..SuspendParams::default()
                                    },
                                )
                                .await;
                            }
                            RrcMessage::SiteChanged => {
                                // Not at the next period: the UEs send with the timing
                                // advance of the old place until they hear of the new one.
                                if si_period_ms > 0 {
                                    self.on_system_information_period(true).await;
                                }
                            }
                            RrcMessage::CounterCheck { ue_id } => {
                                self.start_counter_check(ue_id).await;
                            }
                            RrcMessage::DrbCounts { ue_id, counts } => {
                                self.handle_drb_counts(ue_id, counts).await;
                            }
                            RrcMessage::DrbsFrozen { ue_id, drbs } => {
                                let msg = NgapMessage::DrbsFrozen { ue_id, drbs };
                                if let Err(e) = self.task_base.ngap_tx.send(msg).await {
                                    error!("NGAP not told the DRB status of UE[{ue_id}]: {e}");
                                }
                            }
                            RrcMessage::Paging { ue_paging_tmsi, tai_list_for_paging, drx_cycle_frames, extended_drx } => {
                                self.handle_paging(ue_paging_tmsi, tai_list_for_paging, drx_cycle_frames, extended_drx)
                                    .await;
                            }
                            // `RrcMessage::NtnTimingAdvanceConfig` was RETIRED by
                            // issue #56. It was a sim-internal channel that carried
                            // `{ satellite_type, common_ta_us, k_offset,
                            // max_doppler_hz, autonomous_ta }` from the NGAP task
                            // after NG Setup, and its handler logged the values and
                            // stored them in `self.ntn_config`, which nothing read.
                            //
                            // It could not have been made to work by adding a reader:
                            // it carried no EPHEMERIS, and TS 38.300 §16.14.2.2 makes
                            // the UE's autonomous timing advance a function of the
                            // ephemeris. Extending the channel to carry one would
                            // have built a private parallel to SIB19, which §16.4
                            // already designates as the carrier. So the NTN
                            // configuration is now derived from this cell's own
                            // config at construction and broadcast in SIB19 --
                            // see `RrcTask::new` and `broadcast_system_information`.
                            // 6G message routing
                            RrcMessage::SixgAiMlInference { ue_id, model_id, input_data } => {
                                self.route_6g_ai_ml(ue_id, model_id, input_data).await;
                            }
                            RrcMessage::SixgIsacSensingData { ue_id, measurement_type, measurements } => {
                                self.route_6g_isac(ue_id, measurement_type, measurements).await;
                            }
                            RrcMessage::SixgSemanticMessage { ue_id, content_type, data } => {
                                self.route_6g_semantic(ue_id, content_type, data).await;
                            }
                            RrcMessage::NwdafHandoverRecommendation { ue_id, target_cell, confidence } => {
                                info!(
                                    "RRC: NWDAF handover recommendation for UE {} to cell {} (confidence={:.2})",
                                    ue_id, target_cell, confidence
                                );
                                // Initiate handover preparation for the recommended UE
                                self.handle_nwdaf_handover(ue_id, target_cell, confidence).await;
                            }
                            RrcMessage::AgentHandover { ue_id, target_cell, trigger } => {
                                self.handle_agent_handover(ue_id, target_cell, trigger).await;
                            }
                            #[cfg(feature = "demo-d442s-sense-to-connect")]
                            RrcMessage::SensingHandoverHint { ue_id, target_cell, object_id, crossing_in_ms } => {
                                self.handle_sensing_hint(ue_id, target_cell, object_id, crossing_in_ms).await;
                            }
                            RrcMessage::HandbackHold { ue_id, cell, hold } => {
                                info!(
                                    "[demo:d446a-agent-conflict] handback hold: UE[{ue_id}] is \
                                     not handed back to its source cell PCI {cell} for {} s",
                                    hold.as_secs()
                                );
                                self.handback_holds
                                    .insert(ue_id, (cell, std::time::Instant::now() + hold));
                            }
                            RrcMessage::ForbiddenNeighbours { ue_id, cells } => {
                                self.handle_forbidden_neighbours(ue_id, cells);
                            }
                            RrcMessage::EnergySwitchOff => {
                                warn!(
                                    "[demo:d446a-agent-conflict] energy switch-off: the cell is \
                                     barred until restart"
                                );
                                self.connection_manager.set_barred(true);
                            }
                        },
                        TaskMessage::Shutdown => {
                            info!("RRC task received shutdown signal");
                            break;
                        }
                    }
                }
                else => {
                    info!("RRC task channel closed");
                    break;
                }
            }
        }

        info!(
            "RRC task stopped with {} UE contexts",
            self.ue_manager.count()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nextgsim_common::config::GnbConfig;
    use nextgsim_common::Plmn;

    // ── #164: the RedCap restrictions are reported, and the arithmetic is pinned.
    //    #57: the bandwidth one is also ENFORCED, as a MAC grant ceiling. ──

    /// Applying the RedCap restrictions SENDS the grant ceiling to the RLS task.
    ///
    /// # Why this test exists separately from the arithmetic ones
    ///
    /// #57's defect was not a wrong number, it was a right number with no reader: the
    /// ceiling was computed and stored behind a getter with zero callers. Every test of
    /// `redcap_prb_ceiling`, `redcap_grant_ceiling_octets` and the report string would have
    /// passed against that defect, because none of them observes the ceiling LEAVING the
    /// RRC task. This one does: it asserts on the message the RLS task receives, which is
    /// the seam the enforcement crosses.
    ///
    /// Together with `rls::task::tests::a_redcap_ues_grants_are_clamped_while_a_normal_ues_are_not`
    /// — which takes a ceiling and shows it shrinking real PDUs — this closes the path from
    /// `supportOfRedCap-r17` to a narrowed grant with no dead link in the middle.
    ///
    /// Verified, not asserted: deleting the `rls_tx.send` in `apply_redcap_restrictions`
    /// fails this test with *"the ceiling must reach the RLS task"*, which is precisely the
    /// pre-#57 state — the ceiling derived and dropped.
    #[tokio::test]
    async fn applying_redcap_restrictions_installs_the_grant_ceiling_on_the_rls_task() {
        let (mut task, _ngap_rx, mut rls_rx) = rrc_task_with_connected_ue(test_config(), 1);

        task.apply_redcap_restrictions(1).await;

        // Drain to the ceiling message rather than demanding it be first: the helper's
        // setup may have queued RLS traffic, and a test that broke when an unrelated
        // message was added would be pinning message order rather than enforcement.
        let mut ceiling = None;
        while let Ok(msg) = rls_rx.try_recv() {
            if let TaskMessage::Message(RlsMessage::SetUeGrantCeiling {
                ue_id,
                grant_octets,
            }) = msg
            {
                assert_eq!(ue_id, 1, "the ceiling must be installed on THIS UE");
                ceiling = grant_octets;
            }
        }

        assert_eq!(
            ceiling,
            Some(296),
            "the ceiling must reach the RLS task, and carry the 296 octets that 54 of 273 \
             PRB scales the cell grant to. `None` here means the value was derived and \
             dropped -- the exact defect #57 was filed about"
        );
    }

    /// The grant ceiling in octets follows the PRB ratio, and never reaches zero.
    ///
    /// Pinned separately from [`RrcTask::redcap_prb_ceiling`] because this is the number
    /// that leaves the RRC task and becomes enforcement: 54/273 of the cell's 1500-octet
    /// grant is 296 — deliberately NOT 300, which is what 20/100 of 1500 would give. The
    /// ceiling is scaled from the floored PRB count rather than recomputed from the
    /// bandwidth, so the grant can never exceed what the PRB ceiling already permitted.
    #[test]
    fn the_redcap_grant_ceiling_follows_the_prb_ratio() {
        use crate::rls::task::MAC_GRANT_BYTES;

        // Rel-17 RedCap: 273 PRB clamped to 54 (20 MHz of 100 MHz).
        assert_eq!(
            RrcTask::redcap_grant_ceiling_octets(273, 54),
            MAC_GRANT_BYTES * 54 / 273,
            "the ceiling must be the PRB fraction of the cell grant"
        );
        assert_eq!(
            RrcTask::redcap_grant_ceiling_octets(273, 54),
            296,
            "and that fraction is 296 octets -- not the 300 a 20/100 bandwidth ratio \
             would give, because the PRB count is floored first"
        );

        // An unrestricted UE's 'ceiling' is the whole grant: the arithmetic must not
        // shave octets off a UE that is not restricted at all.
        assert_eq!(
            RrcTask::redcap_grant_ceiling_octets(273, 273),
            MAC_GRANT_BYTES,
            "a full-bandwidth UE keeps the whole cell grant"
        );

        // Rel-18 reduced RedCap: 5 MHz, 13 PRB.
        assert_eq!(RrcTask::redcap_grant_ceiling_octets(273, 13), 71);

        // A ratio small enough to floor to zero still yields one octet: a zero grant
        // would stop the bearer rather than narrow it (the RLS task refuses one too).
        assert_eq!(
            RrcTask::redcap_grant_ceiling_octets(u32::MAX, 1),
            1,
            "a vanishing ratio must still leave a transmittable grant"
        );
    }

    /// The PRB ceiling for each RedCap release, and for an unrestricted UE.
    ///
    /// Fixtures chosen so none can coincide with another: 273, 54 and 13 are three
    /// distinct values, and 54 is not a round fraction of 273 — a ceiling that rounded
    /// instead of flooring would give 55, and one that used a different cell PRB count
    /// would not give 54 at all. A test using only the 100 MHz case would pass against a
    /// clamp that did nothing.
    #[test]
    fn the_redcap_prb_ceiling_is_derived_from_the_clamped_bandwidth() {
        assert_eq!(
            RrcTask::redcap_prb_ceiling(273, 100, 100),
            273,
            "an unclamped 100 MHz cell keeps its full PRB grid (TS 38.101-1 Table 5.3.2-1)"
        );
        assert_eq!(
            RrcTask::redcap_prb_ceiling(273, 100, 20),
            54,
            "Rel-17 RedCap is 20 MHz: 273 * 20 / 100 FLOORS to 54, not 55 — rounding up \
             would permit one PRB more than the UE's RF supports"
        );
        assert_eq!(
            RrcTask::redcap_prb_ceiling(273, 100, 5),
            13,
            "Rel-18 reduced RedCap is 5 MHz: 273 * 5 / 100 floors to 13"
        );
        assert_eq!(
            RrcTask::redcap_prb_ceiling(273, 100, 0),
            1,
            "a ceiling of zero would read as 'no resources at all' rather than 'the \
             narrowest possible allocation'"
        );
    }

    /// The report names all four ceilings, says which one is enforced, and says the other
    /// three are not.
    ///
    /// This is the assertion that pins the composition rather than the bundle: before #164
    /// the reporting path asked for the bandwidth and the HD-FDD flag only, so a version
    /// that obtained the bundle and then still printed two of its four fields would satisfy
    /// every other test here. Since #57 it also pins the enforcement split, because the
    /// line is now making two different claims about two different sets of ceilings.
    #[test]
    fn the_report_names_every_restriction_in_force() {
        use crate::rrc::redcap::{RedCapProcessor, RedCapUeCapabilities};

        let mut processor = RedCapProcessor::new();
        processor.configure(RedCapUeCapabilities::rel17());
        let r = processor.get_restrictions().expect("configured");
        let report = RrcTask::redcap_restriction_report(100, 273, 20, &r);

        assert!(
            report.contains("20 MHz") && report.contains("54 PRB"),
            "the clamped bandwidth and its PRB ceiling must be named: {report}"
        );
        assert!(
            report.contains("MIMO layers <= 1"),
            "the MIMO layer cap must be named -- it was derived and dropped before #164: \
             {report}"
        );
        assert!(
            report.contains("HD-FDD gaps=true"),
            "the half-duplex FDD flag must be named: {report}"
        );
        assert!(
            report.contains("HARQ timing offset")
                && report.contains(&r.harq_timing_offset.to_string()),
            "the HARQ timing offset must be named, and must be the value the restriction \
             set carries rather than a hardcoded one -- also dropped before #164: {report}"
        );
        // #57 split this assertion in two. It used to require the whole line to say "not
        // enforced", which was true of all four ceilings then and is false of the
        // bandwidth now: the grant ceiling IS applied. A line that still claimed blanket
        // non-enforcement would understate what the code does, which is the same class of
        // defect -- a comment that does not match the behaviour -- pointing the other way.
        assert!(
            report.contains("enforced as a 296-octet MAC grant ceiling"),
            "the report must name the grant ceiling the bandwidth limit is actually \
             enforced as, and its value: 273 PRB clamped to 54 scales the 1500-octet cell \
             grant to 1500 * 54 / 273 = 296 octets. Naming a ceiling without naming the \
             enforcement is what #57 was filed about: {report}"
        );
        assert!(
            report.contains("these three reported, not enforced"),
            "the report must still say the MIMO, duplex and HARQ ceilings are NOT \
             enforced -- nothing models them, and a line that dropped the caveat when the \
             bandwidth became enforceable would claim three restrictions this gNB does not \
             apply (#164): {report}"
        );
    }

    /// All four restrictions reach the reporting path, not just the two it used to ask for.
    ///
    /// This is #164's substance: `max_mimo_layers` and `harq_timing_offset` were derived by
    /// `apply_restrictions` and then dropped, which is the same computed-and-never-reported
    /// defect the issue was filed about. Asserting the bundle is what stops the RRC task
    /// silently reverting to two accessors.
    #[test]
    fn the_whole_redcap_restriction_set_is_available_to_the_reporting_path() {
        use crate::rrc::redcap::{RedCapProcessor, RedCapUeCapabilities};

        let mut processor = RedCapProcessor::new();
        assert!(
            processor.get_restrictions().is_none(),
            "an unconfigured processor restricts nothing: a non-RedCap UE must not be clamped"
        );
        assert_eq!(
            processor.restrict_bandwidth(100),
            100,
            "and its bandwidth is untouched"
        );

        processor.configure(RedCapUeCapabilities::rel17());
        let r = processor
            .get_restrictions()
            .expect("a configured processor reports its restrictions");

        assert_eq!(r.max_bandwidth_mhz, 20, "Rel-17 RedCap is a 20 MHz UE");
        assert_eq!(
            r.max_mimo_layers, 1,
            "Rel-17 RedCap is single-layer — derived before #164 and never reported"
        );
        assert!(
            r.half_duplex_fdd,
            "Rel-17 RedCap is half-duplex FDD, so it needs scheduling gaps"
        );
        assert_ne!(
            r.harq_timing_offset, 0,
            "relaxed processing means a non-zero HARQ timing offset — also derived before \
             #164 and never reported"
        );

        assert_eq!(
            processor.restrict_bandwidth(100),
            20,
            "the clamp is against the CELL's bandwidth, which the restriction set does not \
             carry: it holds the UE's ceiling, not the minimum of the two"
        );
        assert_eq!(
            processor.restrict_bandwidth(10),
            10,
            "a cell narrower than the UE's ceiling is not widened to it"
        );
    }

    /// AS security off: most tests here hand the gNB its RRC PDUs, and read what
    /// it sends, in the clear. The tests of AS security turn it on.
    fn test_config() -> GnbConfig {
        GnbConfig {
            as_security_enabled: false,
            nci: 0x000000010,
            gnb_id_length: 32,
            plmn: Plmn::new(1, 1, false),
            tac: 1,
            nssai: vec![],
            amf_configs: vec![],
            link_ip: "127.0.0.1".parse().unwrap(),
            ngap_ip: "127.0.0.1".parse().unwrap(),
            gtp_ip: "127.0.0.1".parse().unwrap(),
            gtp_advertise_ip: None,
            upf_addr: None,
            upf_port: 2152,
            ntn_config: None,
            snpn_config: None,
            ..Default::default()
        }
    }

    // ========================================================================
    // NWDAF-driven handover (issue #39)
    // ========================================================================

    /// A gNB RRC task with a connected UE and every receiver alive.
    #[allow(clippy::type_complexity)]
    fn rrc_task_with_connected_ue(
        config: GnbConfig,
        ue_id: i32,
    ) -> (
        RrcTask,
        tokio::sync::mpsc::Receiver<TaskMessage<NgapMessage>>,
        tokio::sync::mpsc::Receiver<TaskMessage<RlsMessage>>,
    ) {
        let (task_base, _app_rx, ngap_rx, _rrc_rx, _gtp_rx, rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 32);
        let mut task = RrcTask::new(task_base);
        task.handle_radio_power_on();
        let ctx = task.ue_manager.create_ue(ue_id);
        ctx.on_setup_request();
        ctx.on_setup_sent();
        ctx.on_setup_complete();
        (task, ngap_rx, rls_rx)
    }

    /// #39, criterion 6: an NWDAF recommendation above the confidence threshold results
    /// in a real `RRCReconfiguration` with `reconfigurationWithSync` — not a log line.
    ///
    /// The old handler validated the UE, checked the confidence, logged
    /// *"Initiating NWDAF-recommended handover"* and returned.
    #[test]
    fn a_confident_nwdaf_recommendation_emits_a_reconfiguration_with_sync() {
        use nextgsim_rrc::procedures::rrc_reconfiguration::decode_handover_command;

        let mut config = test_config();
        // A configured secondary cell makes the recommended target one of ours, so this is
        // the intra-gNB arm. The inter-gNB arm is covered separately.
        config.scell_phys_cell_id = Some(42);
        let (mut task, _ngap_rx, mut rls_rx) = rrc_task_with_connected_ue(config, 1);

        run_async(async {
            task.handle_nwdaf_handover(1, 42, 0.95).await;
        });

        let pdu = loop {
            match rls_rx.try_recv() {
                Ok(TaskMessage::Message(RlsMessage::DownlinkRrc { data, .. })) => break data,
                Ok(_) => continue,
                Err(e) => panic!("no RRCReconfiguration was emitted: {e}"),
            }
        };
        let command = decode_handover_command(pdu.data())
            .expect("the emitted PDU must be a real handover command");
        assert_eq!(
            command.target_phys_cell_id, 42,
            "and it must name the recommended cell"
        );
        assert!(
            command.master_key_update.is_some(),
            "with a masterKeyUpdate, or the UE keeps the source cell's keys \
             (TS 33.501 §6.9.2.3.1)"
        );
    }

    /// The negative controls: below the threshold, for an unknown UE, and for the serving
    /// cell itself, nothing is emitted.
    ///
    /// Without these, a handler that fired unconditionally would pass the test above.
    #[test]
    fn a_recommendation_that_should_be_ignored_emits_nothing() {
        let mut config = test_config();
        config.scell_phys_cell_id = Some(42);
        let own_cell = (config.nci & 0xF_FFFF_FFFF) as i32;
        let (mut task, mut ngap_rx, mut rls_rx) = rrc_task_with_connected_ue(config, 1);

        run_async(async {
            // Below the 0.7 threshold.
            task.handle_nwdaf_handover(1, 42, 0.69).await;
            // Unknown UE.
            task.handle_nwdaf_handover(99, 42, 0.99).await;
            // Already the serving cell.
            task.handle_nwdaf_handover(1, own_cell, 0.99).await;
        });

        assert!(
            !matches!(
                rls_rx.try_recv(),
                Ok(TaskMessage::Message(RlsMessage::DownlinkRrc { .. }))
            ),
            "no handover command must be emitted for a recommendation that should be ignored"
        );
        assert!(
            ngap_rx.try_recv().is_err(),
            "and nothing must be asked of NGAP either"
        );
    }

    /// #39, criterion 3: a recommendation naming a cell this gNB does **not** serve takes
    /// the inter-gNB arm and asks NGAP to start the handover.
    #[test]
    fn a_recommendation_for_another_nodes_cell_asks_ngap_to_hand_over() {
        let config = test_config();
        // No secondary cell configured, so cell 777 belongs to another node.
        let (mut task, mut ngap_rx, _rls_rx) = rrc_task_with_connected_ue(config, 1);

        run_async(async {
            task.handle_nwdaf_handover(1, 777, 0.9).await;
        });

        let request = loop {
            match ngap_rx.try_recv() {
                Ok(TaskMessage::Message(NgapMessage::InitiateHandover(r))) => break r,
                Ok(_) => continue,
                Err(e) => panic!("NGAP was not asked to start a handover: {e}"),
            }
        };
        assert_eq!(request.ue_id, 1);
        assert_eq!(
            request.target_cell_identity, 777,
            "the target the NWDAF named must reach NGAP unchanged"
        );
    }

    /// #483: after a load-balancing handover-in, an A3 report naming the source
    /// cell (PCI 32) does not start a HANDOVER REQUIRED for the hold; another PCI,
    /// or the same one after the hold, does.
    /// #483: the energy guardrail's connected set is every UE context plus every
    /// admitted handover arrival not bound yet, whatever their bearers carry.
    #[tokio::test]
    async fn connected_ues_are_contexts_and_admitted_arrivals() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        assert!(task.connected_ue_ids().is_empty());
        task.ue_manager.create_ue(7);
        task.handle_expect_handover_arrival(16_777_216, 1);
        task.handle_expect_handover_arrival(7, 2);
        assert_eq!(task.connected_ue_ids(), vec![7, 16_777_216]);
        task.ue_manager.delete_ue(7);
        task.pending_handover_arrivals.remove(&7);
        assert_eq!(task.connected_ue_ids(), vec![16_777_216]);
    }

    #[tokio::test]
    async fn a_held_source_cell_is_not_handed_back() {
        let mut config = test_config();
        config.handover_neighbours = vec![
            nextgsim_common::config::HandoverNeighbourConfig {
                nci: 0x20,
                tac: 1,
                plmn: None,
                gnb_id_length: None,
                position: None,
            },
            nextgsim_common::config::HandoverNeighbourConfig {
                nci: 0x30,
                tac: 1,
                plmn: None,
                gnb_id_length: None,
                position: None,
            },
        ];
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        let initiated = |rx: &mut mpsc::Receiver<TaskMessage<NgapMessage>>| {
            let mut n = 0;
            while let Ok(m) = rx.try_recv() {
                if matches!(m, TaskMessage::Message(NgapMessage::InitiateHandover(_))) {
                    n += 1;
                }
            }
            n
        };
        task.handback_holds.insert(
            1001,
            (32, std::time::Instant::now() + Duration::from_secs(60)),
        );
        task.handover_to_reported_pci(1001, 32).await;
        assert_eq!(initiated(&mut ngap_rx), 0, "held: no handback");
        task.handover_to_reported_pci(1001, 48).await;
        assert_eq!(initiated(&mut ngap_rx), 1, "another cell is not held");
        task.handback_holds.insert(
            1001,
            (32, std::time::Instant::now() - Duration::from_secs(1)),
        );
        task.handover_to_reported_pci(1001, 32).await;
        assert_eq!(
            initiated(&mut ngap_rx),
            1,
            "an expired hold no longer holds"
        );
    }

    #[test]
    fn test_rrc_task_creation() {
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let task = RrcTask::new(task_base);
        assert_eq!(task.ue_manager.count(), 0);
    }

    #[test]
    fn test_radio_power_on() {
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        assert!(task.connection_manager.is_barred());
        task.handle_radio_power_on();
        assert!(!task.connection_manager.is_barred());
    }

    /// #336: with no AMF ready the radio is off: no MIB or SIB1 goes out on a
    /// system-information period (before NG Setup, and after RadioPowerOff), and
    /// RRC setups are refused; RadioPowerOn puts both back. The MIB that goes out
    /// never says `cellBarred` (TS 38.304 §5.3.1's 300 s exclusion).
    #[test]
    fn a_cell_with_no_amf_is_off_the_air() {
        use nextgsim_rrc::procedures::system_information::{decode_mib, CellBarredStatus};
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            task.on_system_information_period(true).await;
            assert!(try_take_broadcast(&mut rls_rx).is_none(), "before NG Setup");
            assert!(task.connection_manager.is_barred());

            task.handle_radio_power_on();
            task.on_system_information_period(true).await;
            let (channel, _, mib) = try_take_broadcast(&mut rls_rx).expect("a MIB");
            assert_eq!(channel, RrcChannel::BcchBch);
            assert_eq!(
                decode_mib(mib.data()).expect("MIB").cell_barred,
                CellBarredStatus::NotBarred
            );
            let (channel, _, _) = try_take_broadcast(&mut rls_rx).expect("SIB1");
            assert_eq!(channel, RrcChannel::BcchDlSch);
            while try_take_broadcast(&mut rls_rx).is_some() {}

            task.handle_radio_power_off();
            task.on_system_information_period(true).await;
            assert!(try_take_broadcast(&mut rls_rx).is_none(), "no AMF ready");
            assert!(task.connection_manager.is_barred(), "RRC setups refused");
        });
    }

    /// #1066: the UEs get the system information as soon as the cell has moved, not
    /// only at the next period.
    #[tokio::test]
    async fn the_system_information_goes_out_when_the_cell_has_moved_1066() {
        let config = GnbConfig {
            si_broadcast_period_ms: 3_600_000,
            ..test_config()
        };
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        task.handle_radio_power_on();
        while rls_rx.try_recv().is_ok() {}
        let (tx, rx) = mpsc::channel(4);
        let run = tokio::spawn(async move { task.run(rx).await });
        tx.send(TaskMessage::Message(RrcMessage::SiteChanged))
            .await
            .unwrap();
        tx.send(TaskMessage::Shutdown).await.unwrap();
        run.await.unwrap();
        let (channel, _, _) = try_take_broadcast(&mut rls_rx).expect("a MIB");
        assert_eq!(channel, RrcChannel::BcchBch);
    }

    #[test]
    fn test_pdu_id_generation() {
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        assert_eq!(task.next_pdu_id(), 1);
        assert_eq!(task.next_pdu_id(), 2);
        assert_eq!(task.next_pdu_id(), 3);
    }

    /// The downlink NAS transport the gNB puts on SRB1 must be a message the UE's
    /// typed dispatch resolves to a DLInformationTransfer, carrying the NAS
    /// unchanged. This is the assertion the old one could not make: it checked for
    /// the bespoke `0x04` leading byte, which no decoder anywhere reads.
    #[test]
    fn the_downlink_nas_transport_dispatches_as_a_dl_information_transfer() {
        use nextgsim_rrc::procedures::dcch_dispatch::{dispatch_dl_dcch, DlDcchMessage};

        let nas = vec![0x7E, 0x00, 0x41];
        let bytes = RrcTask::build_dl_information_transfer(&OctetString::from_slice(&nas))
            .expect("the DLInformationTransfer must encode");
        match dispatch_dl_dcch(&bytes).expect("and decode as a DL-DCCH-Message") {
            DlDcchMessage::DlInformationTransfer(transfer) => {
                assert_eq!(
                    transfer.dedicated_nas_message,
                    Some(nas),
                    "the NAS must survive the transport byte for byte"
                );
            }
            other => panic!("expected DlInformationTransfer, got {other:?}"),
        }
    }

    // ========================================================================
    // Wave-6 C3: UL-DCCH RRCSetupComplete dispatch — additive-accept.
    // The gNB must accept BOTH the UE's primary ASN.1 UPER encoding
    // (TS 38.331 §6.2.2, leading byte 0x10 for tid 0 — previously dropped by
    // the nibble dispatcher) and the UE's bespoke fallback framing
    // [0x04, tid, 0x01, NAS...]. One dedicated test per encoding.
    // ========================================================================

    use nextgsim_rrc::procedures::information_transfer::{
        encode_ul_information_transfer, UlInformationTransferParams,
    };

    fn run_async<F: std::future::Future>(fut: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("tokio runtime")
            .block_on(fut)
    }

    /// Drives a real ASN.1 RRCSetupRequest through `handle_uplink_rrc` so the
    /// gNB creates the UE context and emits the RRCSetup (fresh task → tid 0).
    async fn establish_pending_setup(task: &mut RrcTask, ue_id: i32) {
        use nextgsim_rrc::procedures::rrc_setup::{
            encode_rrc_setup_request, RrcSetupRequestParams,
        };

        task.handle_radio_power_on();
        let req = encode_rrc_setup_request(&RrcSetupRequestParams {
            ue_identity: UeIdentity::RandomValue(0x1234567890),
            establishment_cause: AsnEstablishmentCause::MoSignalling,
        })
        .expect("encode RRCSetupRequest");
        task.handle_uplink_rrc(ue_id, RrcChannel::UlCcch, OctetString::from_slice(&req))
            .await;
    }

    /// Pops the next Initial UE Message from the NGAP channel, if any.
    fn try_take_initial_nas(
        ngap_rx: &mut mpsc::Receiver<TaskMessage<NgapMessage>>,
    ) -> Option<(i32, OctetString)> {
        while let Ok(msg) = ngap_rx.try_recv() {
            if let TaskMessage::Message(NgapMessage::InitialNasDelivery { ue_id, pdu, .. }) = msg {
                return Some((ue_id, pdu));
            }
        }
        None
    }

    /// #871, TS 38.331 §5.3.3.4: the AMF that the UE names reaches NGAP, however it
    /// names it.
    #[test]
    fn the_amf_that_the_ue_names_reaches_ngap_871() {
        use nextgsim_rrc::procedures::rrc_setup::{
            encode_rrc_setup_complete, encode_rrc_setup_request, RegisteredAmfParams,
            RegisteredAmfPlmn, RrcSetupCompleteParams, RrcSetupRequestParams,
        };
        let part1 = UeIdentity::Ng5gSTmsiPart1(0x42_C0A8_0001);
        let random = UeIdentity::RandomValue(0x42_C0A8_0001);
        let part2 = Some(Ng5gSTmsiValue::Part2(0xFF42 >> 7));
        let s_tmsi = Some(RegisteredAmf {
            plmn: None,
            amf_region_id: None,
            amf_set_id: 0xFF42 >> 6,
            amf_pointer: 2,
            tmsi: Some([0xC0, 0xA8, 0x00, 0x01]),
        });
        let guami = |plmn| RegisteredAmfParams {
            plmn,
            amf_region_id: 2,
            amf_set_id: 0x3FD,
            amf_pointer: 5,
        };
        let from_guami = |plmn| {
            Some(RegisteredAmf {
                plmn: Some(plmn),
                amf_region_id: Some(2),
                amf_set_id: 0x3FD,
                amf_pointer: 5,
                tmsi: None,
            })
        };
        let other_plmn = RegisteredAmfPlmn {
            mcc: Some([3, 1, 0]),
            mnc: vec![2, 6, 4],
        };
        let full = Some(Ng5gSTmsiValue::Full(0xFF42_C0A8_0001));
        for (request, value, registered_amf, expected) in [
            (part1, part2.clone(), None, s_tmsi),
            (random.clone(), full, None, s_tmsi),
            (random.clone(), part2, None, None),
            (random.clone(), None, None, None),
            (
                random.clone(),
                None,
                Some(guami(None)),
                from_guami(test_config().plmn.to_ran_octets()),
            ),
            (
                random,
                None,
                Some(guami(Some(other_plmn))),
                from_guami([0x13, 0x20, 0x46]),
            ),
        ] {
            let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
                GnbTaskBase::new(test_config(), 16);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                task.handle_radio_power_on();
                let request = encode_rrc_setup_request(&RrcSetupRequestParams {
                    ue_identity: request,
                    establishment_cause: AsnEstablishmentCause::MoSignalling,
                })
                .expect("encode RRCSetupRequest");
                task.handle_uplink_rrc(1, RrcChannel::UlCcch, OctetString::from_slice(&request))
                    .await;
                let complete = encode_rrc_setup_complete(&RrcSetupCompleteParams {
                    registered_amf,
                    rrc_transaction_id: 0,
                    selected_plmn_identity: 1,
                    guami_type: None,
                    s_nssai_list: None,
                    dedicated_nas_message: vec![0x7E, 0x00, 0x41],
                    ng_5g_s_tmsi_value: value,
                })
                .expect("encode RRCSetupComplete");
                task.handle_uplink_rrc(1, RrcChannel::UlDcch, OctetString::from_slice(&complete))
                    .await;
            });
            let got = std::iter::from_fn(|| ngap_rx.try_recv().ok()).find_map(|msg| match msg {
                TaskMessage::Message(NgapMessage::InitialNasDelivery {
                    registered_amf, ..
                }) => Some(registered_amf),
                _ => None,
            });
            assert_eq!(got, Some(expected));
        }
        assert!(!format!("{s_tmsi:?}").contains("192"), "no 5G-TMSI in logs");
    }

    /// #874: the wait time of a refused UE is in its RRCRelease, and its context
    /// goes.
    #[test]
    fn a_release_carries_the_wait_time_874() {
        for wait_time in [None, Some(10)] {
            let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
                GnbTaskBase::new(test_config(), 16);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                establish_pending_setup(&mut task, 1).await;
                task.ue_manager
                    .try_find_ue_mut(1)
                    .expect("context")
                    .on_setup_complete();
                task.handle_an_release(1, wait_time).await;
            });
            let release = std::iter::from_fn(|| rls_rx.try_recv().ok()).find_map(|msg| match msg {
                TaskMessage::Message(RlsMessage::DownlinkRrc { data, .. }) => {
                    nextgsim_rrc::procedures::rrc_release::decode_rrc_release(data.data()).ok()
                }
                _ => None,
            });
            assert_eq!(release.expect("an RRCRelease").wait_time, wait_time);
            assert!(task.ue_manager.try_find_ue(1).is_none());
        }
    }

    #[test]
    fn test_ul_dcch_asn1_rrc_setup_complete_accepted() {
        use nextgsim_rrc::procedures::rrc_setup::{
            encode_rrc_setup_complete, RrcSetupCompleteParams,
        };

        let config = test_config();
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            establish_pending_setup(&mut task, 1).await;

            let nas: Vec<u8> = vec![0x7E, 0x00, 0x41, 0x79, 0x00, 0x0D];
            let complete = encode_rrc_setup_complete(&RrcSetupCompleteParams {
                registered_amf: None,
                rrc_transaction_id: 0,
                selected_plmn_identity: 1,
                guami_type: None,
                s_nssai_list: None,
                dedicated_nas_message: nas.clone(),
                ng_5g_s_tmsi_value: None,
            })
            .expect("encode RRCSetupComplete");

            // UL-DCCH-Message c1 index 2 (rrcSetupComplete), tid 0: leading
            // byte 0x10, low nibble 0x0 — matches no legacy dispatch arm.
            assert_eq!(complete[0], 0x10, "ASN.1 RRCSetupComplete leading byte");

            task.handle_uplink_rrc(1, RrcChannel::UlDcch, OctetString::from_slice(&complete))
                .await;

            let (ue_id, pdu) = try_take_initial_nas(&mut ngap_rx)
                .expect("ASN.1 RRCSetupComplete must produce an Initial UE Message");
            assert_eq!(ue_id, 1);
            assert_eq!(pdu.data(), &nas[..], "NAS must be byte-for-byte identical");
        });
    }

    #[test]
    fn test_ul_dcch_bespoke_rrc_setup_complete_accepted() {
        let config = test_config();
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            establish_pending_setup(&mut task, 1).await;

            let nas: Vec<u8> = vec![0x7E, 0x00, 0x41, 0x79, 0x00, 0x0D];
            // Bespoke fallback framing from the UE (ue/rrc/task.rs
            // send_rrc_setup_complete fallback): [0x04, tid, 0x01, NAS...].
            let mut bespoke = vec![0x04, 0x00, 0x01];
            bespoke.extend_from_slice(&nas);

            task.handle_uplink_rrc(1, RrcChannel::UlDcch, OctetString::from_slice(&bespoke))
                .await;

            let (ue_id, pdu) = try_take_initial_nas(&mut ngap_rx)
                .expect("bespoke RRCSetupComplete must still produce an Initial UE Message");
            assert_eq!(ue_id, 1);
            assert_eq!(pdu.data(), &nas[..], "NAS must be byte-for-byte identical");
        });
    }

    // ========================================================================
    // Wave-6 C5: fully-typed UL-DCCH dispatch (TS 38.331 §6.2.1). The gNB
    // routes every c1 message type from its typed fields — no `bytes[0] & 0x0F`
    // nibble matching, no `bytes[N..]` NAS slicing. `try_dispatch_typed_ul_dcch`
    // is exercised DIRECTLY (independent of the compile-time
    // C5_TYPED_DCCH_DISPATCH wire gate), mirroring the transaction-allocator
    // test pattern in transaction.rs.
    // ========================================================================

    /// Pops the next Uplink NAS Delivery from the NGAP channel, if any.
    fn try_take_uplink_nas(
        ngap_rx: &mut mpsc::Receiver<TaskMessage<NgapMessage>>,
    ) -> Option<(i32, OctetString)> {
        while let Ok(msg) = ngap_rx.try_recv() {
            if let TaskMessage::Message(NgapMessage::UplinkNasDelivery { ue_id, pdu }) = msg {
                return Some((ue_id, pdu));
            }
        }
        None
    }

    #[test]
    fn test_typed_ul_dcch_setup_complete_dispatched() {
        use nextgsim_rrc::procedures::rrc_setup::{
            encode_rrc_setup_complete, RrcSetupCompleteParams,
        };
        let config = test_config();
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            establish_pending_setup(&mut task, 1).await;
            let nas = vec![0x7E, 0x00, 0x41, 0x02];
            let complete = encode_rrc_setup_complete(&RrcSetupCompleteParams {
                registered_amf: None,
                rrc_transaction_id: 0,
                selected_plmn_identity: 1,
                guami_type: None,
                s_nssai_list: None,
                dedicated_nas_message: nas.clone(),
                ng_5g_s_tmsi_value: None,
            })
            .unwrap();
            assert!(
                task.try_dispatch_typed_ul_dcch(1, &complete).await,
                "typed dispatch must handle RRCSetupComplete"
            );
            let (ue_id, pdu) = try_take_initial_nas(&mut ngap_rx).expect("Initial UE Message");
            assert_eq!(ue_id, 1);
            assert_eq!(pdu.data(), &nas[..]);
        });
    }

    #[test]
    fn test_typed_ul_dcch_ul_information_transfer_forwards_nas() {
        use nextgsim_rrc::procedures::information_transfer::{
            encode_ul_information_transfer, UlInformationTransferParams,
        };
        let config = test_config();
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            let nas = vec![0x7E, 0x00, 0x55, 0xAB];
            let ulit = encode_ul_information_transfer(&UlInformationTransferParams {
                dedicated_nas_message: Some(nas.clone()),
            })
            .unwrap();
            assert!(task.try_dispatch_typed_ul_dcch(9, &ulit).await);
            let (ue_id, pdu) = try_take_uplink_nas(&mut ngap_rx).expect("Uplink NAS Delivery");
            assert_eq!(ue_id, 9);
            assert_eq!(
                pdu.data(),
                &nas[..],
                "uplink NAS must survive typed dispatch byte-for-byte"
            );
        });
    }

    #[test]
    fn test_typed_ul_dcch_security_mode_complete_tid_verified() {
        use nextgsim_rrc::procedures::security_mode::{
            encode_security_mode_complete, SecurityModeCompleteParams,
        };
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            // Seed a UE context with an outstanding SecurityMode tid (0).
            {
                let ctx = task.ue_manager.create_ue(1);
                assert_eq!(
                    ctx.transactions
                        .allocate_cycling(RrcProcedure::SecurityMode),
                    0
                );
            }
            // Mismatch (echo tid 1) — fail-closed: outstanding stays pending.
            let bad = encode_security_mode_complete(&SecurityModeCompleteParams {
                rrc_transaction_id: 1,
            })
            .unwrap();
            assert!(task.try_dispatch_typed_ul_dcch(1, &bad).await);
            assert_eq!(
                task.ue_manager
                    .try_find_ue(1)
                    .unwrap()
                    .transactions
                    .outstanding(RrcProcedure::SecurityMode),
                Some(0),
                "mismatched SecurityModeComplete must not clear the outstanding tid"
            );
            // Correct echo (tid 0) — verified & cleared.
            let good = encode_security_mode_complete(&SecurityModeCompleteParams {
                rrc_transaction_id: 0,
            })
            .unwrap();
            assert!(task.try_dispatch_typed_ul_dcch(1, &good).await);
            assert_eq!(
                task.ue_manager
                    .try_find_ue(1)
                    .unwrap()
                    .transactions
                    .outstanding(RrcProcedure::SecurityMode),
                None,
                "correct SecurityModeComplete tid clears the outstanding transaction"
            );
        });
    }

    #[test]
    fn test_typed_ul_dcch_reconfiguration_complete_dispatched() {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            encode_rrc_reconfiguration_complete, RrcReconfigurationCompleteParams,
        };
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            let reconf_complete =
                encode_rrc_reconfiguration_complete(&RrcReconfigurationCompleteParams {
                    rrc_transaction_id: 0,
                })
                .unwrap();
            assert!(
                task.try_dispatch_typed_ul_dcch(3, &reconf_complete).await,
                "typed dispatch must handle RRCReconfigurationComplete"
            );
        });
    }

    #[test]
    fn test_typed_ul_dcch_unsupported_falls_through() {
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            // Leading bit 1 -> messageClassExtension: a well-formed but
            // non-dispatched UL-DCCH-Message. The typed dispatcher returns false
            // so the caller can fall through to the legacy path.
            assert!(!task.try_dispatch_typed_ul_dcch(1, &[0x80]).await);
        });
    }

    /// The C5-enabled typed DLInformationTransfer builder must produce the
    /// hand-derived golden UPER bytes (TS 38.331 §5.7.1; see nextgsim-rrc
    /// `golden_dl_information_transfer_bytes`). Exercised directly regardless
    /// of the compile-time wire gate.
    #[test]
    fn test_build_dl_information_transfer_typed_golden() {
        let nas = OctetString::from_slice(&[0x7E, 0x00, 0x42]);
        let bytes = RrcTask::build_dl_information_transfer(&nas)
            .expect("typed DLInformationTransfer must encode");
        assert_eq!(
            bytes,
            vec![0x28, 0x80, 0x6F, 0xC0, 0x08, 0x40],
            "typed DLInformationTransfer(tid 0, NAS) must equal the golden UPER"
        );
    }

    /// The bespoke `[0x04, 0x00, 0x00, NAS…]` framing this builder used to emit
    /// while the C5 wire gate was off is NOT a DL-DCCH-Message the UE can route,
    /// which is why it was retired rather than kept as a fallback (issue #151).
    #[test]
    fn the_retired_legacy_dl_framing_would_not_dispatch_at_the_ue() {
        use nextgsim_rrc::procedures::dcch_dispatch::{dispatch_dl_dcch, DlDcchMessage};

        let legacy = [0x04u8, 0x00, 0x00, 0x7E, 0x00, 0x42];
        assert!(
            !matches!(
                dispatch_dl_dcch(&legacy),
                Ok(DlDcchMessage::DlInformationTransfer(_))
            ),
            "the legacy framing must NOT resolve to a DLInformationTransfer -- if it \
             did, the retirement would have been unnecessary"
        );
    }

    // ========================================================================
    // System information broadcast (#21, TS 38.331 §5.2.1)
    // ========================================================================

    /// The MIB goes out on BCCH-BCH on every period and decodes back to this
    /// cell's values.
    #[test]
    fn the_mib_is_broadcast_on_bcch_bch() {
        use nextgsim_rrc::procedures::system_information::decode_mib;

        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            task.broadcast_system_information(false).await;
        });

        let (channel, _, pdu) = try_take_broadcast(&mut rls_rx).expect("a MIB broadcast");
        assert_eq!(channel, RrcChannel::BcchBch);
        decode_mib(pdu.data()).expect("the broadcast MIB must decode");
        assert!(
            try_take_broadcast(&mut rls_rx).is_none(),
            "SIB1 is only sent on every second period"
        );
    }

    /// SIB1 goes out on BCCH-DL-SCH and carries the configured PLMN, TAC and NCI —
    /// the values a UE would otherwise have to assume.
    #[test]
    fn sib1_is_broadcast_on_bcch_dl_sch_with_this_cells_identity() {
        use nextgsim_rrc::procedures::system_information::decode_sib1;

        let config = test_config();
        let (nci, tac) = (config.nci, config.tac);
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            task.broadcast_system_information(true).await;
        });

        let (mib_channel, _, _) = try_take_broadcast(&mut rls_rx).expect("the MIB comes first");
        assert_eq!(mib_channel, RrcChannel::BcchBch);

        let (channel, pdu_id, pdu) = try_take_broadcast(&mut rls_rx).expect("a SIB1 broadcast");
        assert_eq!(channel, RrcChannel::BcchDlSch);
        assert_eq!(pdu_id, 0, "broadcast PDUs are not acknowledged per UE");

        let sib1 = decode_sib1(pdu.data()).expect("the broadcast SIB1 must decode");
        let info = &sib1.plmn_identity_info_list[0];
        assert_eq!(info.cell_identity, nci);
        assert_eq!(info.tracking_area_code, Some(tac));
    }

    // ========================================================================
    // Paging (#35): NGAP Paging -> PCCH broadcast
    // ========================================================================

    /// 5G-S-TMSI as the NGAP task serialises it: AMF Set ID 0x155 and AMF
    /// Pointer 0x2A packed into 0x556A, then the 32-bit 5G-TMSI.
    const PAGED_S_TMSI: [u8; 6] = [0x55, 0x6A, 0xDE, 0xAD, 0xBE, 0xEF];

    /// One served TAI serialised as `RrcMessage::Paging` carries it: 3-octet
    /// PLMN identity followed by a 3-octet TAC.
    fn served_tai_list() -> Vec<u8> {
        vec![0x00, 0xF1, 0x10, 0x00, 0x00, 0x01]
    }

    /// Pops the next broadcast RRC PDU the gNB handed to its RLS.
    fn try_take_broadcast(
        rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
    ) -> Option<(RrcChannel, u32, OctetString)> {
        while let Ok(msg) = rls_rx.try_recv() {
            if let TaskMessage::Message(RlsMessage::BroadcastRrc {
                rrc_channel,
                pdu_id,
                data,
            }) = msg
            {
                return Some((rrc_channel, pdu_id, data));
            }
        }
        None
    }

    /// Waits up to `budget` for a broadcast to reach RLS.
    ///
    /// Needed because issue #99 made the PCCH Paging transmission DEFERRED to the
    /// paged UE's paging frame, on its own task -- so a `try_recv` immediately
    /// after `handle_paging` is racing the occasion by design.
    async fn await_broadcast(
        rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
        budget: Duration,
    ) -> Option<(RrcChannel, u32, OctetString)> {
        let deadline = tokio::time::Instant::now() + budget;
        loop {
            if let Some(found) = try_take_broadcast(rx) {
                return Some(found);
            }
            if tokio::time::Instant::now() >= deadline {
                return None;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// CRITERION 4 (issue #99): the transmission is scheduled at the paged UE's
    /// paging frame, not at whatever frame the paging arrived in.
    ///
    /// Asserted on the pure `schedule_paging` with a SYNTHETIC SFN, so it does not
    /// depend on when the test ran. The awaiting broadcast test below cannot make
    /// this claim: it passes just as well against a gNB that transmits
    /// immediately.
    #[test]
    fn the_paging_transmission_is_scheduled_at_the_paged_ues_own_frame() {
        use nextgsim_rrc::procedures::paging_occasion::{
            paging_occasion, ue_id_from_s_tmsi, PagingCycleConfig,
        };

        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let task = RrcTask::new(task_base);

        let cycle = PagingCycleConfig::with_default_spreading(32).expect("valid cycle");
        let occasion = paging_occasion(ue_id_from_s_tmsi(&PAGED_S_TMSI), &cycle);
        let pf = occasion.pf_residue();

        // From the UE's own frame: transmit now.
        let at_occasion = task
            .schedule_paging(&PAGED_S_TMSI, Some(32), None, u64::from(pf))
            .expect("a paging frame");
        assert_eq!(at_occasion.paging_frame, pf);
        assert!(at_occasion.delay.is_zero(), "already at the occasion");

        // From one frame past it: the next occasion is a full cycle away, and the
        // delay must be that many frames of 10 ms -- not zero.
        let one_past = (pf + 1) % 1024;
        let deferred = task
            .schedule_paging(&PAGED_S_TMSI, Some(32), None, u64::from(one_past))
            .expect("a paging frame");
        assert_ne!(
            deferred.paging_frame, one_past,
            "the paging frame must be the UE's, not the frame the paging arrived in"
        );
        assert!(occasion.is_paging_frame(deferred.paging_frame));
        assert_eq!(
            deferred.delay,
            Duration::from_millis(31 * 10),
            "31 frames at 10 ms each"
        );
        assert_eq!(deferred.t, 32, "the DRX cycle the AMF asked for");
        assert_eq!(deferred.ue_id, ue_id_from_s_tmsi(&PAGED_S_TMSI));
    }

    /// An unusable DRX cycle falls back to the cell default rather than dropping
    /// the paging: a UE not paged at all is worse off than one paged on a cycle
    /// the AMF did not ask for.
    #[test]
    fn an_invalid_drx_cycle_falls_back_to_the_cell_default() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let task = RrcTask::new(task_base);

        // 100 frames is not a `defaultPagingCycle` value.
        let schedule = task
            .schedule_paging(&PAGED_S_TMSI, Some(100), None, 0)
            .expect("a paging frame");
        assert_eq!(schedule.t, DEFAULT_PAGING_CYCLE_FRAMES);
    }

    /// The page waits for the Paging Time Window (TS 38.304 §7.4). The hashed ID of the 5G-TMSI
    /// 0x12341234 is 1203: with a cycle of 4 hyperframes the window begins at frame 512 of the
    /// fourth. The paging frame is 0x34 of each 128.
    #[test]
    fn a_page_waits_for_the_paging_time_window_3632() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let task = RrcTask::new(task_base);
        let s_tmsi = [0x00, 0x41, 0x12, 0x34, 0x12, 0x34];
        let drx = Some(ExtendedDrx::new(4, Some(1)));
        let schedule = |now| task.schedule_paging(&s_tmsi, None, drx, now);
        let first = 3 * 1024 + 512 + 0x34;
        for (now, frame) in [
            (0, first),
            (first, first),
            (first + 128, first + 128),
            (first + 200, first + 4096),
        ] {
            let schedule = schedule(now).expect("a paging frame");
            assert_eq!(schedule.paging_frame_number, frame);
            assert_eq!(schedule.paging_frame, (frame % 1024) as u16);
            assert_eq!(schedule.delay, Duration::from_millis((frame - now) * 10));
            assert_eq!(schedule.t, 128);
        }
        // Without extended DRX it does not wait.
        let usual = task.schedule_paging(&s_tmsi, None, None, 0);
        assert_eq!(usual.expect("a paging frame").paging_frame, 0x34);

        // The window of 1.28 s has no paging frame of a cycle of 2.56 s: nothing is sent.
        let short = Some(ExtendedDrx::new(4, Some(0)));
        let none = (0..100).any(|n| {
            task.schedule_paging(&[0, 0x41, 0, 0, 0, n], Some(256), short, 0)
                .is_none()
        });
        assert!(none);
    }

    /// A UE does not use extended DRX in a cell whose SIB1 does not allow it.
    #[test]
    fn a_cell_that_does_not_allow_extended_drx_3632() {
        for (edrx_allowed_idle, t) in [(true, 256), (false, 32)] {
            let config = GnbConfig {
                edrx_allowed_idle,
                ..test_config()
            };
            let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
                GnbTaskBase::new(config, 16);
            let mut task = RrcTask::new(task_base);
            let drx = Some(ExtendedDrx::new(0, None));
            let schedule = run_async(async {
                task.handle_paging(PAGED_S_TMSI.to_vec(), served_tai_list(), Some(32), drx)
                    .await
            });
            assert_eq!(schedule.expect("scheduled").t, t);
        }
    }

    #[test]
    fn a_paged_5g_s_tmsi_is_broadcast_as_a_pcch_paging_record() {
        use nextgsim_rrc::procedures::paging::{decode_paging, PagedUeIdentity};

        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);

        // ISSUE #99 CHANGED THE TIMING: the PCCH Paging now goes out at the UE's
        // paging frame, so the broadcast can be up to T radio frames away. rf32
        // bounds that at 320 ms.
        let (channel, pdu_id, pdu) = run_async(async {
            // The schedule handle_paging USED, not one recomputed from a second
            // clock read: across a frame boundary the two differ by a whole cycle
            // (issue #299).
            let schedule = task
                .handle_paging(PAGED_S_TMSI.to_vec(), served_tai_list(), Some(32), None)
                .await
                .expect("a well-formed 5G-S-TMSI is scheduled, not dropped");
            await_broadcast(&mut rls_rx, schedule.delay + Duration::from_millis(200)).await
        })
        .expect("paging must be broadcast to RLS at the UE's paging frame");
        assert_eq!(channel, RrcChannel::Pcch, "paging goes out on PCCH");
        assert_eq!(pdu_id, 0, "a broadcast is not per-UE acknowledged");

        let records = decode_paging(pdu.data()).expect("the broadcast PDU must be a PCCH Paging");
        assert_eq!(records.len(), 1);
        assert_eq!(
            records[0].ue_identity,
            PagedUeIdentity::FiveGSTmsi(PAGED_S_TMSI),
            "the record must carry the 5G-S-TMSI the AMF paged"
        );
        assert!(
            !records[0].non_3gpp_access,
            "3GPP-access paging must not set accessType"
        );
    }

    /// A 5G-S-TMSI of the wrong length cannot be encoded into the 48-bit
    /// `NG-5G-S-TMSI` BIT STRING, and zero-padding one would page a different
    /// UE. Nothing is transmitted.
    #[test]
    fn a_malformed_5g_s_tmsi_broadcasts_nothing() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            assert_eq!(
                task.handle_paging(vec![0xDE, 0xAD, 0xBE], served_tai_list(), None, None)
                    .await,
                None,
                "a dropped paging has no schedule"
            );
        });

        assert!(
            try_take_broadcast(&mut rls_rx).is_none(),
            "a short 5G-S-TMSI must not be padded into a paging record"
        );
    }

    // ========================================================================
    // Secondary cell configuration (issue #112, TS 38.331 §5.3.5.5.9)
    // ========================================================================

    /// Pops the next dedicated downlink RRC PDU for `ue_id`, if any.
    fn try_take_downlink_rrc(
        rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
        ue_id: i32,
    ) -> Option<(RrcChannel, OctetString)> {
        while let Ok(msg) = rls_rx.try_recv() {
            if let TaskMessage::Message(RlsMessage::DownlinkRrc {
                ue_id: id,
                rrc_channel,
                data,
                ..
            }) = msg
            {
                if id == ue_id {
                    return Some((rrc_channel, data));
                }
            }
        }
        None
    }

    /// With no `scell_phys_cell_id` configured, nothing is transmitted: the
    /// pre-#112 behaviour, byte for byte.
    #[test]
    fn no_scell_configuration_is_sent_by_default() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);

        run_async(async { task.send_scell_configuration(1).await });

        assert!(
            try_take_downlink_rrc(&mut rls_rx, 1).is_none(),
            "scell_phys_cell_id defaults to None, so no SCell is added"
        );
    }

    /// A configured SCell is sent as `[0x0E][tid][UPER CellGroupConfig]`, and the
    /// container decodes back to the configured `physCellId` — the two ends have
    /// to agree on the bytes, which is what makes a real UPER container worth
    /// having.
    #[test]
    fn a_configured_scell_is_sent_once_as_uper() {
        use nextgsim_rrc::procedures::scell_config::decode_scell_config;

        let mut config = test_config();
        config.scell_phys_cell_id = Some(42);
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);

        run_async(async { task.send_scell_configuration(7).await });

        let (channel, pdu) =
            try_take_downlink_rrc(&mut rls_rx, 7).expect("an SCell configuration is sent");
        assert_eq!(channel, RrcChannel::DlDcch, "SRB1, not CCCH");
        let bytes = pdu.data();
        assert_eq!(bytes[0], SIM_RECONFIGURATION_WITH_SCELL);
        let decoded = decode_scell_config(&bytes[2..]).expect("the container is real UPER");
        assert_eq!(decoded.to_add.len(), 1);
        assert_eq!(decoded.to_add[0].phys_cell_id, 42);
        assert_eq!(decoded.to_add[0].scell_index, DEFAULT_SCELL_INDEX);
        assert!(decoded.to_release.is_empty());

        // Once per UE: the UE acknowledges each reconfiguration, and the
        // acknowledgement is what would trigger the next one.
        run_async(async { task.send_scell_configuration(7).await });
        assert!(
            try_take_downlink_rrc(&mut rls_rx, 7).is_none(),
            "the same UE is not reconfigured a second time"
        );

        // A different UE still gets its own.
        run_async(async { task.send_scell_configuration(8).await });
        assert!(
            try_take_downlink_rrc(&mut rls_rx, 8).is_some(),
            "the once-per-UE guard is per UE, not global"
        );
    }

    // ========================================================================
    // RRC re-establishment dispatch (issue #37, TS 38.331 §5.3.7.2 / §5.3.3.1)
    // ========================================================================

    /// Drives a UE through setup and records its AS security context, as Initial
    /// Context Setup does.
    async fn establish_with_security(task: &mut RrcTask, ue_id: i32, k_rrc_int: [u8; 16], ncc: u8) {
        use nextgsim_rrc::procedures::rrc_reestablishment::{
            phys_cell_id_from_nci, SIMULATED_C_RNTI,
        };

        establish_pending_setup(task, ue_id).await;
        task.handle_as_security_for_reestablishment(
            ue_id,
            ReestablishmentSecurity {
                k_rrc_int,
                // These two fixtures do not exercise ciphering; NEA0 with a zero key
                // is the honest 'no ciphering configured' state (issue #31).
                k_rrc_enc: [0u8; 16],
                ciphering_alg_id: 0,
                integrity_alg_id: 2, // NIA2
                c_rnti: SIMULATED_C_RNTI,
                phys_cell_id: phys_cell_id_from_nci(task.task_base.config.nci),
                next_hop_chaining_count: ncc,
                next_hop: None,
                kgnb: [0x11; 32],
            },
        );
    }

    /// A UPER `RRCReestablishmentRequest` as the UE builds it.
    fn reestablishment_request_pdu(nci: u64, k_rrc_int: &[u8; 16], corrupt: bool) -> OctetString {
        use nextgsim_rrc::procedures::rrc_reestablishment::{
            compute_short_mac_i, encode_rrc_reestablishment_request, phys_cell_id_from_nci,
            ReestablishmentCauseValue, ReestablishmentUeIdentity, RrcReestablishmentRequestParams,
            SIMULATED_C_RNTI,
        };

        let pci = phys_cell_id_from_nci(nci);
        let mut short_mac_i =
            compute_short_mac_i(k_rrc_int, 2, SIMULATED_C_RNTI, pci, nci & 0xF_FFFF_FFFF)
                .expect("compute");
        if corrupt {
            short_mac_i ^= 0xFFFF;
        }
        let bytes = encode_rrc_reestablishment_request(&RrcReestablishmentRequestParams {
            ue_identity: ReestablishmentUeIdentity {
                c_rnti: SIMULATED_C_RNTI,
                phys_cell_id: pci,
                short_mac_i,
            },
            reestablishment_cause: ReestablishmentCauseValue::OtherFailure,
        })
        .expect("encode");
        OctetString::from_slice(&bytes)
    }

    /// The dispatch half of #37: a real UPER `RRCReestablishmentRequest` on
    /// UL-CCCH reaches the re-establishment handler and is answered with an
    /// `RRCReestablishment` on DL-DCCH.
    ///
    /// Before this the same logical message reached `process_rrc_setup_request`,
    /// because the UE's bespoke framing decoded as an `RRCSetupRequest`.
    #[test]
    fn a_verified_reestablishment_request_is_answered_on_dl_dcch() {
        use nextgsim_rrc::procedures::rrc_reestablishment::decode_rrc_reestablishment;

        let config = test_config();
        let nci = config.nci;
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            establish_with_security(&mut task, 1, [0xA1; 16], 6).await;
            // Drain the RRCSetup emitted by the setup above.
            let _setup = try_take_downlink_rrc(&mut rls_rx, 1);

            task.handle_uplink_rrc(
                1,
                RrcChannel::UlCcch,
                reestablishment_request_pdu(nci, &[0xA1; 16], false),
            )
            .await;

            let (channel, pdu) =
                try_take_downlink_rrc(&mut rls_rx, 1).expect("a reply is transmitted");
            assert_eq!(channel, RrcChannel::DlDcch, "SRB1, not CCCH");
            let decoded = decode_rrc_reestablishment(pdu.data())
                .expect("the reply is an RRCReestablishment, not an RRCSetup");
            assert_eq!(
                decoded.next_hop_chaining_count, 6,
                "carrying the security context's NCC"
            );
        });
    }

    /// The RLS messages an RRC task under test sent, as short labels.
    fn rls_trace(rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<RlsMessage>>) -> Vec<String> {
        let mut seen = Vec::new();
        while let Ok(TaskMessage::Message(msg)) = rx.try_recv() {
            match msg {
                RlsMessage::RebindUe { from, to } => seen.push(format!("rebind {from}->{to}")),
                RlsMessage::DownlinkRrc {
                    ue_id, rrc_channel, ..
                } => seen.push(format!("{rrc_channel:?} to {ue_id}")),
                _ => {}
            }
        }
        seen
    }

    /// An `RRCReestablishmentComplete` UL-DCCH PDU for `tid`, plain.
    fn reestablishment_complete_pdu(tid: u8) -> Vec<u8> {
        use nextgsim_rrc::procedures::rrc_reestablishment::{
            encode_rrc_reestablishment_complete, RrcReestablishmentCompleteParams,
        };
        encode_rrc_reestablishment_complete(&RrcReestablishmentCompleteParams {
            rrc_transaction_id: tid,
        })
        .expect("encode RRCReestablishmentComplete")
    }

    /// #397 / #406: a UE heard again under a new RLS id (it lost its RLS
    /// context during a pause) re-establishes the context of its old id. The
    /// RRCReestablishment goes to the new id directly, and the context's
    /// downlink is NOT moved on the request: RLS rebinds the new id only once
    /// the RRCReestablishmentComplete arrives on it. No context is left on the
    /// new id, and the Complete is handled under the context.
    #[test]
    fn a_reestablishment_under_a_new_rls_id_binds_on_the_complete() {
        use nextgsim_rrc::procedures::rrc_reestablishment::decode_rrc_reestablishment;

        let config = test_config();
        let nci = config.nci;
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            establish_with_security(&mut task, 1, [0xA1; 16], 6).await;
            while rls_rx.try_recv().is_ok() {}
            // A transient context on the new id (left by, say, an RRCSetupRequest
            // the UE sent there before it tried to re-establish): it must not
            // outlive the re-establishment, or two contexts would name one UE.
            task.ue_manager.create_ue(5);

            task.handle_uplink_rrc(
                5,
                RrcChannel::UlCcch,
                reestablishment_request_pdu(nci, &[0xA1; 16], false),
            )
            .await;
            let mut tid = None;
            let mut seen = Vec::new();
            while let Ok(TaskMessage::Message(msg)) = rls_rx.try_recv() {
                match msg {
                    RlsMessage::RebindUe { from, to } => seen.push(format!("rebind {from}->{to}")),
                    RlsMessage::DownlinkRrc { ue_id, data, .. } => {
                        tid = Some(
                            decode_rrc_reestablishment(data.data())
                                .expect("an RRCReestablishment")
                                .rrc_transaction_id,
                        );
                        seen.push(format!("reply to {ue_id}"));
                    }
                    _ => {}
                }
            }
            assert_eq!(
                seen,
                vec!["reply to 5".to_string()],
                "no rebind on the request"
            );
            assert!(
                task.ue_manager.try_find_ue(5).is_none(),
                "no context on the new id"
            );

            task.handle_uplink_rrc(
                5,
                RrcChannel::UlDcch,
                OctetString::from_slice(&reestablishment_complete_pdu(tid.expect("tid"))),
            )
            .await;
            assert_eq!(rls_trace(&mut rls_rx), vec!["rebind 5->1".to_string()]);
            assert!(task.pending_reestablishment_binds.is_empty());
            assert!(
                task.ue_manager
                    .try_find_ue(1)
                    .is_some_and(crate::RrcUeContext::is_connected),
                "the Complete is handled under the context"
            );
        });
    }

    /// The SRB1 security of `context`'s pending re-establishment (#414).
    fn pending_srb(task: &RrcTask, context: i32) -> nextgsim_pdcp::SrbSecurity {
        let sec = task
            .ue_manager
            .try_find_ue(context)
            .and_then(|c| c.pending_reestablishment.as_ref())
            .and_then(|p| p.security.as_ref())
            .expect("re-derived keys pending");
        nextgsim_pdcp::SrbSecurity::new(
            sec.k_rrc_enc,
            sec.k_rrc_int,
            sec.ciphering_alg_id,
            sec.integrity_alg_id,
        )
        .expect("legal algorithms")
    }

    /// What a UE needs to be suspended (#937).
    fn give_srb2_and_a_drb(task: &mut RrcTask, ue_id: i32) {
        let ctx = task.ue_manager.try_find_ue_mut(ue_id);
        ctx.expect("ctx").give_srb2_and_a_drb();
    }

    /// The secured context of UE 1 (AS security active), keyed so that
    /// `reestablishment_request_pdu(.., &[0xA1; 16], ..)` verifies.
    fn secured_context(task: &mut RrcTask) {
        use nextgsim_rrc::procedures::rrc_reestablishment::{
            phys_cell_id_from_nci, SIMULATED_C_RNTI,
        };
        task.handle_radio_power_on();
        let pci = phys_cell_id_from_nci(task.task_base.config.nci);
        let ctx = task.ue_manager.find_or_create_ue(1);
        ctx.on_setup_complete();
        ctx.set_reestablishment_security(ReestablishmentSecurity {
            k_rrc_int: [0xA1; 16],
            k_rrc_enc: [0x52; 16],
            integrity_alg_id: 2,
            ciphering_alg_id: 2,
            c_rnti: SIMULATED_C_RNTI,
            phys_cell_id: pci,
            next_hop_chaining_count: 0,
            next_hop: None,
            kgnb: [0x11; 32],
        });
        ctx.on_as_security_activated();
    }

    /// The NGAP messages an RRC task under test sent: (uplink NAS PDUs, AS key
    /// refreshes).
    fn ngap_trace(
        rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<NgapMessage>>,
    ) -> (Vec<Vec<u8>>, usize) {
        let (nas, refreshed, _) = ngap_trace_with_returns(rx);
        (nas, refreshed)
    }

    /// [`ngap_trace`], plus the UEs NGAP was told re-established here (#538).
    fn ngap_trace_with_returns(
        rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<NgapMessage>>,
    ) -> (Vec<Vec<u8>>, usize, Vec<i32>) {
        let (mut nas, mut refreshed, mut returned) = (Vec::new(), 0, Vec::new());
        while let Ok(TaskMessage::Message(msg)) = rx.try_recv() {
            match msg {
                NgapMessage::UplinkNasDelivery { pdu, .. } => nas.push(pdu.data().to_vec()),
                NgapMessage::AsKeyRefreshed { .. } => refreshed += 1,
                NgapMessage::UeReestablished { ue_id } => returned.push(ue_id),
                _ => {}
            }
        }
        (nas, refreshed, returned)
    }

    /// #414: a replayed RRCReestablishmentRequest changes nothing of a
    /// connected UE's context: its keys, SRB1 COUNTs and state stay, NGAP is
    /// not told of a re-key, and the UE's next SRB1 PDU, under its current keys
    /// at its next UL COUNT, still verifies and is handled.
    #[test]
    fn a_replayed_request_leaves_a_connected_ues_keys_counts_and_state() {
        let config = GnbConfig {
            as_security_enabled: true,
            ..test_config()
        };
        let nci = config.nci;
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            secured_context(&mut task);
            let ctx = task.ue_manager.try_find_ue(1).unwrap();
            let keys = ctx.srb_security().unwrap();
            let counts = ctx.pdcp_counts();
            let probe = keys.protect(7, 0, 1, b"probe");

            task.handle_uplink_rrc(
                9,
                RrcChannel::UlCcch,
                reestablishment_request_pdu(nci, &[0xA1; 16], false),
            )
            .await;
            assert_eq!(rls_trace(&mut rls_rx), vec!["DlDcch to 9".to_string()]);
            let ctx = task.ue_manager.try_find_ue(1).unwrap();
            assert!(ctx.is_connected(), "the state is untouched");
            assert_eq!(ctx.pdcp_counts(), counts, "the SRB1 COUNTs are untouched");
            assert_eq!(
                ctx.srb_security().unwrap().protect(7, 0, 1, b"probe"),
                probe,
                "the keys are untouched"
            );
            let (_, refreshed, returned) = ngap_trace_with_returns(&mut ngap_rx);
            assert_eq!(refreshed, 0, "no re-key reaches NGAP");
            assert!(returned.is_empty(), "nor a re-establishment (#538)");

            let nas = vec![0x7E, 0x00, 0x67];
            let pdu = encode_ul_information_transfer(&UlInformationTransferParams {
                dedicated_nas_message: Some(nas.clone()),
            })
            .expect("encode ULInformationTransfer");
            let pdu = keys.protect(counts.1, SRB1_PDCP_BEARER, PDCP_DIRECTION_UPLINK, &pdu);
            task.handle_uplink_rrc(1, RrcChannel::UlDcch, OctetString::from_slice(&pdu))
                .await;
            assert_eq!(
                ngap_trace(&mut ngap_rx).0,
                vec![nas],
                "the UE's next SRB1 PDU still verifies"
            );
        });
    }

    /// #414: a replay landing in the middle of a genuine re-establishment does
    /// not break it. The replayer is answered with the same transaction id and
    /// the same re-derived keys; the genuine RRCReestablishment was integrity
    /// protected (not ciphered) with them at DL COUNT 0; the genuine Complete
    /// still verifies and is bound, and only then are the keys taken into use
    /// and NGAP told.
    #[test]
    fn a_replay_during_a_genuine_reestablishment_does_not_break_it() {
        use nextgsim_rrc::procedures::rrc_reestablishment::decode_rrc_reestablishment;
        let config = GnbConfig {
            as_security_enabled: true,
            ..test_config()
        };
        let nci = config.nci;
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            secured_context(&mut task);
            let downlinks = |rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<RlsMessage>>| {
                let mut out = Vec::new();
                while let Ok(TaskMessage::Message(msg)) = rx.try_recv() {
                    if let RlsMessage::DownlinkRrc { ue_id, data, .. } = msg {
                        out.push((ue_id, data.data().to_vec()));
                    }
                }
                out
            };
            task.handle_uplink_rrc(
                5,
                RrcChannel::UlCcch,
                reestablishment_request_pdu(nci, &[0xA1; 16], false),
            )
            .await;
            let genuine = downlinks(&mut rls_rx);
            let new = pending_srb(&task, 1);
            let body = new
                .verify_integrity_only(0, SRB1_PDCP_BEARER, PDCP_DIRECTION_DOWNLINK, &genuine[0].1)
                .expect("MAC-I under the re-derived K_RRCint at DL COUNT 0");
            let tid = decode_rrc_reestablishment(body)
                .expect("an RRCReestablishment, not ciphered")
                .rrc_transaction_id;

            task.handle_uplink_rrc(
                9,
                RrcChannel::UlCcch,
                reestablishment_request_pdu(nci, &[0xA1; 16], false),
            )
            .await;
            let replayed = downlinks(&mut rls_rx);
            assert_eq!(replayed, vec![(9, genuine[0].1.clone())], "the same answer");

            let complete = reestablishment_complete_pdu(tid);
            let real = new.protect(0, SRB1_PDCP_BEARER, PDCP_DIRECTION_UPLINK, &complete);
            assert_eq!(
                ngap_trace(&mut ngap_rx).1,
                0,
                "no re-key before the Complete"
            );
            task.handle_uplink_rrc(5, RrcChannel::UlDcch, OctetString::from_slice(&real))
                .await;
            assert_eq!(rebinds(&mut rls_rx), vec![(5, 1)]);
            assert!(task.pending_reestablishment_binds.is_empty());
            let ctx = task.ue_manager.try_find_ue(1).unwrap();
            assert!(ctx.is_connected());
            assert!(ctx.pending_reestablishment.is_none());
            assert_eq!(
                ctx.srb_security().unwrap().protect(1, 0, 0, b"x"),
                new.protect(1, 0, 0, b"x"),
                "the re-derived keys are in use"
            );
            let (_, refreshed, returned) = ngap_trace_with_returns(&mut ngap_rx);
            assert_eq!(refreshed, 1, "NGAP told once, on the Complete");
            assert_eq!(
                returned,
                vec![1],
                "and told the UE is served here again, which stops a source's \
                 TNGRELOCoverall (#538)"
            );
        });
    }

    /// The DL-DCCH PDUs an RRC task under test sent, by RLS id.
    fn dl_dcch_sent(
        rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<RlsMessage>>,
    ) -> Vec<(i32, Vec<u8>)> {
        let mut out = Vec::new();
        while let Ok(TaskMessage::Message(msg)) = rx.try_recv() {
            if let RlsMessage::DownlinkRrc {
                ue_id,
                rrc_channel: RrcChannel::DlDcch,
                data,
                ..
            } = msg
            {
                out.push((ue_id, data.data().to_vec()));
            }
        }
        out
    }

    /// #414 review, TS 38.331 §5.3.7.4/§5.3.7.5: a DL-DCCH message for a
    /// context whose secured re-establishment waits for its Complete is held:
    /// the re-establishing UE could not verify it under the context's current
    /// keys. The Complete commits the re-derived keys, and the held message
    /// goes after the rebind, under them, at DL COUNT 1 (the
    /// RRCReestablishment spent 0).
    #[test]
    fn downlink_during_a_secured_reestablishment_waits_for_the_complete() {
        use nextgsim_rrc::procedures::information_transfer::decode_dl_information_transfer;
        let config = GnbConfig {
            as_security_enabled: true,
            ..test_config()
        };
        let nci = config.nci;
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            secured_context(&mut task);
            task.handle_uplink_rrc(
                5,
                RrcChannel::UlCcch,
                reestablishment_request_pdu(nci, &[0xA1; 16], false),
            )
            .await;
            let tid = task
                .ue_manager
                .try_find_ue(1)
                .unwrap()
                .pending_reestablishment
                .as_ref()
                .unwrap()
                .transaction_id;
            let new = pending_srb(&task, 1);
            assert_eq!(dl_dcch_sent(&mut rls_rx).len(), 1, "the RRCReestablishment");

            let nas = vec![0x7E, 0x00, 0x68];
            task.handle_nas_delivery(1, OctetString::from_slice(&nas))
                .await;
            assert!(dl_dcch_sent(&mut rls_rx).is_empty(), "held");

            let complete = reestablishment_complete_pdu(tid);
            let real = new.protect(0, SRB1_PDCP_BEARER, PDCP_DIRECTION_UPLINK, &complete);
            task.handle_uplink_rrc(5, RrcChannel::UlDcch, OctetString::from_slice(&real))
                .await;
            let sent = dl_dcch_sent(&mut rls_rx);
            assert_eq!(sent.len(), 1, "{sent:02x?}");
            assert_eq!(
                sent[0].0, 1,
                "to the context, which RLS now routes to the UE"
            );
            let plain = new
                .unprotect(1, SRB1_PDCP_BEARER, PDCP_DIRECTION_DOWNLINK, &sent[0].1)
                .expect("under the re-derived keys at DL COUNT 1");
            let info = decode_dl_information_transfer(&plain).expect("DLInformationTransfer");
            assert_eq!(info.dedicated_nas_message, Some(nas));
        });
    }

    /// #414 review: the same for a re-establishment heard under the context's
    /// own RLS id: the held message goes once the Complete commits.
    #[test]
    fn downlink_held_on_the_contexts_own_id_goes_after_the_complete() {
        let config = GnbConfig {
            as_security_enabled: true,
            ..test_config()
        };
        let nci = config.nci;
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            secured_context(&mut task);
            task.handle_uplink_rrc(
                1,
                RrcChannel::UlCcch,
                reestablishment_request_pdu(nci, &[0xA1; 16], false),
            )
            .await;
            let tid = task
                .ue_manager
                .try_find_ue(1)
                .unwrap()
                .pending_reestablishment
                .as_ref()
                .unwrap()
                .transaction_id;
            let new = pending_srb(&task, 1);
            dl_dcch_sent(&mut rls_rx);
            task.handle_nas_delivery(1, OctetString::from_slice(&[0x7E, 0x00, 0x68]))
                .await;
            assert!(dl_dcch_sent(&mut rls_rx).is_empty(), "held");
            let real = new.protect(
                0,
                SRB1_PDCP_BEARER,
                PDCP_DIRECTION_UPLINK,
                &reestablishment_complete_pdu(tid),
            );
            task.handle_uplink_rrc(1, RrcChannel::UlDcch, OctetString::from_slice(&real))
                .await;
            let sent = dl_dcch_sent(&mut rls_rx);
            assert_eq!(sent.len(), 1);
            assert!(new
                .unprotect(1, SRB1_PDCP_BEARER, PDCP_DIRECTION_DOWNLINK, &sent[0].1)
                .is_ok());
        });
    }

    /// #422 review: once the re-establishment has expired, a new DL-DCCH
    /// message does not overtake the held ones: they go first, in order,
    /// whatever the SI broadcast period (here off, which parks the SI timer).
    #[test]
    fn a_new_downlink_after_the_expiry_goes_behind_the_held_ones() {
        use nextgsim_rrc::procedures::information_transfer::decode_dl_information_transfer;
        let config = GnbConfig {
            as_security_enabled: true,
            si_broadcast_period_ms: 0,
            ..test_config()
        };
        let nci = config.nci;
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            secured_context(&mut task);
            let ctx = task.ue_manager.try_find_ue(1).unwrap();
            let keys = ctx.srb_security().unwrap();
            let dl_count = ctx.pdcp_counts().0;
            task.handle_uplink_rrc(
                9,
                RrcChannel::UlCcch,
                reestablishment_request_pdu(nci, &[0xA1; 16], false),
            )
            .await;
            dl_dcch_sent(&mut rls_rx);
            task.handle_nas_delivery(1, OctetString::from_slice(&[0x7E, 0x00, 0x01]))
                .await;
            task.ue_manager
                .try_find_ue_mut(1)
                .unwrap()
                .pending_reestablishment
                .as_mut()
                .unwrap()
                .since -= REESTABLISHMENT_BIND_TIMEOUT + std::time::Duration::from_millis(1);
            task.handle_nas_delivery(1, OctetString::from_slice(&[0x7E, 0x00, 0x02]))
                .await;
            task.expire_pending_reestablishments().await;
            let order: Vec<u8> = dl_dcch_sent(&mut rls_rx)
                .iter()
                .enumerate()
                .map(|(i, (_, pdu))| {
                    let plain = keys
                        .unprotect(
                            dl_count + i as u32,
                            SRB1_PDCP_BEARER,
                            PDCP_DIRECTION_DOWNLINK,
                            pdu,
                        )
                        .expect("in COUNT order under the current keys");
                    decode_dl_information_transfer(&plain)
                        .unwrap()
                        .dedicated_nas_message
                        .unwrap()[2]
                })
                .collect();
            assert_eq!(order, vec![1, 2], "held first, then the new one");
        });
    }

    /// #414 review: an AN release of a context with a pending re-establishment
    /// sends its RRCRelease; it is not held behind the re-establishment.
    #[test]
    fn a_release_during_a_pending_reestablishment_is_sent() {
        let config = GnbConfig {
            as_security_enabled: true,
            ..test_config()
        };
        let nci = config.nci;
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            secured_context(&mut task);
            task.handle_uplink_rrc(
                9,
                RrcChannel::UlCcch,
                reestablishment_request_pdu(nci, &[0xA1; 16], false),
            )
            .await;
            dl_dcch_sent(&mut rls_rx);
            task.handle_an_release(1, None).await;
            let sent = dl_dcch_sent(&mut rls_rx);
            assert_eq!(sent.len(), 1, "the RRCRelease");
            assert_eq!(sent[0].0, 1);
        });
    }

    /// #414 review: what a replayed request's re-establishment held goes under
    /// the context's current keys once it expires, so a connected UE still on
    /// them gets it, at most `REESTABLISHMENT_BIND_TIMEOUT` late.
    #[test]
    fn held_downlink_goes_under_the_current_keys_when_the_reestablishment_expires() {
        use nextgsim_rrc::procedures::information_transfer::decode_dl_information_transfer;
        let config = GnbConfig {
            as_security_enabled: true,
            ..test_config()
        };
        let nci = config.nci;
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            secured_context(&mut task);
            let ctx = task.ue_manager.try_find_ue(1).unwrap();
            let keys = ctx.srb_security().unwrap();
            let dl_count = ctx.pdcp_counts().0;
            task.handle_uplink_rrc(
                9,
                RrcChannel::UlCcch,
                reestablishment_request_pdu(nci, &[0xA1; 16], false),
            )
            .await;
            dl_dcch_sent(&mut rls_rx);
            let nas = vec![0x7E, 0x00, 0x68];
            task.handle_nas_delivery(1, OctetString::from_slice(&nas))
                .await;
            assert!(dl_dcch_sent(&mut rls_rx).is_empty(), "held");

            task.expire_pending_reestablishments().await;
            assert!(dl_dcch_sent(&mut rls_rx).is_empty(), "not expired yet");
            task.ue_manager
                .try_find_ue_mut(1)
                .unwrap()
                .pending_reestablishment
                .as_mut()
                .unwrap()
                .since -= REESTABLISHMENT_BIND_TIMEOUT + std::time::Duration::from_millis(1);
            task.expire_pending_reestablishments().await;
            let sent = dl_dcch_sent(&mut rls_rx);
            assert_eq!(sent.len(), 1);
            assert_eq!(sent[0].0, 1);
            let plain = keys
                .unprotect(
                    dl_count,
                    SRB1_PDCP_BEARER,
                    PDCP_DIRECTION_DOWNLINK,
                    &sent[0].1,
                )
                .expect("under the current keys at the context's next DL COUNT");
            assert_eq!(
                decode_dl_information_transfer(&plain)
                    .unwrap()
                    .dedicated_nas_message,
                Some(nas)
            );
            assert!(task
                .ue_manager
                .try_find_ue(1)
                .unwrap()
                .pending_reestablishment
                .is_none());
        });
    }

    /// #406, under AS security: only an RRCReestablishmentComplete protected
    /// with the re-derived keys binds the new RLS id. A PDU that fails the
    /// integrity check, here a Complete under the old keys, binds nothing and
    /// spends no UL COUNT, so the real Complete still verifies after it.
    #[test]
    fn under_as_security_only_a_verified_complete_binds() {
        let config = GnbConfig {
            as_security_enabled: true,
            ..test_config()
        };
        let nci = config.nci;
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            secured_context(&mut task);
            let old = task
                .ue_manager
                .try_find_ue(1)
                .unwrap()
                .srb_security()
                .unwrap();
            task.handle_uplink_rrc(
                5,
                RrcChannel::UlCcch,
                reestablishment_request_pdu(nci, &[0xA1; 16], false),
            )
            .await;
            assert_eq!(rls_trace(&mut rls_rx), vec!["DlDcch to 5".to_string()]);
            let new = pending_srb(&task, 1);
            let tid = task
                .ue_manager
                .try_find_ue(1)
                .unwrap()
                .transactions
                .outstanding(RrcProcedure::Reestablishment)
                .expect("an outstanding re-establishment");
            let complete = reestablishment_complete_pdu(tid);

            // A verified PDU that is not a Complete binds nothing either
            let other = encode_ul_information_transfer(&UlInformationTransferParams {
                dedicated_nas_message: Some(vec![0x7E, 0x00, 0x41]),
            })
            .expect("encode ULInformationTransfer");
            let other = new.protect(0, SRB1_PDCP_BEARER, PDCP_DIRECTION_UPLINK, &other);
            task.handle_uplink_rrc(5, RrcChannel::UlDcch, OctetString::from_slice(&other))
                .await;
            assert!(rls_trace(&mut rls_rx).is_empty(), "not a Complete");

            let forged = old.protect(0, SRB1_PDCP_BEARER, PDCP_DIRECTION_UPLINK, &complete);
            task.handle_uplink_rrc(5, RrcChannel::UlDcch, OctetString::from_slice(&forged))
                .await;
            assert!(
                rls_trace(&mut rls_rx).is_empty(),
                "the old keys bind nothing"
            );
            assert!(task.pending_reestablishment_binds.contains_key(&5));

            let real = new.protect(0, SRB1_PDCP_BEARER, PDCP_DIRECTION_UPLINK, &complete);
            // The right keys with a broken MAC-I bind nothing either
            let mut tampered = real.clone();
            *tampered.last_mut().unwrap() ^= 0x01;
            task.handle_uplink_rrc(5, RrcChannel::UlDcch, OctetString::from_slice(&tampered))
                .await;
            assert!(
                rls_trace(&mut rls_rx).is_empty(),
                "a bad MAC-I binds nothing"
            );

            task.handle_uplink_rrc(5, RrcChannel::UlDcch, OctetString::from_slice(&real))
                .await;
            assert_eq!(rls_trace(&mut rls_rx), vec!["rebind 5->1".to_string()]);
            assert_eq!(
                task.ue_manager.try_find_ue(1).unwrap().pdcp_counts(),
                (1, 1),
                "the RRCReestablishment spent DL COUNT 0 and the Complete UL COUNT 0"
            );
        });
    }

    /// #406, the replay: a captured RRCReestablishmentRequest replayed from a
    /// second RLS id does not move the context's downlink. Its answer goes to
    /// the replaying id, nothing is rebound without a verified Complete, and the
    /// binding is dropped once it times out.
    #[test]
    fn a_replayed_request_from_another_rls_id_does_not_move_the_downlink() {
        let config = GnbConfig {
            as_security_enabled: true,
            ..test_config()
        };
        let nci = config.nci;
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            secured_context(&mut task);
            task.handle_uplink_rrc(
                9,
                RrcChannel::UlCcch,
                reestablishment_request_pdu(nci, &[0xA1; 16], false),
            )
            .await;
            assert_eq!(
                rls_trace(&mut rls_rx),
                vec!["DlDcch to 9".to_string()],
                "answered where the request came from, no rebind"
            );
            // The replayer cannot produce a Complete under the re-derived keys
            task.handle_uplink_rrc(
                9,
                RrcChannel::UlDcch,
                OctetString::from_slice(&reestablishment_complete_pdu(0)),
            )
            .await;
            assert!(rls_trace(&mut rls_rx).is_empty(), "no rebind 9->1");

            // Past the timeout the binding goes, whatever arrives
            task.pending_reestablishment_binds.get_mut(&9).unwrap().1 -=
                REESTABLISHMENT_BIND_TIMEOUT + std::time::Duration::from_millis(1);
            task.handle_uplink_rrc(
                9,
                RrcChannel::UlDcch,
                OctetString::from_slice(&reestablishment_complete_pdu(0)),
            )
            .await;
            assert!(task.pending_reestablishment_binds.is_empty());
            assert!(rls_trace(&mut rls_rx).is_empty());
        });
    }

    /// #412 review: a UE that gives up its re-establishment on a new RLS id and
    /// sets up afresh there within the bind timeout is not swallowed. The
    /// RRCSetup made a context on the id, so its RRCSetupComplete reaches NGAP
    /// as an Initial UE Message and the pending binding goes.
    #[test]
    fn a_fresh_setup_on_the_pending_rls_id_is_not_swallowed() {
        use nextgsim_rrc::procedures::rrc_setup::{
            encode_rrc_setup_complete, RrcSetupCompleteParams,
        };
        let config = test_config();
        let nci = config.nci;
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            establish_with_security(&mut task, 1, [0xA1; 16], 6).await;
            task.handle_uplink_rrc(
                5,
                RrcChannel::UlCcch,
                reestablishment_request_pdu(nci, &[0xA1; 16], false),
            )
            .await;
            assert!(task.pending_reestablishment_binds.contains_key(&5));
            while ngap_rx.try_recv().is_ok() {}

            establish_pending_setup(&mut task, 5).await;
            let nas: Vec<u8> = vec![0x7E, 0x00, 0x41, 0x79, 0x00, 0x0D];
            let complete = encode_rrc_setup_complete(&RrcSetupCompleteParams {
                registered_amf: None,
                rrc_transaction_id: 0,
                selected_plmn_identity: 1,
                guami_type: None,
                s_nssai_list: None,
                dedicated_nas_message: nas.clone(),
                ng_5g_s_tmsi_value: None,
            })
            .expect("encode RRCSetupComplete");
            task.handle_uplink_rrc(5, RrcChannel::UlDcch, OctetString::from_slice(&complete))
                .await;
            let (ue_id, pdu) =
                try_take_initial_nas(&mut ngap_rx).expect("the RRCSetupComplete reaches NGAP");
            assert_eq!(ue_id, 5);
            assert_eq!(pdu.data(), &nas[..]);
            assert!(task.pending_reestablishment_binds.is_empty());
        });
    }

    /// #406 / #414: another request for the same context leaves the earlier
    /// binding pending, so a replay cannot displace the genuine UE's. The first
    /// id whose Complete verifies is bound, and every binding of the context
    /// goes with it; the context's release takes them too.
    #[test]
    fn another_request_keeps_the_pending_binding_until_one_completes() {
        let config = test_config();
        let nci = config.nci;
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            establish_with_security(&mut task, 1, [0xA1; 16], 6).await;
            for rls in [9, 5] {
                task.handle_uplink_rrc(
                    rls,
                    RrcChannel::UlCcch,
                    reestablishment_request_pdu(nci, &[0xA1; 16], false),
                )
                .await;
            }
            let mut pending: Vec<i32> =
                task.pending_reestablishment_binds.keys().copied().collect();
            pending.sort_unstable();
            assert_eq!(pending, vec![5, 9]);
            let tid = task
                .ue_manager
                .try_find_ue(1)
                .unwrap()
                .pending_reestablishment
                .as_ref()
                .expect("pending")
                .transaction_id;
            while rls_rx.try_recv().is_ok() {}
            task.handle_uplink_rrc(
                9,
                RrcChannel::UlDcch,
                OctetString::from_slice(&reestablishment_complete_pdu(tid)),
            )
            .await;
            assert_eq!(rebinds(&mut rls_rx), vec![(9, 1)]);
            assert!(task.pending_reestablishment_binds.is_empty());

            // The context's release takes its pending binding with it
            task.handle_uplink_rrc(
                5,
                RrcChannel::UlCcch,
                reestablishment_request_pdu(nci, &[0xA1; 16], false),
            )
            .await;
            assert!(!task.pending_reestablishment_binds.is_empty());
            task.handle_an_release(1, None).await;
            assert!(task.pending_reestablishment_binds.is_empty());
        });
    }

    /// The control: a re-establishment heard under the context's own id needs no
    /// rebind.
    #[test]
    fn a_reestablishment_under_the_same_rls_id_rebinds_nothing() {
        let config = test_config();
        let nci = config.nci;
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            establish_with_security(&mut task, 1, [0xA1; 16], 6).await;
            while rls_rx.try_recv().is_ok() {}
            task.handle_uplink_rrc(
                1,
                RrcChannel::UlCcch,
                reestablishment_request_pdu(nci, &[0xA1; 16], false),
            )
            .await;
            assert!(rebinds(&mut rls_rx).is_empty());
        });
    }

    /// A `shortMAC-I` the network cannot reproduce falls back to `RRCSetup`
    /// (§5.3.3.1) — on DL-CCCH, because that is where an `RRCSetup` belongs.
    #[test]
    fn an_unverifiable_reestablishment_request_is_answered_with_an_rrc_setup() {
        use nextgsim_rrc::procedures::rrc_reestablishment::decode_rrc_reestablishment;
        use nextgsim_rrc::procedures::rrc_setup::decode_rrc_setup;

        let config = test_config();
        let nci = config.nci;
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            establish_with_security(&mut task, 1, [0xA1; 16], 0).await;
            let _setup = try_take_downlink_rrc(&mut rls_rx, 1);

            let request = reestablishment_request_pdu(nci, &[0xA1; 16], true);
            task.handle_uplink_rrc(1, RrcChannel::UlCcch, request.clone())
                .await;
            // UE 1 has an N2 connection, so the new RRC connection gets an id of its own
            // (#916), under which RLS delivers the request again.
            assert_eq!(to_rls(&mut rls_rx), ["1 anew"]);
            task.handle_uplink_rrc(2, RrcChannel::UlCcch, request).await;

            let (channel, pdu) =
                try_take_downlink_rrc(&mut rls_rx, 2).expect("the fallback is transmitted");
            assert_eq!(channel, RrcChannel::DlCcch, "an RRCSetup rides SRB0");
            assert!(
                decode_rrc_reestablishment(pdu.data()).is_err(),
                "not a re-establishment"
            );
            decode_rrc_setup(pdu.data()).expect("an RRCSetup fallback");
        });
    }

    /// A UE the network has no context for at all also gets the `RRCSetup`
    /// fallback rather than a fabricated re-establishment.
    #[test]
    fn a_reestablishment_from_an_unknown_ue_is_answered_with_an_rrc_setup() {
        use nextgsim_rrc::procedures::rrc_setup::decode_rrc_setup;

        let config = test_config();
        let nci = config.nci;
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            task.handle_radio_power_on();

            task.handle_uplink_rrc(
                7,
                RrcChannel::UlCcch,
                reestablishment_request_pdu(nci, &[0xA1; 16], false),
            )
            .await;

            let (channel, pdu) =
                try_take_downlink_rrc(&mut rls_rx, 7).expect("the fallback is transmitted");
            assert_eq!(channel, RrcChannel::DlCcch);
            decode_rrc_setup(pdu.data()).expect("an RRCSetup fallback");
            assert_eq!(
                task.ue_manager.count(),
                1,
                "one fresh context, from the setup"
            );
        });
    }

    // ========================================================================
    // Strict RRC: no raw NAS on UL-DCCH (issue #30 criterion 6, TS 38.331 §5.3.3)
    // ========================================================================

    /// A bare 5GMM NAS PDU, as a UE that skips the establishment handshake sends
    /// it: EPD 0x7E, security header 0x00, then a Registration Request.
    fn raw_nas_on_dcch() -> OctetString {
        OctetString::from_slice(&[0x7E, 0x00, 0x41, 0x79, 0x00, 0x0D])
    }

    /// **Strict by default.** TS 38.331 §5.3.3 carries the initial NAS inside
    /// `RRCSetupComplete`, so a UE that sends bare NAS on DCCH fails to attach: no
    /// Initial UE Message reaches NGAP and no context is fabricated for it.
    #[test]
    fn a_raw_nas_pdu_on_dcch_is_discarded_by_default() {
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        assert!(
            !task.task_base.config.accept_raw_nas_on_dcch,
            "the shipped default is strict"
        );

        run_async(async {
            task.handle_radio_power_on();
            task.handle_uplink_rrc(1, RrcChannel::UlDcch, raw_nas_on_dcch())
                .await;
        });

        assert!(
            try_take_initial_nas(&mut ngap_rx).is_none(),
            "no Initial UE Message may be sent for a UE that skipped RRCSetup"
        );
        assert_eq!(
            task.ue_manager.count(),
            0,
            "and no context is auto-created for it"
        );
    }

    /// With the transitional switch on, the leniency behaves exactly as it did
    /// before the gate: the context is auto-created and the NAS goes out as an
    /// Initial UE Message. Asserted so the interop path is not silently lost.
    #[test]
    fn a_raw_nas_pdu_on_dcch_is_accepted_when_configured() {
        let mut config = test_config();
        config.accept_raw_nas_on_dcch = true;
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            task.handle_radio_power_on();
            task.handle_uplink_rrc(1, RrcChannel::UlDcch, raw_nas_on_dcch())
                .await;
        });

        let (ue_id, pdu) = try_take_initial_nas(&mut ngap_rx)
            .expect("the leniency forwards the NAS as an Initial UE Message");
        assert_eq!(ue_id, 1);
        assert_eq!(pdu.data(), raw_nas_on_dcch().data());
        assert_eq!(task.ue_manager.count(), 1, "the context is auto-created");
    }

    /// The strict discard is **specific to bare NAS**: an encapsulated uplink NAS
    /// still delivers, so the gate does not touch the path a UE that did the
    /// handshake uses.
    ///
    /// The fixture is a REAL UPER `ULInformationTransfer`. It used to be the bespoke
    /// `[0x08, tid, NAS…]` framing, with a note that a conformant message "is not
    /// routed today either" -- true then, and fixed by the typed dispatch
    /// (issue #151). The bespoke form is now the one that does not route, and it
    /// decoded as a well-formed RRCReconfigurationComplete while it did.
    #[test]
    fn the_strict_default_does_not_affect_an_encapsulated_uplink_nas() {
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            establish_pending_setup(&mut task, 1).await;
            if let Some(ctx) = task.ue_manager.try_find_ue_mut(1) {
                ctx.on_setup_complete();
            }
            let pdu = encode_ul_information_transfer(&UlInformationTransferParams {
                dedicated_nas_message: Some(raw_nas_on_dcch().data().to_vec()),
            })
            .expect("encode ULInformationTransfer");
            task.handle_uplink_rrc(1, RrcChannel::UlDcch, OctetString::from_slice(&pdu))
                .await;
        });

        let mut delivered = None;
        while let Ok(msg) = ngap_rx.try_recv() {
            if let TaskMessage::Message(NgapMessage::UplinkNasDelivery { ue_id, pdu, .. }) = msg {
                delivered = Some((ue_id, pdu));
            }
        }
        let (ue_id, pdu) = delivered.expect("an encapsulated uplink NAS must still reach NGAP");
        assert_eq!(ue_id, 1);
        assert_eq!(
            pdu.data(),
            raw_nas_on_dcch().data(),
            "and with the envelope stripped"
        );
    }

    /// Security material for a UE the RRC task has no context for is dropped,
    /// not used to invent one.
    #[test]
    fn security_for_an_unknown_ue_creates_no_context() {
        use nextgsim_rrc::procedures::rrc_reestablishment::SIMULATED_C_RNTI;

        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);

        task.handle_as_security_for_reestablishment(
            42,
            ReestablishmentSecurity {
                k_rrc_int: [0; 16],
                k_rrc_enc: [0u8; 16],
                ciphering_alg_id: 0,
                integrity_alg_id: 2,
                c_rnti: SIMULATED_C_RNTI,
                phys_cell_id: 1,
                next_hop_chaining_count: 0,
                next_hop: None,
                kgnb: [0x11; 32],
            },
        );

        assert_eq!(task.ue_manager.count(), 0);
    }

    /// A `physCellId` outside `INTEGER (0..1007)` has no encoding. Nothing is
    /// transmitted, and the UE is not marked as configured — so correcting the
    /// configuration and reconnecting works rather than silently staying quiet.
    #[test]
    fn an_unencodable_scell_phys_cell_id_transmits_nothing() {
        let mut config = test_config();
        config.scell_phys_cell_id = Some(2000); // > 1007
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);

        run_async(async { task.send_scell_configuration(1).await });

        assert!(
            try_take_downlink_rrc(&mut rls_rx, 1).is_none(),
            "an out-of-range physCellId must not be truncated onto the wire"
        );
        assert!(
            !task.scell_configured_ues.contains(&1),
            "a UE that was never sent a configuration is not marked as configured"
        );
    }

    // ========================================================================
    // AS security end to end (issue #31, criteria 4/5/7)
    // ========================================================================

    fn as_security_config() -> nextgsim_common::config::GnbConfig {
        nextgsim_common::config::GnbConfig {
            as_security_enabled: true,
            ..test_config()
        }
    }

    const AS_K_INT: [u8; 16] = [0x2Au8; 16];
    const AS_K_ENC: [u8; 16] = [0x3Bu8; 16];

    /// Drives a UE to ACTIVE AS security with NEA2/NIA2, the way Initial Context
    /// Setup plus a SecurityModeComplete would.
    async fn activate_as_security(task: &mut RrcTask, ue_id: i32) {
        use nextgsim_rrc::procedures::rrc_reestablishment::{
            phys_cell_id_from_nci, SIMULATED_C_RNTI,
        };
        establish_pending_setup(task, ue_id).await;
        task.handle_as_security_for_reestablishment(
            ue_id,
            ReestablishmentSecurity {
                k_rrc_int: AS_K_INT,
                k_rrc_enc: AS_K_ENC,
                integrity_alg_id: 2,
                ciphering_alg_id: 2,
                c_rnti: SIMULATED_C_RNTI,
                phys_cell_id: phys_cell_id_from_nci(task.task_base.config.nci),
                next_hop_chaining_count: 0,
                next_hop: None,
                kgnb: [0x11; 32],
            },
        );
        // As a SecurityModeCommand went out, then the UE's Complete integrity
        // protected at UL COUNT 0 (TS 38.331 §5.3.4.3, #285).
        task.ue_manager
            .try_find_ue_mut(ue_id)
            .expect("context")
            .smc_awaiting_answer = true;
        task.handle_ul_dcch_message(ue_id, &OctetString::from_slice(&protected_smc_complete(0)))
            .await;
        assert!(
            task.ue_manager
                .try_find_ue(ue_id)
                .expect("context")
                .as_security_active(),
            "a verified SecurityModeComplete activates"
        );
    }

    /// A SecurityModeComplete as the UE sends it: integrity protected at UL COUNT
    /// 0, not ciphered (TS 38.331 §5.3.4.3, #285).
    fn protected_smc_complete(tid: u8) -> Vec<u8> {
        use nextgsim_rrc::procedures::security_mode::{
            encode_security_mode_complete, SecurityModeCompleteParams,
        };
        let pdu = encode_security_mode_complete(&SecurityModeCompleteParams {
            rrc_transaction_id: tid,
        })
        .expect("encode");
        ue_side_security().protect_integrity_only(0, 0, 0, &pdu)
    }

    fn ue_failures(task: &RrcTask) -> u64 {
        task.ue_manager
            .try_find_ue(7)
            .unwrap()
            .ul_integrity_failures
    }

    /// What NGAP was told of RRC_INACTIVE: the UE, and whether it is there.
    fn told_inactivity(
        ngap_rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<NgapMessage>>,
    ) -> Vec<(i32, bool)> {
        std::iter::from_fn(|| ngap_rx.try_recv().ok())
            .filter_map(|msg| match msg {
                TaskMessage::Message(NgapMessage::UeInactivity { ue_id, inactive }) => {
                    Some((ue_id, inactive))
                }
                _ => None,
            })
            .collect()
    }

    /// #922, TS 33.501 §6.8.2.1.3: the gNB verifies the resumeMAC-I with the old
    /// key, answers on the keys of KgNB*, and tells NGAP so that the DRBs follow.
    /// A message protected before the suspend is refused after the resume. NGAP
    /// learns that the UE is in RRC_INACTIVE and when it has left it (#899).
    #[test]
    fn a_resume_runs_on_the_keys_of_a_new_kgnb_922() {
        resume_with_new_keys(None);
    }

    /// #897, TS 33.501 §6.8.2.1.3: with an unused {NH, NCC} pair the suspend signals its
    /// NCC, and the resume runs on a key from its NH.
    #[test]
    fn a_resume_uses_the_pair_of_a_path_switch_897() {
        resume_with_new_keys(Some(NextHop {
            nh: [0x77; 32],
            ncc: 2,
        }));
    }

    fn resume_with_new_keys(pair: Option<NextHop>) {
        use nextgsim_crypto::kdf::derive_kgnb_star;
        use nextgsim_rrc::procedures::dcch_dispatch::{dispatch_dl_dcch, DlDcchMessage};
        use nextgsim_rrc::procedures::rrc_resume::{
            compute_resume_mac_i, encode_rrc_resume_complete, encode_rrc_resume_request1,
            ResumeCauseValue, RrcResumeCompleteParams, RrcResumeRequest1Params,
        };
        use nextgsim_rrc::procedures::suspend_config::decode_suspend_config;

        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(as_security_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            activate_as_security(&mut task, 7).await;
            let ctx = task.ue_manager.try_find_ue_mut(7).unwrap();
            ctx.on_setup_complete();
            let old = task
                .ue_manager
                .try_find_ue(7)
                .unwrap()
                .reestablishment_security
                .clone()
                .unwrap();
            if let Some(pair) = pair {
                task.store_next_hop(7, pair);
            }
            let before = ue_side_security().protect(0, 0, 0, &[0x3A, 0x00]);
            while try_take_downlink_rrc(&mut rls_rx, 7).is_some() {}
            give_srb2_and_a_drb(&mut task, 7);
            task.handle_suspend_ue(7, SuspendParams::default()).await;
            let (_, release) = try_take_downlink_rrc(&mut rls_rx, 7).expect("the release");
            let release = ue_side_security()
                .unprotect(1, 0, 1, release.data())
                .unwrap();
            let Ok(DlDcchMessage::RrcRelease(release)) = dispatch_dl_dcch(&release) else {
                panic!("an RRCRelease");
            };
            let config = decode_suspend_config(&release.suspend_config.unwrap()).unwrap();
            let ncc = pair.map_or(0, |pair| pair.ncc);
            assert_eq!(config.next_hop_chaining_count, ncc);

            let cell = task.cell_identity();
            let request = encode_rrc_resume_request1(&RrcResumeRequest1Params {
                resume_identity: config.full_i_rnti,
                resume_mac_i: compute_resume_mac_i(
                    &old.k_rrc_int,
                    old.integrity_alg_id,
                    old.c_rnti,
                    old.phys_cell_id,
                    cell,
                )
                .unwrap(),
                resume_cause: ResumeCauseValue::MoData,
            })
            .unwrap();
            assert_eq!(told_inactivity(&mut ngap_rx), [(7, true)]);
            task.handle_uplink_rrc(7, RrcChannel::UlCcch1, OctetString::from_slice(&request))
                .await;

            let kgnb = derive_kgnb_star(
                &pair.map_or(old.kgnb, |pair| pair.nh),
                phys_cell_id_from_nci(cell),
                task.task_base.config.dl_arfcn,
            );
            let mut refreshed = Vec::new();
            while let Ok(TaskMessage::Message(m)) = ngap_rx.try_recv() {
                match m {
                    NgapMessage::AsKeyRefreshed { ue_id, kgnb } => refreshed.push((ue_id, kgnb)),
                    NgapMessage::UeInactivity { .. } => panic!("not resumed yet"),
                    _ => {}
                }
            }
            assert_eq!(refreshed, [(7, kgnb)]);
            let new = task
                .ue_manager
                .try_find_ue(7)
                .unwrap()
                .srb_security()
                .unwrap();
            let (_, resume) = try_take_downlink_rrc(&mut rls_rx, 7).expect("the RRCResume");
            assert!(ue_side_security()
                .unprotect(0, 0, 1, resume.data())
                .is_err());
            let resume = new.unprotect(0, 0, 1, resume.data()).expect("the new keys");
            let Ok(DlDcchMessage::RrcResume(resume)) = dispatch_dl_dcch(&resume) else {
                panic!("an RRCResume");
            };
            assert!(
                task.unprotect_ul_dcch(7, &OctetString::from_slice(&before))
                    .is_none(),
                "a message from before the suspend"
            );
            let complete = encode_rrc_resume_complete(&RrcResumeCompleteParams {
                rrc_transaction_id: resume.rrc_transaction_id,
                dedicated_nas_message: None,
                selected_plmn_identity: None,
            })
            .unwrap();
            let complete = new.protect(0, 0, 0, &complete);
            task.handle_uplink_rrc(7, RrcChannel::UlDcch, OctetString::from_slice(&complete))
                .await;
            assert_eq!(told_inactivity(&mut ngap_rx), [(7, false)]);
        });
    }

    /// The UE's view of the same security state, built through the SHARED layer.
    fn ue_side_security() -> nextgsim_pdcp::srb_security::SrbSecurity {
        nextgsim_pdcp::srb_security::SrbSecurity::new(AS_K_ENC, AS_K_INT, 2, 2).expect("legal ids")
    }

    /// #31, criterion 4: the **SecurityModeCommand** itself is integrity protected
    /// and NOT ciphered (TS 38.331 §5.3.4.2), and the UE's verifier accepts it.
    ///
    /// Added because a revert round found this untested: making the command go out
    /// unprotected left every UE-side SMC test green, since those tests compute the
    /// MAC themselves rather than taking it from the gNB's send path.
    #[test]
    fn the_security_mode_command_is_integrity_protected_and_not_ciphered() {
        use nextgsim_rrc::procedures::rrc_reestablishment::{
            phys_cell_id_from_nci, SIMULATED_C_RNTI,
        };
        use nextgsim_rrc::procedures::security_mode::{
            decode_security_mode_command, encode_security_mode_command, CipheringAlgorithmType,
            IntegrityAlgorithmType, SecurityAlgorithms, SecurityModeCommandParams,
        };

        let (task_base, _app_rx, _ngap_rx, rrc_drop, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(as_security_config(), 16);
        drop(rrc_drop);
        let mut task = RrcTask::new(task_base);

        let smc = encode_security_mode_command(&SecurityModeCommandParams {
            rrc_transaction_id: 0,
            security_algorithms: SecurityAlgorithms {
                ciphering_algorithm: CipheringAlgorithmType::Nea2,
                integrity_algorithm: Some(IntegrityAlgorithmType::Nia2),
            },
        })
        .expect("encodes");

        run_async(async {
            establish_pending_setup(&mut task, 7).await;
            task.handle_as_security_for_reestablishment(
                7,
                ReestablishmentSecurity {
                    k_rrc_int: AS_K_INT,
                    k_rrc_enc: AS_K_ENC,
                    integrity_alg_id: 2,
                    ciphering_alg_id: 2,
                    c_rnti: SIMULATED_C_RNTI,
                    phys_cell_id: phys_cell_id_from_nci(task.task_base.config.nci),
                    next_hop_chaining_count: 0,
                    next_hop: None,
                    kgnb: [0x11; 32],
                },
            );
            while try_take_downlink_rrc(&mut rls_rx, 7).is_some() {}

            let protected = task.protect_security_mode_command(7, OctetString::from_slice(&smc));
            task.send_rrc_message(7, RrcChannel::DlDcch, protected)
                .await;
        });

        let (_ch, out) = try_take_downlink_rrc(&mut rls_rx, 7).expect("the command");
        let bytes = out.data();
        assert_eq!(
            bytes.len(),
            SRB_HEADER_LEN + smc.len() + MAC_I_LEN_GNB,
            "the command must carry a PDCP header and a MAC-I"
        );
        assert_eq!(
            &bytes[SRB_HEADER_LEN..][..smc.len()],
            &smc[..],
            "and must NOT be ciphered: the UE has not confirmed it can decipher \
             anything yet (TS 38.331 §5.3.4.2)"
        );
        assert!(
            decode_security_mode_command(&bytes[SRB_HEADER_LEN..][..smc.len()]).is_ok(),
            "so the command is still decodable as it stands on the wire"
        );

        // The MAC-I the UE would compute: integrity only, COUNT 0.
        let verified =
            nextgsim_pdcp::srb_security::SrbSecurity::new([0u8; 16], AS_K_INT, 0, 2).expect("ids");
        assert_eq!(
            verified.verify_integrity_only(
                GNB_SMC_PDCP_COUNT,
                SRB1_PDCP_BEARER,
                PDCP_DIRECTION_DOWNLINK,
                bytes,
            ),
            Ok(&smc[..]),
            "the MAC must be the one the UE computes, or activation fails with no \
             other symptom"
        );
    }

    /// #31, criterion 7: a downlink SRB1 PDU carries a MAC-I and is ciphered, and
    /// the **UE's** verifier accepts it.
    #[test]
    fn a_downlink_srb1_pdu_is_protected_and_the_ue_verifies_it() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(as_security_config(), 16);
        let mut task = RrcTask::new(task_base);

        let plaintext = vec![0x00u8, 0x01, 0x02, 0x03];
        run_async(async {
            activate_as_security(&mut task, 7).await;
            // Drain everything the setup emitted, so the next PDU is ours.
            while try_take_downlink_rrc(&mut rls_rx, 7).is_some() {}
            task.send_rrc_message(7, RrcChannel::DlDcch, OctetString::from_slice(&plaintext))
                .await;
        });

        let (channel, protected) = try_take_downlink_rrc(&mut rls_rx, 7).expect("a downlink PDU");
        assert_eq!(channel, RrcChannel::DlDcch);
        let bytes = protected.data();
        assert_eq!(
            bytes.len(),
            SRB_HEADER_LEN + plaintext.len() + MAC_I_LEN_GNB,
            "a PDCP header and a MAC-I"
        );
        assert_ne!(
            &bytes[SRB_HEADER_LEN..][..plaintext.len()],
            &plaintext[..],
            "and the PDU must be ciphered, not just tagged"
        );

        // The DL sequence continues at 1: COUNT 0 was the SecurityModeCommand.
        let recovered = ue_side_security()
            .unprotect(1, 0, 1, bytes)
            .expect("the UE must verify what the gNB protected");
        assert_eq!(recovered, plaintext);
    }

    /// #31, criterion 7: an uplink PDU with a forged MAC-I is **discarded** and
    /// never reaches a handler (TS 33.501 §6.5).
    #[test]
    fn an_uplink_srb1_pdu_with_a_forged_mac_is_discarded_before_dispatch() {
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(as_security_config(), 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            activate_as_security(&mut task, 7).await;
            while try_take_downlink_rrc(&mut rls_rx, 7).is_some() {}
            while ngap_rx.try_recv().is_ok() {}

            // A well-formed uplink NAS PDU, protected then forged.
            let nas = vec![0x08u8, 0x00, 0x7E, 0x00, 0x41];
            let mut protected = ue_side_security().protect(1, 0, 0, &nas);
            let last = protected.len() - 1;
            protected[last] ^= 0xFF;

            task.handle_ul_dcch_message(7, &OctetString::from_slice(&protected))
                .await;
        });

        assert!(
            ngap_rx.try_recv().is_err(),
            "a PDU that failed integrity must reach NO handler: nothing may be \
             forwarded to NGAP from it"
        );
    }

    /// The guard's own verdict, asserted directly (issue #31, criterion 4).
    ///
    /// Added because the dispatch-level test above is **not sufficient on its own**:
    /// a revert round that passed the forged PDU through unchanged also left it
    /// green, because ciphertext is undispatchable anyway and nothing reached NGAP
    /// either way. This asserts what actually distinguishes discard from
    /// pass-through — `unprotect_ul_dcch` returning `None` — with the valid PDU as
    /// the positive control.
    #[test]
    fn unprotect_ul_dcch_returns_none_for_a_forged_mac_and_the_plaintext_for_a_valid_one() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(as_security_config(), 16);
        let mut task = RrcTask::new(task_base);

        let nas = vec![0x08u8, 0x00, 0x7E, 0x00, 0x41];
        run_async(async {
            activate_as_security(&mut task, 7).await;
            while try_take_downlink_rrc(&mut rls_rx, 7).is_some() {}

            // Valid first, consuming UL COUNT 1 (the SecurityModeComplete took 0).
            let good = ue_side_security().protect(1, 0, 0, &nas);
            let recovered = task
                .unprotect_ul_dcch(7, &OctetString::from_slice(&good))
                .expect("a valid PDU must be accepted");
            assert_eq!(
                recovered.data(),
                &nas[..],
                "and must be DECIPHERED: returning the ciphertext unchanged would \
                 make every dispatcher fail for the wrong reason"
            );

            // Then a forged one at UL COUNT 2.
            let mut bad = ue_side_security().protect(2, 0, 0, &nas);
            let last = bad.len() - 1;
            bad[last] ^= 0xFF;
            assert!(
                task.unprotect_ul_dcch(7, &OctetString::from_slice(&bad))
                    .is_none(),
                "a forged MAC-I must yield None -- the PDU is DISCARDED, not passed \
                 on for a dispatcher to fail on (TS 33.501 §6.5)"
            );
            assert_eq!(ue_failures(&task), 1, "counted (#924)");

            // It moved nothing: the genuine COUNT 2 is accepted (#924), and so is
            // COUNT 5 after three lost ones (#925). A replay is discarded and is
            // no integrity failure.
            for (count, accepted) in [(2, true), (5, true), (5, false), (3, false), (6, true)] {
                let pdu = ue_side_security().protect(count, 0, 0, &nas);
                assert_eq!(
                    task.unprotect_ul_dcch(7, &OctetString::from_slice(&pdu))
                        .is_some(),
                    accepted,
                    "COUNT {count}"
                );
            }
            assert_eq!(ue_failures(&task), 1);
        });
    }

    /// #285, TS 38.331 §5.3.4.3: AS security activates only on a SecurityModeComplete
    /// whose MAC-I (UL COUNT 0) verifies. An unprotected Complete -- what the gNB
    /// used to accept -- or one with a forged MAC-I does not activate, and the
    /// gNB keeps sending in the clear.
    #[test]
    fn only_a_verified_security_mode_complete_activates_as_security() {
        use nextgsim_rrc::procedures::rrc_reestablishment::{
            phys_cell_id_from_nci, SIMULATED_C_RNTI,
        };
        use nextgsim_rrc::procedures::security_mode::{
            encode_security_mode_complete, SecurityModeCompleteParams,
        };
        for case in ["unprotected", "forged"] {
            let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
                GnbTaskBase::new(as_security_config(), 16);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                establish_pending_setup(&mut task, 7).await;
                task.handle_as_security_for_reestablishment(
                    7,
                    ReestablishmentSecurity {
                        k_rrc_int: AS_K_INT,
                        k_rrc_enc: AS_K_ENC,
                        integrity_alg_id: 2,
                        ciphering_alg_id: 2,
                        c_rnti: SIMULATED_C_RNTI,
                        phys_cell_id: phys_cell_id_from_nci(task.task_base.config.nci),
                        next_hop_chaining_count: 0,
                        next_hop: None,
                        kgnb: [0x11; 32],
                    },
                );
                task.ue_manager
                    .try_find_ue_mut(7)
                    .unwrap()
                    .smc_awaiting_answer = true;
                let pdu = match case {
                    "unprotected" => encode_security_mode_complete(&SecurityModeCompleteParams {
                        rrc_transaction_id: 0,
                    })
                    .unwrap(),
                    _ => {
                        let mut p = protected_smc_complete(0);
                        let last = p.len() - 1;
                        p[last] ^= 0x01;
                        p
                    }
                };
                task.handle_ul_dcch_message(7, &OctetString::from_slice(&pdu))
                    .await;
                assert!(
                    !task.ue_manager.try_find_ue(7).unwrap().as_security_active(),
                    "{case} SecurityModeComplete must not activate"
                );
            });
        }
    }

    /// #285, TS 33.501 §6.7.4: the gNB starts downlink protection right after
    /// sending the SecurityModeCommand, before the Complete: the DL-DCCH PDU that
    /// follows the command (here the DL NAS of the same Initial Context Setup) is
    /// protected at DL COUNT 1, which is where the UE, having verified the command,
    /// expects it. A SecurityModeFailure turns it back off.
    #[test]
    fn downlink_protection_starts_with_the_security_mode_command() {
        use nextgsim_rrc::procedures::rrc_reestablishment::{
            phys_cell_id_from_nci, SIMULATED_C_RNTI,
        };
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(as_security_config(), 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            establish_pending_setup(&mut task, 7).await;
            task.handle_as_security_for_reestablishment(
                7,
                ReestablishmentSecurity {
                    k_rrc_int: AS_K_INT,
                    k_rrc_enc: AS_K_ENC,
                    integrity_alg_id: 2,
                    ciphering_alg_id: 2,
                    c_rnti: SIMULATED_C_RNTI,
                    phys_cell_id: phys_cell_id_from_nci(task.task_base.config.nci),
                    next_hop_chaining_count: 0,
                    next_hop: None,
                    kgnb: [0x11; 32],
                },
            );
            let ctx = task.ue_manager.try_find_ue_mut(7).unwrap();
            ctx.smc_awaiting_answer = true;
            ctx.dl_protection_active = true; // as the SMC arm sets it once sent
            ctx.smc_sent_at = Some(std::time::Instant::now());
            let plain = vec![0x28u8, 0x11, 0x22];
            let sent = task
                .protect_dl_dcch(7, RrcChannel::DlDcch, OctetString::from_slice(&plain))
                .expect("sent");
            assert_eq!(
                ue_side_security().unprotect(1, 0, 1, sent.data()).unwrap(),
                plain,
                "protected at DL COUNT 1 before the SecurityModeComplete"
            );
            task.handle_security_mode_failure(7, 0).await;
            let after = task
                .protect_dl_dcch(7, RrcChannel::DlDcch, OctetString::from_slice(&plain))
                .expect("sent");
            assert_eq!(
                after.data(),
                &plain[..],
                "back in the clear after a failure"
            );
        });
    }

    /// #285: a re-establishment restarts both SRB1 COUNTs at 0, and the
    /// RRCReestablishment goes out integrity protected but NOT ciphered
    /// (TS 38.331 §5.3.7.4, §5.3.7.5).
    #[test]
    fn a_reestablishment_restarts_srb1_and_sends_an_integrity_only_reestablishment() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(as_security_config(), 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            activate_as_security(&mut task, 7).await;
            let ctx = task.ue_manager.try_find_ue_mut(7).unwrap();
            ctx.reestablish_srb1_pdcp();
            ctx.dl_next_integrity_only = true;
            let plain = vec![0x55u8, 0x66, 0x77];
            let sent = task
                .protect_dl_dcch(7, RrcChannel::DlDcch, OctetString::from_slice(&plain))
                .expect("sent");
            assert_eq!(
                ue_side_security().verify_integrity_only(0, 0, 1, sent.data()),
                Ok(&plain[..]),
                "MAC-I at DL COUNT 0, not ciphered"
            );
            // The next one is ciphered again, at DL COUNT 1.
            let next = task
                .protect_dl_dcch(7, RrcChannel::DlDcch, OctetString::from_slice(&plain))
                .expect("sent");
            assert_eq!(
                ue_side_security().unprotect(1, 0, 1, next.data()).unwrap(),
                plain
            );
            // And the uplink restarted at COUNT 0 too.
            let ul = ue_side_security().protect(0, 0, 0, &plain);
            assert!(task
                .unprotect_ul_dcch(7, &OctetString::from_slice(&ul))
                .is_some());
            while try_take_downlink_rrc(&mut rls_rx, 7).is_some() {}
        });
    }

    /// The positive control: the SAME uplink PDU with its real MAC-I is accepted
    /// and dispatched. Without it, "discarded" could mean the gNB discards
    /// everything once security is on.
    #[test]
    fn an_uplink_srb1_pdu_with_a_valid_mac_is_accepted_and_dispatched() {
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(as_security_config(), 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            activate_as_security(&mut task, 7).await;
            while try_take_downlink_rrc(&mut rls_rx, 7).is_some() {}
            while ngap_rx.try_recv().is_ok() {}

            // A real UL-DCCH ULInformationTransfer, integrity protected and ciphered
            // as the UE sends it. Was the bespoke `[0x08, 0x00, NAS…]` framing until
            // issue #151 made the UE a conformant typed peer.
            let nas = encode_ul_information_transfer(&UlInformationTransferParams {
                dedicated_nas_message: Some(vec![0x7E, 0x00, 0x41]),
            })
            .expect("encode ULInformationTransfer");
            let protected = ue_side_security().protect(1, 0, 0, &nas);
            task.handle_ul_dcch_message(7, &OctetString::from_slice(&protected))
                .await;
        });

        assert!(
            ngap_rx.try_recv().is_ok(),
            "the valid PDU must be deciphered and dispatched; otherwise the \
             forged-MAC test above says nothing"
        );
    }

    /// #31, criterion 5: a DRB-establishing RRCReconfiguration is refused while AS
    /// security activation has not even been initiated (no protected
    /// SecurityModeCommand went out), because a DRB carries user data
    /// (TS 33.501 §6.6.1). Once the command is out it goes, protected (#700).
    #[test]
    fn a_drb_reconfiguration_is_refused_before_as_security_is_activated() {
        let (task_base, _app_rx, _ngap_rx, rrc_tx_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(as_security_config(), 16);
        let mut task = RrcTask::new(task_base);
        let (tx, rx) = tokio::sync::mpsc::channel::<TaskMessage<RrcMessage>>(4);
        drop(rrc_tx_rx);

        run_async(async {
            // Set up the UE but do NOT activate security.
            establish_pending_setup(&mut task, 7).await;
            while try_take_downlink_rrc(&mut rls_rx, 7).is_some() {}

            tx.send(TaskMessage::Message(RrcMessage::RrcReconfiguration {
                ue_id: 7,
                pdu: OctetString::from_slice(&[0x00, 0x00, 0x00]),
            }))
            .await
            .expect("queued");
            tx.send(TaskMessage::Shutdown).await.expect("queued");
            drop(tx);
            task.run(rx).await;
        });

        assert!(
            try_take_downlink_rrc(&mut rls_rx, 7).is_none(),
            "no DRB configuration may cross the radio before AS security is active"
        );
    }

    /// #627: a reconfiguration refused before AS security does not take the NAS
    /// PDUs of its `dedicatedNAS-MessageList` with it. Each goes in a
    /// DLInformationTransfer, as it did before it rode the reconfiguration
    /// (TS 38.413 §8.2.2.2: the NG-RAN node "shall pass it to the UE").
    #[test]
    fn a_refused_reconfigurations_nas_pdus_still_reach_the_ue_627() {
        use nextgsim_rrc::procedures::dcch_dispatch::{dispatch_dl_dcch, DlDcchMessage};
        use nextgsim_rrc::procedures::rrc_reconfiguration::build_drb_release_reconfiguration_params;

        let nas_a = vec![0x2E, 0x01, 0x01, 0xD3, 0x24];
        let nas_b = vec![0x2E, 0x01, 0x02, 0xD3, 0x24];
        let mut params = build_drb_release_reconfiguration_params(0, &[(1, 4)]).expect("build");
        params.dedicated_nas_message_list = vec![nas_a.clone(), nas_b.clone()];
        let pdu = encode_rrc_reconfiguration(&params).expect("encode");

        // Connected, so a DLInformationTransfer can go, but AS security is not active.
        let (mut task, _ngap_rx, mut rls_rx) = rrc_task_with_connected_ue(as_security_config(), 7);
        let (tx, rx) = tokio::sync::mpsc::channel::<TaskMessage<RrcMessage>>(4);

        run_async(async {
            tx.send(TaskMessage::Message(RrcMessage::RrcReconfiguration {
                ue_id: 7,
                pdu: OctetString::from_slice(&pdu),
            }))
            .await
            .expect("queued");
            tx.send(TaskMessage::Shutdown).await.expect("queued");
            drop(tx);
            task.run(rx).await;
        });

        let sent: Vec<DlDcchMessage> = std::iter::from_fn(|| try_take_downlink_rrc(&mut rls_rx, 7))
            .map(|(_, data)| dispatch_dl_dcch(data.data()).expect("a DL-DCCH-Message"))
            .collect();
        let nas: Vec<Vec<u8>> = sent
            .iter()
            .map(|m| match m {
                DlDcchMessage::DlInformationTransfer(t) => {
                    t.dedicated_nas_message.clone().expect("a NAS PDU")
                }
                other => panic!("only DLInformationTransfers may go, not {other:?}"),
            })
            .collect();
        assert_eq!(nas, vec![nas_a, nas_b], "each NAS PDU, in order");
    }

    /// #627 round 2: a refused reconfiguration whose NAS-PDU list cannot be read
    /// is not taken as one with no NAS PDUs: the gate says so (an error, logged as
    /// a warning) and sends nothing in their place. A readable one passes on each
    /// of its PDUs. Before, a decode error gave an empty list, silently.
    #[test]
    fn a_refused_reconfiguration_that_does_not_decode_is_reported_627() {
        use nextgsim_rrc::procedures::rrc_reconfiguration::build_drb_release_reconfiguration_params;

        let mut params = build_drb_release_reconfiguration_params(0, &[(1, 4)]).expect("build");
        params.dedicated_nas_message_list = vec![vec![0x2E, 0x01, 0x01, 0xD3, 0x24]];
        let good = encode_rrc_reconfiguration(&params).expect("encode");
        let truncated = &good[..2];

        let (mut task, _ngap_rx, mut rls_rx) = rrc_task_with_connected_ue(as_security_config(), 7);
        run_async(async {
            assert!(
                task.pass_on_refused_reconfigurations_nas_pdus(7, truncated)
                    .await
                    .is_err(),
                "an unreadable list is reported, not taken as empty"
            );
            assert!(
                try_take_downlink_rrc(&mut rls_rx, 7).is_none(),
                "nothing goes in its place"
            );
            assert_eq!(
                task.pass_on_refused_reconfigurations_nas_pdus(7, &good)
                    .await
                    .expect("readable"),
                1,
                "control: a readable list's PDU is passed on"
            );
            assert!(try_take_downlink_rrc(&mut rls_rx, 7).is_some());
        });
    }

    /// #700: a connected UE keyed by the NGAP plane, with a protected SecurityModeCommand
    /// sent and not yet answered -- where an Initial Context Setup leaves it
    /// when it hands over the DRB setup of the sessions it carries. Returns the
    /// SecurityModeCommand's DL-DCCH PDU.
    async fn awaiting_security_mode_answer_700(
        task: &mut RrcTask,
        rls_rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<RlsMessage>>,
        ue_id: i32,
    ) -> OctetString {
        use nextgsim_rrc::procedures::rrc_reestablishment::{
            phys_cell_id_from_nci, SIMULATED_C_RNTI,
        };
        use nextgsim_rrc::procedures::security_mode::{
            encode_security_mode_command, CipheringAlgorithmType, IntegrityAlgorithmType,
            SecurityAlgorithms, SecurityModeCommandParams,
        };
        task.handle_as_security_for_reestablishment(
            ue_id,
            ReestablishmentSecurity {
                k_rrc_int: AS_K_INT,
                k_rrc_enc: AS_K_ENC,
                integrity_alg_id: 2,
                ciphering_alg_id: 2,
                c_rnti: SIMULATED_C_RNTI,
                phys_cell_id: phys_cell_id_from_nci(task.task_base.config.nci),
                next_hop_chaining_count: 0,
                next_hop: None,
                kgnb: [0x11; 32],
            },
        );
        while try_take_downlink_rrc(rls_rx, ue_id).is_some() {}
        let smc = encode_security_mode_command(&SecurityModeCommandParams {
            rrc_transaction_id: 0,
            security_algorithms: SecurityAlgorithms {
                ciphering_algorithm: CipheringAlgorithmType::Nea2,
                integrity_algorithm: Some(IntegrityAlgorithmType::Nia2),
            },
        })
        .expect("encode SecurityModeCommand");
        task.handle_security_mode_command(ue_id, OctetString::from_slice(&smc))
            .await;
        try_take_downlink_rrc(rls_rx, ue_id)
            .expect("the SecurityModeCommand")
            .1
    }

    /// #700: a DRB setup carrying a NAS PDU, as #690 builds it for a session.
    fn drb_setup_with_nas_700(nas: &[u8]) -> Vec<u8> {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            build_drb_reconfiguration_params, DrbIntegrityProtection, DrbRlcMode,
        };
        let mut params = build_drb_reconfiguration_params(
            0,
            5,
            1,
            4,
            &[9],
            true,
            DrbIntegrityProtection::Disabled,
            DrbRlcMode::Unacknowledged,
            None,
        )
        .expect("build");
        params.dedicated_nas_message_list = vec![nas.to_vec()];
        encode_rrc_reconfiguration(&params).expect("encode")
    }

    /// #700: the DRB setup an Initial Context Setup hands over right behind the
    /// SecurityModeCommand goes to the UE, protected with the new keys at the
    /// next DL COUNT, instead of being refused for want of the Complete.
    /// TS 38.331 §5.3.1.2: the network may establish DRBs "prior to receiving
    /// the confirmation of the initial AS security activation from the UE", and
    /// "will apply both ciphering and integrity protection" to that
    /// reconfiguration.
    #[test]
    fn a_drb_setup_behind_the_security_mode_command_goes_protected_700() {
        let nas = vec![0x2E, 0x05, 0x01, 0xC2, 0x11, 0x00];
        let setup = drb_setup_with_nas_700(&nas);
        let (mut task, _ngap_rx, mut rls_rx) = rrc_task_with_connected_ue(as_security_config(), 7);
        run_async(async {
            awaiting_security_mode_answer_700(&mut task, &mut rls_rx, 7).await;
            task.handle_rrc_reconfiguration(7, OctetString::from_slice(&setup))
                .await;
        });
        let (_, sent) = try_take_downlink_rrc(&mut rls_rx, 7)
            .expect("the DRB setup goes, not refused for want of the Complete");
        assert_eq!(
            ue_side_security()
                .unprotect(1, 0, 1, sent.data())
                .expect("protected with the new keys"),
            add_srb2(&setup).unwrap().unwrap(),
            "the DRB setup itself, with SRB2 (#937), at DL COUNT 1 behind the command"
        );
        assert!(
            try_take_downlink_rrc(&mut rls_rx, 7).is_none(),
            "nothing else: its NAS PDU rides it, it is not also passed on"
        );
        assert_eq!(
            task.ue_manager
                .try_find_ue(7)
                .unwrap()
                .reconfigurations_before_smc_answer
                .len(),
            1,
            "kept until the command is answered"
        );
    }

    /// #700: when the UE answers the SecurityModeCommand with a
    /// SecurityModeFailure it could not read the DRB setup sent behind it, which
    /// went protected with the keys it refused: the radio bearer establishment
    /// failed (TS 38.331 §5.3.1.2). The NAS PDU it carried is passed on in the
    /// clear, as for a reconfiguration refused outright (#627).
    #[test]
    fn a_security_mode_failure_passes_on_the_unread_drb_setups_nas_700() {
        use nextgsim_rrc::procedures::dcch_dispatch::{dispatch_dl_dcch, DlDcchMessage};
        let nas = vec![0x2E, 0x05, 0x01, 0xC2, 0x11, 0x00];
        let setup = drb_setup_with_nas_700(&nas);
        let (mut task, _ngap_rx, mut rls_rx) = rrc_task_with_connected_ue(as_security_config(), 7);
        run_async(async {
            awaiting_security_mode_answer_700(&mut task, &mut rls_rx, 7).await;
            task.handle_rrc_reconfiguration(7, OctetString::from_slice(&setup))
                .await;
            while try_take_downlink_rrc(&mut rls_rx, 7).is_some() {}
            task.handle_security_mode_failure(7, 0).await;
        });
        let (_, sent) = try_take_downlink_rrc(&mut rls_rx, 7).expect("the NAS PDU is passed on");
        match dispatch_dl_dcch(sent.data()).expect("in the clear: a DL-DCCH-Message") {
            DlDcchMessage::DlInformationTransfer(t) => {
                assert_eq!(t.dedicated_nas_message, Some(nas));
            }
            other => panic!("a DLInformationTransfer, not {other:?}"),
        }
        assert!(try_take_downlink_rrc(&mut rls_rx, 7).is_none());
        assert!(task
            .ue_manager
            .try_find_ue(7)
            .unwrap()
            .reconfigurations_before_smc_answer
            .is_empty());
    }

    /// #937, TS 38.331 §5.3.1.1, §4.2.2: SRB2 goes to the UE with its first DRB and not
    /// again. From then on NAS messages are on SRB2, at COUNTs of its own, and only they.
    #[test]
    fn srb2_comes_with_the_first_drb_and_takes_the_nas_937() {
        let setup = drb_setup_with_nas_700(&[0x2E, 0x05]);
        let uplink = |nas: &[u8]| {
            encode_ul_information_transfer(&UlInformationTransferParams {
                dedicated_nas_message: Some(nas.to_vec()),
            })
            .expect("encode")
        };
        let (mut task, mut ngap_rx, mut rls_rx) =
            rrc_task_with_connected_ue(as_security_config(), 7);
        let keys = ue_side_security();
        let mut sent = Vec::new();
        run_async(async {
            awaiting_security_mode_answer_700(&mut task, &mut rls_rx, 7).await;
            let nas = OctetString::from_slice(&[0x7E, 0x00, 0x42]);
            task.handle_nas_delivery(7, nas.clone()).await;
            for _ in 0..2 {
                task.handle_rrc_reconfiguration(7, OctetString::from_slice(&setup))
                    .await;
                task.handle_nas_delivery(7, nas.clone()).await;
            }
            while let Some(pdu) = try_take_downlink_rrc(&mut rls_rx, 7) {
                sent.push(pdu);
            }

            task.handle_ul_dcch_message(7, &OctetString::from_slice(&protected_smc_complete(0)))
                .await;
            while ngap_rx.try_recv().is_ok() {}
            let first = keys.protect(0, SRB2_PDCP_BEARER, PDCP_DIRECTION_UPLINK, &uplink(&[1]));
            let mut forged =
                keys.protect(1, SRB2_PDCP_BEARER, PDCP_DIRECTION_UPLINK, &uplink(&[2]));
            *forged.last_mut().unwrap() ^= 1;
            let not_nas = keys.protect(
                1,
                SRB2_PDCP_BEARER,
                PDCP_DIRECTION_UPLINK,
                &reestablishment_complete_pdu(0),
            );
            let last = keys.protect(2, SRB2_PDCP_BEARER, PDCP_DIRECTION_UPLINK, &uplink(&[3]));
            // The second one is a replay
            for pdu in [&first, &first, &forged, &not_nas, &last] {
                let pdu = OctetString::from_slice(pdu);
                task.handle_uplink_rrc(7, RrcChannel::UlDcchSrb2, pdu).await;
            }
        });
        let expected = [
            (RrcChannel::DlDcch, 1),
            (RrcChannel::DlDcch, 2),
            (RrcChannel::DlDcchSrb2, 0),
            (RrcChannel::DlDcch, 3),
            (RrcChannel::DlDcchSrb2, 1),
        ];
        assert_eq!(sent.len(), expected.len());
        let plain: Vec<Vec<u8>> = sent
            .iter()
            .zip(expected)
            .map(|((channel, pdu), (on, count))| {
                assert_eq!(*channel, on);
                let bearer = u8::from(on == RrcChannel::DlDcchSrb2);
                keys.unprotect(count, bearer, PDCP_DIRECTION_DOWNLINK, pdu.data())
                    .expect("at the next COUNT of its bearer")
            })
            .collect();
        assert_eq!(Some(&plain[1]), add_srb2(&setup).unwrap().as_ref());
        assert_eq!(plain[3], setup, "the UE has SRB2 already");
        let (nas, _) = ngap_trace(&mut ngap_rx);
        assert_eq!(nas, [[1], [3]]);
        let ctx = task.ue_manager.try_find_ue(7).unwrap();
        assert_eq!(ctx.srb2, Some(Srb2Counts { dl: 2, ul: 3 }));
        assert_eq!(ctx.ul_integrity_failures, 1);
    }

    /// #937: a UE that was given no SRB2 has nothing to send on it.
    #[test]
    fn a_pdu_on_srb2_from_a_ue_without_it_is_discarded_937() {
        let transfer = encode_ul_information_transfer(&UlInformationTransferParams {
            dedicated_nas_message: Some(vec![0x7E, 0x00, 0x43]),
        })
        .expect("encode");
        let config = GnbConfig {
            as_security_enabled: false,
            ..test_config()
        };
        let (mut task, mut ngap_rx, _rls_rx) = rrc_task_with_connected_ue(config, 7);
        for srb2 in [None, Some(Srb2Counts::default())] {
            task.ue_manager.try_find_ue_mut(7).unwrap().srb2 = srb2;
            let pdu = OctetString::from_slice(&transfer);
            run_async(task.handle_uplink_rrc(7, RrcChannel::UlDcchSrb2, pdu));
            assert_eq!(
                ngap_trace(&mut ngap_rx).0.len(),
                usize::from(srb2.is_some())
            );
        }
    }

    /// #937, TS 38.331 §5.3.7.1: the first message after a re-establishment resumes SRB2
    /// and the DRBs, on SRB1. A NAS message that waited goes behind it on SRB2, whose
    /// COUNTs start again.
    #[test]
    fn a_reestablished_ue_gets_its_srb2_and_drbs_back_first_937() {
        use nextgsim_rrc::procedures::information_transfer::decode_dl_information_transfer;
        use nextgsim_rrc::procedures::srb2::read_srb2;
        let config = as_security_config();
        let nci = config.nci;
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            secured_context(&mut task);
            let ctx = task.ue_manager.try_find_ue_mut(1).unwrap();
            ctx.srb2 = Some(Srb2Counts { dl: 4, ul: 9 });
            ctx.drb_mirror
                .apply_reconfiguration(&drb_setup_with_nas_700(&[]), |_| {
                    nextgsim_rrc::procedures::drb_l2_config::DrbRlcMode::Unacknowledged
                });
            assert_eq!(ctx.drb_mirror.drb_ids(), [1]);
            task.handle_uplink_rrc(
                1,
                RrcChannel::UlCcch,
                reestablishment_request_pdu(nci, &[0xA1; 16], false),
            )
            .await;
            let new = pending_srb(&task, 1);
            let ctx = task.ue_manager.try_find_ue(1).unwrap();
            let tid = ctx.pending_reestablishment.as_ref().unwrap().transaction_id;
            let nas = vec![0x7E, 0x00, 0x68];
            task.handle_nas_delivery(1, OctetString::from_slice(&nas))
                .await;
            while try_take_downlink_rrc(&mut rls_rx, 1).is_some() {}
            let complete = new.protect(
                0,
                SRB1_PDCP_BEARER,
                PDCP_DIRECTION_UPLINK,
                &reestablishment_complete_pdu(tid),
            );
            task.handle_uplink_rrc(1, RrcChannel::UlDcch, OctetString::from_slice(&complete))
                .await;

            let (channel, pdu) = try_take_downlink_rrc(&mut rls_rx, 1).expect("the bearers");
            assert_eq!(channel, RrcChannel::DlDcch);
            let plain = new
                .unprotect(1, SRB1_PDCP_BEARER, PDCP_DIRECTION_DOWNLINK, pdu.data())
                .expect("on the new key");
            let data =
                nextgsim_rrc::procedures::rrc_reconfiguration::decode_rrc_reconfiguration(&plain)
                    .expect("an RRCReconfiguration");
            let rbc: nextgsim_rrc::codec::RadioBearerConfig =
                nextgsim_rrc::codec::decode_rrc(&data.radio_bearer_config.unwrap()).unwrap();
            assert_eq!(read_srb2(&rbc), Some(true));
            assert_eq!(rbc.drb_to_add_mod_list.unwrap().0.len(), 1);

            let (channel, pdu) = try_take_downlink_rrc(&mut rls_rx, 1).expect("the NAS message");
            assert_eq!(channel, RrcChannel::DlDcchSrb2);
            let plain = new
                .unprotect(0, SRB2_PDCP_BEARER, PDCP_DIRECTION_DOWNLINK, pdu.data())
                .expect("on the new key");
            let transfer = decode_dl_information_transfer(&plain).unwrap();
            assert_eq!(transfer.dedicated_nas_message, Some(nas));
        });
    }

    /// #704: the release requests the RRC task handed to NGAP, by cause.
    fn release_requests_704(
        ngap_rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<NgapMessage>>,
        ue: i32,
    ) -> usize {
        let mut n = 0;
        while let Ok(msg) = ngap_rx.try_recv() {
            if let TaskMessage::Message(NgapMessage::UeContextReleaseRequest { ue_id, cause }) = msg
            {
                assert_eq!(ue_id, ue);
                assert!(
                    matches!(cause, UeReleaseRequestCause::AsSecurityActivationFailure),
                    "{cause:?}"
                );
                n += 1;
            }
        }
        n
    }

    /// #704: what a failed activation leaves behind: no answer awaited, the
    /// downlink back in the clear, and the setup that rode behind the command
    /// passed on as its NAS PDU in a DLInformationTransfer.
    fn assert_activation_failed_704(
        task: &RrcTask,
        rls_rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<RlsMessage>>,
        nas: &[u8],
    ) {
        use nextgsim_rrc::procedures::dcch_dispatch::{dispatch_dl_dcch, DlDcchMessage};
        let ctx = task.ue_manager.try_find_ue(7).unwrap();
        assert!(!ctx.as_security_active());
        assert!(!ctx.dl_protection_active, "back in the clear");
        assert!(ctx.smc_sent_at.is_none() && !ctx.smc_awaiting_answer);
        assert!(ctx.reconfigurations_before_smc_answer.is_empty());
        let (_, sent) = try_take_downlink_rrc(rls_rx, 7).expect("the NAS PDU is passed on");
        match dispatch_dl_dcch(sent.data()).expect("in the clear: a DL-DCCH-Message") {
            DlDcchMessage::DlInformationTransfer(t) => {
                assert_eq!(t.dedicated_nas_message.as_deref(), Some(nas));
            }
            other => panic!("a DLInformationTransfer, not {other:?}"),
        }
        assert!(try_take_downlink_rrc(rls_rx, 7).is_none());
    }

    /// #704, TS 38.331 §5.3.4.3 / §5.3.1.2: a SecurityModeComplete whose MAC-I
    /// does not verify, answering the outstanding command, is a failed initial
    /// AS security activation, not a message to drop and wait past: the setup
    /// behind the command is passed on, and the AMF is asked to release the UE.
    /// Abuse: a second Complete, valid or forged, fails nothing again.
    #[test]
    fn an_unverified_security_mode_complete_fails_the_activation_704() {
        let nas = vec![0x2E, 0x05, 0x01, 0xC2, 0x11, 0x00];
        let setup = drb_setup_with_nas_700(&nas);
        let (mut task, mut ngap_rx, mut rls_rx) =
            rrc_task_with_connected_ue(as_security_config(), 7);
        let mut forged = protected_smc_complete(0);
        let last = forged.len() - 1;
        forged[last] ^= 0x01;
        run_async(async {
            awaiting_security_mode_answer_700(&mut task, &mut rls_rx, 7).await;
            task.handle_rrc_reconfiguration(7, OctetString::from_slice(&setup))
                .await;
            while try_take_downlink_rrc(&mut rls_rx, 7).is_some() {}
            task.handle_ul_dcch_message(7, &OctetString::from_slice(&forged))
                .await;
        });
        assert_activation_failed_704(&task, &mut rls_rx, &nas);
        assert_eq!(release_requests_704(&mut ngap_rx, 7), 1);

        run_async(async {
            for pdu in [forged.clone(), protected_smc_complete(0)] {
                task.handle_ul_dcch_message(7, &OctetString::from_slice(&pdu))
                    .await;
            }
        });
        assert!(!task.ue_manager.try_find_ue(7).unwrap().as_security_active());
        assert!(try_take_downlink_rrc(&mut rls_rx, 7).is_none());
        assert_eq!(
            release_requests_704(&mut ngap_rx, 7),
            0,
            "a late or replayed Complete fails nothing again"
        );
    }

    /// #704, TS 38.331 §5.3.1.2: "The network should release the RRC connection
    /// if the initial AS security activation and/ or the radio bearer
    /// establishment fails". A SecurityModeFailure now asks the AMF to release
    /// the UE (TS 38.413 §8.3.2); before, the gNB kept it, unprotected. A second
    /// SecurityModeFailure asks nothing more.
    #[test]
    fn a_security_mode_failure_asks_for_the_release_704() {
        let nas = vec![0x2E, 0x05, 0x01, 0xC2, 0x11, 0x00];
        let setup = drb_setup_with_nas_700(&nas);
        let (mut task, mut ngap_rx, mut rls_rx) =
            rrc_task_with_connected_ue(as_security_config(), 7);
        run_async(async {
            awaiting_security_mode_answer_700(&mut task, &mut rls_rx, 7).await;
            task.handle_rrc_reconfiguration(7, OctetString::from_slice(&setup))
                .await;
            while try_take_downlink_rrc(&mut rls_rx, 7).is_some() {}
            task.handle_security_mode_failure(7, 0).await;
        });
        assert_activation_failed_704(&task, &mut rls_rx, &nas);
        assert_eq!(release_requests_704(&mut ngap_rx, 7), 1);
        run_async(task.handle_security_mode_failure(7, 0));
        assert_eq!(release_requests_704(&mut ngap_rx, 7), 0);
    }

    /// #704, timeout: a protected SecurityModeCommand that is not answered
    /// within SECURITY_MODE_ANSWER_GUARD is a failed activation too, so a silent
    /// UE does not hold its context and the setups behind the command forever.
    /// Just inside the guard, nothing happens.
    #[test]
    fn an_unanswered_security_mode_command_fails_the_activation_in_time_704() {
        let nas = vec![0x2E, 0x05, 0x01, 0xC2, 0x11, 0x00];
        let setup = drb_setup_with_nas_700(&nas);
        let (mut task, mut ngap_rx, mut rls_rx) =
            rrc_task_with_connected_ue(as_security_config(), 7);
        run_async(async {
            awaiting_security_mode_answer_700(&mut task, &mut rls_rx, 7).await;
            task.handle_rrc_reconfiguration(7, OctetString::from_slice(&setup))
                .await;
            while try_take_downlink_rrc(&mut rls_rx, 7).is_some() {}
        });
        let sent = task
            .ue_manager
            .try_find_ue(7)
            .unwrap()
            .smc_sent_at
            .expect("armed");
        run_async(task.expire_security_mode_answers(
            sent + SECURITY_MODE_ANSWER_GUARD - Duration::from_millis(1),
        ));
        assert!(task.ue_manager.try_find_ue(7).unwrap().dl_protection_active);
        assert!(try_take_downlink_rrc(&mut rls_rx, 7).is_none());
        assert_eq!(release_requests_704(&mut ngap_rx, 7), 0, "not yet");

        run_async(task.expire_security_mode_answers(sent + SECURITY_MODE_ANSWER_GUARD));
        assert_activation_failed_704(&task, &mut rls_rx, &nas);
        assert_eq!(release_requests_704(&mut ngap_rx, 7), 1);
        run_async(task.expire_security_mode_answers(sent + 2 * SECURITY_MODE_ANSWER_GUARD));
        assert_eq!(release_requests_704(&mut ngap_rx, 7), 0, "once");
    }

    /// #704: only a verified SecurityModeComplete ends the wait. An unprotected
    /// UL-DCCH PDU the UE sent before it read the command (here a
    /// ULInformationTransfer) is passed on and the Complete behind it still
    /// verifies at UL COUNT 0 and activates. Before, the first UL PDU after the
    /// command ended the wait, so the Complete behind it could not verify.
    #[test]
    fn an_unprotected_pdu_before_the_complete_does_not_end_the_wait_704() {
        use nextgsim_rrc::procedures::information_transfer::{
            encode_ul_information_transfer, UlInformationTransferParams,
        };
        let (mut task, mut ngap_rx, mut rls_rx) =
            rrc_task_with_connected_ue(as_security_config(), 7);
        let transfer = encode_ul_information_transfer(&UlInformationTransferParams {
            dedicated_nas_message: Some(vec![0x7E, 0x00, 0x43]),
        })
        .expect("encode");
        run_async(async {
            awaiting_security_mode_answer_700(&mut task, &mut rls_rx, 7).await;
            task.handle_ul_dcch_message(7, &OctetString::from_slice(&transfer))
                .await;
            assert!(task.ue_manager.try_find_ue(7).unwrap().smc_awaiting_answer);
            task.handle_ul_dcch_message(7, &OctetString::from_slice(&protected_smc_complete(0)))
                .await;
        });
        let ctx = task.ue_manager.try_find_ue(7).unwrap();
        assert!(ctx.as_security_active(), "the Complete behind it verified");
        assert!(ctx.smc_sent_at.is_none());
        assert_eq!(release_requests_704(&mut ngap_rx, 7), 0);
    }

    /// #700: a SecurityModeComplete that activates AS security means the UE
    /// read what followed the command, so nothing is kept: a SecurityModeFailure
    /// arriving after it passes nothing on a second time.
    #[test]
    fn a_verified_security_mode_complete_settles_the_drb_setup_700() {
        let nas = vec![0x2E, 0x05, 0x01, 0xC2, 0x11, 0x00];
        let setup = drb_setup_with_nas_700(&nas);
        let (mut task, _ngap_rx, mut rls_rx) = rrc_task_with_connected_ue(as_security_config(), 7);
        run_async(async {
            awaiting_security_mode_answer_700(&mut task, &mut rls_rx, 7).await;
            task.handle_rrc_reconfiguration(7, OctetString::from_slice(&setup))
                .await;
            while try_take_downlink_rrc(&mut rls_rx, 7).is_some() {}
            // As a Complete whose MAC-I verified (the UL-DCCH path sets this).
            task.ue_manager
                .try_find_ue_mut(7)
                .unwrap()
                .smc_complete_verified = true;
            task.handle_security_mode_complete(7, 0).await;
            let ctx = task.ue_manager.try_find_ue(7).unwrap();
            assert!(ctx.as_security_active());
            assert!(ctx.reconfigurations_before_smc_answer.is_empty());
            task.handle_security_mode_failure(7, 0).await;
        });
        assert!(
            try_take_downlink_rrc(&mut rls_rx, 7).is_none(),
            "a late failure does not pass the NAS PDU on again"
        );
    }

    // ========================================================================
    // Non-zero transaction identifiers on the wire (issue #151). Unpinning them
    // is what the typed dispatch buys, and the gNB verifies the echo FAIL-CLOSED
    // -- so the round trip needs a positive AND a negative control.
    // ========================================================================

    // ========================================================================
    // Measurement-report-driven handover (TS 38.331 §5.5.5, issue #162). Both the
    // parser and the A3 evaluator existed, were tested, and were reached by nothing.
    // ========================================================================

    /// A real UPER `MeasurementReport` with one serving cell and one neighbour.
    fn measurement_report_pdu(serving_dbm: i32, neighbour_pci: u16, neighbour_dbm: i32) -> Vec<u8> {
        measurement_report_of(serving_dbm, &[(neighbour_pci, neighbour_dbm)])
    }

    /// A report with the neighbours (PCI, dBm).
    fn measurement_report_of(serving_dbm: i32, neighbours: &[(u16, i32)]) -> Vec<u8> {
        use nextgsim_rrc::procedures::measurement_report::{
            dbm_to_rsrp_range, encode_measurement_report, MeasCellResults, MeasResult2Nr,
            MeasResultCellNr, MeasResultNr, MeasResultServFreqNr, MeasurementReportParams,
        };
        let cell = |pci: u16, dbm: i32| MeasResultNr {
            phys_cell_id: Some(pci),
            cell_results: MeasResultCellNr {
                ssb_results: Some(MeasCellResults {
                    rsrp: Some(dbm_to_rsrp_range(f64::from(dbm))),
                    rsrq: None,
                    sinr: None,
                }),
                csi_rs_results: None,
            },
            rs_index_results: None,
        };
        encode_measurement_report(&MeasurementReportParams {
            meas_id: 1,
            serv_freq_results: vec![MeasResultServFreqNr {
                serv_cell_index: 0,
                meas_result_serving_cell: cell(1, serving_dbm),
                meas_result_best_neigh_cell: None,
            }],
            neigh_freq_results: vec![MeasResult2Nr {
                ssb_frequency_arfcn: None,
                ref_freq_csi_rs: None,
                meas_result_list: neighbours.iter().map(|&(p, dbm)| cell(p, dbm)).collect(),
            }],
            eutra_neigh_results: Vec::new(),
            enhanced_quantities: None,
        })
        .expect("encode MeasurementReport")
    }

    /// A neighbour comfortably better than the serving cell must move the UE. The target
    /// is not one of this gNB's cells, so the handover leaves over NGAP as HANDOVER
    /// REQUIRED -- which is the truth for a single-cell gNB, not a fallback (see
    /// `execute_handover`).
    #[test]
    fn a_measurement_report_with_a_better_neighbour_triggers_a_handover() {
        // #324: the reported PCI is resolved through the configured neighbours.
        // The neighbour is NCI 1050, whose PCI is 1050 % 1008 = 42 and whose gNB ID
        // is 1050 >> 4 = 65 with this gNB's 32-bit ID length; TAC 7.
        let mut config = test_config();
        config.handover_neighbours = vec![nextgsim_common::config::HandoverNeighbourConfig {
            nci: 1050,
            tac: 7,
            plmn: None,
            gnb_id_length: None,
            position: None,
        }];
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            establish_pending_setup(&mut task, 7).await;
            if let Some(ctx) = task.ue_manager.try_find_ue_mut(7) {
                ctx.on_setup_complete();
            }
            while ngap_rx.try_recv().is_ok() {}

            // Neighbour 20 dB better: past any plausible A3 offset plus hysteresis.
            let pdu = measurement_report_pdu(-100, 42, -80);
            task.handle_uplink_rrc(7, RrcChannel::UlDcch, OctetString::from_slice(&pdu))
                .await;
        });

        let mut initiated = None;
        while let Ok(msg) = ngap_rx.try_recv() {
            if let TaskMessage::Message(NgapMessage::InitiateHandover(init)) = msg {
                initiated = Some(init);
            }
        }
        let init =
            initiated.expect("a report naming a much better neighbour must start a handover");
        assert_eq!(init.ue_id, 7);
        assert_eq!(
            init.target_cell_identity, 1050,
            "the neighbour cell whose PCI the UE reported"
        );
        assert_eq!(init.target_gnb_id, 1050 >> 4, "that neighbour's gNB ID");
        assert_eq!(init.target_tac, 7, "and its TAC");
    }

    /// #1022: the best neighbour that the UE may go to is the target. PCI 42 is NCI 1050,
    /// PCI 43 is NCI 1051.
    #[test]
    fn a_forbidden_neighbour_is_no_target_1022() {
        for (forbidden, target) in [
            (vec![], Some(1050)),
            (vec![1051], Some(1050)),
            (vec![1050], Some(1051)),
            (vec![1050, 1051], None),
        ] {
            let mut config = neighbour_1050(test_config());
            let mut second = config.handover_neighbours[0];
            second.nci = 1051;
            config.handover_neighbours.push(second);
            let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
                GnbTaskBase::new(config, 16);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                establish_pending_setup(&mut task, 7).await;
                if let Some(ctx) = task.ue_manager.try_find_ue_mut(7) {
                    ctx.on_setup_complete();
                }
                // The last message counts, and that of another UE does not
                task.handle_forbidden_neighbours(7, vec![1050, 1051]);
                task.handle_forbidden_neighbours(7, forbidden.clone());
                task.handle_forbidden_neighbours(8, vec![1050, 1051]);
                let pdu = measurement_report_of(-100, &[(42, -70), (43, -80)]);
                task.handle_uplink_rrc(7, RrcChannel::UlDcch, OctetString::from_slice(&pdu))
                    .await;
            });
            let asked: Vec<u64> = initiations(&mut ngap_rx)
                .iter()
                .map(|i| i.target_cell_identity)
                .collect();
            assert_eq!(asked, Vec::from_iter(target), "{forbidden:?}");
        }
    }

    /// #1022: the SCell of this gNB is not a neighbour, though one may have its PCI.
    #[tokio::test]
    async fn the_scell_is_no_forbidden_neighbour_1022() {
        for (scell, forbidden) in [(None, true), (Some(42), false), (Some(43), true)] {
            let mut config = neighbour_1050(test_config());
            config.scell_phys_cell_id = scell;
            let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
                GnbTaskBase::new(config, 16);
            let mut task = RrcTask::new(task_base);
            task.handle_forbidden_neighbours(7, vec![1050]);
            assert_eq!(task.is_forbidden_neighbour(7, 42), forbidden, "{scell:?}");
        }
    }

    /// #1022: a neighbour's PLMN goes to NGAP with it.
    #[tokio::test]
    async fn the_plmn_of_a_neighbour_is_that_of_the_target_1022() {
        let plmn = Some(Plmn::new(1, 1, false));
        let mut config = neighbour_1050(test_config());
        config.handover_neighbours[0].plmn = plmn;
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        task.handover_to_reported_pci(7, 42).await;
        task.execute_handover(7, 1050, HandoverTrigger::default())
            .await;
        let asked = initiations(&mut ngap_rx);
        assert_eq!(asked.len(), 2);
        assert!(asked.iter().all(|i| i.target_plmn == plmn));
    }

    /// nextgsim#491: the knowledge demo gets a known UE's report, before the
    /// handover it leads to, and none of a UE this gNB does not serve.
    #[cfg(feature = "nextgsim-nkef")]
    #[test]
    fn a_measurement_report_reaches_the_knowledge_demo() {
        use crate::nkef::live::{Event, KnowledgeModeInTest};
        let (mut task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut sixg = task_base.init_6g_tasks(16);
        let mut task = RrcTask::new(task_base);
        let _mode = KnowledgeModeInTest::new("on");
        run_async(async {
            establish_pending_setup(&mut task, 7).await;
            if let Some(ctx) = task.ue_manager.try_find_ue_mut(7) {
                ctx.on_setup_complete();
            }
            let pdu = measurement_report_pdu(-100, 42, -80);
            for ue_id in [8, 7] {
                task.handle_uplink_rrc(ue_id, RrcChannel::UlDcch, OctetString::from_slice(&pdu))
                    .await;
            }
        });
        let mut seen = Vec::new();
        while let Ok(TaskMessage::Message(m)) = sixg.nkef_rx.try_recv() {
            if let crate::tasks::NkefMessage::Saw { ue_id, event, .. } = m {
                seen.push((ue_id, event));
            }
        }
        let report = Event::A3Report {
            serving_dbm: -100,
            neighbours: vec![(42, -80)],
        };
        assert_eq!(seen, [(7, report)]);
    }

    /// What RRC asked NGAP to start since the last drain (`InitiateHandover`),
    /// in order.
    fn initiations(
        rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<NgapMessage>>,
    ) -> Vec<crate::tasks::HandoverInitiation> {
        let mut out = Vec::new();
        while let Ok(m) = rx.try_recv() {
            if let TaskMessage::Message(NgapMessage::InitiateHandover(init)) = m {
                out.push(*init);
            }
        }
        out
    }

    /// The configured inter-gNB neighbour of the handover tests: NCI 1050, PCI
    /// 1050 % 1008 = 42, TAC 7.
    fn neighbour_1050(mut config: GnbConfig) -> GnbConfig {
        config.handover_neighbours = vec![nextgsim_common::config::HandoverNeighbourConfig {
            nci: 1050,
            tac: 7,
            plmn: None,
            gnb_id_length: None,
            position: None,
        }];
        config
    }

    /// D441D's anchor (nextgsim#467): "the core sees the same NGAP cause in
    /// both arms". An NWDAF-recommended handover and an A3-triggered one to the
    /// same neighbour each reach the wire as one HANDOVER REQUIRED with cause
    /// radioNetwork handover-desirable-for-radio-reason (TS 38.413 §9.3.1.2),
    /// the cause the #483 baseline in `ngap::task` pins for the A3 path. Taken
    /// from RRC's handler to the NGAP encoder, so a trigger that set its own
    /// cause on either path fails here.
    #[test]
    fn the_nwdaf_and_the_a3_handover_carry_the_same_cause() {
        use nextgsim_ngap::procedures::handover::HandoverCause;
        use nextgsim_ngap::procedures::ng_setup::RadioNetworkCause;
        for path in ["nwdaf", "a3"] {
            let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
                GnbTaskBase::new(neighbour_1050(test_config()), 16);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                establish_pending_setup(&mut task, 7).await;
                if let Some(ctx) = task.ue_manager.try_find_ue_mut(7) {
                    ctx.on_setup_complete();
                }
                while ngap_rx.try_recv().is_ok() {}
                if path == "nwdaf" {
                    task.handle_nwdaf_handover(7, 1050, 0.95).await;
                } else {
                    let pdu = measurement_report_pdu(-100, 42, -80);
                    task.handle_uplink_rrc(7, RrcChannel::UlDcch, OctetString::from_slice(&pdu))
                        .await;
                }
            });
            let asked = initiations(&mut ngap_rx);
            assert_eq!(asked.len(), 1, "{path}");
            assert_eq!(asked[0].target_cell_identity, 1050, "{path}");
            let wire = run_async(crate::ngap::handover_required_on_the_wire(7, asked));
            assert_eq!(wire.len(), 1, "{path}");
            assert_eq!(
                wire[0].cause,
                HandoverCause::RadioNetwork(RadioNetworkCause::HandoverDesirableForRadioReason),
                "{path}"
            );
        }
    }

    /// Demo D442S (nextgsim#451): a HINT the SEN2 client linked to a UE this
    /// gNB serves starts one N2 handover to the named neighbour, with the radio
    /// cause and the object carried for NGAP's outcome, and starts the UE's
    /// hold-off; a second HINT inside the hold-off starts nothing. A HINT for
    /// a UE this gNB does not serve, or naming its own cell, starts nothing.
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    #[test]
    fn a_sensing_hint_hands_the_ue_over_once_per_hold_off() {
        use nextgsim_ngap::procedures::handover::HandoverCause;
        use nextgsim_ngap::procedures::ng_setup::RadioNetworkCause;
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(neighbour_1050(test_config()), 16);
        let hints = task_base.sensing_hints.clone();
        let own = (task_base.config.nci & 0xF_FFFF_FFFF) as i32;
        let mut task = RrcTask::new(task_base);
        run_async(async {
            establish_pending_setup(&mut task, 7).await;
            if let Some(ctx) = task.ue_manager.try_find_ue_mut(7) {
                ctx.on_setup_complete();
            }
            while ngap_rx.try_recv().is_ok() {}
            // Each one not acted on is ended in the ledger.
            let sent = crate::sensing_hints::Decision::Sent;
            let failed = |why: &str| Some(crate::sensing_hints::Outcome::Failed(why.into()));
            hints.note("40", Some(9), Some(1050), Some(500), sent.clone());
            task.handle_sensing_hint(9, 1050, "40".into(), 500).await;
            assert_eq!(
                hints.record("40").unwrap().outcome,
                failed("the UE is not served here")
            );
            hints.note("41", Some(7), Some(own), Some(500), sent.clone());
            task.handle_sensing_hint(7, own, "41".into(), 500).await;
            assert_eq!(
                hints.record("41").unwrap().outcome,
                failed("the target is the serving cell")
            );
            assert!(initiations(&mut ngap_rx).is_empty(), "unknown UE, own cell");
            assert_eq!(hints.holdoff(7, tokio::time::Instant::now()), None);

            task.handle_sensing_hint(7, 1050, "42".into(), 850).await;
            let asked = initiations(&mut ngap_rx);
            assert_eq!(asked.len(), 1);
            assert_eq!(asked[0].target_cell_identity, 1050);
            assert_eq!(asked[0].trigger.sensing_object_id.as_deref(), Some("42"));
            assert_eq!(
                asked[0].trigger.cause,
                HandoverCause::RadioNetwork(RadioNetworkCause::HandoverDesirableForRadioReason)
            );
            assert_eq!(
                hints.holdoff(7, tokio::time::Instant::now()).as_deref(),
                Some("42")
            );
            hints.note("43", Some(7), Some(1050), Some(200), sent);
            task.handle_sensing_hint(7, 1050, "43".into(), 200).await;
            assert!(initiations(&mut ngap_rx).is_empty(), "inside the hold-off");
            assert_eq!(
                hints.record("43").unwrap().outcome,
                failed("in the hold-off of obj 42")
            );
            assert_eq!(
                hints.holdoff(7, tokio::time::Instant::now()).as_deref(),
                Some("42"),
                "the acting hint's hold-off stands"
            );
        });
    }

    /// Demo D442S: the linkable set is the served UEs that consent, refreshed
    /// at most once a second, and only while the demo is active: with it off
    /// nothing reads consent. A release forgets the UE's consent override and
    /// hold-off (ids are reused).
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    #[test]
    fn the_linkable_set_follows_consent_only_while_d442s_is_active() {
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let hints = task_base.sensing_hints.clone();
        let mut task = RrcTask::new(task_base);
        run_async(async {
            establish_pending_setup(&mut task, 7).await;
            establish_pending_setup(&mut task, 8).await;
            while ngap_rx.try_recv().is_ok() {}
            hints.set_consent(7, true);
            let t0 = tokio::time::Instant::now();

            task.d442s_demo = None;
            task.d442s_refresh_linkable(t0);
            assert!(!hints.is_linkable(7), "demo off: consent is not read");

            task.d442s_demo = Some(crate::demo::d442s_test_runtime("act"));
            task.d442s_refresh_linkable(t0);
            assert!(hints.is_linkable(7));
            assert!(!hints.is_linkable(8), "no consent by default");
            hints.set_consent(8, true);
            task.d442s_refresh_linkable(t0 + Duration::from_millis(900));
            assert!(!hints.is_linkable(8), "refreshed at most once a second");
            task.d442s_refresh_linkable(t0 + Duration::from_millis(1000));
            assert!(hints.is_linkable(8));

            hints.start_holdoff(7, "42", t0);
            task.handle_an_release(7, None).await;
            assert!(
                !hints.holds_anything_for(7),
                "released: nothing kept for UE 7"
            );
            assert!(!hints.consents(7), "a reused id starts with the default");
        });
    }

    /// #324: a better neighbour whose PCI no configured neighbour carries is not
    /// handed over to. Before, the PCI itself became the target gNB ID.
    #[test]
    fn a_better_neighbour_that_is_not_configured_triggers_nothing() {
        let mut config = test_config();
        config.handover_neighbours = vec![nextgsim_common::config::HandoverNeighbourConfig {
            nci: 1050,
            tac: 7,
            plmn: None,
            gnb_id_length: None,
            position: None,
        }];
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            establish_pending_setup(&mut task, 7).await;
            if let Some(ctx) = task.ue_manager.try_find_ue_mut(7) {
                ctx.on_setup_complete();
            }
            while ngap_rx.try_recv().is_ok() {}
            let pdu = measurement_report_pdu(-100, 43, -80);
            task.handle_uplink_rrc(7, RrcChannel::UlDcch, OctetString::from_slice(&pdu))
                .await;
        });
        while let Ok(msg) = ngap_rx.try_recv() {
            assert!(
                !matches!(msg, TaskMessage::Message(NgapMessage::InitiateHandover(_))),
                "PCI 43 is no configured neighbour"
            );
        }
    }

    /// #324: the decision margin is the configured `cho_a3_offset_db` /
    /// `cho_hysteresis_db`, the values the UE's measurement configuration carries.
    /// A neighbour 2 dB better triggers nothing under the default 3/1 dB margin and
    /// a handover under a configured 1/0.5 dB one.
    #[test]
    fn the_handover_decision_uses_the_configured_a3_margin() {
        for (offset, hysteresis, expect) in [(3.0, 1.0, false), (1.0, 0.5, true)] {
            let mut config = test_config();
            config.cho_a3_offset_db = offset;
            config.cho_hysteresis_db = hysteresis;
            config.handover_neighbours = vec![nextgsim_common::config::HandoverNeighbourConfig {
                nci: 1050,
                tac: 7,
                plmn: None,
                gnb_id_length: None,
                position: None,
            }];
            let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
                GnbTaskBase::new(config, 16);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                establish_pending_setup(&mut task, 7).await;
                if let Some(ctx) = task.ue_manager.try_find_ue_mut(7) {
                    ctx.on_setup_complete();
                }
                while ngap_rx.try_recv().is_ok() {}
                let pdu = measurement_report_pdu(-90, 42, -88);
                task.handle_uplink_rrc(7, RrcChannel::UlDcch, OctetString::from_slice(&pdu))
                    .await;
            });
            let mut handed_over = false;
            while let Ok(msg) = ngap_rx.try_recv() {
                handed_over |=
                    matches!(msg, TaskMessage::Message(NgapMessage::InitiateHandover(_)));
            }
            assert_eq!(
                handed_over, expect,
                "offset {offset}, hysteresis {hysteresis}"
            );
        }
    }

    /// D441D (#467): in a predictive mode (`lsq`, `onnx`) an A3 report naming a
    /// configured neighbour is evaluated but not acted on: the predictor
    /// decides. In mode `a3` the same report hands over, as with no demo.
    #[cfg(feature = "demo-d441d-predictive-ho")]
    #[test]
    fn d441d_shadows_the_a3_handover_in_its_predictive_modes() {
        for (mode, expect) in [("lsq", false), ("onnx", false), ("a3", true)] {
            let mut config = test_config();
            config.handover_neighbours = vec![nextgsim_common::config::HandoverNeighbourConfig {
                nci: 1050,
                tac: 7,
                plmn: None,
                gnb_id_length: None,
                position: None,
            }];
            let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
                GnbTaskBase::new(config, 16);
            let mut task = RrcTask::new(task_base);
            let yaml = format!(
                "demo:\n  enabled: true\n  d441d-predictive-ho:\n    enabled: true\n    mode: {mode}\n"
            );
            let rt = nextgsim_demo::DemoRuntime::from_root(
                &serde_yaml::from_str(&yaml).unwrap(),
                crate::demo::registry(),
            )
            .unwrap();
            task.d441d_demo = Some(Box::leak(Box::new(rt)));
            run_async(async {
                establish_pending_setup(&mut task, 7).await;
                if let Some(ctx) = task.ue_manager.try_find_ue_mut(7) {
                    ctx.on_setup_complete();
                }
                while ngap_rx.try_recv().is_ok() {}
                let pdu = measurement_report_pdu(-100, 42, -80);
                task.handle_uplink_rrc(7, RrcChannel::UlDcch, OctetString::from_slice(&pdu))
                    .await;
            });
            let mut handed_over = false;
            while let Ok(msg) = ngap_rx.try_recv() {
                handed_over |=
                    matches!(msg, TaskMessage::Message(NgapMessage::InitiateHandover(_)));
            }
            assert_eq!(handed_over, expect, "mode {mode}");
        }
    }

    #[cfg(feature = "demo-d441d-predictive-ho")]
    fn d441d_runtime(on: bool, mode: &str) -> &'static nextgsim_demo::DemoRuntime {
        let yaml = format!(
            "demo:\n  enabled: {on}\n  d441d-predictive-ho:\n    enabled: true\n    mode: {mode}\n"
        );
        let rt = nextgsim_demo::DemoRuntime::from_root(
            &serde_yaml::from_str(&yaml).unwrap(),
            crate::demo::registry(),
        )
        .unwrap();
        Box::leak(Box::new(rt))
    }

    #[cfg(feature = "demo-d441d-predictive-ho")]
    fn connect(task: &mut RrcTask, ue_id: i32) {
        let ctx = task.ue_manager.create_ue(ue_id);
        ctx.on_setup_request();
        ctx.on_setup_sent();
        ctx.on_setup_complete();
    }

    /// D441D (#467): while the demo is active RRC reports to the NWDAF the UEs
    /// it has connected and is not already handing over, once per change; a
    /// context still in setup (or a handover-in not yet arrived) is not in it.
    /// With the demo off it reports nothing.
    #[cfg(feature = "demo-d441d-predictive-ho")]
    #[test]
    fn d441d_reports_the_served_ues_to_the_nwdaf_on_change() {
        for active in [true, false] {
            let (mut task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
                GnbTaskBase::new(test_config(), 16);
            let mut sixg = task_base.init_6g_tasks(16);
            let mut task = RrcTask::new(task_base);
            task.d441d_demo = Some(d441d_runtime(active, "lsq"));
            connect(&mut task, 5);
            connect(&mut task, 3);
            connect(&mut task, 8);
            task.ue_manager.create_ue(9); // setup in progress
            task.d441d_executing.insert(8); // HANDOVER COMMAND sent
            task.report_served_ues_to_nwdaf();
            task.report_served_ues_to_nwdaf(); // unchanged: not re-sent
            task.ue_manager.delete_ue(5);
            task.report_served_ues_to_nwdaf();
            let mut seen = Vec::new();
            while let Ok(TaskMessage::Message(crate::tasks::NwdafMessage::ServedUes { ue_ids })) =
                sixg.nwdaf_rx.try_recv()
            {
                seen.push(ue_ids);
            }
            let want: Vec<Vec<i32>> = if active {
                vec![vec![3, 5], vec![3]]
            } else {
                Vec::new()
            };
            assert_eq!(seen, want, "active {active}");
        }
    }

    /// D441D (#467): an NWDAF recommendation for a UE whose handover is already
    /// executing starts no second HANDOVER REQUIRED.
    #[cfg(feature = "demo-d441d-predictive-ho")]
    #[test]
    fn d441d_does_not_re_recommend_an_executing_handover() {
        for executing in [true, false] {
            let mut config = test_config();
            config.handover_neighbours = vec![nextgsim_common::config::HandoverNeighbourConfig {
                nci: 1050,
                tac: 7,
                plmn: None,
                gnb_id_length: None,
                position: None,
            }];
            let (task, mut ngap_rx, _rls_rx) = rrc_task_with_connected_ue(config, 7);
            let mut task = task;
            task.d441d_demo = Some(d441d_runtime(true, "lsq"));
            if executing {
                // What the source does on the AMF's HANDOVER COMMAND.
                run_async(task.handle_send_handover_command(7, OctetString::from_slice(&[0])));
                assert!(task.d441d_executing.contains(&7));
            }
            run_async(task.handle_nwdaf_handover(7, 1050, 0.95));
            let mut sent = false;
            while let Ok(m) = ngap_rx.try_recv() {
                sent |= matches!(m, TaskMessage::Message(NgapMessage::InitiateHandover(_)));
            }
            assert_eq!(sent, !executing, "executing {executing}");
        }
    }

    /// D441D (#467), the A3 fallback: in mode lsq a shadowed A3 report is acted
    /// on once its grace has run out with no predictive handover (counted, and
    /// reported to the NWDAF scorecard); not when a predictive handover started
    /// within the grace, and not when the handover is already executing.
    #[cfg(feature = "demo-d441d-predictive-ho")]
    #[test]
    fn d441d_acts_on_a3_when_no_predictive_handover_comes() {
        use std::time::{Duration, Instant};
        for case in ["none", "predicted", "predicted_late", "executing"] {
            let mut config = test_config();
            config.handover_neighbours = vec![nextgsim_common::config::HandoverNeighbourConfig {
                nci: 1050,
                tac: 7,
                plmn: None,
                gnb_id_length: None,
                position: None,
            }];
            let (mut task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
                GnbTaskBase::new(config, 16);
            let mut sixg = task_base.init_6g_tasks(16);
            let mut task = RrcTask::new(task_base);
            task.d441d_demo = Some(d441d_runtime(true, "lsq"));
            run_async(async {
                establish_pending_setup(&mut task, 7).await;
                if let Some(ctx) = task.ue_manager.try_find_ue_mut(7) {
                    ctx.on_setup_complete();
                }
                while ngap_rx.try_recv().is_ok() {}
                let pdu = measurement_report_pdu(-100, 42, -80);
                task.handle_uplink_rrc(7, RrcChannel::UlDcch, OctetString::from_slice(&pdu))
                    .await;
                task.d441d_a3_fallback_sweep().await;
            });
            let initiated = |rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<NgapMessage>>| {
                let mut n = 0;
                while let Ok(m) = rx.try_recv() {
                    n += usize::from(matches!(
                        m,
                        TaskMessage::Message(NgapMessage::InitiateHandover(_))
                    ));
                }
                n
            };
            assert_eq!(
                initiated(&mut ngap_rx),
                0,
                "{case}: shadowed within the grace"
            );
            // The grace runs out.
            let first = Instant::now() - Duration::from_millis(1500);
            task.d441d_a3_pending.get_mut(&7).expect("pending").1 = first;
            match case {
                "predicted" => {
                    task.d441d_predictive_at
                        .insert(7, first - Duration::from_millis(500));
                }
                // After the report but within the grace: the predictor acted
                // in time, so A3 does not.
                "predicted_late" => {
                    task.d441d_predictive_at
                        .insert(7, first + Duration::from_millis(300));
                }
                "executing" => {
                    task.d441d_executing.insert(7);
                }
                _ => {}
            }
            run_async(task.d441d_a3_fallback_sweep());
            let want = usize::from(case == "none");
            assert_eq!(initiated(&mut ngap_rx), want, "{case}");
            assert_eq!(task.d441d_fallbacks, want as u64, "{case}");
            let mut notified = 0;
            while let Ok(TaskMessage::Message(crate::tasks::NwdafMessage::A3Fallback { ue_id })) =
                sixg.nwdaf_rx.try_recv()
            {
                assert_eq!(ue_id, 7);
                notified += 1;
            }
            assert_eq!(notified, want, "{case}");
            assert!(task.d441d_a3_pending.is_empty(), "{case}: decided once");
        }
    }

    /// D441D (#467): a UE whose handover failed after the HANDOVER COMMAND (T304
    /// at the target) and that re-establishes here on the same context is this
    /// gNB's again: back in the served set, and a shadowed A3 report from it is
    /// acted on by the fallback once the grace has run out.
    #[cfg(feature = "demo-d441d-predictive-ho")]
    #[test]
    fn d441d_a_failed_handover_re_established_here_is_served_again() {
        use std::time::{Duration, Instant};
        let mut config = test_config();
        config.handover_neighbours = vec![nextgsim_common::config::HandoverNeighbourConfig {
            nci: 1050,
            tac: 7,
            plmn: None,
            gnb_id_length: None,
            position: None,
        }];
        let nci = config.nci;
        let (mut task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut sixg = task_base.init_6g_tasks(16);
        let mut task = RrcTask::new(task_base);
        task.d441d_demo = Some(d441d_runtime(true, "lsq"));
        let served = |sixg: &mut crate::tasks::GnbSixgReceivers| {
            let mut last = None;
            while let Ok(m) = sixg.nwdaf_rx.try_recv() {
                if let TaskMessage::Message(crate::tasks::NwdafMessage::ServedUes { ue_ids }) = m {
                    last = Some(ue_ids);
                }
            }
            last
        };
        run_async(async {
            establish_with_security(&mut task, 1, [0xA1; 16], 6).await;
            if let Some(ctx) = task.ue_manager.try_find_ue_mut(1) {
                ctx.on_setup_complete();
            }
            task.report_served_ues_to_nwdaf();
            assert_eq!(served(&mut sixg), Some(vec![1]));
            // The AMF's HANDOVER COMMAND goes out; the handover then fails.
            task.handle_send_handover_command(1, OctetString::from_slice(&[0]))
                .await;
            task.report_served_ues_to_nwdaf();
            assert_eq!(served(&mut sixg), Some(vec![]), "executing");
            // An A3 report while it is executing is held, for the old episode.
            let pdu = measurement_report_pdu(-100, 42, -80);
            task.handle_uplink_rrc(1, RrcChannel::UlDcch, OctetString::from_slice(&pdu))
                .await;
            assert!(task.d441d_a3_pending.contains_key(&1));
            while rls_rx.try_recv().is_ok() {}
            // The UE re-establishes here on the same context.
            task.handle_uplink_rrc(
                1,
                RrcChannel::UlCcch,
                reestablishment_request_pdu(nci, &[0xA1; 16], false),
            )
            .await;
            task.handle_uplink_rrc(
                1,
                RrcChannel::UlDcch,
                OctetString::from_slice(&reestablishment_complete_pdu(0)),
            )
            .await;
        });
        assert!(
            !task.d441d_executing.contains(&1),
            "re-established: not executing"
        );
        assert!(
            task.d441d_a3_pending.is_empty(),
            "the report held from before the re-establishment is dropped"
        );
        task.report_served_ues_to_nwdaf();
        assert_eq!(served(&mut sixg), Some(vec![1]), "served again");
        while ngap_rx.try_recv().is_ok() {}
        run_async(async {
            let pdu = measurement_report_pdu(-100, 42, -80);
            task.handle_uplink_rrc(1, RrcChannel::UlDcch, OctetString::from_slice(&pdu))
                .await;
            task.d441d_a3_pending.get_mut(&1).expect("held").1 =
                Instant::now() - Duration::from_millis(1500);
            task.d441d_a3_fallback_sweep().await;
        });
        let mut initiated = 0;
        while let Ok(m) = ngap_rx.try_recv() {
            initiated += usize::from(matches!(
                m,
                TaskMessage::Message(NgapMessage::InitiateHandover(_))
            ));
        }
        assert_eq!(initiated, 1, "the A3 fallback acts for it");
        assert_eq!(task.d441d_fallbacks, 1);
    }

    /// D441D (#467 plan §7 case 13): the mode switched from lsq to a3 inside
    /// the A3 grace. In lsq the UE's first A3 report is held; then `set
    /// mode=a3`. The UE's next A3 report acts at once (A3 is active now), and
    /// when the grace runs out the sweep acts on the held report too
    /// (`fallback=a3`): RRC asks NGAP twice, because the UE is marked executing
    /// only at the HANDOVER COMMAND. NGAP runs one Handover Preparation per UE
    /// at a time (TS 38.413 §8.4.1.1, TNGRELOCprep), so one HANDOVER REQUIRED
    /// goes on the wire. Only a second one there would be a defect.
    #[cfg(feature = "demo-d441d-predictive-ho")]
    #[test]
    fn d441d_mode_switch_mid_grace_prepares_once() {
        use std::time::{Duration, Instant};
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(neighbour_1050(test_config()), 16);
        let mut task = RrcTask::new(task_base);
        let demo = d441d_runtime(true, "lsq");
        task.d441d_demo = Some(demo);
        let report = || OctetString::from_slice(&measurement_report_pdu(-100, 42, -80));
        run_async(async {
            establish_pending_setup(&mut task, 7).await;
            if let Some(ctx) = task.ue_manager.try_find_ue_mut(7) {
                ctx.on_setup_complete();
            }
            while ngap_rx.try_recv().is_ok() {}
            task.handle_uplink_rrc(7, RrcChannel::UlDcch, report())
                .await;
        });
        assert!(
            initiations(&mut ngap_rx).is_empty(),
            "lsq holds the A3 report"
        );
        assert!(task.d441d_a3_pending.contains_key(&7));
        assert_eq!(
            demo.set_mode(crate::demo::D441D_KEY, "a3", "test"),
            Ok("lsq".to_string())
        );
        run_async(task.handle_uplink_rrc(7, RrcChannel::UlDcch, report()));
        let mut asked = initiations(&mut ngap_rx);
        assert_eq!(asked.len(), 1, "a3 acts on the next report");
        // The held report's grace runs out.
        task.d441d_a3_pending.get_mut(&7).expect("still held").1 =
            Instant::now() - Duration::from_millis(1500);
        run_async(task.d441d_a3_fallback_sweep());
        assert!(task.d441d_a3_pending.is_empty(), "decided once");
        assert_eq!(
            task.d441d_fallbacks, 1,
            "the sweep acted on the held report"
        );
        asked.extend(initiations(&mut ngap_rx));
        // Both paths asked NGAP (if RRC is ever changed to ask once, this
        // count changes, and the wire assertion below still holds).
        assert_eq!(asked.len(), 2, "RRC asked NGAP from both paths");
        let wire = run_async(crate::ngap::handover_required_on_the_wire(7, asked));
        assert_eq!(wire.len(), 1, "one Handover Preparation per UE at a time");
    }

    /// D441D (#467 plan §7 case 13, the reverse): a3 -> lsq while the A3
    /// handover's preparation is in flight. The UE is not executing yet (that
    /// starts at the HANDOVER COMMAND), so a predictive recommendation for it
    /// reaches RRC, which asks NGAP; NGAP's one-preparation rule (TS 38.413
    /// §8.4.1.1) drops it. The A3 preparation stays the only HANDOVER REQUIRED
    /// on the wire, and no A3 fallback follows.
    #[cfg(feature = "demo-d441d-predictive-ho")]
    #[test]
    fn d441d_switch_to_lsq_during_an_a3_preparation_prepares_once() {
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(neighbour_1050(test_config()), 16);
        let mut task = RrcTask::new(task_base);
        let demo = d441d_runtime(true, "a3");
        task.d441d_demo = Some(demo);
        run_async(async {
            establish_pending_setup(&mut task, 7).await;
            if let Some(ctx) = task.ue_manager.try_find_ue_mut(7) {
                ctx.on_setup_complete();
            }
            while ngap_rx.try_recv().is_ok() {}
            let pdu = measurement_report_pdu(-100, 42, -80);
            task.handle_uplink_rrc(7, RrcChannel::UlDcch, OctetString::from_slice(&pdu))
                .await;
        });
        let mut asked = initiations(&mut ngap_rx);
        assert_eq!(asked.len(), 1, "a3 acts on the report");
        assert!(task.d441d_a3_pending.is_empty(), "a3 holds nothing");
        assert_eq!(
            demo.set_mode(crate::demo::D441D_KEY, "lsq", "test"),
            Ok("a3".to_string())
        );
        run_async(async {
            task.handle_nwdaf_handover(7, 1050, 0.95).await;
            task.d441d_a3_fallback_sweep().await;
        });
        assert_eq!(task.d441d_fallbacks, 0, "no A3 fallback");
        asked.extend(initiations(&mut ngap_rx));
        assert_eq!(asked.len(), 2, "RRC passed the recommendation to NGAP");
        let wire = run_async(crate::ngap::handover_required_on_the_wire(7, asked));
        assert_eq!(wire.len(), 1, "the A3 preparation is the only one");
    }

    /// The negative control: a neighbour that does NOT beat the serving cell by the A3
    /// margin must move nothing. Without it the test above would pass for a gNB that
    /// handed over on any report at all.
    #[test]
    fn a_measurement_report_with_no_better_neighbour_triggers_nothing() {
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            establish_pending_setup(&mut task, 7).await;
            if let Some(ctx) = task.ue_manager.try_find_ue_mut(7) {
                ctx.on_setup_complete();
            }
            while ngap_rx.try_recv().is_ok() {}

            // The neighbour is WORSE than the serving cell.
            let pdu = measurement_report_pdu(-80, 42, -100);
            task.handle_uplink_rrc(7, RrcChannel::UlDcch, OctetString::from_slice(&pdu))
                .await;
        });

        while let Ok(msg) = ngap_rx.try_recv() {
            assert!(
                !matches!(msg, TaskMessage::Message(NgapMessage::InitiateHandover(_))),
                "a worse neighbour is not a handover trigger"
            );
        }
    }

    /// A report for a UE this gNB does not hold is reported and not acted on: handing
    /// over a context that does not exist would allocate against nothing.
    #[test]
    fn a_measurement_report_for_an_unknown_ue_triggers_nothing() {
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            task.handle_radio_power_on();
            while ngap_rx.try_recv().is_ok() {}
            let pdu = measurement_report_pdu(-100, 42, -80);
            task.handle_uplink_rrc(99, RrcChannel::UlDcch, OctetString::from_slice(&pdu))
                .await;
        });

        while let Ok(msg) = ngap_rx.try_recv() {
            assert!(
                !matches!(msg, TaskMessage::Message(NgapMessage::InitiateHandover(_))),
                "an unknown UE must not be handed over"
            );
        }
    }

    // ========================================================================
    // Conditional handover, gNB side (TS 38.331 §5.3.5.13, issue #160). The UE
    // runtime for it has existed since #114 with no production stimulus.
    // ========================================================================

    /// A gNB with CHO armed and neighbours configured must send a conditional
    /// reconfiguration whose container the REAL UE handler stores as a candidate.
    ///
    /// The UE end is what makes this an end-to-end assertion: decoding the container
    /// with the same encoder that wrote it would pass for a container no UE accepts.
    #[test]
    fn an_armed_gnb_sends_candidates_the_ue_stores() {
        let mut config = test_config();
        config.conditional_handover = true;
        config.reselection.intra_freq_neighbours = vec![
            nextgsim_common::config::IntraFreqNeighbourConfig {
                phys_cell_id: 42,
                q_offset_db: 0,
            },
            nextgsim_common::config::IntraFreqNeighbourConfig {
                phys_cell_id: 43,
                q_offset_db: 0,
            },
        ];
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);

        let pdu = run_async(async {
            establish_pending_setup(&mut task, 7).await;
            while try_take_downlink_rrc(&mut rls_rx, 7).is_some() {}
            task.send_conditional_handover_configuration(7).await;
            let mut last = None;
            while let Some(pdu) = try_take_downlink_rrc(&mut rls_rx, 7) {
                last = Some(pdu);
            }
            last.expect("the gNB must send a conditional reconfiguration")
                .1
        });

        assert_eq!(
            pdu.data()[0],
            SIM_RECONFIGURATION_WITH_CHO,
            "the simulator's conditional-reconfiguration envelope (issue #107 retires it)"
        );

        // The REAL UE handler, from the other crate, is what has to accept it.
        let decoded =
            nextgsim_rrc::procedures::conditional_handover::decode_cho_config(&pdu.data()[2..])
                .expect("the UE's decoder must accept the container");
        assert_eq!(
            decoded.candidate_cells.len(),
            2,
            "one candidate per configured intra-frequency neighbour"
        );
        assert_eq!(
            decoded
                .candidate_cells
                .iter()
                .map(|c| c.target_cell.phys_cell_id)
                .collect::<Vec<_>>(),
            vec![42, 43],
            "the candidates are the SIB3 neighbours, in configuration order"
        );
        for candidate in &decoded.candidate_cells {
            assert!(
                matches!(candidate.condition, ChoCondition::EventA3(_)),
                "condEventA3 only: the encoder rejects the predictive conditions and \
                 A5 needs thresholds this gNB has no configuration for"
            );
        }
    }

    /// Negative control one: the gate off sends nothing, whatever is configured.
    #[test]
    fn a_gnb_with_conditional_handover_off_sends_no_candidates() {
        let mut config = test_config();
        config.conditional_handover = false;
        config.reselection.intra_freq_neighbours =
            vec![nextgsim_common::config::IntraFreqNeighbourConfig {
                phys_cell_id: 42,
                q_offset_db: 0,
            }];
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            establish_pending_setup(&mut task, 7).await;
            while try_take_downlink_rrc(&mut rls_rx, 7).is_some() {}
            task.send_conditional_handover_configuration(7).await;
            assert!(
                try_take_downlink_rrc(&mut rls_rx, 7).is_none(),
                "arming CHO changes what the UE does on its own, so it must be asked for"
            );
        });
    }

    /// The codec fact behind the no-neighbours case: an empty candidate list is
    /// REFUSED, so a gNB with no neighbours cannot send a configuration naming no cell
    /// even if every guard above it were removed. Pinned here because a revert round
    /// showed the early return in the sender is not independently verifiable -- this is
    /// what actually holds.
    #[test]
    fn the_cho_encoder_refuses_an_empty_candidate_list() {
        let empty = ChoConfig {
            config_id: CHO_CONFIG_ID,
            candidate_cells: vec![],
            max_candidate_cells: None,
            report_cho_execution: false,
            predictive_ho_enabled: false,
            ai_model_id: None,
        };
        assert!(
            encode_cho_config(&empty).is_err(),
            "a conditional reconfiguration naming no candidate must not encode"
        );
    }

    /// Negative control two: armed but with no neighbours sends nothing rather than an
    /// empty candidate list, which would arm a configuration naming no cell.
    #[test]
    fn an_armed_gnb_with_no_neighbours_sends_no_candidates() {
        let mut config = test_config();
        config.conditional_handover = true;
        config.reselection.intra_freq_neighbours = vec![];
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            establish_pending_setup(&mut task, 7).await;
            while try_take_downlink_rrc(&mut rls_rx, 7).is_some() {}
            task.send_conditional_handover_configuration(7).await;
            assert!(
                try_take_downlink_rrc(&mut rls_rx, 7).is_none(),
                "no neighbours means no candidates, not an empty list"
            );
        });
    }

    /// #1022: no candidate that the UE may not go to.
    #[test]
    fn a_forbidden_neighbour_is_no_candidate_1022() {
        let mut config = neighbour_1050(test_config());
        config.conditional_handover = true;
        config.reselection.intra_freq_neighbours =
            vec![nextgsim_common::config::IntraFreqNeighbourConfig {
                phys_cell_id: 42,
                q_offset_db: 0,
            }];
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            establish_pending_setup(&mut task, 7).await;
            while try_take_downlink_rrc(&mut rls_rx, 7).is_some() {}
            for (forbidden, sent) in [(vec![1050], false), (vec![], true)] {
                task.handle_forbidden_neighbours(7, forbidden);
                task.send_conditional_handover_configuration(7).await;
                assert_eq!(try_take_downlink_rrc(&mut rls_rx, 7).is_some(), sent);
            }
        });
    }

    /// Once per UE. A second call must send nothing: the UE acknowledges each
    /// reconfiguration and the acknowledgement is what triggers the next one, so
    /// resending is how a loop starts.
    #[test]
    fn conditional_handover_candidates_are_sent_once_per_ue() {
        let mut config = test_config();
        config.conditional_handover = true;
        config.reselection.intra_freq_neighbours =
            vec![nextgsim_common::config::IntraFreqNeighbourConfig {
                phys_cell_id: 42,
                q_offset_db: 0,
            }];
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            establish_pending_setup(&mut task, 7).await;
            while try_take_downlink_rrc(&mut rls_rx, 7).is_some() {}

            task.send_conditional_handover_configuration(7).await;
            assert!(
                try_take_downlink_rrc(&mut rls_rx, 7).is_some(),
                "the first call arms the UE"
            );

            task.send_conditional_handover_configuration(7).await;
            assert!(
                try_take_downlink_rrc(&mut rls_rx, 7).is_none(),
                "the second must send nothing"
            );
        });
    }

    /// **#605 review**, TS 38.331 §5.3.5.6.4: the DRB release the NGAP task sends
    /// for a PDU SESSION RESOURCE RELEASE COMMAND rides the same
    /// `RrcReconfiguration` message as the DRB setup, and reaches the UE alone.
    /// The SCell and conditional-handover configurations that follow a setup
    /// are once per UE, and the setup spent them, so the release drags neither
    /// along. Pinned with both configured: setup, SCell, CHO, then the release
    /// and nothing after it.
    ///
    /// REVERT-VERIFIED: with the SCell configuration not once per UE, this fails
    /// at "the release alone"; likewise with the CHO configuration.
    #[test]
    fn a_drb_release_after_a_setup_reaches_the_ue_alone_605() {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            build_drb_release_reconfiguration_params, encode_rrc_reconfiguration,
        };
        let mut config = test_config();
        config.scell_phys_cell_id = Some(42);
        config.conditional_handover = true;
        config.reselection.intra_freq_neighbours =
            vec![nextgsim_common::config::IntraFreqNeighbourConfig {
                phys_cell_id: 43,
                q_offset_db: 0,
            }];
        // This arm forwards the PDU as it is: any bytes stand in for the setup.
        let setup = vec![0xAA, 0x55];
        let release = encode_rrc_reconfiguration(
            &build_drb_release_reconfiguration_params(2, &[(1, 4)]).expect("build"),
        )
        .expect("encode");
        let (task_base, _app_rx, _ngap_rx, rrc_tx_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        let (tx, rx) = tokio::sync::mpsc::channel::<TaskMessage<RrcMessage>>(4);
        drop(rrc_tx_rx);

        let sent = run_async(async {
            establish_pending_setup(&mut task, 7).await;
            while try_take_downlink_rrc(&mut rls_rx, 7).is_some() {}
            for pdu in [&setup[..], &release[..]] {
                tx.send(TaskMessage::Message(RrcMessage::RrcReconfiguration {
                    ue_id: 7,
                    pdu: OctetString::from_slice(pdu),
                }))
                .await
                .expect("queued");
            }
            tx.send(TaskMessage::Shutdown).await.expect("queued");
            drop(tx);
            task.run(rx).await;
            let mut sent = Vec::new();
            while let Some((channel, pdu)) = try_take_downlink_rrc(&mut rls_rx, 7) {
                assert_eq!(channel, RrcChannel::DlDcch);
                sent.push(pdu.data().to_vec());
            }
            sent
        });

        assert_eq!(sent.first(), Some(&setup), "the setup first: {sent:02x?}");
        assert_eq!(
            sent.last(),
            Some(&release),
            "the release alone, last: {sent:02x?}"
        );
        assert_eq!(sent.len(), 4, "setup, SCell, CHO, release: {sent:02x?}");
        assert_eq!(sent[1][0], SIM_RECONFIGURATION_WITH_SCELL);
        assert_eq!(sent[2][0], SIM_RECONFIGURATION_WITH_CHO);
    }

    /// An offset TS 38.331 does not allow must be refused, and must NOT consume the
    /// once-per-UE mark -- a corrected configuration on a later UE has to be tried.
    #[test]
    fn an_illegal_a3_offset_is_refused_and_does_not_spend_the_once_per_ue_mark() {
        let mut config = test_config();
        config.conditional_handover = true;
        // A3Offset is INTEGER(-30..30) in half-dB steps; 99 dB is not a value.
        config.cho_a3_offset_db = 99.0;
        config.reselection.intra_freq_neighbours =
            vec![nextgsim_common::config::IntraFreqNeighbourConfig {
                phys_cell_id: 42,
                q_offset_db: 0,
            }];
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            establish_pending_setup(&mut task, 7).await;
            while try_take_downlink_rrc(&mut rls_rx, 7).is_some() {}
            task.send_conditional_handover_configuration(7).await;
            assert!(
                try_take_downlink_rrc(&mut rls_rx, 7).is_none(),
                "an out-of-range offset must not be sent"
            );
            assert!(
                !task.cho_configured_ues.contains(&7),
                "and must not mark the UE as configured, or a fixed config is skipped"
            );
        });
    }

    // ========================================================================
    // HANDOVER NOTIFY (TS 38.413 §8.4.3, issue #156). The message and its sender
    // existed; nothing produced the DETECTION that a completed reconfiguration is
    // a handover arrival.
    // ========================================================================

    /// An admitted handover-in, then the arriving UE's RRCReconfigurationComplete,
    /// must report HANDOVER NOTIFY toward the AMF.
    #[test]
    fn an_admitted_handover_arrival_reports_handover_notify() {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            encode_rrc_reconfiguration_complete, RrcReconfigurationCompleteParams,
        };

        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            establish_pending_setup(&mut task, 7).await;
            while ngap_rx.try_recv().is_ok() {}

            // The NGAP task arms the detection after HANDOVER REQUEST ACKNOWLEDGE.
            task.handle_expect_handover_arrival(7, 7);
            assert!(task.expects_handover_arrival(7));

            // The UE echoes the tid the SOURCE issued, which this target never
            // allocated -- `verify` returns NoOutstanding and tolerates it. A target
            // that rejected the echo would discard the arrival.
            let complete = encode_rrc_reconfiguration_complete(&RrcReconfigurationCompleteParams {
                rrc_transaction_id: 2,
            })
            .expect("encode RRCReconfigurationComplete");
            task.handle_uplink_rrc(7, RrcChannel::UlDcch, OctetString::from_slice(&complete))
                .await;
        });

        let mut notified = false;
        while let Ok(msg) = ngap_rx.try_recv() {
            if let TaskMessage::Message(NgapMessage::HandoverAccessCompleted { ue_id }) = msg {
                assert_eq!(ue_id, 7);
                notified = true;
            }
        }
        assert!(
            notified,
            "the target must report the arrival, or the AMF keeps the source path and \
             the downlink black-holes"
        );
        assert!(
            !task.expects_handover_arrival(7),
            "and the expectation is spent"
        );
    }

    /// #671 / #626: the arriving handover-in context's DRB mirror is the layout
    /// the handover command stated, armed with the arrival; and a DRB setup this
    /// task sends a connected UE is recorded in its mirror.
    #[test]
    fn the_drb_mirror_starts_from_the_command_and_follows_what_is_sent_671() {
        use nextgsim_rrc::procedures::drb_l2_config::DrbRlcMode;
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            build_multi_drb_reconfiguration_params, encode_rrc_reconfiguration,
            encode_rrc_reconfiguration_complete, DrbIntegrityProtection, DrbSpec,
            HandoverBearerSession, RrcReconfigurationCompleteParams,
        };
        let spec = |drb_id: u8, lcid: u8| DrbSpec {
            drb_id,
            lcid,
            qfis: vec![1],
            default_drb: true,
            sdap_header: true,
            integrity_protection: DrbIntegrityProtection::Disabled,
        };
        let command_drbs = vec![HandoverBearerSession {
            pdu_session_id: 5,
            specs: vec![spec(5, 8)],
            rlc_mode: DrbRlcMode::Unacknowledged,
        }];
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            establish_pending_setup(&mut task, 7).await;
            task.handle_expect_handover_arrival(7, 7);
            task.pending_handover_drbs.insert(
                7,
                super::super::drb_mirror::DrbMirror::from_sessions(&command_drbs),
            );
            let complete = encode_rrc_reconfiguration_complete(&RrcReconfigurationCompleteParams {
                rrc_transaction_id: 0,
            })
            .unwrap();
            task.handle_uplink_rrc(7, RrcChannel::UlDcch, OctetString::from_slice(&complete))
                .await;
            assert_eq!(
                task.ue_manager
                    .try_find_ue(7)
                    .unwrap()
                    .drb_mirror
                    .sessions(),
                command_drbs,
                "the arriving context has the command's DRBs"
            );
            assert!(task.pending_handover_drbs.is_empty(), "spent");

            let setup = encode_rrc_reconfiguration(
                &build_multi_drb_reconfiguration_params(
                    0,
                    6,
                    &[spec(6, 9)],
                    DrbRlcMode::Unacknowledged,
                    None,
                )
                .unwrap(),
            )
            .unwrap();
            task.handle_rrc_reconfiguration(7, OctetString::from_slice(&setup))
                .await;
            let psis: Vec<u8> = task
                .ue_manager
                .try_find_ue(7)
                .unwrap()
                .drb_mirror
                .sessions()
                .iter()
                .map(|s| s.pdu_session_id)
                .collect();
            assert_eq!(psis, vec![5, 6], "PSI 6's DRB setup is recorded");
        });
    }

    /// The uplink PDUs an RRC task under test asks RLS to rebind, as (from, to).
    fn rebinds(
        rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::RlsMessage>>,
    ) -> Vec<(i32, i32)> {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            if let TaskMessage::Message(crate::tasks::RlsMessage::RebindUe { from, to }) = msg {
                out.push((from, to));
            }
        }
        out
    }

    /// The DRB release and downlink RRC messages RRC sent RLS, in order (#364).
    fn drb_release_and_downlinks(
        rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::RlsMessage>>,
    ) -> Vec<String> {
        let mut out = Vec::new();
        while let Ok(TaskMessage::Message(msg)) = rx.try_recv() {
            match msg {
                crate::tasks::RlsMessage::ReleaseUeDrbs { ue_id } => {
                    out.push(format!("release drbs {ue_id}"));
                }
                crate::tasks::RlsMessage::DownlinkRrc {
                    ue_id, rrc_channel, ..
                } => out.push(format!("{rrc_channel:?} to {ue_id}")),
                _ => {}
            }
        }
        out
    }

    /// #315 / #364 review: a new RRC connection leaves no DRB L2 entity behind
    /// (TS 38.331 §5.3.3.4: it carries SRB1 only), so RLS is told to release
    /// the UE's DRB entities before the RRCSetup goes out.
    #[test]
    fn an_rrc_setup_releases_the_ues_drb_entities() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            establish_pending_setup(&mut task, 3).await;
        });
        assert_eq!(
            drb_release_and_downlinks(&mut rls_rx),
            vec!["release drbs 3".to_string(), "DlCcch to 3".to_string()]
        );
    }

    /// #315 / #364 review: an AN release takes the UE's DRB L2 entities with
    /// the connection (TS 38.331 §5.3.11), after the RRCRelease.
    #[test]
    fn an_an_release_releases_the_ues_drb_entities() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            establish_pending_setup(&mut task, 4).await;
            while rls_rx.try_recv().is_ok() {}
            task.handle_an_release(4, None).await;
        });
        let seen = drb_release_and_downlinks(&mut rls_rx);
        assert_eq!(seen.last(), Some(&"release drbs 4".to_string()), "{seen:?}");
        assert_eq!(seen.iter().filter(|m| m.starts_with("release")).count(), 1);
    }

    /// The HANDOVER NOTIFYs an RRC task under test reported, by UE id.
    fn notified(rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<NgapMessage>>) -> Vec<i32> {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            if let TaskMessage::Message(NgapMessage::HandoverAccessCompleted { ue_id }) = msg {
                out.push(ue_id);
            }
        }
        out
    }

    fn reconfiguration_complete() -> OctetString {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            encode_rrc_reconfiguration_complete, RrcReconfigurationCompleteParams,
        };
        OctetString::from_slice(
            &encode_rrc_reconfiguration_complete(&RrcReconfigurationCompleteParams {
                rrc_transaction_id: 1,
            })
            .expect("encode RRCReconfigurationComplete"),
        )
    }

    /// SRB keys a handover-in derived from `KgNB*` (#325), NEA2 / NIA2.
    fn arrival_security() -> ReestablishmentSecurity {
        ReestablishmentSecurity {
            k_rrc_int: [0x51; 16],
            k_rrc_enc: [0x52; 16],
            integrity_alg_id: 2,
            ciphering_alg_id: 2,
            c_rnti: 0x03E8,
            phys_cell_id: 1,
            next_hop_chaining_count: 1,
            next_hop: None,
            kgnb: [0x53; 32],
        }
    }

    fn arrival_srb(sec: &ReestablishmentSecurity) -> SrbSecurity {
        SrbSecurity::new(
            sec.k_rrc_enc,
            sec.k_rrc_int,
            sec.ciphering_alg_id,
            sec.integrity_alg_id,
        )
        .expect("legal ids")
    }

    /// #325, TS 38.331 §5.3.5.8.3: under AS security the arriving
    /// RRCReconfigurationComplete is the first protected UL PDU on the target. It
    /// is verified and deciphered with the KgNB* keys at UL COUNT 0, the arrival is
    /// bound and reported, and SRB1 then runs protected on those keys with the
    /// COUNTs restarted: the next DL PDU goes out at DL COUNT 0, the next UL PDU
    /// is expected at UL COUNT 1. Before, the target held no keys and could read
    /// none of it.
    #[test]
    fn a_secured_handover_arrival_is_verified_with_the_kgnb_star_keys() {
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(
                GnbConfig {
                    as_security_enabled: true,
                    ..test_config()
                },
                16,
            );
        let mut task = RrcTask::new(task_base);
        let sec = arrival_security();
        let ue_side = arrival_srb(&sec);
        run_async(async {
            task.handle_expect_secured_handover_arrival(1000, 0x03E8, Some(sec.clone()));
            let protected = ue_side.protect(
                0,
                SRB1_PDCP_BEARER,
                PDCP_DIRECTION_UPLINK,
                reconfiguration_complete().data(),
            );
            task.handle_uplink_rrc_with_c_rnti(
                7,
                RrcChannel::UlDcch,
                OctetString::from_slice(&protected),
                Some(0x03E8),
            )
            .await;
        });
        assert_eq!(rebinds(&mut rls_rx), vec![(7, 1000)]);
        assert_eq!(notified(&mut ngap_rx), vec![1000]);
        let ctx = task.ue_manager.try_find_ue(1000).expect("bound");
        assert!(ctx.as_security_active());
        assert_eq!(
            ctx.pdcp_counts(),
            (0, 1),
            "SRB1 PDCP re-established; UL COUNT 0 was spent on the Complete"
        );

        // The next downlink PDU is protected at DL COUNT 0 with the KgNB* keys
        let nas = [0x7E, 0x02, 0x11, 0x22];
        run_async(task.handle_nas_delivery(1000, OctetString::from_slice(&nas)));
        let dl = loop {
            match rls_rx.try_recv() {
                Ok(TaskMessage::Message(crate::tasks::RlsMessage::DownlinkRrc {
                    ue_id: 1000,
                    data,
                    ..
                })) => break data,
                Ok(_) => continue,
                Err(e) => panic!("no downlink PDU: {e}"),
            }
        };
        assert!(
            ue_side
                .unprotect(0, SRB1_PDCP_BEARER, PDCP_DIRECTION_DOWNLINK, dl.data())
                .is_ok(),
            "the first DL PDU on the target verifies at DL COUNT 0 with the KgNB* keys"
        );
    }

    /// #325: an arrival whose Complete fails integrity with the KgNB* keys (here,
    /// protected with other keys) is discarded and not bound: no rebind, no
    /// HANDOVER NOTIFY, the admission still pending.
    #[test]
    fn a_secured_arrival_that_fails_integrity_is_not_bound() {
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(
                GnbConfig {
                    as_security_enabled: true,
                    ..test_config()
                },
                16,
            );
        let mut task = RrcTask::new(task_base);
        let sec = arrival_security();
        let wrong = arrival_srb(&ReestablishmentSecurity {
            k_rrc_int: [0x99; 16],
            ..arrival_security()
        });
        run_async(async {
            task.handle_expect_secured_handover_arrival(1000, 0x03E8, Some(sec));
            let protected = wrong.protect(
                0,
                SRB1_PDCP_BEARER,
                PDCP_DIRECTION_UPLINK,
                reconfiguration_complete().data(),
            );
            task.handle_uplink_rrc_with_c_rnti(
                7,
                RrcChannel::UlDcch,
                OctetString::from_slice(&protected),
                Some(0x03E8),
            )
            .await;
        });
        assert!(rebinds(&mut rls_rx).is_empty());
        assert!(notified(&mut ngap_rx).is_empty());
        assert!(task.expects_handover_arrival(1000));
        assert!(task.ue_manager.try_find_ue(1000).is_none());
    }

    /// #325: an intra-gNB handover under AS security signals the UE's current
    /// NCC in the masterKeyUpdate (a horizontal re-key keeps it, TS 33.501
    /// §6.9.2.3.2), and this gNB re-keys SRB1 to KgNB* for the target PCI with the
    /// COUNTs restarted, as the UE does (TS 38.331 §5.3.5.7, §5.3.5.8.3). The NCC
    /// used to be a fixed 0, and the gNB kept the source keys.
    #[test]
    fn an_intra_gnb_handover_signals_the_current_ncc_and_re_keys_srb1() {
        use nextgsim_crypto::kdf::{
            derive_kgnb_star, derive_rrc_up_key, AlgorithmTypeDistinguisher,
        };
        use nextgsim_rrc::procedures::rrc_reconfiguration::decode_handover_command;
        const SCELL_PCI: u16 = 21;
        let config = GnbConfig {
            as_security_enabled: true,
            scell_phys_cell_id: Some(SCELL_PCI),
            ..test_config()
        };
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config.clone(), 16);
        let mut task = RrcTask::new(task_base);
        let sec = ReestablishmentSecurity {
            next_hop_chaining_count: 2,
            ..arrival_security()
        };
        {
            let ctx = task.ue_manager.find_or_create_ue(5);
            ctx.on_setup_complete();
            ctx.set_reestablishment_security(sec.clone());
            ctx.on_as_security_activated();
        }
        run_async(task.execute_handover(5, i32::from(SCELL_PCI), HandoverTrigger::default()));
        let dl = loop {
            match rls_rx.try_recv() {
                Ok(TaskMessage::Message(crate::tasks::RlsMessage::DownlinkRrc {
                    ue_id: 5,
                    data,
                    ..
                })) => break data,
                Ok(_) => continue,
                Err(e) => panic!("no handover command: {e}"),
            }
        };
        // Sent on the SOURCE keys
        let plain = arrival_srb(&sec)
            .unprotect(1, SRB1_PDCP_BEARER, PDCP_DIRECTION_DOWNLINK, dl.data())
            .expect("the command is protected with the source keys");
        let command = decode_handover_command(&plain).expect("a handover command");
        assert_eq!(
            command.master_key_update.map(|m| m.next_hop_chaining_count),
            Some(2),
            "the UE's current NCC, so it keys horizontally"
        );
        let kgnb_star = derive_kgnb_star(&sec.kgnb, SCELL_PCI, config.dl_arfcn);
        let kept = task.ue_manager.try_find_ue(5).expect("ctx");
        let kept = kept.reestablishment_security.as_ref().expect("keys");
        assert_eq!(kept.kgnb, sec.kgnb, "until the UE has completed (#994)");
        let complete = complete_994(command.rrc_transaction_id);
        let new = rekeyed_security(&sec, SCELL_PCI, config.dl_arfcn);
        run_async(uplink_994(&mut task, &new, 0, &complete));
        let ctx = task.ue_manager.try_find_ue(5).expect("ctx");
        let now = ctx.reestablishment_security.as_ref().expect("keys");
        assert_eq!(now.kgnb, kgnb_star);
        assert_eq!(
            now.k_rrc_int,
            derive_rrc_up_key(&kgnb_star, AlgorithmTypeDistinguisher::RrcInt, 2)
        );
        assert_eq!(ctx.pdcp_counts(), (0, 1), "SRB1 PDCP re-established");
    }

    fn complete_994(rrc_transaction_id: u8) -> Vec<u8> {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            encode_rrc_reconfiguration_complete, RrcReconfigurationCompleteParams,
        };
        encode_rrc_reconfiguration_complete(&RrcReconfigurationCompleteParams {
            rrc_transaction_id,
        })
        .expect("encode")
    }

    /// UE 5 sends `pdu` on SRB1 with the keys `sec` at `count`.
    async fn uplink_994(task: &mut RrcTask, sec: &ReestablishmentSecurity, count: u32, pdu: &[u8]) {
        let pdu = arrival_srb(sec).protect(count, SRB1_PDCP_BEARER, PDCP_DIRECTION_UPLINK, pdu);
        task.handle_uplink_rrc(5, RrcChannel::UlDcch, OctetString::from_slice(&pdu))
            .await;
    }

    /// The next DL-DCCH PDU for the UE, if one was sent.
    fn downlink_994(
        rls_rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<RlsMessage>>,
    ) -> Option<OctetString> {
        while let Ok(msg) = rls_rx.try_recv() {
            if let TaskMessage::Message(RlsMessage::DownlinkRrc { data, .. }) = msg {
                return Some(data);
            }
        }
        None
    }

    /// The ends of key changes that NGAP was told of.
    fn key_changes_994(
        ngap_rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<NgapMessage>>,
    ) -> Vec<(Option<u32>, Option<[u8; 32]>)> {
        let mut ends = Vec::new();
        while let Ok(msg) = ngap_rx.try_recv() {
            if let TaskMessage::Message(NgapMessage::KeyChangeEnded { change, kgnb, .. }) = msg {
                ends.push((change, kgnb));
            }
        }
        ends
    }

    fn count_938(drb_id: u8, uplink: u32, downlink: u32) -> CountInfo {
        CountInfo {
            drb_id,
            uplink,
            downlink,
        }
    }

    /// Whether RLS was asked for the COUNTs of UE 5.
    fn counts_asked_938(rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>) -> bool {
        matches!(
            rls_rx.try_recv(),
            Ok(TaskMessage::Message(RlsMessage::ReadDrbCounts { ue_id: 5 }))
        )
    }

    /// The CounterCheck sent to UE 5 at the downlink COUNT `count`.
    fn counter_check_938(
        rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
        count: u32,
    ) -> CounterCheckData {
        use nextgsim_rrc::procedures::dcch_dispatch::{dispatch_dl_dcch, DlDcchMessage};
        let data = downlink_994(rls_rx).expect("a CounterCheck");
        let plain = arrival_srb(&arrival_security())
            .unprotect(
                count,
                SRB1_PDCP_BEARER,
                PDCP_DIRECTION_DOWNLINK,
                data.data(),
            )
            .expect("protected");
        match dispatch_dl_dcch(&plain).expect("decodes") {
            DlDcchMessage::CounterCheck(check) => check,
            other => panic!("{other:?}"),
        }
    }

    fn counter_check_response_938(rrc_transaction_id: u8, drbs: &[CountInfo]) -> Vec<u8> {
        use nextgsim_rrc::procedures::counter_check::encode_counter_check_response;
        encode_counter_check_response(&CounterCheckResponseData {
            rrc_transaction_id,
            drbs: drbs.to_vec(),
        })
        .expect("encode")
    }

    /// A gNB with AS security, and UE 5 connected with the keys of `arrival_security`.
    fn secured_ue_5_938() -> (RrcTask, mpsc::Receiver<TaskMessage<RlsMessage>>) {
        let config = GnbConfig {
            as_security_enabled: true,
            ..test_config()
        };
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        let ctx = task.ue_manager.find_or_create_ue(5);
        ctx.on_setup_complete();
        ctx.set_reestablishment_security(arrival_security());
        ctx.on_as_security_activated();
        (task, rls_rx)
    }

    /// TS 38.331 §5.3.6 (#938): the COUNTs go to the UE protected. An empty answer ends
    /// the check, one with a DRB has the COUNTs read again. An answer with another
    /// transaction identifier, or to no CounterCheck, changes nothing.
    #[test]
    fn a_counter_check_runs_and_its_answer_is_compared_938() {
        let (mut task, mut rls_rx) = secured_ue_5_938();
        let sec = arrival_security();
        let state = |task: &RrcTask| {
            let ctx = task.ue_manager.try_find_ue(5).expect("ctx");
            ctx.counter_check.clone()
        };
        let counts = vec![count_938(1, 1000, 2000), count_938(2, 5, 6)];

        run_async(uplink_994(
            &mut task,
            &sec,
            0,
            &counter_check_response_938(0, &[]),
        ));
        assert_eq!(state(&task), None);

        run_async(task.start_counter_check(5));
        assert!(counts_asked_938(&mut rls_rx));
        run_async(task.start_counter_check(5));
        assert!(!counts_asked_938(&mut rls_rx), "one at a time");
        run_async(task.handle_drb_counts(5, counts.clone()));
        let check = counter_check_938(&mut rls_rx, 1);
        let msbs: Vec<_> = counts.iter().map(CountInfo::msb).collect();
        assert_eq!(check.drbs, msbs);
        let sent = Some(CounterCheckState::Sent(counts.clone()));
        assert_eq!(state(&task), sent);

        let tid = check.rrc_transaction_id;
        let other_tid = counter_check_response_938((tid + 1) % 4, &[]);
        run_async(uplink_994(&mut task, &sec, 1, &other_tid));
        assert_eq!(state(&task), sent, "still waits");
        run_async(uplink_994(
            &mut task,
            &sec,
            2,
            &counter_check_response_938(tid, &[]),
        ));
        assert_eq!(state(&task), None);
        assert!(!counts_asked_938(&mut rls_rx), "all agree");

        run_async(task.start_counter_check(5));
        assert!(counts_asked_938(&mut rls_rx));
        run_async(task.handle_drb_counts(5, counts.clone()));
        let tid = counter_check_938(&mut rls_rx, 2).rrc_transaction_id;
        let differs = [count_938(1, 200, 2000)];
        run_async(uplink_994(
            &mut task,
            &sec,
            3,
            &counter_check_response_938(tid, &differs),
        ));
        assert!(counts_asked_938(&mut rls_rx), "read again");
        assert_eq!(
            state(&task),
            Some(CounterCheckState::Comparing {
                sent: counts.clone(),
                ue: differs.to_vec(),
            })
        );
        run_async(task.handle_drb_counts(5, counts));
        assert_eq!(state(&task), None);
        assert!(rls_rx.try_recv().is_err(), "the connection stays");
    }

    /// #938: no check without a DRB, without a connection with AS security, or while the
    /// keys change. A check ends where the COUNTs restart, and an unanswered one is
    /// replaced.
    #[test]
    fn when_no_counter_check_runs_938() {
        let (mut task, mut rls_rx) = secured_ue_5_938();
        run_async(task.start_counter_check(5));
        assert!(counts_asked_938(&mut rls_rx));
        run_async(task.handle_drb_counts(5, vec![]));
        assert!(rls_rx.try_recv().is_err(), "no DRB");

        run_async(task.start_counter_check(6));
        assert!(rls_rx.try_recv().is_err(), "an unknown UE");
        task.ue_manager.find_or_create_ue(6).on_setup_complete();
        run_async(task.start_counter_check(6));
        assert!(rls_rx.try_recv().is_err(), "no AS security");
        assert!(task.handover_manager.initiate_handover(5, 1, 2).is_some());
        run_async(task.start_counter_check(5));
        assert!(rls_rx.try_recv().is_err(), "a handover runs");
        task.handover_manager.remove_ue(5);
        let ctx = task.ue_manager.try_find_ue_mut(5).expect("ctx");
        ctx.pending_key_change = Some(PendingKeyChange {
            security: arrival_security(),
            transaction_id: 0,
            change: None,
        });
        run_async(task.start_counter_check(5));
        assert!(rls_rx.try_recv().is_err(), "the key changes");
        let ctx = task.ue_manager.try_find_ue_mut(5).expect("ctx");
        ctx.pending_key_change = None;

        for count in 1..=2 {
            run_async(task.start_counter_check(5));
            assert!(counts_asked_938(&mut rls_rx));
            run_async(task.handle_drb_counts(5, vec![count_938(1, 1, 1)]));
            counter_check_938(&mut rls_rx, count);
        }
        let ctx = task.ue_manager.try_find_ue_mut(5).expect("ctx");
        assert!(ctx.counter_check.is_some());
        ctx.reestablish_srb1_pdcp();
        assert_eq!(ctx.counter_check, None);

        ctx.counter_check = Some(CounterCheckState::Reading);
        let setup = drb_setup_with_nas_700(&[0x2E, 0x05]);
        run_async(task.handle_rrc_reconfiguration(5, OctetString::from_slice(&setup)));
        let ctx = task.ue_manager.try_find_ue(5).expect("ctx");
        assert_eq!(ctx.counter_check, None, "a DRB may start again");
    }

    /// #994, TS 33.501 §6.9.4.4: a new K_gNB of the AMF goes to the UE in an intra-cell
    /// handover on the old keys. It waits while AS security is not active or a handover
    /// runs, and is not sent twice.
    #[test]
    fn a_new_kgnb_of_the_amf_is_an_intra_cell_handover_994() {
        use nextgsim_crypto::kdf::derive_kgnb_star;
        use nextgsim_rrc::procedures::rrc_reconfiguration::decode_handover_command;
        let config = GnbConfig {
            as_security_enabled: true,
            ..test_config()
        };
        let pci = phys_cell_id_from_nci(config.nci);
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config.clone(), 16);
        let mut task = RrcTask::new(task_base);
        let sec = arrival_security();
        let kgnb = [0x78; 32];
        {
            let ctx = task.ue_manager.find_or_create_ue(5);
            ctx.on_setup_complete();
            ctx.set_reestablishment_security(sec.clone());
        }
        let ask = |change, kgnb| RrcMessage::ChangeKgnb {
            ue_id: 5,
            change,
            kgnb,
        };
        run_async(task.handle_ue_signalling(ask(1, [0x77; 32])));
        assert!(rls_rx.try_recv().is_err(), "AS security is not active yet");
        run_async(task.handle_ue_signalling(ask(2, kgnb)));
        assert_eq!(key_changes_994(&mut ngap_rx), [(Some(1), None)], "replaced");

        let ctx = task.ue_manager.try_find_ue_mut(5).unwrap();
        ctx.on_as_security_activated();
        assert!(task.handover_manager.initiate_handover(5, 1, 2).is_some());
        run_async(task.change_waiting_keys());
        assert!(rls_rx.try_recv().is_err(), "a handover runs");

        task.handover_manager.remove_ue(5);
        run_async(task.change_waiting_keys());
        assert!(
            matches!(
                rls_rx.try_recv(),
                Ok(TaskMessage::Message(RlsMessage::UeKeyChange {
                    ue_id: 5,
                    runs: true
                }))
            ),
            "user data waits from before the command"
        );
        let data = downlink_994(&mut rls_rx).expect("a command");
        let plain = arrival_srb(&sec)
            .unprotect(1, SRB1_PDCP_BEARER, PDCP_DIRECTION_DOWNLINK, data.data())
            .expect("protected with the old keys");
        let command = decode_handover_command(&plain).expect("a handover command");
        assert_eq!(command.target_phys_cell_id, pci);
        assert_eq!(command.new_ue_identity, sec.c_rnti);
        let update = command.master_key_update.expect("a masterKeyUpdate");
        assert!(update.key_set_change_indicator);
        assert_eq!(update.next_hop_chaining_count, 0);

        // The old keys stay until the UE has completed on the new ones. The UE cannot
        // read a message on either in between, so it waits.
        let from = ReestablishmentSecurity {
            kgnb,
            next_hop_chaining_count: 0,
            ..sec.clone()
        };
        let new = rekeyed_security(&from, pci, config.dl_arfcn);
        assert_eq!(new.kgnb, derive_kgnb_star(&kgnb, pci, config.dl_arfcn));
        let nas = OctetString::from_slice(&[0x7e, 0, 0x42]);
        run_async(task.handle_nas_delivery(5, nas));
        assert!(downlink_994(&mut rls_rx).is_none(), "held");
        // With SRB2 and a DRB, so that only the change of the key is in the way
        let ctx = task.ue_manager.try_find_ue_mut(5).unwrap();
        ctx.give_srb2_and_a_drb();
        assert!(key_changes_994(&mut ngap_rx).is_empty());
        run_async(task.handle_suspend_ue(5, SuspendParams::default()));
        assert!(downlink_994(&mut rls_rx).is_none(), "not suspended");
        assert!(ngap_rx.try_recv().is_err(), "no release asked for either");
        let ctx = task.ue_manager.try_find_ue_mut(5).expect("it stays");
        ctx.srb2 = None;
        ctx.drb_mirror = Default::default();
        let tid = command.rrc_transaction_id;
        // On the old keys, with another transaction, at another COUNT
        run_async(uplink_994(&mut task, &new, 0, &complete_994((tid + 1) % 4)));
        run_async(uplink_994(&mut task, &new, 1, &complete_994(tid)));
        run_async(uplink_994(&mut task, &sec, 0, &complete_994((tid + 1) % 4)));
        let ctx = task.ue_manager.try_find_ue(5).unwrap();
        assert_eq!(ctx.pdcp_counts(), (2, 1), "read with the old keys");
        let now = ctx.reestablishment_security.as_ref().unwrap();
        assert_eq!((now.kgnb, now.next_hop_chaining_count), (sec.kgnb, 1));
        assert!(key_changes_994(&mut ngap_rx).is_empty());

        run_async(uplink_994(&mut task, &new, 0, &complete_994(tid)));
        let ctx = task.ue_manager.try_find_ue(5).unwrap();
        let now = ctx.reestablishment_security.as_ref().unwrap();
        assert_eq!((now.kgnb, now.next_hop_chaining_count), (new.kgnb, 0));
        assert_eq!(ctx.pdcp_counts(), (1, 1));
        assert_eq!(key_changes_994(&mut ngap_rx), [(Some(2), Some(new.kgnb))]);
        let data = downlink_994(&mut rls_rx).expect("the NAS message that waited");
        arrival_srb(&new)
            .unprotect(0, SRB1_PDCP_BEARER, PDCP_DIRECTION_DOWNLINK, data.data())
            .expect("protected with the new keys");
        assert!(!task.handover_manager.is_in_progress(5));
        run_async(task.change_waiting_keys());
        run_async(task.expire_key_changes());
        assert!(rls_rx.try_recv().is_err(), "once");
        assert!(key_changes_994(&mut ngap_rx).is_empty());
    }

    /// A gNB whose UE 5 was sent a new key in change 1 and has not answered.
    fn changing_key_994() -> (
        RrcTask,
        tokio::sync::mpsc::Receiver<TaskMessage<NgapMessage>>,
        tokio::sync::mpsc::Receiver<TaskMessage<RlsMessage>>,
        ReestablishmentSecurity,
    ) {
        let config = GnbConfig {
            as_security_enabled: true,
            ..test_config()
        };
        let sec = ReestablishmentSecurity {
            phys_cell_id: phys_cell_id_from_nci(config.nci),
            ..arrival_security()
        };
        let (task_base, _app_rx, ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        let ctx = task.ue_manager.find_or_create_ue(5);
        ctx.on_setup_complete();
        ctx.set_reestablishment_security(sec.clone());
        ctx.on_as_security_activated();
        run_async(task.handle_ue_signalling(RrcMessage::ChangeKgnb {
            ue_id: 5,
            change: 1,
            kgnb: [0x78; 32],
        }));
        assert!(downlink_994(&mut rls_rx).is_some(), "the command");
        (task, ngap_rx, rls_rx, sec)
    }

    /// #897, TS 33.501 §6.9.2.3.2: the pair of a path switch leaves the key in use as it
    /// is. The next handover is keyed from its NH and signals its NCC, the one after that
    /// from the KgNB again. A handover that the UE does not complete leaves it unused.
    #[test]
    fn the_pair_of_a_path_switch_keys_the_next_handover_897() {
        use nextgsim_crypto::kdf::derive_kgnb_star;
        use nextgsim_rrc::procedures::rrc_reconfiguration::decode_handover_command;
        const SCELL_PCI: u16 = 21;
        let config = GnbConfig {
            as_security_enabled: true,
            scell_phys_cell_id: Some(SCELL_PCI),
            ..test_config()
        };
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config.clone(), 32);
        let mut task = RrcTask::new(task_base);
        let pair = NextHop {
            nh: [0x77; 32],
            ncc: 4,
        };
        task.store_next_hop(5, pair);
        assert!(task.ue_manager.try_find_ue(5).is_none(), "an unknown UE");

        let sec = arrival_security();
        let ctx = task.ue_manager.find_or_create_ue(5);
        ctx.on_setup_complete();
        ctx.set_reestablishment_security(sec.clone());
        ctx.on_as_security_activated();
        let older = NextHop {
            nh: [0x66; 32],
            ncc: 3,
        };
        task.store_next_hop(5, older);
        task.store_next_hop(5, pair);
        let keys = |task: &RrcTask| {
            let ctx = task.ue_manager.try_find_ue(5).unwrap();
            let sec = ctx.reestablishment_security.as_ref().unwrap();
            (sec.kgnb, sec.next_hop_chaining_count, sec.next_hop)
        };
        let in_use = (sec.kgnb, sec.next_hop_chaining_count, Some(pair));
        assert_eq!(keys(&task), in_use);
        assert!(!format!("{pair:?}").contains("119"), "no key");

        let mut handover = |task: &mut RrcTask, on: &ReestablishmentSecurity, count| {
            run_async(task.execute_handover(5, i32::from(SCELL_PCI), HandoverTrigger::default()));
            let data = downlink_994(&mut rls_rx).expect("a command");
            let plain = arrival_srb(on)
                .unprotect(
                    count,
                    SRB1_PDCP_BEARER,
                    PDCP_DIRECTION_DOWNLINK,
                    data.data(),
                )
                .expect("protected with the key in use");
            let command = decode_handover_command(&plain).expect("a handover command");
            let update = command.master_key_update.expect("a masterKeyUpdate");
            assert!(!update.key_set_change_indicator);
            (command.rrc_transaction_id, update.next_hop_chaining_count)
        };
        let (_, ncc) = handover(&mut task, &sec, 1);
        assert_eq!(ncc, pair.ncc);
        let later = std::time::Instant::now() + std::time::Duration::from_secs(60);
        assert_eq!(task.handover_manager.check_timeouts(later), [5]);
        run_async(task.expire_key_changes());
        assert_eq!(keys(&task), in_use, "the UE has not completed");

        let (tid, ncc) = handover(&mut task, &sec, 2);
        assert_eq!(ncc, pair.ncc);
        let from_nh = derive_kgnb_star(&pair.nh, SCELL_PCI, config.dl_arfcn);
        let with_pair = task.ue_manager.try_find_ue(5).unwrap();
        let with_pair = with_pair.reestablishment_security.clone().unwrap();
        let new = rekeyed_security(&with_pair, SCELL_PCI, config.dl_arfcn);
        run_async(uplink_994(&mut task, &new, 0, &complete_994(tid)));
        assert_eq!(keys(&task), (from_nh, pair.ncc, None));

        let (_, ncc) = handover(&mut task, &new, 0);
        assert_eq!(ncc, pair.ncc, "the same chain");
        let ctx = task.ue_manager.try_find_ue(5).unwrap();
        assert_eq!(
            ctx.pending_key_change.as_ref().unwrap().security.kgnb,
            derive_kgnb_star(&from_nh, SCELL_PCI, config.dl_arfcn)
        );
    }

    /// #897: a pair that comes while a change of key runs is for the one after it, and
    /// one of before a new K_gNB of the AMF is of another chain and not used with it.
    #[test]
    fn a_pair_during_a_change_of_key_is_for_the_next_one_897() {
        let (mut task, _ngap_rx, _rls_rx, _sec) = changing_key_994();
        let pair = NextHop {
            nh: [0x77; 32],
            ncc: 1,
        };
        task.store_next_hop(5, pair);
        let ctx = task.ue_manager.try_find_ue(5).unwrap();
        let change = ctx.pending_key_change.clone().unwrap();
        assert_eq!(change.security.next_hop, Some(pair));
        let complete = complete_994(change.transaction_id);
        run_async(uplink_994(&mut task, &change.security, 0, &complete));
        let ctx = task.ue_manager.try_find_ue(5).unwrap();
        let now = ctx.reestablishment_security.as_ref().unwrap();
        assert_eq!((now.kgnb, now.next_hop), (change.security.kgnb, Some(pair)));

        run_async(task.handle_ue_signalling(RrcMessage::ChangeKgnb {
            ue_id: 5,
            change: 2,
            kgnb: [0x79; 32],
        }));
        let ctx = task.ue_manager.try_find_ue(5).unwrap();
        let change = ctx.pending_key_change.as_ref().unwrap();
        let sec = &change.security;
        assert_eq!((sec.next_hop_chaining_count, sec.next_hop), (0, None));
        assert_eq!(
            sec.kgnb,
            nextgsim_crypto::kdf::derive_kgnb_star(
                &[0x79; 32],
                sec.phys_cell_id,
                task.task_base.config.dl_arfcn
            )
        );
    }

    /// #897: so is a pair that comes while a re-establishment runs.
    #[test]
    fn a_pair_during_a_re_establishment_is_for_the_next_key_897() {
        let (mut task, _ngap_rx, _rls_rx, sec) = changing_key_994();
        let new = rekeyed_security(&sec, sec.phys_cell_id, task.task_base.config.dl_arfcn);
        let ctx = task.ue_manager.try_find_ue_mut(5).unwrap();
        ctx.pending_reestablishment = Some(PendingReestablishment {
            security: Some(new.clone()),
            transaction_id: 0,
            since: std::time::Instant::now(),
        });
        let pair = NextHop {
            nh: [0x77; 32],
            ncc: 1,
        };
        task.store_next_hop(5, pair);
        let complete = reestablishment_complete_pdu(0);
        run_async(uplink_994(&mut task, &new, 0, &complete));
        let ctx = task.ue_manager.try_find_ue(5).unwrap();
        assert!(ctx.pending_reestablishment.is_none());
        let now = ctx.reestablishment_security.as_ref().unwrap();
        assert_eq!((now.kgnb, now.next_hop), (new.kgnb, Some(pair)));
    }

    /// #994, TS 38.331 §5.3.5.8.3: a UE that does not complete goes back to the key of
    /// before, and so does this gNB, when T304 has passed.
    #[test]
    fn a_key_that_the_ue_does_not_take_is_given_up_994() {
        let (mut task, mut ngap_rx, mut rls_rx, sec) = changing_key_994();
        let nas = OctetString::from_slice(&[0x7e, 0, 0x42]);
        run_async(task.handle_nas_delivery(5, nas));
        run_async(task.expire_pending_reestablishments());
        run_async(task.expire_key_changes());
        assert!(downlink_994(&mut rls_rx).is_none(), "not before T304");

        let later = std::time::Instant::now() + std::time::Duration::from_secs(60);
        assert_eq!(task.handover_manager.check_timeouts(later), [5]);
        run_async(task.expire_key_changes());
        assert_eq!(key_changes_994(&mut ngap_rx), [(Some(1), None)]);
        let data = downlink_994(&mut rls_rx).expect("the NAS message that waited");
        arrival_srb(&sec)
            .unprotect(2, SRB1_PDCP_BEARER, PDCP_DIRECTION_DOWNLINK, data.data())
            .expect("protected with the old keys, at their next COUNT");
    }

    /// #994: a UE that cannot take the new key re-establishes with the key of before
    /// (TS 38.331 §5.3.5.8.2), which ends the change. A request alone, which can be a
    /// replay, does not.
    #[test]
    fn a_re_establishment_ends_a_change_of_key_994() {
        for completes in [true, false] {
            let (mut task, mut ngap_rx, mut rls_rx, sec) = changing_key_994();
            let arfcn = task.task_base.config.dl_arfcn;
            let from_old = rekeyed_security(&sec, sec.phys_cell_id, arfcn);
            let ctx = task.ue_manager.try_find_ue_mut(5).unwrap();
            ctx.pending_reestablishment = Some(PendingReestablishment {
                security: Some(from_old.clone()),
                transaction_id: 0,
                since: std::time::Instant::now(),
            });
            let new = ctx.pending_key_change.clone().unwrap();
            if completes {
                let complete = reestablishment_complete_pdu(0);
                run_async(uplink_994(&mut task, &from_old, 0, &complete));
                assert_eq!(key_changes_994(&mut ngap_rx), [(Some(1), None)]);
            } else {
                let complete = complete_994(new.transaction_id);
                run_async(uplink_994(&mut task, &new.security, 0, &complete));
                assert_eq!(
                    key_changes_994(&mut ngap_rx),
                    [(Some(1), Some(new.security.kgnb))]
                );
            }
            let ctx = task.ue_manager.try_find_ue(5).unwrap();
            assert!(ctx.pending_key_change.is_none() && ctx.pending_reestablishment.is_none());
            let now = ctx.reestablishment_security.as_ref().unwrap().kgnb;
            let expected = if completes { from_old } else { new.security };
            assert_eq!(now, expected.kgnb);
            assert!(!format!("{ctx:?}").contains("120, 120, 120"), "no key");
            while rls_rx.try_recv().is_ok() {}
        }
    }

    /// #994: NGAP hears of the end of the change that runs and of the one that waits, when
    /// the UE's connection is lost or an Initial Context Setup brings another key.
    /// Otherwise its later answers to the AMF would wait for good.
    #[test]
    fn changes_of_key_that_nothing_ends_any_more_are_reported_994() {
        for lost in [true, false] {
            let (mut task, mut ngap_rx, _rls_rx, sec) = changing_key_994();
            run_async(task.handle_ue_signalling(RrcMessage::ChangeKgnb {
                ue_id: 5,
                change: 2,
                kgnb: [0x79; 32],
            }));
            assert!(key_changes_994(&mut ngap_rx).is_empty());
            if lost {
                run_async(task.end_lost_connection(5));
            } else {
                run_async(task.take_new_as_security(5, sec.clone()));
                let ctx = task.ue_manager.try_find_ue(5).unwrap();
                let now = ctx.reestablishment_security.as_ref().unwrap();
                assert_eq!(now.kgnb, sec.kgnb);
                assert!(ctx.pending_key_change.is_none() && ctx.new_kgnb.is_none());
            }
            assert_eq!(
                key_changes_994(&mut ngap_rx),
                [(Some(1), None), (Some(2), None)]
            );
        }
    }

    /// #994: NGAP hears of a new key that a UE in RRC_INACTIVE was not reached for.
    #[test]
    fn a_new_key_for_a_ue_that_is_not_reached_is_reported_994() {
        let (task, mut ngap_rx, _rls_rx, _sec) = changing_key_994();
        let held = vec![RrcMessage::ChangeKgnb {
            ue_id: 5,
            change: 7,
            kgnb: [0x79; 32],
        }];
        run_async(task.report_undelivered(5, held, UeReleaseRequestCause::RanPagingFailure));
        assert_eq!(key_changes_994(&mut ngap_rx), [(Some(7), None)]);
    }

    /// #994: a release in the middle of a change goes out on the new key, which the UE
    /// has from the command before it.
    #[test]
    fn a_release_during_a_change_of_key_is_on_the_new_key_994() {
        let (mut task, _ngap_rx, mut rls_rx, _sec) = changing_key_994();
        let ctx = task.ue_manager.try_find_ue(5).unwrap();
        let new = ctx.pending_key_change.clone().unwrap().security;
        run_async(task.handle_an_release(5, None));
        let data = downlink_994(&mut rls_rx).expect("a release");
        arrival_srb(&new)
            .unprotect(0, SRB1_PDCP_BEARER, PDCP_DIRECTION_DOWNLINK, data.data())
            .expect("protected with the new keys");
    }

    /// #725: the intra-gNB handover command restates the DRBs the UE was told
    /// (the DRB mirror, #671) beside its `fullConfig`, so a UE applying TS 38.331
    /// §5.3.5.11 as written keeps its user plane. It used to carry none, and the
    /// two ends agreed only because the UE kept the DRBs §5.3.5.11 releases.
    #[test]
    fn an_intra_gnb_handover_restates_the_ues_drbs_725() {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            decode_rrc_reconfiguration, DrbIntegrityProtection, DrbRlcMode, DrbSpec,
            HandoverBearerSession,
        };
        const SCELL_PCI: u16 = 21;
        let config = GnbConfig {
            scell_phys_cell_id: Some(SCELL_PCI),
            ..test_config()
        };
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        let sessions = vec![HandoverBearerSession {
            pdu_session_id: 3,
            specs: vec![DrbSpec {
                drb_id: 2,
                lcid: 5,
                qfis: vec![9, 6],
                default_drb: true,
                sdap_header: true,
                integrity_protection: DrbIntegrityProtection::Disabled,
            }],
            rlc_mode: DrbRlcMode::Unacknowledged,
        }];
        {
            let ctx = task.ue_manager.find_or_create_ue(5);
            ctx.on_setup_complete();
            ctx.drb_mirror = super::super::drb_mirror::DrbMirror::from_sessions(&sessions);
        }
        run_async(task.execute_handover(5, i32::from(SCELL_PCI), HandoverTrigger::default()));
        let dl = loop {
            match rls_rx.try_recv() {
                Ok(TaskMessage::Message(crate::tasks::RlsMessage::DownlinkRrc {
                    ue_id: 5,
                    data,
                    ..
                })) => break data,
                Ok(_) => continue,
                Err(e) => panic!("no handover command: {e}"),
            }
        };
        let data = decode_rrc_reconfiguration(dl.data()).expect("an RRCReconfiguration");
        assert!(data.full_config);
        // What the command alone sets up: §5.3.5.11 released everything else.
        let mut after = super::super::drb_mirror::DrbMirror::default();
        after.apply_reconfiguration(dl.data(), |_| DrbRlcMode::Unacknowledged);
        assert_eq!(after.sessions(), sessions, "the UE's DRBs, restated");
        assert_eq!(
            task.ue_manager
                .try_find_ue(5)
                .expect("ctx")
                .drb_mirror
                .sessions(),
            sessions,
            "and the mirror is unchanged: the command told the UE nothing new"
        );
    }

    /// #396 review: under a secured expectation, a PLAINTEXT UL-DCCH PDU from the
    /// expected C-RNTI (here an ULInformationTransfer carrying NAS) fails the
    /// KgNB* integrity check and is discarded outright: it is neither bound nor
    /// dispatched, so no NAS reaches NGAP and no HANDOVER NOTIFY goes out.
    #[test]
    fn a_plaintext_pdu_under_a_secured_expectation_is_discarded() {
        use nextgsim_rrc::procedures::information_transfer::{
            encode_ul_information_transfer, UlInformationTransferParams,
        };
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(
                GnbConfig {
                    as_security_enabled: true,
                    ..test_config()
                },
                16,
            );
        let mut task = RrcTask::new(task_base);
        let plain = encode_ul_information_transfer(&UlInformationTransferParams {
            dedicated_nas_message: Some(vec![0x7E, 0x00, 0x67, 0x01]),
        })
        .expect("encode ULInformationTransfer");
        run_async(async {
            task.handle_expect_secured_handover_arrival(1000, 0x03E8, Some(arrival_security()));
            task.handle_uplink_rrc_with_c_rnti(
                7,
                RrcChannel::UlDcch,
                OctetString::from_slice(&plain),
                Some(0x03E8),
            )
            .await;
        });
        assert!(rebinds(&mut rls_rx).is_empty());
        let mut nas = 0;
        let mut notify = 0;
        while let Ok(msg) = ngap_rx.try_recv() {
            match msg {
                TaskMessage::Message(NgapMessage::UplinkNasDelivery { .. })
                | TaskMessage::Message(NgapMessage::InitialNasDelivery { .. }) => nas += 1,
                TaskMessage::Message(NgapMessage::HandoverAccessCompleted { .. }) => notify += 1,
                _ => {}
            }
        }
        assert_eq!((nas, notify), (0, 0), "discarded, not dispatched");
        assert!(task.expects_handover_arrival(1000));
    }

    fn uplink_nas(ue_id: i32, nas: u8) -> RrcMessage {
        let transfer = encode_ul_information_transfer(&UlInformationTransferParams {
            dedicated_nas_message: Some(vec![nas]),
        });
        RrcMessage::UplinkRrc {
            ue_id,
            rrc_channel: RrcChannel::UlDcchSrb2,
            data: OctetString::from_slice(&transfer.expect("encode")),
            c_rnti: None,
        }
    }

    /// The RRCReconfigurationComplete of an arrival that RLS hears as `heard_as`, admitted as
    /// `ue_id` with a PDU session: what NGAP and RLS say about it.
    fn arrival_with_a_session(heard_as: i32, ue_id: i32, c_rnti: u16) -> [RrcMessage; 2] {
        use nextgsim_rrc::procedures::drb_l2_config::DrbRlcMode;
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            DrbIntegrityProtection, DrbSpec, HandoverBearerSession,
        };
        let session = HandoverBearerSession {
            pdu_session_id: 1,
            specs: vec![DrbSpec {
                drb_id: 1,
                lcid: 4,
                qfis: vec![1],
                default_drb: true,
                sdap_header: true,
                integrity_protection: DrbIntegrityProtection::Disabled,
            }],
            rlc_mode: DrbRlcMode::Acknowledged,
        };
        let admission = RrcMessage::ExpectHandoverArrival {
            ue_id,
            c_rnti,
            security: None,
            drbs: vec![session],
        };
        let complete = RrcMessage::UplinkRrc {
            ue_id: heard_as,
            rrc_channel: RrcChannel::UlDcch,
            data: reconfiguration_complete(),
            c_rnti: Some(c_rnti),
        };
        [admission, complete]
    }

    /// Runs the task with `messages`: the NAS messages for NGAP, and what goes to RLS.
    fn after_1121(messages: Vec<RrcMessage>) -> (Vec<(i32, u8)>, Vec<String>) {
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 64);
        let mut task = RrcTask::new(task_base);
        task.handle_radio_power_on();
        run_async(async {
            let (tx, rx) = mpsc::channel(64);
            for message in messages {
                tx.send(TaskMessage::Message(message))
                    .await
                    .expect("queued");
            }
            tx.send(TaskMessage::Shutdown).await.expect("queued");
            task.run(rx).await;
        });
        let nas = std::iter::from_fn(|| ngap_rx.try_recv().ok())
            .filter_map(|message| match message {
                TaskMessage::Message(NgapMessage::UplinkNasDelivery { ue_id, pdu }) => {
                    Some((ue_id, pdu.data()[0]))
                }
                _ => None,
            })
            .collect();
        (nas, rls_trace(&mut rls_rx))
    }

    /// #1121: what RLS handed over before it knew the UE under its admitted id is a message of
    /// that UE. Afterwards the id before names nobody. Two UEs that arrive at the same time
    /// keep apart, and so does one that has not arrived.
    #[test]
    fn an_uplink_message_right_after_an_arrival_is_handled_1121() {
        let mut messages = Vec::new();
        messages.extend(arrival_with_a_session(0, 1000, 0x03E8));
        messages.push(uplink_nas(0, 1));
        messages.extend(arrival_with_a_session(4, 1001, 0x03E9));
        messages.extend([
            uplink_nas(4, 2),
            uplink_nas(0, 3),
            uplink_nas(5, 4),
            RrcMessage::UeRebound { from: 0 },
            uplink_nas(0, 5),
            uplink_nas(4, 6),
            uplink_nas(1000, 7),
            RrcMessage::UeRebound { from: 4 },
            uplink_nas(4, 8),
            uplink_nas(1001, 9),
        ]);
        let (nas, to_rls) = after_1121(messages);
        assert_eq!(
            nas,
            [
                (1000, 1),
                (1001, 2),
                (1000, 3),
                (1001, 6),
                (1000, 7),
                (1001, 9)
            ]
        );
        assert_eq!(to_rls, ["rebind 0->1000", "rebind 4->1001"]);
    }

    /// #1121: the UE is released before RLS has changed its id. Its late messages reach nobody.
    /// When it connects again, it is answered under the id that RLS has for it by then.
    #[test]
    fn a_release_before_rls_has_changed_the_id_1121() {
        use nextgsim_rrc::procedures::rrc_setup::{
            encode_rrc_setup_request, RrcSetupRequestParams,
        };
        let request = encode_rrc_setup_request(&RrcSetupRequestParams {
            ue_identity: UeIdentity::RandomValue(0x1234567890),
            establishment_cause: AsnEstablishmentCause::MoSignalling,
        })
        .expect("encode RRCSetupRequest");
        let mut messages = Vec::from(arrival_with_a_session(0, 1000, 0x03E8));
        messages.extend([
            RrcMessage::AnRelease {
                ue_id: 1000,
                wait_time: None,
            },
            uplink_nas(0, 1),
            RrcMessage::UplinkRrc {
                ue_id: 0,
                rrc_channel: RrcChannel::UlCcch,
                data: OctetString::from_slice(&request),
                c_rnti: None,
            },
            RrcMessage::UeRebound { from: 0 },
            uplink_nas(0, 2),
        ]);
        let (nas, to_rls) = after_1121(messages);
        assert_eq!(nas, []);
        assert_eq!(
            to_rls,
            ["rebind 0->1000", "DlDcch to 1000", "DlCcch to 1000"]
        );
    }

    /// #324, #355 review: two concurrent handovers into one target. Each arriving
    /// UE speaks first under an RLS id of its own, and is bound to the admission
    /// whose C-RNTI it presents, whatever the order of arrival. The binding used to
    /// take the lowest pending admission, so the second admission's UE, arriving
    /// first, took the first one's NGAP context, sessions and tunnels.
    #[test]
    fn concurrent_handover_arrivals_are_bound_by_their_c_rnti() {
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            task.handle_expect_handover_arrival(1000, 0x03E8);
            task.handle_expect_handover_arrival(1001, 0x03E9);
            // UE B (admitted as 1001) arrives first, heard as RLS UE 9.
            task.handle_uplink_rrc_with_c_rnti(
                9,
                RrcChannel::UlDcch,
                reconfiguration_complete(),
                Some(0x03E9),
            )
            .await;
            assert_eq!(rebinds(&mut rls_rx), vec![(9, 1001)]);
            assert_eq!(notified(&mut ngap_rx), vec![1001]);
            // Then UE A, heard as RLS UE 8.
            task.handle_uplink_rrc_with_c_rnti(
                8,
                RrcChannel::UlDcch,
                reconfiguration_complete(),
                Some(0x03E8),
            )
            .await;
            assert_eq!(rebinds(&mut rls_rx), vec![(8, 1000)]);
            assert_eq!(notified(&mut ngap_rx), vec![1000]);
        });
        assert!(!task.expects_handover_arrival(1000));
        assert!(!task.expects_handover_arrival(1001));
    }

    /// #355 review: nothing is bound by guesswork. With an admission pending, none
    /// of these binds, and the admission stays pending:
    /// - a PDU with no C-RNTI;
    /// - a PDU with a C-RNTI no admission holds;
    /// - a PDU with the right C-RNTI that is not an RRCReconfigurationComplete.
    #[test]
    fn an_arrival_is_not_bound_without_its_c_rnti_and_its_complete() {
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            task.handle_expect_handover_arrival(1000, 0x03E8);
            for (c_rnti, pdu) in [
                (None, reconfiguration_complete()),
                (Some(0x0BAD), reconfiguration_complete()),
                (Some(0x03E8), OctetString::from_slice(&[0xFF, 0x00])),
            ] {
                task.handle_uplink_rrc_with_c_rnti(9, RrcChannel::UlDcch, pdu, c_rnti)
                    .await;
                assert!(rebinds(&mut rls_rx).is_empty(), "{c_rnti:?}");
                assert!(notified(&mut ngap_rx).is_empty(), "{c_rnti:?}");
            }
        });
        assert!(task.expects_handover_arrival(1000));
        assert!(task.ue_manager.try_find_ue(1000).is_none());
    }

    /// #355 review: a released admission (the handover was cancelled or failed
    /// before the UE arrived) is no longer awaited, so a later PDU presenting its
    /// C-RNTI is bound to nothing.
    #[test]
    fn a_released_admission_is_not_bound_to() {
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            task.handle_expect_handover_arrival(1000, 0x03E8);
            task.handle_an_release(1000, None).await;
            task.handle_uplink_rrc_with_c_rnti(
                9,
                RrcChannel::UlDcch,
                reconfiguration_complete(),
                Some(0x03E8),
            )
            .await;
            assert!(rebinds(&mut rls_rx).is_empty());
            assert!(notified(&mut ngap_rx).is_empty());
        });
        assert!(!task.expects_handover_arrival(1000));
    }

    /// The negative control: an ORDINARY RRCReconfigurationComplete, with no admission
    /// pending, must report nothing. Without it the test above would pass for a gNB
    /// that notified on every reconfiguration.
    #[test]
    fn an_ordinary_reconfiguration_complete_reports_no_handover_notify() {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            encode_rrc_reconfiguration_complete, RrcReconfigurationCompleteParams,
        };

        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            establish_pending_setup(&mut task, 7).await;
            while ngap_rx.try_recv().is_ok() {}
            assert!(
                !task.expects_handover_arrival(7),
                "precondition: no admission pending"
            );

            let complete = encode_rrc_reconfiguration_complete(&RrcReconfigurationCompleteParams {
                rrc_transaction_id: 0,
            })
            .expect("encode RRCReconfigurationComplete");
            task.handle_uplink_rrc(7, RrcChannel::UlDcch, OctetString::from_slice(&complete))
                .await;
        });

        while let Ok(msg) = ngap_rx.try_recv() {
            assert!(
                !matches!(
                    msg,
                    TaskMessage::Message(NgapMessage::HandoverAccessCompleted { .. })
                ),
                "a reconfiguration acknowledgement is not an arrival"
            );
        }
    }

    /// An arrival is reported ONCE. A UE reconfigured again after landing must not
    /// notify twice, or the AMF switches a path it has already switched.
    #[test]
    fn a_second_reconfiguration_complete_after_an_arrival_does_not_notify_again() {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            encode_rrc_reconfiguration_complete, RrcReconfigurationCompleteParams,
        };

        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);

        let notifies = run_async(async {
            establish_pending_setup(&mut task, 7).await;
            while ngap_rx.try_recv().is_ok() {}
            task.handle_expect_handover_arrival(7, 7);

            for tid in [2u8, 3] {
                let complete =
                    encode_rrc_reconfiguration_complete(&RrcReconfigurationCompleteParams {
                        rrc_transaction_id: tid,
                    })
                    .expect("encode RRCReconfigurationComplete");
                task.handle_uplink_rrc(7, RrcChannel::UlDcch, OctetString::from_slice(&complete))
                    .await;
            }

            let mut count = 0;
            while let Ok(msg) = ngap_rx.try_recv() {
                if matches!(
                    msg,
                    TaskMessage::Message(NgapMessage::HandoverAccessCompleted { .. })
                ) {
                    count += 1;
                }
            }
            count
        });
        assert_eq!(notifies, 1, "exactly one HANDOVER NOTIFY per arrival");
    }

    /// A `SecurityModeFailure` is DISPATCHED to its own handler and clears the
    /// outstanding SecurityMode transaction. Before the typed dispatch it fell
    /// through to the nibble fallback and was logged as an unhandled type, so a UE
    /// refusing AS security looked exactly like one that answered nothing.
    #[test]
    fn a_security_mode_failure_is_dispatched_and_clears_the_transaction() {
        use nextgsim_rrc::procedures::security_mode::{
            encode_security_mode_failure, SecurityModeFailureParams,
        };

        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            establish_pending_setup(&mut task, 7).await;
            let tid = task
                .ue_manager
                .try_find_ue_mut(7)
                .expect("context")
                .transactions
                .allocate_cycling(RrcProcedure::SecurityMode);

            let bytes = encode_security_mode_failure(&SecurityModeFailureParams {
                rrc_transaction_id: tid,
            })
            .expect("encode SecurityModeFailure");
            assert!(
                task.try_dispatch_typed_ul_dcch(7, &bytes).await,
                "the failure must be recognised, not fall through as an unhandled type"
            );
            assert_eq!(
                task.ue_manager
                    .try_find_ue(7)
                    .and_then(|ctx| ctx.transactions.outstanding(RrcProcedure::SecurityMode)),
                None,
                "and the refused transaction must be cleared"
            );
            assert!(
                ngap_rx.try_recv().is_err(),
                "a SecurityModeFailure is RRC-local and must not reach NGAP"
            );
        });
    }

    /// The gNB allocates a NON-ZERO tid for the second procedure of a UE, the UE
    /// echoes it, and the gNB accepts it. While the C5 gate was off every gNB->UE
    /// tid was pinned to 0, so this cycle could not be exercised at all.
    #[test]
    fn a_non_zero_transaction_identifier_round_trips_and_is_accepted() {
        use nextgsim_rrc::procedures::ue_capability::build_minimal_nr_capability_container;
        use nextgsim_rrc::procedures::ue_capability::{
            encode_ue_capability_information, UeCapabilityInformationParams,
            UeCapabilityRatContainer,
        };

        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            establish_pending_setup(&mut task, 7).await;
            // The RRCSetup consumed tid 0 for the Setup procedure; the capability
            // enquiry is this UE's SECOND allocation.
            task.send_ue_capability_enquiry(7).await;
            let enquiry = {
                let mut last = None;
                while let Some(pdu) = try_take_downlink_rrc(&mut rls_rx, 7) {
                    last = Some(pdu);
                }
                last.expect("the gNB must send a UECapabilityEnquiry")
            };
            let allocated = task
                .ue_manager
                .try_find_ue(7)
                .and_then(|ctx| ctx.transactions.outstanding(RrcProcedure::UeCapability))
                .expect("the enquiry must record an outstanding transaction");
            assert_ne!(
                allocated, 0,
                "the second procedure for this UE must NOT be tid 0 -- if it is, the \
                 allocator is still pinned and this test proves nothing"
            );
            // The enquiry on the wire carries that tid, in bits 5-6 of its leading
            // byte -- not in a separate envelope octet.
            assert_eq!(
                enquiry.1.data()[0],
                (6 << 3) | (allocated << 1),
                "UECapabilityEnquiry is DL-DCCH c1 index 6: leading byte is \
                 (index << 3) | (tid << 1)"
            );

            let container = build_minimal_nr_capability_container(78).expect("container");
            let answer = |tid: u8| {
                encode_ue_capability_information(&UeCapabilityInformationParams {
                    rrc_transaction_id: tid,
                    containers: vec![UeCapabilityRatContainer {
                        rat_type: RatType::Nr,
                        container: container.clone(),
                    }],
                })
                .expect("encode UECapabilityInformation")
            };

            // NEGATIVE control first, so the positive one cannot pass on leftover
            // state: a wrong tid is discarded and stores nothing.
            let wrong = (allocated + 1) % 4;
            task.handle_uplink_rrc(
                7,
                RrcChannel::UlDcch,
                OctetString::from_slice(&answer(wrong)),
            )
            .await;
            assert!(
                task.ue_manager
                    .try_find_ue(7)
                    .and_then(|ctx| ctx.nr_capability.clone())
                    .is_none(),
                "an echo of tid {wrong} against outstanding {allocated} must be \
                 DISCARDED (TS 38.331 §5.6.1)"
            );

            task.handle_uplink_rrc(
                7,
                RrcChannel::UlDcch,
                OctetString::from_slice(&answer(allocated)),
            )
            .await;
            assert_eq!(
                task.ue_manager
                    .try_find_ue(7)
                    .and_then(|ctx| ctx.nr_capability.clone()),
                Some(container),
                "the correctly echoed tid must be accepted and the capability stored"
            );
        });
    }

    // ========================================================================
    // A lost radio link (#915)
    // ========================================================================

    impl RrcTask {
        /// Gives `ue_id` an RRC connection, configured and under way in every way
        /// this task keeps a record of per UE.
        pub(crate) fn seed_connected_ue(&mut self, ue_id: i32) {
            let ctx = self.ue_manager.create_ue(ue_id);
            ctx.on_setup_request();
            ctx.on_setup_sent();
            ctx.on_setup_complete();
            self.scell_configured_ues.insert(ue_id);
            self.cho_configured_ues.insert(ue_id);
            self.handle_forbidden_neighbours(ue_id, vec![1050]);
            assert!(self
                .handover_manager
                .initiate_handover(ue_id, 1, 2)
                .is_some());
        }

        /// How many entries each per-UE store holds (#915).
        pub(crate) fn per_ue_entries(&self) -> Vec<(&'static str, usize)> {
            vec![
                ("RRC contexts", self.ue_manager.count()),
                ("suspended contexts", self.ue_manager.suspended_count()),
                ("SCell UEs", self.scell_configured_ues.len()),
                ("CHO UEs", self.cho_configured_ues.len()),
                ("handover contexts", self.handover_manager.ue_count()),
                ("arrivals", self.pending_handover_arrivals.len()),
                ("arrival keys", self.pending_handover_security.len()),
                ("arrival DRBs", self.pending_handover_drbs.len()),
                ("bindings", self.pending_reestablishment_binds.len()),
                ("handback holds", self.handback_holds.len()),
                ("forbidden neighbours", self.forbidden_neighbours.len()),
                ("relays", self.relay_local_ue_ids.len()),
                ("RAN paging", self.ran_paging.len()),
            ]
        }
    }

    /// The UEs the NGAP task was asked to release for a lost radio link.
    fn asked_to_release(
        ngap_rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<NgapMessage>>,
    ) -> Vec<i32> {
        let mut asked = Vec::new();
        while let Ok(msg) = ngap_rx.try_recv() {
            if let TaskMessage::Message(NgapMessage::RadioLinkFailure { ue_id }) = msg {
                asked.push(ue_id);
            }
        }
        asked
    }

    const GUARD: Duration = Duration::from_secs(5);

    /// A connected UE that is lost goes to the NGAP task when the guard ends, not
    /// before, and once.
    #[test]
    fn a_lost_ue_is_released_when_the_guard_ends() {
        let (mut task, mut ngap_rx, _rls_rx) = rrc_task_with_connected_ue(test_config(), 1);
        let lost = std::time::Instant::now();
        run_async(async {
            task.handle_signal_lost(1, lost).await;
            task.expire_radio_link_guards(lost + GUARD - Duration::from_millis(1))
                .await;
            assert!(asked_to_release(&mut ngap_rx).is_empty(), "too early");
            task.expire_radio_link_guards(lost + GUARD).await;
            assert_eq!(asked_to_release(&mut ngap_rx), [1]);
            task.expire_radio_link_guards(lost + GUARD * 2).await;
            assert!(asked_to_release(&mut ngap_rx).is_empty(), "asked again");
        });
    }

    /// #921: a bearer that does not deliver any more gives the UE the same time, once. A
    /// UE in RRC_INACTIVE or without a connection keeps what it has.
    #[test]
    fn a_ue_that_acknowledges_nothing_is_released_when_the_guard_ends_921() {
        let (mut task, mut ngap_rx, mut rls_rx) = rrc_task_with_connected_ue(test_config(), 1);
        let first = std::time::Instant::now();
        run_async(async {
            task.handle_max_retransmissions(1, first).await;
            task.handle_max_retransmissions(1, first + GUARD / 2).await;
            task.expire_radio_link_guards(first + GUARD - Duration::from_millis(1))
                .await;
            assert!(asked_to_release(&mut ngap_rx).is_empty(), "too early");
            task.expire_radio_link_guards(first + GUARD).await;
            assert_eq!(asked_to_release(&mut ngap_rx), [1]);

            while rls_rx.try_recv().is_ok() {}
            task.handle_max_retransmissions(2, first).await;
            task.expire_radio_link_guards(first + GUARD).await;
            assert!(asked_to_release(&mut ngap_rx).is_empty());
            assert!(rls_rx.try_recv().is_err(), "nothing about UE 2");
        });
    }

    /// The cell tracks every UE in range. The loss of one that has no RRC
    /// connection here, or is in RRC_INACTIVE, releases nothing.
    #[test]
    fn the_loss_of_a_ue_without_a_connection_releases_nothing() {
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        secured_context(&mut task);
        let lost = std::time::Instant::now();
        run_async(async {
            give_srb2_and_a_drb(&mut task, 1);
            task.handle_suspend_ue(1, SuspendParams::default()).await;
            assert_eq!(task.ue_manager.suspended_count(), 1, "UE 1 is suspended");
            task.handle_signal_lost(1, lost).await;
            task.handle_signal_lost(2, lost).await;
            task.expire_radio_link_guards(lost + GUARD).await;
            assert!(asked_to_release(&mut ngap_rx).is_empty());
            assert_eq!(task.ue_manager.suspended_count(), 1, "it may still resume");
        });
    }

    /// A lost UE comes back by re-establishment, heard under a new RLS id. The guard
    /// does not end while its Complete is awaited, and the Complete cancels it.
    #[test]
    fn a_reestablishment_under_a_new_rls_id_cancels_the_guard() {
        use nextgsim_rrc::procedures::rrc_reestablishment::decode_rrc_reestablishment;
        let config = test_config();
        let nci = config.nci;
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            establish_with_security(&mut task, 1, [0xA1; 16], 6).await;
            while rls_rx.try_recv().is_ok() {}
            let lost = std::time::Instant::now();
            task.handle_signal_lost(1, lost).await;
            task.handle_uplink_rrc(
                5,
                RrcChannel::UlCcch,
                reestablishment_request_pdu(nci, &[0xA1; 16], false),
            )
            .await;
            let tid = loop {
                match rls_rx.try_recv().expect("an RRCReestablishment") {
                    TaskMessage::Message(RlsMessage::DownlinkRrc { data, .. }) => {
                        break decode_rrc_reestablishment(data.data())
                            .expect("decodes")
                            .rrc_transaction_id
                    }
                    _ => continue,
                }
            };
            task.expire_radio_link_guards(lost + GUARD).await;
            assert!(
                asked_to_release(&mut ngap_rx).is_empty(),
                "the UE is coming back"
            );
            task.handle_uplink_rrc(
                5,
                RrcChannel::UlDcch,
                OctetString::from_slice(&reestablishment_complete_pdu(tid)),
            )
            .await;
            task.expire_radio_link_guards(lost + GUARD * 2).await;
            assert!(asked_to_release(&mut ngap_rx).is_empty(), "it is back");
        });
    }

    /// The guard goes with the context, so a new UE under the same id has none.
    #[test]
    fn a_release_ends_the_guard() {
        let (mut task, mut ngap_rx, _rls_rx) = rrc_task_with_connected_ue(test_config(), 1);
        let lost = std::time::Instant::now();
        run_async(async {
            task.handle_signal_lost(1, lost).await;
            task.handle_an_release(1, None).await;
            task.seed_connected_ue(1);
            task.expire_radio_link_guards(lost + GUARD).await;
            assert!(asked_to_release(&mut ngap_rx).is_empty());
        });
    }

    /// The UEs RLS was told to await no longer.
    fn not_awaited(rls_rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<RlsMessage>>) -> Vec<i32> {
        std::iter::from_fn(|| rls_rx.try_recv().ok())
            .filter_map(|msg| match msg {
                TaskMessage::Message(RlsMessage::ForgetLostUe { ue_id }) => Some(ue_id),
                _ => None,
            })
            .collect()
    }

    /// RLS remembers the id of a lost UE as long as the guard runs, and no longer:
    /// not after its end, and never for a UE without a connection or one that is
    /// suspended.
    #[test]
    fn rls_awaits_a_lost_ue_only_while_the_guard_runs() {
        let (mut task, _ngap_rx, mut rls_rx) = rrc_task_with_connected_ue(test_config(), 2);
        secured_context(&mut task);
        let lost = std::time::Instant::now();
        run_async(async {
            task.handle_signal_lost(2, lost).await;
            assert!(not_awaited(&mut rls_rx).is_empty(), "the guard runs");
            task.expire_radio_link_guards(lost + GUARD).await;
            assert_eq!(not_awaited(&mut rls_rx), [2], "the guard ended");
            task.handle_signal_lost(3, lost).await;
            assert_eq!(not_awaited(&mut rls_rx), [3], "no connection");
            task.handle_signal_lost(1, lost).await;
            give_srb2_and_a_drb(&mut task, 1);
            task.handle_suspend_ue(1, SuspendParams::default()).await;
            assert_eq!(not_awaited(&mut rls_rx), [1], "suspended");
        });
    }

    /// The UE is back on its connection: the guard ends. Heard for a moment only, it
    /// gets no new time.
    #[tokio::test]
    async fn a_restored_link_cancels_the_guard_and_a_short_return_does_not() {
        for (restored, asked) in [(true, vec![]), (false, vec![1])] {
            let (mut task, mut ngap_rx, _rls_rx) = rrc_task_with_connected_ue(test_config(), 1);
            let lost = std::time::Instant::now();
            task.handle_signal_lost(1, lost).await;
            if restored {
                assert!(task.cancel_radio_link_guard(1, "test"));
            } else {
                task.handle_signal_lost(1, lost + GUARD / 2).await;
            }
            task.expire_radio_link_guards(lost + GUARD).await;
            assert_eq!(asked_to_release(&mut ngap_rx), asked);
        }
    }

    // ========================================================================
    // A new connection replaces the old one (#916, #931, #932, #933)
    // ========================================================================

    fn setup_request(random: u64) -> OctetString {
        use nextgsim_rrc::procedures::rrc_setup::{
            encode_rrc_setup_request, RrcSetupRequestParams,
        };
        let request = encode_rrc_setup_request(&RrcSetupRequestParams {
            ue_identity: UeIdentity::RandomValue(random),
            establishment_cause: AsnEstablishmentCause::MoSignalling,
        });
        OctetString::from_slice(&request.expect("encode RRCSetupRequest"))
    }

    /// What RLS was told, without the DRB releases.
    fn to_rls(rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>) -> Vec<String> {
        std::iter::from_fn(|| rls_rx.try_recv().ok())
            .filter_map(|msg| match msg {
                TaskMessage::Message(RlsMessage::DownlinkRrc {
                    ue_id, rrc_channel, ..
                }) => Some(format!("{rrc_channel:?} to {ue_id}")),
                TaskMessage::Message(RlsMessage::UeStartsAnew { ue_id, .. }) => {
                    Some(format!("{ue_id} anew"))
                }
                _ => None,
            })
            .collect()
    }

    /// A request on the id of a connected or a suspended UE ends that connection, and
    /// the UE is set up under the id it gets from RLS. A barred cell changes nothing.
    #[tokio::test]
    async fn a_setup_request_of_a_connected_ue_ends_its_old_connection() {
        for (suspended, barred) in [(false, false), (true, false), (false, true)] {
            let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
                GnbTaskBase::new(test_config(), 32);
            let mut task = RrcTask::new(task_base);
            secured_context(&mut task);
            if suspended {
                give_srb2_and_a_drb(&mut task, 1);
                task.handle_suspend_ue(1, SuspendParams::default()).await;
                assert_eq!(task.ue_manager.suspended_count(), 1);
            }
            if barred {
                task.handle_radio_power_off();
            }
            to_rls(&mut rls_rx);
            let request = setup_request(0x916);
            task.handle_uplink_rrc(1, RrcChannel::UlCcch, request.clone())
                .await;
            if barred {
                assert!(to_rls(&mut rls_rx).is_empty());
                assert!(asked_to_release(&mut ngap_rx).is_empty());
                assert_eq!(task.ue_manager.count(), 1);
                continue;
            }
            assert_eq!(to_rls(&mut rls_rx), ["1 anew"]);
            assert_eq!(asked_to_release(&mut ngap_rx), [1]);
            assert!(
                task.per_ue_entries().iter().all(|(_, n)| *n == 0),
                "{:?}",
                task.per_ue_entries()
            );
            // As RLS delivers it again.
            task.handle_uplink_rrc(2, RrcChannel::UlCcch, request).await;
            assert_eq!(to_rls(&mut rls_rx), ["DlCcch to 2"]);
            assert!(asked_to_release(&mut ngap_rx).is_empty());
        }
    }

    /// #943: the channel of the setup request says whether the UE is a RedCap UE, also when
    /// RLS delivers the request again under a new id. NGAP gets it with the first NAS message.
    #[tokio::test]
    async fn a_redcap_ue_is_known_from_its_setup_request() {
        use nextgsim_rrc::procedures::rrc_setup::{
            encode_rrc_setup_complete, RrcSetupCompleteParams,
        };
        for channel in [RrcChannel::UlCcch, RrcChannel::UlCcchRedCap] {
            let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
                GnbTaskBase::new(test_config(), 32);
            let mut task = RrcTask::new(task_base);
            secured_context(&mut task);
            to_rls(&mut rls_rx);
            let request = setup_request(0x943);
            task.handle_uplink_rrc(1, channel, request.clone()).await;
            let again = std::iter::from_fn(|| rls_rx.try_recv().ok()).find_map(|msg| match msg {
                TaskMessage::Message(RlsMessage::UeStartsAnew { rrc_channel, .. }) => {
                    Some(rrc_channel)
                }
                _ => None,
            });
            assert_eq!(again, Some(channel));

            task.handle_uplink_rrc(2, channel, request).await;
            let complete = encode_rrc_setup_complete(&RrcSetupCompleteParams {
                registered_amf: None,
                rrc_transaction_id: 0,
                selected_plmn_identity: 1,
                guami_type: None,
                s_nssai_list: None,
                dedicated_nas_message: vec![0x7E, 0x00, 0x41],
                ng_5g_s_tmsi_value: None,
            })
            .expect("encode RRCSetupComplete");
            task.handle_uplink_rrc(2, RrcChannel::UlDcch, OctetString::from_slice(&complete))
                .await;
            let told = std::iter::from_fn(|| ngap_rx.try_recv().ok()).find_map(|msg| match msg {
                TaskMessage::Message(NgapMessage::InitialNasDelivery { redcap, .. }) => {
                    Some(redcap)
                }
                _ => None,
            });
            assert_eq!(told, Some(channel == RrcChannel::UlCcchRedCap));
        }
    }

    /// The gNB warns when the capabilities say something else than the setup.
    #[test]
    fn a_capability_that_disagrees_with_the_setup_gives_a_warning() {
        assert_eq!(redcap_mismatch(1, true, true), None);
        assert_eq!(redcap_mismatch(1, false, false), None);
        let lacking = redcap_mismatch(1, true, false).expect("warning");
        assert!(lacking.contains("does not declare"), "{lacking}");
        let extra = redcap_mismatch(1, false, true).expect("warning");
        assert!(extra.contains("as a normal UE"), "{extra}");
    }

    /// The RRCSetup was lost. A UE without an N2 connection keeps its id and gets the
    /// RRCSetup again, for the same identity and for a new random one.
    #[tokio::test]
    async fn a_repeated_setup_request_gets_the_rrc_setup_again() {
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        task.handle_radio_power_on();
        for random in [1, 1, 2] {
            task.handle_uplink_rrc(1, RrcChannel::UlCcch, setup_request(random))
                .await;
            assert_eq!(to_rls(&mut rls_rx), ["DlCcch to 1"]);
            let ctx = task.ue_manager.try_find_ue(1).expect("a context");
            assert_eq!(ctx.initial_id, Some(random as i64));
        }
        assert!(ngap_rx.try_recv().is_err(), "NGAP does not know this UE");
    }

    /// No answer to the RRCSetup or RRCResume: the context ends with the guard, and NGAP
    /// is asked for the release of the UE that it knows.
    #[tokio::test]
    async fn a_setup_without_its_complete_ends() {
        for resumed in [false, true] {
            let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
                GnbTaskBase::new(test_config(), 32);
            let mut task = RrcTask::new(task_base);
            if resumed {
                secured_context(&mut task);
                let ctx = task.ue_manager.try_find_ue_mut(1).unwrap();
                ctx.on_setup_sent();
            } else {
                task.handle_radio_power_on();
                task.handle_uplink_rrc(1, RrcChannel::UlCcch, setup_request(1))
                    .await;
            }
            let sent = task.ue_manager.try_find_ue(1).unwrap().setup_sent_at;
            let sent = sent.expect("it waits");
            task.expire_setups(sent + SETUP_COMPLETE_GUARD - Duration::from_millis(1))
                .await;
            assert_eq!(task.ue_manager.count(), 1, "too early");
            task.expire_setups(sent + SETUP_COMPLETE_GUARD).await;
            assert_eq!(task.ue_manager.count(), 0);
            let expected: &[i32] = if resumed { &[1] } else { &[] };
            assert_eq!(asked_to_release(&mut ngap_rx), expected);
        }
    }

    /// A connected UE has no such guard.
    #[tokio::test]
    async fn a_completed_setup_does_not_expire() {
        let (mut task, mut ngap_rx, _rls_rx) = rrc_task_with_connected_ue(test_config(), 1);
        task.expire_setups(std::time::Instant::now() + SETUP_COMPLETE_GUARD * 10)
            .await;
        assert_eq!(task.ue_manager.count(), 1);
        assert!(ngap_rx.try_recv().is_err());
    }

    /// #931: a UE that cannot be suspended stays connected, and the AMF is asked for its
    /// release. A UE without a connection is left alone.
    #[tokio::test]
    async fn a_refused_suspend_asks_the_amf_for_the_release() {
        let (mut task, mut ngap_rx, mut rls_rx) = rrc_task_with_connected_ue(test_config(), 1);
        task.handle_suspend_ue(1, SuspendParams::default()).await;
        assert!(matches!(
            ngap_rx.try_recv(),
            Ok(TaskMessage::Message(NgapMessage::UeContextReleaseRequest {
                ue_id: 1,
                cause: UeReleaseRequestCause::RanOriginated,
            }))
        ));
        assert!(to_rls(&mut rls_rx).is_empty(), "no RRCRelease yet");
        assert_eq!(task.ue_manager.count(), 1);

        task.handle_suspend_ue(2, SuspendParams::default()).await;
        assert!(ngap_rx.try_recv().is_err());
        task.handle_an_release(1, None).await;
        assert_eq!(to_rls(&mut rls_rx), ["DlDcch to 1"], "on the AMF's command");
    }

    /// #932: the RRCReconfigurationComplete ends an intra-gNB handover, so a second one
    /// is possible.
    #[tokio::test]
    async fn two_intra_gnb_handovers_in_a_row() {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            decode_handover_command, encode_rrc_reconfiguration_complete,
            RrcReconfigurationCompleteParams,
        };
        let mut config = test_config();
        config.scell_phys_cell_id = Some(42);
        let (mut task, _ngap_rx, mut rls_rx) = rrc_task_with_connected_ue(config, 1);
        for _ in 0..2 {
            assert!(!task.handover_manager.is_in_progress(1));
            task.execute_handover(1, 42, HandoverTrigger::default())
                .await;
            assert!(task.handover_manager.is_in_progress(1));
            let (_, command) = try_take_downlink_rrc(&mut rls_rx, 1).expect("a command");
            let tid = decode_handover_command(command.data())
                .expect("a handover command")
                .rrc_transaction_id;
            let complete = encode_rrc_reconfiguration_complete(&RrcReconfigurationCompleteParams {
                rrc_transaction_id: tid,
            })
            .expect("a Complete");
            task.handle_uplink_rrc(1, RrcChannel::UlDcch, OctetString::from_slice(&complete))
                .await;
        }
        assert!(!task.handover_manager.is_in_progress(1));
    }

    /// #933: after a suspend the UE is configured again. The RRCResume has released what
    /// it had.
    #[tokio::test]
    async fn a_suspend_forgets_the_mobility_configuration() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        task.seed_connected_ue(1);
        secured_context(&mut task);
        give_srb2_and_a_drb(&mut task, 1);
        task.handle_suspend_ue(1, SuspendParams::default()).await;
        let left: Vec<_> = task
            .per_ue_entries()
            .into_iter()
            .filter(|(_, n)| *n > 0)
            .collect();
        // The connection to the AMF stays, and with it what the UE may not do (#1022)
        assert_eq!(
            left,
            [("suspended contexts", 1), ("forbidden neighbours", 1)]
        );
    }
    // ========================================================================
    // RRC_INACTIVE: a refused resume, another RLS id, the end (#927 to #930, #948)
    // ========================================================================

    /// An RRCResumeRequest1 of the UE of [`secured_context`]. `right`: with its resumeMAC-I.
    fn resume_request(task: &RrcTask, i_rnti: u64, right: bool) -> OctetString {
        use nextgsim_rrc::procedures::rrc_reestablishment::SIMULATED_C_RNTI;
        use nextgsim_rrc::procedures::rrc_resume::{
            compute_resume_mac_i, encode_rrc_resume_request1, ResumeCauseValue,
            RrcResumeRequest1Params,
        };
        let cell = task.cell_identity();
        let pci = phys_cell_id_from_nci(cell);
        let mac = compute_resume_mac_i(&[0xA1; 16], 2, SIMULATED_C_RNTI, pci, cell).unwrap();
        let request = encode_rrc_resume_request1(&RrcResumeRequest1Params {
            resume_identity: i_rnti,
            resume_mac_i: if right { mac } else { !mac },
            resume_cause: ResumeCauseValue::MoData,
        });
        OctetString::from_slice(&request.expect("encode RRCResumeRequest1"))
    }

    /// A task with UE 1 in RRC_INACTIVE, its I-RNTI, and what goes to NGAP and RLS.
    async fn task_with_suspended_ue(
        params: SuspendParams,
    ) -> (
        RrcTask,
        u64,
        mpsc::Receiver<TaskMessage<NgapMessage>>,
        mpsc::Receiver<TaskMessage<RlsMessage>>,
    ) {
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        secured_context(&mut task);
        give_srb2_and_a_drb(&mut task, 1);
        task.handle_suspend_ue(1, params).await;
        let i_rnti = task.ue_manager.suspended_i_rntis()[0];
        while ngap_rx.try_recv().is_ok() {}
        while rls_rx.try_recv().is_ok() {}
        (task, i_rnti, ngap_rx, rls_rx)
    }

    /// #927, TS 38.331 §5.3.3.1: a UE whose context is not found or not verified gets an
    /// RRCSetup, and the stored context stays. On the id of the suspended UE, the sender
    /// first gets another id.
    #[tokio::test]
    async fn a_refused_resume_gets_an_rrc_setup() {
        for (known, from) in [(false, 2), (true, 2), (true, 1)] {
            let (mut task, i_rnti, mut ngap_rx, mut rls_rx) =
                task_with_suspended_ue(SuspendParams::default()).await;
            let request = resume_request(&task, i_rnti + u64::from(!known), false);
            task.handle_uplink_rrc(from, RrcChannel::UlCcch1RedCap, request.clone())
                .await;
            if from == 1 {
                assert_eq!(to_rls(&mut rls_rx), ["1 anew"]);
                task.handle_uplink_rrc(2, RrcChannel::UlCcchRedCap, request)
                    .await;
            }
            assert_eq!(to_rls(&mut rls_rx), ["DlCcch to 2"]);
            let ctx = task.ue_manager.try_find_ue(2).expect("a new context");
            assert_eq!(ctx.redcap_indicated, Some(true));
            assert_eq!(ctx.establishment_cause, 4, "mo-Data");
            assert!(asked_to_release(&mut ngap_rx).is_empty());

            let request = resume_request(&task, i_rnti, true);
            task.handle_uplink_rrc(1, RrcChannel::UlCcch1, request)
                .await;
            assert_eq!(to_rls(&mut rls_rx), ["DlDcch to 1"], "UE 1 still resumes");
        }
    }

    /// #939: neither the resumeMAC-I that came nor the right one is in the log.
    #[tokio::test]
    async fn the_log_of_a_refused_resume_has_no_resume_mac_i() {
        let (mut task, i_rnti, _ngap_rx, _rls_rx) =
            task_with_suspended_ue(SuspendParams::default()).await;
        let request = resume_request(&task, i_rnti, false);
        let sent = decode_rrc_resume_request1(request.data())
            .unwrap()
            .resume_mac_i;
        let presented = ResumeRequestPresented {
            identity: SuspendedIdentity::Full(i_rnti),
            resume_mac_i: sent,
            cause: 4,
            resuming_cell_identity: task.cell_identity(),
        };
        let rejection = task
            .connection_manager
            .process_rrc_resume_request(&mut task.ue_manager, presented, None)
            .unwrap_err();
        let text = refused_resume(2, &presented, rejection);
        assert_eq!(
            text,
            format!(
                "RRC Resume of UE[2] with I-RNTI {i_rnti:#x} refused: \
                 resumeMAC-I verification failed"
            )
        );
        for mac in [sent, !sent] {
            assert!(!text.contains(&format!("{mac:04x}")) && !text.contains(&mac.to_string()));
        }
    }

    /// A UE that says on its own link that it has another I-RNTI has lost the old context.
    #[tokio::test]
    async fn an_unknown_i_rnti_on_the_id_of_a_suspended_ue_ends_its_old_connection() {
        let (mut task, i_rnti, mut ngap_rx, mut rls_rx) =
            task_with_suspended_ue(SuspendParams::default()).await;
        let request = resume_request(&task, i_rnti + 1, true);
        task.handle_uplink_rrc(1, RrcChannel::UlCcch1, request)
            .await;
        assert_eq!(to_rls(&mut rls_rx), ["1 anew"]);
        assert_eq!(asked_to_release(&mut ngap_rx), [1]);
        assert_eq!(task.ue_manager.suspended_count(), 0);
    }

    /// A cell that is off the air answers nothing (#336).
    #[tokio::test]
    async fn a_barred_cell_does_not_answer_a_resume() {
        let (mut task, i_rnti, mut ngap_rx, mut rls_rx) =
            task_with_suspended_ue(SuspendParams::default()).await;
        task.handle_radio_power_off();
        let request = resume_request(&task, i_rnti, true);
        task.handle_uplink_rrc(1, RrcChannel::UlCcch1, request)
            .await;
        assert!(rls_rx.try_recv().is_err());
        assert!(ngap_rx.try_recv().is_err());
        assert_eq!(task.ue_manager.suspended_count(), 1);
    }

    /// #928: RLS hears the UE under a new id. It is bound to the old one before the RRCResume
    /// goes out, and NGAP gets everything for the UE that it knows.
    #[tokio::test]
    async fn a_resume_under_a_new_rls_id_goes_on_with_the_old_one() {
        use nextgsim_rrc::procedures::rrc_resume::{
            encode_rrc_resume_complete, RrcResumeCompleteParams,
        };
        let (mut task, i_rnti, mut ngap_rx, mut rls_rx) =
            task_with_suspended_ue(SuspendParams::default()).await;
        let request = resume_request(&task, i_rnti, true);
        task.handle_uplink_rrc(5, RrcChannel::UlCcch1, request)
            .await;
        let order: Vec<String> = std::iter::from_fn(|| rls_rx.try_recv().ok())
            .filter_map(|msg| match msg {
                TaskMessage::Message(RlsMessage::RebindUe { from, to }) => {
                    Some(format!("{from} is {to}"))
                }
                TaskMessage::Message(RlsMessage::DownlinkRrc { ue_id, .. }) => {
                    Some(format!("RRC to {ue_id}"))
                }
                _ => None,
            })
            .collect();
        assert_eq!(order, ["5 is 1", "RRC to 1"]);
        assert!(task.ue_manager.try_find_ue(5).is_none());

        let complete = encode_rrc_resume_complete(&RrcResumeCompleteParams {
            rrc_transaction_id: 0,
            dedicated_nas_message: Some(vec![0x7E, 0x00, 0x4C]),
            selected_plmn_identity: None,
        })
        .expect("encode RRCResumeComplete");
        let keys = task.ue_manager.try_find_ue(1).unwrap().srb_security();
        let complete = if task.task_base.config.as_security_enabled {
            keys.unwrap()
                .protect(0, SRB1_PDCP_BEARER, PDCP_DIRECTION_UPLINK, &complete)
        } else {
            complete
        };
        // RLS still has the id before for it (#1121).
        task.handle_uplink_rrc(5, RrcChannel::UlDcch, OctetString::from_slice(&complete))
            .await;
        let mut told = Vec::new();
        while let Ok(TaskMessage::Message(msg)) = ngap_rx.try_recv() {
            match msg {
                NgapMessage::AsKeyRefreshed { ue_id, .. } => told.push(("keys", ue_id)),
                NgapMessage::UeInactivity { ue_id, inactive } => {
                    assert!(!inactive);
                    told.push(("active", ue_id));
                }
                NgapMessage::UplinkNasDelivery { ue_id, .. } => told.push(("NAS", ue_id)),
                _ => {}
            }
        }
        assert_eq!(told, [("keys", 1), ("active", 1), ("NAS", 1)]);
    }

    /// #930: a release ends the suspended context, and a resume with it gets an RRCSetup.
    #[tokio::test]
    async fn a_release_ends_the_suspended_context() {
        let (mut task, i_rnti, _ngap_rx, mut rls_rx) =
            task_with_suspended_ue(SuspendParams::default()).await;
        task.handle_an_release(2, None).await;
        assert_eq!(task.ue_manager.suspended_count(), 1, "another UE");
        task.handle_an_release(1, None).await;
        assert_eq!(task.ue_manager.suspended_count(), 0);
        assert!(
            to_rls(&mut rls_rx).is_empty(),
            "no RRCRelease without paging"
        );
        let request = resume_request(&task, i_rnti, true);
        task.handle_uplink_rrc(1, RrcChannel::UlCcch1, request)
            .await;
        assert_eq!(to_rls(&mut rls_rx), ["DlCcch to 1"]);
    }

    /// #930, #948, TS 23.501 §5.3.3.2.5: a UE that misses its periodic RNA update is released,
    /// once. Without t380 the longest t380 counts.
    #[tokio::test]
    async fn a_ue_that_misses_its_rna_update_is_released() {
        for (t380_minutes, guard) in [(Some(5), 5 * 60 + 60), (None, 720 * 60 + 60)] {
            let (mut task, _, mut ngap_rx, _rls_rx) = task_with_suspended_ue(SuspendParams {
                t380_minutes,
                ..SuspendParams::default()
            })
            .await;
            let now = std::time::Instant::now();
            let guard = Duration::from_secs(guard);
            task.expire_suspended(now + guard - Duration::from_secs(30))
                .await;
            assert_eq!(task.ue_manager.suspended_count(), 1, "too early");
            assert!(asked_to_release(&mut ngap_rx).is_empty());
            task.expire_suspended(now + guard).await;
            assert_eq!(task.ue_manager.suspended_count(), 0);
            assert_eq!(asked_to_release(&mut ngap_rx), [1]);
            task.expire_suspended(now + guard * 2).await;
            assert!(asked_to_release(&mut ngap_rx).is_empty(), "asked again");
        }
    }

    /// A UE that has resumed has no such guard.
    #[tokio::test]
    async fn a_resume_ends_the_guard_of_the_rna_update() {
        let (mut task, i_rnti, mut ngap_rx, _rls_rx) =
            task_with_suspended_ue(SuspendParams::default()).await;
        let request = resume_request(&task, i_rnti, true);
        task.handle_uplink_rrc(1, RrcChannel::UlCcch1, request)
            .await;
        task.expire_suspended(std::time::Instant::now() + Duration::from_secs(86_400))
            .await;
        assert!(asked_to_release(&mut ngap_rx).is_empty());
        assert_eq!(task.ue_manager.count(), 1);
    }

    /// TS 38.331 §6.2.2: `ResumeCause` is `EstablishmentCause` with rna-Update in between.
    #[test]
    fn the_cause_of_a_resume_becomes_an_establishment_cause() {
        let causes: Vec<i64> = (0..=11).map(establishment_cause_of_resume).collect();
        let none = CAUSE_NOT_AVAILABLE;
        assert_eq!(causes, [0, 1, 2, 3, 4, 5, 6, 7, none, 8, 9, none]);
    }

    /// Each page on PCCH by its I-RNTI, and each other RRC message by channel and UE.
    fn paged_and_sent(rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>) -> Vec<String> {
        use nextgsim_rrc::procedures::paging::decode_paging;
        std::iter::from_fn(|| rls_rx.try_recv().ok())
            .filter_map(|msg| match msg {
                TaskMessage::Message(RlsMessage::BroadcastRrc {
                    rrc_channel: RrcChannel::Pcch,
                    data,
                    ..
                }) => match decode_paging(data.data()).expect("a Paging message")[..] {
                    [ref record] => match record.ue_identity {
                        PagedUeIdentity::FullIRnti([a, b, c, d, e]) => {
                            let i_rnti = u64::from_be_bytes([0, 0, 0, a, b, c, d, e]);
                            Some(format!("page {i_rnti}"))
                        }
                        ref other => panic!("{other:?}"),
                    },
                    ref other => panic!("{other:?}"),
                },
                TaskMessage::Message(RlsMessage::DownlinkRrc {
                    ue_id, rrc_channel, ..
                }) => Some(format!("{rrc_channel:?} to {ue_id}")),
                _ => None,
            })
            .collect()
    }

    /// What NGAP was told of undelivered NAS PDUs and releases, in order.
    fn reported(ngap_rx: &mut mpsc::Receiver<TaskMessage<NgapMessage>>) -> Vec<String> {
        std::iter::from_fn(|| ngap_rx.try_recv().ok())
            .filter_map(|msg| match msg {
                TaskMessage::Message(NgapMessage::NasNotDelivered { ue_id, pdu, cause }) => {
                    Some(format!("NAS {:?} of {ue_id}: {cause:?}", pdu.data()))
                }
                TaskMessage::Message(NgapMessage::UeContextReleaseRequest { ue_id, cause }) => {
                    Some(format!("release {ue_id}: {cause:?}"))
                }
                TaskMessage::Message(NgapMessage::RadioLinkFailure { ue_id }) => {
                    Some(format!("{ue_id} is lost"))
                }
                _ => None,
            })
            .collect()
    }

    fn downlink_nas(ue_id: i32, octet: u8) -> RrcMessage {
        RrcMessage::NasDelivery {
            ue_id,
            pdu: OctetString::from_slice(&[octet]),
        }
    }

    fn after_the_paging() -> std::time::Instant {
        std::time::Instant::now() + Duration::from_secs(60)
    }

    /// #929, TS 38.300 §9.2.2.1: signalling for a UE in RRC_INACTIVE pages it by its I-RNTI,
    /// and reaches it after the resume, in order.
    #[tokio::test]
    async fn signalling_for_a_suspended_ue_pages_it_and_waits() {
        use nextgsim_rrc::procedures::rrc_resume::{
            encode_rrc_resume_complete, RrcResumeCompleteParams,
        };
        let (mut task, i_rnti, mut ngap_rx, mut rls_rx) =
            task_with_suspended_ue(SuspendParams::default()).await;
        task.handle_ue_signalling(downlink_nas(1, 1)).await;
        task.handle_ue_signalling(RrcMessage::UeCapabilityEnquiry { ue_id: 1 })
            .await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        let pages = paged_and_sent(&mut rls_rx);
        assert!(!pages.is_empty());
        assert!(
            pages.iter().all(|page| *page == format!("page {i_rnti}")),
            "{pages:?}"
        );

        let request = resume_request(&task, i_rnti, true);
        task.handle_uplink_rrc(1, RrcChannel::UlCcch1, request)
            .await;
        task.handle_ue_signalling(downlink_nas(1, 2)).await;
        // Longer than the time between two pages
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(
            paged_and_sent(&mut rls_rx).last().map(String::as_str),
            Some("DlDcch to 1"),
            "only the RRCResume, and no page after it"
        );
        task.expire_ran_paging(after_the_paging()).await;

        let complete = encode_rrc_resume_complete(&RrcResumeCompleteParams {
            rrc_transaction_id: 0,
            dedicated_nas_message: None,
            selected_plmn_identity: None,
        })
        .expect("encode RRCResumeComplete");
        let ctx = task.ue_manager.try_find_ue(1).unwrap();
        let complete = if task.task_base.config.as_security_enabled {
            ctx.srb_security().unwrap().protect(
                0,
                SRB1_PDCP_BEARER,
                PDCP_DIRECTION_UPLINK,
                &complete,
            )
        } else {
            complete
        };
        task.handle_uplink_rrc(1, RrcChannel::UlDcch, OctetString::from_slice(&complete))
            .await;
        assert_eq!(
            paged_and_sent(&mut rls_rx),
            ["DlDcchSrb2 to 1", "DlDcch to 1", "DlDcchSrb2 to 1"],
            "NAS is on SRB2, which came back with the DRB (#937)"
        );
        assert!(reported(&mut ngap_rx).is_empty());
        assert_eq!(task.ran_paging.len(), 0);

        task.handle_ue_signalling(downlink_nas(1, 3)).await;
        assert_eq!(paged_and_sent(&mut rls_rx), ["DlDcchSrb2 to 1"]);
    }

    /// #929, TS 23.501 §5.3.3.2.5: a UE that does not answer the RAN paging is released, and
    /// the AMF gets each NAS PDU back, also one that comes later. The UE is not paged again.
    #[tokio::test]
    async fn an_unanswered_ran_paging_is_reported() {
        let reconfiguration = encode_rrc_reconfiguration(&RrcReconfigurationParams {
            rrc_transaction_id: 0,
            radio_bearer_config: None,
            secondary_cell_group: None,
            master_cell_group: None,
            full_config: false,
            master_key_update: None,
            meas_config: None,
            ntn_config: None,
            sl_config: None,
            sl_l2_relay_ue_config: None,
            sl_l2_remote_ue_config: None,
            dedicated_nas_message_list: vec![vec![2], vec![3]],
        })
        .expect("encode RRCReconfiguration");
        let (mut task, _, mut ngap_rx, mut rls_rx) =
            task_with_suspended_ue(SuspendParams::default()).await;
        task.handle_ue_signalling(downlink_nas(1, 1)).await;
        task.handle_ue_signalling(RrcMessage::RrcReconfiguration {
            ue_id: 1,
            pdu: OctetString::from_slice(&reconfiguration),
        })
        .await;
        task.expire_ran_paging(std::time::Instant::now()).await;
        assert!(reported(&mut ngap_rx).is_empty(), "the UE still has time");

        task.expire_ran_paging(after_the_paging()).await;
        assert_eq!(
            reported(&mut ngap_rx),
            [
                "NAS [1] of 1: RanPagingFailure",
                "NAS [2] of 1: RanPagingFailure",
                "NAS [3] of 1: RanPagingFailure",
                "release 1: RanPagingFailure",
            ]
        );
        paged_and_sent(&mut rls_rx);
        task.handle_ue_signalling(downlink_nas(1, 4)).await;
        task.page_in_ran(1);
        task.expire_ran_paging(after_the_paging()).await;
        assert_eq!(reported(&mut ngap_rx), ["NAS [4] of 1: RanPagingFailure"]);
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(paged_and_sent(&mut rls_rx).is_empty());

        task.handle_an_release(1, None).await;
        assert_eq!(task.ran_paging.len(), 0);
    }

    /// #929: user data that waits in RLS pages the UE too; without an answer the UE is
    /// released. A UE that is not suspended is not paged.
    #[tokio::test]
    async fn waiting_user_data_pages_a_suspended_ue() {
        let (mut task, i_rnti, mut ngap_rx, mut rls_rx) =
            task_with_suspended_ue(SuspendParams::default()).await;
        task.page_in_ran(2);
        assert_eq!(task.ran_paging.len(), 0);
        task.page_in_ran(1);
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(paged_and_sent(&mut rls_rx)[0], format!("page {i_rnti}"));
        task.expire_ran_paging(after_the_paging()).await;
        assert_eq!(reported(&mut ngap_rx), ["release 1: RanPagingFailure"]);
    }

    /// #929: no more than a limit waits, a release by the AMF drops what waits, and a UE
    /// that is lost gives it back to the AMF.
    #[tokio::test]
    async fn the_end_of_the_connection_ends_the_wait() {
        let (mut task, _, mut ngap_rx, _rls_rx) =
            task_with_suspended_ue(SuspendParams::default()).await;
        for _ in 0..=super::super::ran_paging::HELD_LIMIT {
            task.handle_ue_signalling(downlink_nas(1, 1)).await;
        }
        assert_eq!(reported(&mut ngap_rx), ["NAS [1] of 1: RanPagingFailure"]);
        task.handle_an_release(1, None).await;
        assert!(reported(&mut ngap_rx).is_empty());
        assert_eq!(task.ran_paging.len(), 0);

        let (mut task, _, mut ngap_rx, _rls_rx) =
            task_with_suspended_ue(SuspendParams::default()).await;
        task.handle_ue_signalling(downlink_nas(1, 1)).await;
        task.end_lost_connection(1).await;
        assert_eq!(
            reported(&mut ngap_rx),
            ["NAS [1] of 1: RadioLinkFailure", "1 is lost"]
        );
        assert_eq!(task.ran_paging.len(), 0);
    }

    /// #929: RLS holds user data back from the RRCRelease on.
    #[tokio::test]
    async fn rls_hears_of_the_suspend_after_the_rrc_release() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        secured_context(&mut task);
        give_srb2_and_a_drb(&mut task, 1);
        task.handle_suspend_ue(1, SuspendParams::default()).await;
        let told: Vec<_> = std::iter::from_fn(|| rls_rx.try_recv().ok()).collect();
        assert!(matches!(
            told[..],
            [
                ..,
                TaskMessage::Message(RlsMessage::DownlinkRrc { ue_id: 1, .. }),
                TaskMessage::Message(RlsMessage::UeInactivity {
                    ue_id: 1,
                    inactive: true
                }),
            ]
        ));
    }

    /// #901: RLS hears that the UE leaves after the handover command, and what it says of
    /// the DRBs goes on to NGAP.
    #[tokio::test]
    async fn rls_hears_of_a_leaving_ue_after_the_handover_command_901() {
        use nextgsim_ngap::procedures::ran_status_transfer::{DrbStatus, PdcpCount};
        let (task_base, _app_rx, mut ngap_rx, rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 32);
        let to_rrc = task_base.rrc_tx.clone();
        let mut task = RrcTask::new(task_base);
        secured_context(&mut task);
        task.handle_send_handover_command(1, OctetString::from_slice(&[0]))
            .await;
        let told: Vec<_> = std::iter::from_fn(|| rls_rx.try_recv().ok()).collect();
        assert!(matches!(
            told[..],
            [
                ..,
                TaskMessage::Message(RlsMessage::DownlinkRrc { ue_id: 1, .. }),
                TaskMessage::Message(RlsMessage::FreezeDrbs { ue_id: 1 }),
            ]
        ));

        let status = DrbStatus {
            drb_id: 1,
            uplink: PdcpCount::Sn12(2),
            downlink: PdcpCount::Sn12(3),
        };
        let frozen = RrcMessage::DrbsFrozen {
            ue_id: 1,
            drbs: vec![status],
        };
        to_rrc.send(frozen).await.unwrap();
        to_rrc.shutdown().await.unwrap();
        task.run(rrc_rx).await;
        let passed_on = std::iter::from_fn(|| ngap_rx.try_recv().ok()).any(|m| {
            matches!(m, TaskMessage::Message(NgapMessage::DrbsFrozen { ue_id: 1, drbs })
                if drbs == [status])
        });
        assert!(passed_on);
    }
}
