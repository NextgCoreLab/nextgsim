//! RRC Task Implementation for UE
//!
//! This module implements the RRC (Radio Resource Control) task for the UE,
//! handling cell selection, RRC connection management, and handover.
//!
//! # Reference
//! - 3GPP TS 38.331: NR; RRC protocol specification
//! - 3GPP TS 38.304: UE procedures in Idle mode and RRC Inactive state
//! - UERANSIM: src/ue/rrc/task.cpp

use std::time::{Duration, Instant};

use tokio::sync::mpsc;
use tokio::time::interval;
use tracing::{debug, error, info, trace, warn};

use crate::rrc::broadcast_log::BroadcastLog;

/// Logs a broadcast line at `$level` when `$changed` (the cell's content is new
/// or changed), and at TRACE when it repeats (#602).
///
/// The line is formatted once. In test builds, a line logged at `$level`
/// (first seen or changed) is also kept in `$task.si_change_lines`, so tests
/// assert on what was logged without capturing tracing output (#787).
macro_rules! log_broadcast {
    ($task:expr, $changed:expr, $level:ident, $($arg:tt)+) => {{
        let line = format!($($arg)+);
        if $changed {
            #[cfg(test)]
            $task.si_change_lines.push(line.clone());
            $level!("{line}");
        } else {
            trace!("{line}");
        }
    }};
}

/// The level of a downlink RRC PDU's `Downlink RRC: ...` line (#602): the
/// broadcast channels carry a PDU every 80-160 ms, TRACE; the others carry
/// procedure messages, DEBUG.
fn downlink_rrc_level(channel: RrcChannel) -> tracing::Level {
    if matches!(channel, RrcChannel::BcchBch | RrcChannel::BcchDlSch) {
        tracing::Level::TRACE
    } else {
        tracing::Level::DEBUG
    }
}

use crate::nas::mm::HandoverKeys;
use crate::rrc::access_control::AccessControl;
use crate::rrc::cell_selection::{
    plmn_from_bcd, CellCategory, CellChangeEvent, CellSelector, MibInfo, Plmn as CellPlmn, Sib1Info,
};
use crate::rrc::conditional_handover::{handover_command_for, CondReconfigStore};
use crate::rrc::handover::{
    parse_handover_command, HandoverCommand, HandoverManager, HandoverState, KeyUpdate,
};
use crate::rrc::inactive::InactiveContext;
use crate::rrc::measurement::{
    EutraCellKey, MeasConfig, MeasEventType, MeasurementManager, ReportTriggerConfig,
    ReportTriggerType,
};
use crate::rrc::reestablishment::{
    ReestablishmentProcedure, ReestablishmentState, ReestablishmentTrigger, RlfDetector,
};
use crate::rrc::resume::{ResumeCause, ResumeIdentity, ResumeProcedure};
use crate::rrc::security::{
    as_security_enabled, compute_short_mac_i, AsSecurityContext, AsSecurityError,
    CipheringAlgorithm, IntegrityAlgorithm, DIRECTION_DOWNLINK, DIRECTION_UPLINK,
    SMC_COMPLETE_PDCP_COUNT, SMC_PDCP_COUNT, SRB1_BEARER, SRB2_BEARER,
};
use crate::rrc::state::{RrcState, RrcStateMachine};
use crate::rrc::warning::WarningReceiver;
#[cfg(feature = "nextgsim-nwdaf")]
use crate::tasks::NwdafReporterMessage;
#[cfg(feature = "nextgsim-she")]
use crate::tasks::SheClientMessage;
use crate::tasks::{
    AccessCategories, AccessCategory, AccessIdentities, AppMessage, NasMessage, PagingMonitoring,
    RegisteredIdentity, RlfCause, RlsMessage, RrcMessage, Task, TaskMessage, UeStatusUpdate,
    UeTaskBase,
};
#[cfg(feature = "nextgsim-isac")]
use crate::tasks::{IsacMeasurementType, IsacSensorMessage};
#[cfg(feature = "nextgsim-semantic")]
use crate::tasks::{SemanticCodecMessage, SemanticTaskType};
use crate::whereabouts::AppliedTiming;
use nextgsim_common::frame_clock;
use nextgsim_common::OctetString;
use nextgsim_common::{Plmn, SNssai};
use nextgsim_pdcp::srb_security::{MAC_I_LEN, SRB_HEADER_LEN};
use nextgsim_rls::RrcChannel;
use nextgsim_rrc::codec::{decode_rrc, BCCH_DL_SCH_Message, CellGroupConfig, RadioBearerConfig};
use nextgsim_rrc::procedures::conditional_handover::decode_cho_config;
use nextgsim_rrc::procedures::counter_check::{
    encode_counter_check_response, CountInfo, CounterCheckData,
};
use nextgsim_rrc::procedures::dcch_dispatch::{
    dispatch_dl_ccch, dispatch_dl_dcch, DlCcchMessage, DlDcchMessage, SIM_RECONFIGURATION_WITH_CHO,
    SIM_RECONFIGURATION_WITH_SCELL,
};
use nextgsim_rrc::procedures::information_transfer::{
    encode_ul_information_transfer, UlInformationTransferParams,
};
use nextgsim_rrc::procedures::measurement_report::{
    db_to_rsrq_range, db_to_sinr_range, dbm_to_eutra_rsrp_range, dbm_to_rsrp_range,
    encode_measurement_report, MeasCellResults, MeasResult2Nr, MeasResultCellNr, MeasResultEutra,
    MeasResultNr, MeasResultServFreqNr, MeasurementReportError, MeasurementReportParams,
};
// The generated ASN.1 `MeasConfig`, aliased: `crate::rrc::measurement::MeasConfig`
// is the UE's own runtime configuration and is imported unqualified below. Two
// same-named types on one measurement path is exactly how a conversion gets
// skipped, so the wire one is named for what it is (issue #170).
use nextgsim_rrc::codec::generated::MeasConfig as AsnMeasConfig;
use nextgsim_rrc::procedures::meas_config::read_a3_meas_configs;
// The sidelink resource request and the grant it is answered with (issue #141).
use nextgsim_rrc::procedures::extended_drx::PagingFrames;
use nextgsim_rrc::procedures::ntn_timing::NtnServingCellConfig;
use nextgsim_rrc::procedures::paging::{
    decode_paging, PagedUeIdentity, FIVE_G_S_TMSI_LEN, I_RNTI_LEN, MAX_PAGE_RECORDS,
};
use nextgsim_rrc::procedures::paging_occasion::PagingCycleConfig;
use nextgsim_rrc::procedures::rrc_reconfiguration::{
    encode_rrc_reconfiguration_complete, RrcReconfigurationCompleteParams, RrcReconfigurationData,
};
use nextgsim_rrc::procedures::rrc_reestablishment::{
    encode_rrc_reestablishment_complete, encode_rrc_reestablishment_request, phys_cell_id_from_nci,
    ReestablishmentCauseValue, ReestablishmentUeIdentity, RrcReestablishmentCompleteParams,
    RrcReestablishmentRequestParams,
};
use nextgsim_rrc::procedures::rrc_release::{CellReselectionPrioritiesParams, RrcReleaseData};
use nextgsim_rrc::procedures::rrc_resume::{
    encode_rrc_resume_complete, encode_rrc_resume_request1, ResumeCauseValue as AsnResumeCause,
    RrcResumeCompleteParams, RrcResumeData, RrcResumeRequest1Params,
};
use nextgsim_rrc::procedures::rrc_setup::{
    encode_rrc_setup_complete, encode_rrc_setup_request, GuamiType, Ng5gSTmsiValue,
    RegisteredAmfParams, RegisteredAmfPlmn, RrcEstablishmentCause as AsnEstablishmentCause,
    RrcSetupCompleteParams, RrcSetupData, RrcSetupRequestParams, SNssai as RrcSNssai, UeIdentity,
};
use nextgsim_rrc::procedures::scell_config::decode_scell_config;
use nextgsim_rrc::procedures::security_mode::{
    decode_security_mode_command, encode_security_mode_complete, encode_security_mode_failure,
    SecurityModeCommandData, SecurityModeCompleteParams, SecurityModeFailureParams,
};
use nextgsim_rrc::procedures::sidelink_ue_information::SlConfigDedicatedParams;
#[cfg(feature = "sidelink")]
use nextgsim_rrc::procedures::sidelink_ue_information::{
    encode_sidelink_ue_information, SidelinkUeInformationParams, SlCastType, SlTxResourceRequest,
    SlUeType,
};
use nextgsim_rrc::procedures::srb2::read_srb2;
use nextgsim_rrc::procedures::suspend_config::{decode_suspend_config, RanNotificationArea};
use nextgsim_rrc::procedures::system_information::{
    decode_mib, is_system_information, parse_sib1, parse_system_information, CellBarredStatus,
    IntraFreqReselection, PlmnIdentity as SibPlmnIdentity, SnpnIdentityInfo, SystemInformationData,
};
use nextgsim_rrc::procedures::ue_capability::{
    build_nr_capability_container, encode_ue_capability_information, RatType,
    UeCapabilityEnquiryData, UeCapabilityInformationParams, UeCapabilityRatContainer,
};

/// Minimum acceptance window after a paging frame, in radio frames (issue #99).
///
/// The gNB transmits *in* the frame; the PDU then crosses a UDP transport, a
/// channel and a task queue before this UE decodes it. A tolerance smaller than
/// that delay drops conformant paging, and under load the delay is tens of
/// milliseconds rather than one frame -- a 20 ms window was tight enough to be
/// exceeded by scheduling jitter alone.
const PAGING_OCCASION_MIN_TOLERANCE_FRAMES: u16 = 4;

/// The acceptance window as a fraction of the DRX cycle: `T / 8`.
///
/// Proportional so the check's strictness is comparable across cycles -- a
/// 40 ms window is generous against a 320 ms cycle and tight against a 2.56 s one
/// -- with [`PAGING_OCCASION_MIN_TOLERANCE_FRAMES`] as the absolute floor for
/// transport delay. It still rejects seven eighths of the cycle, so a paging from
/// a foreign occasion is refused rather than the check being decorative.
const PAGING_OCCASION_TOLERANCE_DIVISOR: u16 = 8;

/// C-RNTI recorded in the AS security context for re-establishment ShortMAC-I
/// (TS 38.331 §5.3.7.4). The sim has no MAC-layer C-RNTI allocation, so a fixed
/// non-zero value is used; it only feeds the re-establishment MAC and is never
/// signalled on the wire.
const AS_SECURITY_C_RNTI: u16 = 0x4601;

/// The 40-bit fullI-RNTI as the five octets a PCCH `PagingRecord` carries it in
/// (TS 38.331 `I-RNTI-Value`, most significant bit first), for RAN paging (#739).
fn i_rnti_octets(full_i_rnti: u64) -> [u8; I_RNTI_LEN] {
    let be = full_i_rnti.to_be_bytes();
    [be[3], be[4], be[5], be[6], be[7]]
}

/// Map the UE's own [`ResumeCause`] onto the ASN.1 `ResumeCause` the wire carries.
///
/// A total match rather than a numeric cast: the two enumerations happen to list the
/// causes in the same order today, and a cast would keep compiling — silently sending
/// the wrong cause — the moment either gained a variant (issue #38).
fn resume_cause_to_asn(cause: ResumeCause) -> AsnResumeCause {
    match cause {
        ResumeCause::Emergency => AsnResumeCause::Emergency,
        ResumeCause::HighPriorityAccess => AsnResumeCause::HighPriorityAccess,
        ResumeCause::MtAccess => AsnResumeCause::MtAccess,
        ResumeCause::MoSignalling => AsnResumeCause::MoSignalling,
        ResumeCause::MoData => AsnResumeCause::MoData,
        ResumeCause::MoVoiceCall => AsnResumeCause::MoVoiceCall,
        ResumeCause::MoVideoCall => AsnResumeCause::MoVideoCall,
        ResumeCause::MoSms => AsnResumeCause::MoSms,
        ResumeCause::RnaUpdate => AsnResumeCause::RnaUpdate,
        ResumeCause::MpsPriorityAccess => AsnResumeCause::MpsPriorityAccess,
        ResumeCause::McsPriorityAccess => AsnResumeCause::McsPriorityAccess,
    }
}

/// Default NR band advertised by the simulated UE (n78, 3.5 GHz TDD)
const DEFAULT_NR_BAND: u16 = 78;

/// Where the CHO container starts in such a message, after the envelope code and
/// the transaction identifier.
const CHO_CONTAINER_OFFSET: usize = 2;

/// Where the `CellGroupConfig` starts in such a message.
const SCELL_CONTAINER_OFFSET: usize = 2;

/// `measId` of the default inter-RAT B1 measurement, installed when
/// `UeConfig::eutra_neighbours` is non-empty. Distinct from the default A3
/// `measId` 1.
const DEFAULT_B1_MEAS_ID: u8 = 2;

/// `q-RxLevMin` assumed for a cell whose SIB1 omits `cellSelectionInfo`
/// (the IE is `OPTIONAL — Cond Standalone` in TS 38.331 §6.3.2).
const DEFAULT_Q_RX_LEV_MIN: i8 = -70;

/// Serving-cell RSRP at or below which the UE reports **out-of-sync** (issue #168).
///
/// # Why this is an RSRP level and not Qout
///
/// TS 38.133 §8.1 defines Qout as the level at which the downlink radio link cannot be
/// reliably received — a **hypothetical PDCCH BLER of 10%** — and Qin as the 2% point. Both
/// are SINR-domain quantities derived from a PDCCH decode model, and this simulator has no
/// PHY: there is no BLER, no SINR and no PDCCH to decode. So the RSRP the UE already
/// measures stands in for the quality metric, and these two constants are the simulator's
/// choice rather than the spec's numbers.
///
/// What IS taken from the spec is the shape: two thresholds with `QIN > QOUT`, so there is a
/// dead band in which neither indication is produced. A single threshold would make a level
/// drifting across it emit alternating in-sync and out-of-sync indications that reset each
/// other's counters, and N310 would never be reached however bad the link got.
///
/// Chosen above `CELL_LOST_THRESHOLD_DBM` (-120 dBm), deliberately: below that the cell
/// selector REMOVES the cell and the `ActiveCellLost` path takes over, so a Qout at or below
/// it could never be observed — the cell would be gone before the link was declared bad.
const QOUT_RSRP_DBM: i32 = -115;

/// Serving-cell RSRP at or above which the UE reports **in-sync**, cancelling T310.
///
/// 5 dB above [`QOUT_RSRP_DBM`]; see that constant for why the gap exists.
const QIN_RSRP_DBM: i32 = -110;

/// A `radioBearerConfig` naming nothing: what a `fullConfig` message that
/// carries none leaves after §5.3.5.11 (TS 38.331), every DRB released. Used
/// for an RRCResume (#671) and a handover command (#725).
fn no_radio_bearers() -> RadioBearerConfig {
    RadioBearerConfig {
        extensions: Default::default(),
        srb_to_add_mod_list: None,
        srb3_to_release: None,
        drb_to_add_mod_list: None,
        drb_to_release_list: None,
        security_config: None,
    }
}

/// The INFO line for a received handover command (#451 S1): the levels the UE
/// last measured for its serving cell and for the target, appended to the
/// line's old text so that greps for `Received handover command: target_pci=`
/// still match. A level the UE has not measured is `none`.
fn handover_command_log_line(
    target_pci: u32,
    serving_dbm: Option<i32>,
    target_dbm: Option<i32>,
) -> String {
    let level = |dbm: Option<i32>| dbm.map_or_else(|| "none".to_string(), |d| d.to_string());
    format!(
        "Received handover command: target_pci={target_pci} (local cell resolved later) \
         serving={} target={}",
        level(serving_dbm),
        level(target_dbm)
    )
}

/// A 5G-S-TMSI as the 48-bit number of which RRC sends the parts.
fn s_tmsi_value(s_tmsi: [u8; FIVE_G_S_TMSI_LEN]) -> u64 {
    s_tmsi
        .iter()
        .fold(0, |value, octet| (value << 8) | u64::from(*octet))
}

/// Converts a broadcast SIB1 PLMN identity into the cell-selection PLMN type.
///
/// `None` when the MCC is absent (TS 38.331 allows it to be omitted, meaning
/// "same as the previous entry" — which this UE cannot resolve from a single
/// entry) or the digit count is not one a PLMN can have.
fn broadcast_plmn(identity: &SibPlmnIdentity) -> Option<CellPlmn> {
    let mcc_digits = identity.mcc.as_ref()?;
    let mcc =
        u16::from(mcc_digits[0]) * 100 + u16::from(mcc_digits[1]) * 10 + u16::from(mcc_digits[2]);
    let mnc = match identity.mnc.len() {
        2 => u16::from(identity.mnc[0]) * 10 + u16::from(identity.mnc[1]),
        3 => {
            u16::from(identity.mnc[0]) * 100
                + u16::from(identity.mnc[1]) * 10
                + u16::from(identity.mnc[2])
        }
        _ => return None,
    };
    // A two-digit MNC is NOT a three-digit one with a leading zero: 001-01 and
    // 001-001 are different networks, so the digit count is carried through.
    Some(CellPlmn::new(mcc, mnc, identity.mnc.len() == 3))
}

/// RRC cycle interval in milliseconds. Measurement events are evaluated once
/// per cycle (`perform_cycle`), so this is also the UE's A3 evaluation cadence;
/// public so the gNB's D441D A3 replica can be pinned to it (nextgsim#467).
pub const RRC_CYCLE_INTERVAL_MS: u64 = 2500;

/// Cell selection interval in milliseconds
const CELL_SELECTION_INTERVAL_MS: u64 = 1000;

/// How long a cell may be heard without its SIB1 before that is logged. A gNB sends
/// SIB1 every 160 ms by default.
const SIB1_WAIT_LOGGED_AFTER: Duration = Duration::from_secs(5);

/// T300: RRCSetupRequest supervision timer, the PRE-SIB1 default (ms),
/// TS 38.331 §5.3.3.2.
///
/// The serving cell broadcasts the operative value in `ue-TimersAndConstants`
/// (§7.1.1) and [`RrcTask::apply_broadcast_t300`] takes it. This constant is the
/// fallback, and unlike the other three guards it is load-bearing in normal operation:
/// T300 guards the RRCSetupRequest, so a UE setting up on a cell whose SIB1 it has not
/// yet decoded has nothing else to guard with.
const T300_DEFAULT_MS: u64 = 1000;

/// A change of the timing advance that is worth a line in the log, in microseconds.
/// A LEO satellite changes it by less than 10 in the time between two SIB19.
const NTN_TA_JUMP_US: f64 = 100.0;

/// The UE's NTN uplink pre-compensation, derived from a received SIB19
/// (TS 38.300 §16.14.2.2, issue #56).
///
/// It holds the **derived, applied** values: the timing advance in
/// microseconds and the Doppler pre-compensation in Hz, alongside the
/// `NtnServingCellConfig` they came from and the position they were computed for.
/// `RrcTask::apply_ntn_precompensation` sends the values to the uplink.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UeNtnTiming {
    /// The `ntn-Config` this was derived from, as SIB19 carried it.
    pub config: NtnServingCellConfig,
    /// The GNSS position the derivation used, ECEF metres. Held so a position
    /// change can be seen to require a re-derivation rather than silently reusing a
    /// TA computed for somewhere else.
    pub gnss_position_ecef_m: [f64; 3],
    /// **The applied timing advance, in microseconds.** `T_TA` of §16.14.2.2: the
    /// service-link RTT the UE derived from the ephemeris plus the broadcast Common
    /// TA. This is the number criterion 5's end-to-end test asserts.
    pub applied_ta_us: f64,
    /// **The applied uplink Doppler pre-compensation, in Hz.** Negative of the shift
    /// the link imposes, so the signal arrives at the satellite on the nominal
    /// frequency.
    pub applied_doppler_hz: f64,
    /// `cellSpecificKoffset`, the scheduling offset of §16.14.2.1. Carried because
    /// it is part of the configuration the UE is applying, and a UE that reported
    /// its pre-compensation without it would be describing half the timing
    /// relationship.
    pub k_offset: u16,
}

impl UeNtnTiming {
    /// Derives the pre-compensation a UE at `gnss_position_ecef_m` shall apply for
    /// the serving cell described by `config` (TS 38.300 §16.14.2.2).
    ///
    /// The whole computation lives in `nextgsim_rrc`'s `ntn_timing`, which both ends
    /// share; this only binds it to the UE's position and carrier.
    pub fn derive(
        config: NtnServingCellConfig,
        gnss_position_ecef_m: [f64; 3],
        uplink_carrier_hz: f64,
    ) -> Self {
        Self {
            config,
            gnss_position_ecef_m,
            applied_ta_us: config.autonomous_ta_us(gnss_position_ecef_m),
            applied_doppler_hz: config
                .uplink_doppler_shift_hz(gnss_position_ecef_m, uplink_carrier_hz),
            k_offset: config.cell_specific_k_offset,
        }
    }
}

/// SRB1 state recorded from a decoded RRCSetup (Wave-6 C2).
///
/// Per TS 38.331 §5.3.3.4 the UE shall apply the RRCSetup's
/// radioBearerConfig and masterCellGroup; per §5.3.5.6.3 the RRCSetup
/// establishes SRB1 (SRB-Identity 1). All subsequent DCCH signalling
/// (SecurityModeCommand, RRCReconfiguration, ...) rides SRB1.
#[derive(Debug, Clone)]
pub struct Srb1Config {
    /// rrc-TransactionIdentifier of the RRCSetup that established SRB1
    pub rrc_transaction_id: u8,
    /// Decoded radioBearerConfig (carries srb-ToAddModList with SRB1)
    pub radio_bearer_config: RadioBearerConfig,
    /// Decoded masterCellGroup (`OCTET STRING (CONTAINING CellGroupConfig)`),
    /// when parseable — carries the RLC-BearerConfig (LCID 1) serving SRB1
    pub cell_group_config: Option<CellGroupConfig>,
}

/// The source PCell's security configuration during a handover (#399).
#[derive(Clone)]
struct HandoverSourceSecurity {
    as_security: Option<AsSecurityContext>,
    as_ncc: u8,
    nh_chain: Option<NhChain>,
    /// Whether the handover command re-keyed (a `masterKeyUpdate`), so the
    /// DRBs need the source keys back.
    rekeyed: bool,
    /// The keys from NAS that those of a NAS container replaced (#1041).
    from_nas: Option<KeysFromNas>,
}

/// The K_AMF, and the K_gNB for a key change, of the latest NAS security context.
#[derive(Clone, Copy)]
struct KeysFromNas {
    kamf: Option<[u8; 32]>,
    security_mode_kgnb: Option<[u8; 32]>,
}

/// The AS security context a resume replaced (#922).
#[derive(Clone)]
struct SecurityBeforeResume {
    as_security: Option<AsSecurityContext>,
    inactive_as_security: Option<AsSecurityContext>,
    as_ncc: u8,
    nh_chain: Option<NhChain>,
}

/// An SRB1 PDU that failed its integrity check (TS 38.331 §5.3.7.2, #926).
#[derive(Debug, PartialEq, Eq)]
struct SrbIntegrityFailure;

/// The UE's NH chain (TS 33.501 §6.9.2.1.1, Annex A.10; #325): the NH that
/// belongs to `ncc`. At NCC 0 it is the KgNB of the AS SecurityModeCommand (the
/// "virtual NH"), which is the SYNC-input of NH(1).
#[derive(Clone, Copy)]
struct NhChain {
    /// The K_AMF that the KgNB at NCC 0 came from. A NAS security mode procedure does
    /// not change it: the AS stays on its keys until the network updates them.
    kamf: Option<[u8; 32]>,
    nh: [u8; 32],
    ncc: u8,
}

/// A `KgNB*`, and the NH chain to keep with it when it changes.
type NewKgnb = ([u8; 32], Option<NhChain>);

impl NhChain {
    /// The chain at `ncc` (0..=7), which counts modulo 8 (TS 33.501 Annex A.10).
    fn advanced_to(mut self, ncc: u8) -> Result<Self, String> {
        while self.ncc != ncc {
            let Some(kamf) = self.kamf.as_ref() else {
                return Err(format!(
                    "NCC {ncc} differs from this UE's NCC {}, and with no K_AMF the NH \
                     chain cannot be synchronised",
                    self.ncc
                ));
            };
            self.nh = nextgsim_crypto::kdf::derive_nh(kamf, &self.nh);
            self.ncc = (self.ncc + 1) % 8;
        }
        Ok(self)
    }
}

impl std::fmt::Debug for NhChain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print key material.
        f.debug_struct("NhChain")
            .field("ncc", &self.ncc)
            .finish_non_exhaustive()
    }
}

/// The PDCP COUNTs of a protected SRB1 (#285).
///
/// Reset to `{0, 0}` wherever TS 38.331 (re-)establishes PDCP for SRB1: RRC
/// re-establishment (§5.3.7.4), RRC resume (§5.3.13.3), and a reconfiguration
/// with sync (handover, §5.3.5.8.3). At AS security activation the
/// SecurityModeCommand has taken DL COUNT 0 and the SecurityModeComplete takes
/// UL COUNT 0, so protection starts at `{1, 1}`. The gNB keeps the same pair
/// (`RrcUeContext::dl_pdcp_count` / `ul_pdcp_count`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Srb1Pdcp {
    /// COUNT of the next UL-DCCH PDU this UE sends.
    tx_count: u32,
    /// COUNT of the next DL-DCCH PDU this UE expects.
    rx_count: u32,
}

impl Srb1Pdcp {
    const RE_ESTABLISHED: Self = Self {
        tx_count: 0,
        rx_count: 0,
    };
}

/// SRB2 (TS 38.331 §5.3.5.6.3, #937). Its keys are those of SRB1, its COUNTs are its
/// own and start at 0. It is protected while SRB1 is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Srb2 {
    pdcp: Srb1Pdcp,
    /// Suspended from an RRCReestablishmentRequest (§5.3.7.4) until the first
    /// RRCReconfiguration after the re-establishment.
    suspended: bool,
}

impl Srb2 {
    const ESTABLISHED: Self = Self {
        pdcp: Srb1Pdcp::RE_ESTABLISHED,
        suspended: false,
    };
}

/// RRC Task for managing cell selection and RRC connections
pub struct RrcTask {
    task_base: UeTaskBase,
    /// RRC state machine
    state_machine: RrcStateMachine,
    /// Cell selector for cell selection/reselection
    cell_selector: CellSelector,
    /// Measurement manager for connected state measurements
    measurement_manager: MeasurementManager,
    /// Handover manager for mobility
    handover_manager: HandoverManager,
    /// PDU ID counter for RRC messages
    pdu_id_counter: u32,
    /// Current serving cell ID
    serving_cell_id: Option<i32>,
    /// The last (PCI, RSRP dBm) pair reported to NAS for positioning (issue #46).
    ///
    /// Held so the report is sent on a CHANGE rather than once per RRC cycle. `None`
    /// means nothing has been reported yet, which is distinct from "the same as last
    /// time" -- the first measurement after a cell change must always go out.
    reported_serving_measurement: Option<(u16, i32)>,
    /// The serving cell last reported to NAS (nextgsim#974).
    reported_serving_cell: Option<crate::nas::lcs::ServingCell>,
    /// Pending NAS PDU for initial message
    initial_nas_pdu: Option<OctetString>,
    /// The NSSAI that the NAS gave with its last message (TS 24.501 §4.6.2.3, #1103). It
    /// is for `initial_nas_pdu`: in RRC_CONNECTED nothing reads it.
    initial_nas_nssai: Vec<SNssai>,
    /// RRC establishment cause
    establishment_cause: i64,
    /// Last cell selection attempt time
    last_cell_selection: Option<Instant>,
    /// The category of the camp after the last cell selection that NAS could hear of
    last_camp_category: Option<CellCategory>,
    /// NAS selected a PLMN and waits for the next cell selection (#1107)
    is_selection_awaited: bool,
    /// NTN timing advance state (if operating via satellite)
    ntn_timing: Option<UeNtnTiming>,
    /// The serving cell's `ntn-Config`, which cell sent it, and when it arrived (#1066)
    serving_ntn: Option<(i32, NtnServingCellConfig, tokio::time::Instant)>,
    /// Whether the log has it that this UE does not know where it is
    ntn_no_place_logged: bool,
    /// Unified access control: the barring in SIB1 of each cell, and T390 (TS
    /// 38.331 §5.3.14)
    access_control: AccessControl,
    /// The access identities that the NAS determined (TS 24.501 §4.5.2)
    access_identities: AccessIdentities,
    /// The access category of the last attempt the NAS made, which an RRCReject
    /// answers
    nas_access_attempt: AccessCategory,
    /// RRC re-establishment procedure state
    reestablishment_proc: ReestablishmentProcedure,
    /// A re-establishment's selected cell whose SIB1 has not been read yet
    /// (#349 review). TS 38.331 §5.3.7.3 has the UE "ensure having valid and up
    /// to date essential system information" before it sends the
    /// RRCReestablishmentRequest, whose shortMAC-I covers the cell's identity
    /// from SIB1. The request goes when the SIB1 arrives, while T311 runs.
    reestablishment_awaiting_sib1: Option<i32>,
    /// The cell that a handover led to, as long as NAS does not know its TAI: its SIB1 has not
    /// been read yet.
    handover_awaiting_sib1: Option<i32>,
    /// The SFN the paging-occasion check reads, pinned by a harness (issue #171).
    ///
    /// A radio frame is 10 ms. A test that chooses an identity for a particular frame and
    /// then delivers a PCCH message has to finish inside that frame, entered at a random
    /// offset into it, or the identity no longer matches — and the failure looks exactly
    /// like the AS dropping a page it should have reported. Pinning removes the clock from
    /// the decision instead of narrowing the window.
    ///
    /// NOT `#[cfg(test)]`: the cross-process harness in
    /// `tests/src/paging_mt_service_request.rs` is a separate crate, where this crate's
    /// `cfg(test)` is off, and it has the same race in the opposite direction — it picks a
    /// frame OUTSIDE the occasion and asserts the record is dropped, so drift into the
    /// occasion makes correct behaviour fail. Same reasoning as the `pub` on
    /// `handle_radio_power_on`, `handle_uplink_rrc` and `perform_cycle`, which that harness
    /// also drives. `None` in production, where nothing calls [`Self::pin_sfn`].
    pinned_frame: Option<u64>,
    /// N310/N311/T310 radio-link monitoring for the serving cell (TS 38.331 §5.3.10.3).
    ///
    /// Owned here because `RlfDetector` had NO owner at all (issue #168): it was exported
    /// twice and instantiated only by its own unit tests, so N310 filtering, N311 recovery
    /// and T310 never ran, and the only way this UE could declare RLF was the RLS task
    /// reporting that the transport had stopped answering. A radio link that merely
    /// DEGRADED never failed.
    rlf_detector: RlfDetector,
    /// RRC resume procedure state
    resume_proc: ResumeProcedure,
    /// What the UE remembers while suspended to RRC_INACTIVE (issue #38).
    ///
    /// `Some` exactly while `state_machine.state()` is `Inactive`: it is created from
    /// an `RRCRelease` carrying a `suspendConfig` and cleared on resume or release,
    /// because an I-RNTI the network has reassigned must not be presented again.
    inactive: Option<InactiveContext>,
    /// The 36-bit NCI of the cell the `suspendConfig` arrived in.
    ///
    /// Needed even when a RAN Notification Area *was* configured: TS 38.304 §5.5 makes
    /// the serving cell the area when none was, so without this an unconfigured area
    /// could not be evaluated at all.
    suspended_in_cell_identity: Option<u64>,
    /// AS security context (set after AS Security Mode Command); required for
    /// ShortMAC-I derivation in re-establishment (TS 38.331 §5.3.7)
    as_security: Option<AsSecurityContext>,
    /// The **UE Inactive AS Context** keys, recorded even when AS security is not
    /// activated on the wire (TS 38.331 §5.3.13.3, issue #201).
    ///
    /// Separate from [`Self::as_security`] on purpose, and the separation is the
    /// whole design. `as_security` means "AS security is ACTIVE": it gates
    /// re-establishment (§5.3.7.2 permits one only after activation), it is the
    /// `KgNB` a handover re-keys from (§6.9.2.3.1), and it keys the DRBs. This
    /// field means only "both ends agree on a `K_RRCint`", which is all
    /// §5.3.13.3's `resumeMAC-I` needs — and which is true with
    /// `as_security_enabled` off, because the gNB derives and distributes that key with no
    /// `as_security_enabled` check.
    ///
    /// Merging the two would silently widen three unrelated procedures: a UE whose
    /// SRB1 is unprotected would start claiming re-establishment eligibility,
    /// chaining handover keys, and (under `up-security`) keying DRBs off a context
    /// no SecurityModeComplete ever confirmed. Hence a second field with one
    /// reader.
    inactive_as_security: Option<AsSecurityContext>,
    /// SRB1 PDCP protection state (TS 38.323 §5.8/§5.9, #285): `Some` while every
    /// UL-DCCH PDU is ciphered and integrity protected and every DL-DCCH PDU is
    /// verified and deciphered with [`Self::as_security`]'s keys (see `Srb1Pdcp`).
    srb1_pdcp: Option<Srb1Pdcp>,
    /// SRB1 integrity protection and ciphering are suspended between an
    /// RRCReestablishmentRequest and the RRCReestablishment that answers it
    /// (TS 38.331 §5.3.7.4 "configure lower layers to suspend integrity protection
    /// and ciphering for SRB1"; #285 review). Only an RRCReestablishment is accepted
    /// then, and it is verified integrity-only with the re-derived key (§5.3.7.5).
    srb1_suspended_for_reestablishment: bool,
    /// SRB2, once the network has set it up (#937).
    srb2: Option<Srb2>,
    /// NAS messages (as ULInformationTransfer, with the PDU identifier) that wait while
    /// SRB2 is suspended or a handover runs, see [`Self::send_uplink_nas`].
    held_uplink_nas: Vec<(u32, OctetString)>,
    /// The keys from before a resume in progress, to go back to on an RRCReject
    /// (TS 38.331 §5.3.15.2, #922).
    security_before_resume: Option<SecurityBeforeResume>,
    /// The NCC associated with the current KgNB (TS 33.501 §6.9.2.1.1): 0 for
    /// the KgNB of the AS SecurityModeCommand, then the `nextHopChainingCount`
    /// last received in a reconfigurationWithSync or an RRCReestablishment
    /// (TS 38.331 §5.3.5.7, §5.3.7.5 "store the nextHopChainingCount value").
    as_ncc: u8,
    /// K_AMF in use by the NAS (#325). The keys of the connection can still be on the
    /// one before, see [`NhChain::kamf`].
    kamf: Option<[u8; 32]>,
    /// The KgNB from `kamf` and the latest SECURITY MODE COMPLETE, for a key change
    /// with keySetChangeIndicator true (TS 33.501 §6.9.4.4, #941).
    security_mode_kgnb: Option<[u8; 32]>,
    /// The NH chain (#325): the KgNB of the AS SecurityModeCommand, which is
    /// the SYNC-input of NH(1), and the NH at `as_ncc` once one was derived.
    nh_chain: Option<NhChain>,
    /// The DRBs keyed so far, as (PSI, DRB identity, integrity on), so a re-key
    /// re-installs their user-plane keys (#325).
    keyed_drbs: Vec<(i32, u8, bool)>,
    /// The PDU session each DRB of this connection serves, from which RRC tells
    /// the NAS when a session's user plane is established or released (TS 38.331
    /// §5.3.5.6, TS 24.501 §5.6.1.1 NOTE 1, nextgsim #605). Cleared with the
    /// connection, like `keyed_drbs`.
    drb_sessions: super::drb_sessions::DrbSessions,
    /// The source PCell's security configuration, snapshotted when a handover
    /// command is applied (#399): the AS context, the NCC and the NH chain, which
    /// a `masterKeyUpdate` replaces with the target's. On T304 expiry the UE
    /// "revert[s] back to the UE configuration used in the source PCell"
    /// (TS 38.331 §5.3.5.8.3) before re-establishing, which keys from the source
    /// KgNB (TS 33.501 §6.11). Cleared when the handover completes.
    handover_source: Option<HandoverSourceSecurity>,
    /// The handover command whose NAS container the NAS checks, with the source cell (#1041).
    handover_awaiting_nas: Option<(i32, HandoverCommand)>,
    /// The number of that command, for the answer.
    handover_attempt: u32,
    /// KgNB handed down from the NAS plane once NAS security is active
    /// (TS 33.501 §6.9.4.1: KgNB = KDF(KAMF, uplink NAS COUNT)). Consumed by the
    /// AS SecurityModeCommand handler to derive K_RRCint/K_RRCenc (Wave-6 I5).
    pending_kgnb: Option<[u8; 32]>,
    /// Whether the NAS uses NIA0, for emergency services without authentication (#1080).
    nia0_allowed: bool,
    /// SRB1 configuration decoded from the RRCSetup (Wave-6 C2); `Some` once
    /// the RRCSetup's radioBearerConfig established SRB1 (TS 38.331
    /// §5.3.5.6.3) — recorded BEFORE any DL-DCCH (SRB1) message is handled
    srb1_config: Option<Srb1Config>,
    /// `rrc-TransactionIdentifier` the RRCSetup carried, to be echoed in the
    /// RRCSetupComplete (TS 38.331 §5.3.3.4). `None` when the peer's RRCSetup was
    /// not decodable, which is the only case that falls back to echoing 0.
    ///
    /// Distinct from `srb1_config.rrc_transaction_id`, which is only recorded
    /// when the radioBearerConfig actually established SRB1: the gNB verifies the
    /// echo fail-closed, so the tid has to survive a configuration this UE could
    /// not apply (issue #151).
    rrc_setup_transaction_id: Option<u8>,
    /// T300 establishment guard (TS 38.331 §5.3.3.2): deadline by which an
    /// RRCSetup must arrive after an RRCSetupRequest. `Some` while establishment
    /// is in flight; cleared on RRCSetup reception or on expiry.
    t300_deadline: Option<tokio::time::Instant>,
    /// T302 (TS 38.331 §5.3.15.2): started by an RRCReject's `waitTime`. While
    /// it runs, access is barred for every access category except '0' and '2'
    /// (§5.3.14.2), so a resume the upper layers ask for is refused; its expiry
    /// alleviates the barring (§5.3.14.4, nextgsim#738).
    t302_deadline: Option<tokio::time::Instant>,
    /// The access categories the upper layers were told are barred, so that they
    /// are told when that is alleviated (§5.3.14.4).
    barring_informed: AccessCategories,
    /// The access categories of the resumes that the upper layers were told are
    /// barred (§5.3.15.2). At the alleviation they ask again, and a pending RNA
    /// update leaves the resumption to them (§5.3.13.8, nextgsim#745).
    nas_resume_barred: AccessCategories,
    /// `pendingRNA-Update` (TS 38.331 §5.3.13.2, §5.3.15.2): an RNA update that
    /// was barred or rejected is owed, and is performed when the barring is
    /// alleviated (§5.3.13.8). Cleared when a resume is initiated (§5.3.13.2)
    /// and on going to RRC_IDLE (§5.3.11) (nextgsim#745).
    pending_rna_update: bool,
    /// The cause of a resume that waits for a cell, in RRC_INACTIVE without one (#1095).
    resume_awaiting_cell: Option<ResumeCause>,
    /// T300 duration in force (ms): the serving cell's broadcast value once one has been
    /// read, [`T300_DEFAULT_MS`] before that. T300 is owned by the task rather than by a
    /// procedure module, so this field is its home; see
    /// [`Self::apply_broadcast_t300`].
    t300_duration_ms: u64,
    /// Deadline for the NAS message of the RRCSetupComplete after a fallback
    /// (#669, TS 38.331 §5.3.3.4): `Some` from an RRCSetup that answered a
    /// re-establishment or a resume until the NAS answers its fallback
    /// indication. The Complete waits for the message (TS 24.501 §5.3.1.2); on
    /// expiry the connection is released locally, as if it had never been set up.
    fallback_nas_deadline: Option<tokio::time::Instant>,
    /// Cells whose system information came from a real BCCH broadcast, so the
    /// simulated fallback must not overwrite it with the UE's own assumptions.
    cells_with_broadcast_si: std::collections::HashSet<i32>,
    /// Cells whose SIB1 this UE has read from their broadcast, as opposed to the
    /// simulated SIB1 a cell is given on detection (`provide_simulated_system_info`,
    /// whose cell identity is the local cell index). A re-establishment's
    /// shortMAC-I needs the real one (#349 review).
    cells_with_broadcast_sib1: std::collections::HashSet<i32>,
    /// Cells that wait for their SIB1 since then, until it comes or its absence is
    /// logged (#972).
    cells_waiting_for_sib1: std::collections::HashMap<i32, tokio::time::Instant>,
    /// What each cell last broadcast, so its system information is logged when
    /// first seen or changed rather than every 80-160 ms (#602).
    broadcast_log: BroadcastLog,
    /// Public warning messages from the serving cell (SIB6 to SIB8)
    warnings: WarningReceiver,
    /// Test builds only: every system-information line logged because it was
    /// first seen or changed, in order (`log_broadcast!` and the MIB's INFO
    /// line), so tests check those decisions without capturing tracing
    /// output (#787).
    #[cfg(test)]
    si_change_lines: Vec<String>,
    /// Stored conditional reconfigurations (TS 38.331 §5.3.5.13), populated only
    /// when `UeConfig::conditional_handover` is set. Evaluated on every
    /// measurement tick; a triggered candidate executes through
    /// `handover_manager`.
    cond_reconfig: CondReconfigStore,
    /// The rrc-TransactionIdentifier of the RRCReconfiguration that carried the
    /// stored CHO container. §5.3.5.13.5 applies the candidate's own
    /// `condRRCReconfig`, whose transaction identifier this simulator's container
    /// does not carry (issue #107), so the carrying message's is echoed instead.
    cho_transaction_id: u8,
    /// The UE's own 5G-S-TMSI, handed down by the NAS plane once a 5G-GUTI is
    /// assigned (`RrcMessage::PagingIdentity`). PCCH `PagingRecord`s are matched
    /// against it (TS 38.331 §5.3.2.3). `None` until the UE has a GUTI, and no
    /// paging record can match then — the AS has no identity to compare.
    paging_s_tmsi: Option<[u8; FIVE_G_S_TMSI_LEN]>,
    /// When the UE listens for a page in RRC_IDLE (`RrcMessage::PagingMonitoring`).
    paging_monitoring: PagingMonitoring,
    /// The cells whose SIB1 allows extended DRX in RRC_IDLE (TS 38.304 §7.4).
    cells_with_extended_drx: std::collections::HashSet<i32>,
    /// The identity from the NAS that a connection establishment carries, so that
    /// the gNB finds the AMF of the UE (`RrcMessage::RegisteredIdentity`)
    registered_identity: Option<RegisteredIdentity>,
    /// The 5G-S-TMSI whose Part1 the last RRCSetupRequest carried, for the Part2 in
    /// the RRCSetupComplete
    setup_request_s_tmsi: Option<u64>,
    /// Configured secondary cells (TS 38.331 §5.3.5.5.9), `sCellIndex` -> the
    /// simulator cell id its `physCellId` names. Released individually by
    /// `sCellToReleaseList` and wholesale on going to RRC_IDLE (§5.3.11).
    ///
    /// A `BTreeMap` because the *lowest* configured index is the one handed to
    /// the measurement manager: A6 is defined against the SCell of the
    /// `measObjectNR` associated with the event (§5.5.4.7), and this simulator's
    /// measurement configuration carries no measurement object, so it can model
    /// one A6 reference and not one per event. That is the ceiling of #112's
    /// "SCell half of CA, not the whole feature".
    configured_scells: std::collections::BTreeMap<u8, i32>,
    /// The dedicated sidelink configuration the network granted, if any
    /// (TS 38.331 §5.8.3, §5.3.5.3; issue #141).
    ///
    /// `None` means no grant is in force, which is the state a UE is in before it asks
    /// and after a `release`. A UE must not transmit sidelink without one: before this
    /// issue there was no such field and no such request, so PC5 ran with the network
    /// unaware of it entirely.
    ///
    /// Readable through [`RrcTask::granted_sl_config`], which is the positive observable
    /// the tests assert on: it holds a value only because a real `RRCReconfiguration`
    /// carrying an `sl-ConfigDedicatedNR-r16` `setup` was decoded.
    granted_sl_config: Option<SlConfigDedicatedParams>,
    /// This UE's SRAP entity, for L2 UE-to-Network relay (TS 38.351; issue #190).
    ///
    /// TS 38.331 §5.3.5.17 has the UE *"establish a SRAP entity as specified in TS 38.351"*
    /// on receiving an `sl-L2RelayUE-Config` or `sl-L2RemoteUE-Config`
    /// (`38331-j30.txt:14448`), then configure the signalled parameters into it — so the
    /// entity is created lazily, on the first such configuration, rather than existing for
    /// every UE.
    ///
    /// `None` means the network has configured no relay or remote-UE operation for this UE,
    /// which is every UE in issue #141's world. Readable through
    /// [`RrcTask::srap_local_remote_ue_id`] and
    /// [`RrcTask::srap_egress_for`], which are the positive observables the tests
    /// assert on: both hold a value only because a real `RRCReconfiguration` carrying the
    /// relay IE was decoded.
    #[cfg(feature = "sidelink")]
    srap: Option<nextgsim_rlc::srap::SrapEntity>,
    /// Which local Remote UE ID this **relay** holds for each remote UE's PC5 Layer-2 ID
    /// (issue #190).
    ///
    /// Kept beside the SRAP entity rather than inside it because the entity is keyed by the
    /// local ID — that is what a received header carries — while the relay's *forwarding*
    /// path knows a peer by its PC5 Layer-2 ID. This is the translation between the two
    /// identity spaces TS 38.300 §16.12.2.1 keeps separate.
    #[cfg(feature = "sidelink")]
    srap_relay_remote_ids: std::collections::HashMap<u32, u8>,
    /// The local Remote UE ID this UE writes in its own SRAP headers, when the network has
    /// configured it as a **remote** UE (issue #190).
    ///
    /// Separate from [`Self::srap_relay_remote_ids`] because the two roles are different: a
    /// relay holds an ID *per remote UE it serves*, while a remote UE holds one ID *for
    /// itself*. One field serving both would make "this UE is a relay for someone" and
    /// "this UE is reached through someone" indistinguishable.
    #[cfg(feature = "sidelink")]
    srap_own_local_id: Option<u8>,
    /// Octets of relayed uplink carried on this UE's own Uu connection as an L2
    /// UE-to-Network relay (issue #190). See [`RrcTask::relayed_uplink_octets`].
    #[cfg(feature = "sidelink")]
    relayed_uplink_octets: u64,
    /// Relayed-uplink SRAP PDUs carried (issue #190).
    #[cfg(feature = "sidelink")]
    relayed_uplink_pdus: u64,
    /// The sidelink resource request this UE has sent and not yet had answered.
    ///
    /// Held so the request is sent ONCE per connection rather than on every RRC cycle:
    /// TS 38.331 §5.8.3.2 triggers the procedure on a *change* of interest, not
    /// periodically, and a UE that re-sent an unchanged request every cycle would flood
    /// SRB1.
    ///
    /// Behind the `sidelink` feature because only the sidelink task sends the trigger
    /// that populates it, and that task does not exist in a default build.
    #[cfg(feature = "sidelink")]
    sent_sl_interest: Option<SidelinkUeInformationParams>,
}

/// Converts this UE's measurement report into the UPER `MeasurementReport` of
/// TS 38.331 §5.5.5 (issue #107).
///
/// A free function rather than a method: it is pure, and keeping it out of the
/// task means the encoding can be tested without constructing an `RrcTask`.
///
/// # The two quantity systems
///
/// The UE measures in **dBm**; `MeasurementReport` carries **RSRP-Range**
/// (`INTEGER (0..127)`, TS 38.133 Table 10.1.6.1-1). `dbm_to_rsrp_range` does the
/// conversion, and it is the one already in `nextgsim-rrc` rather than a second
/// copy — the gNB's parser uses `rsrp_range_to_dbm` to invert it, so a second
/// mapping is how the two ends would disagree.
///
/// # An absent measurement is absent, not zero
///
/// `RSRP-Range` 0 means "below -156 dBm", a real and very weak measurement, so a
/// cell whose RSRP the UE does not have reports **no** SSB results rather than
/// range 0. The old byte format substituted -120 dBm, which reported a plausible
/// level the UE had never measured.
fn build_uper_measurement_report(
    report: &crate::rrc::measurement::MeasurementReport,
) -> Result<Vec<u8>, MeasurementReportError> {
    fn cell_results(cell: &crate::rrc::measurement::CellMeasResult) -> Option<MeasCellResults> {
        // Only the quantities the UE actually has. All three absent means no
        // ssb-Results at all, which is what "not measured" looks like on the wire.
        let rsrp = cell.rsrp.map(|dbm| dbm_to_rsrp_range(f64::from(dbm)));
        let rsrq = cell.rsrq.map(|db| db_to_rsrq_range(f64::from(db)));
        let sinr = cell.sinr.map(|db| db_to_sinr_range(f64::from(db)));
        if rsrp.is_none() && rsrq.is_none() && sinr.is_none() {
            return None;
        }
        Some(MeasCellResults { rsrp, rsrq, sinr })
    }

    fn meas_result_nr(cell: &crate::rrc::measurement::CellMeasResult) -> MeasResultNr {
        MeasResultNr {
            // PhysCellId is INTEGER (0..1007); the UE's own `pci` is a u32 local
            // index, so a value past the ASN.1 bound would fail the encode. Reduced
            // the same way `phys_cell_id_from_nci` does, for the same reason.
            phys_cell_id: Some((cell.pci % 1008) as u16),
            cell_results: MeasResultCellNr {
                ssb_results: cell_results(cell),
                csi_rs_results: None,
            },
            rs_index_results: None,
        }
    }

    let serv_freq_results = vec![MeasResultServFreqNr {
        // The serving cell is always servCellIndex 0 here: this simulator models
        // one serving cell plus an optional SCell for measurement reference only
        // (issue #112), and the SCell is never the report's serving entry.
        serv_cell_index: 0,
        meas_result_serving_cell: meas_result_nr(&report.serving_cell),
        // `measResultBestNeighCell` is left absent rather than filled with the
        // strongest neighbour: it is the best neighbour ON THE SERVING FREQUENCY,
        // and the neighbour list below already carries every measured cell. Filling
        // it would report the same cell twice.
        meas_result_best_neigh_cell: None,
    }];

    // `measResultNeighCells` is a CHOICE, so a report carries NR results or E-UTRA
    // results and never both (TS 38.331 §5.5.5). An E-UTRA report is a B1/B2
    // report; anything else is intra-NR.
    let (neigh_freq_results, eutra_neigh_results) = if report.eutra_neighbor_cells.is_empty() {
        let nr = if report.neighbor_cells.is_empty() {
            Vec::new()
        } else {
            vec![MeasResult2Nr {
                ssb_frequency_arfcn: None,
                ref_freq_csi_rs: None,
                meas_result_list: report.neighbor_cells.iter().map(meas_result_nr).collect(),
            }]
        };
        (nr, Vec::new())
    } else {
        (
            Vec::new(),
            report
                .eutra_neighbor_cells
                .iter()
                .map(|c| {
                    MeasResultEutra::with_rsrp(
                        c.cell.pci,
                        // An E-UTRA neighbour with no RSRP reports range 0, which
                        // TS 36.133 defines as "below -140 dBm" -- the honest value
                        // for a cell the UE detected but could not measure.
                        c.rsrp
                            .map_or(0, |dbm| dbm_to_eutra_rsrp_range(f64::from(dbm))),
                    )
                })
                .collect(),
        )
    };

    encode_measurement_report(&MeasurementReportParams {
        meas_id: report.meas_id,
        serv_freq_results,
        neigh_freq_results,
        eutra_neigh_results,
        enhanced_quantities: None,
    })
}

impl RrcTask {
    pub fn new(task_base: UeTaskBase) -> Self {
        // Get HPLMN from config
        let hplmn = task_base.config.hplmn;
        let selected_plmn = CellPlmn::new(hplmn.mcc, hplmn.mnc, hplmn.long_mnc);

        let mut cell_selector = CellSelector::new();
        cell_selector.set_selected_plmn(Some(selected_plmn));
        // SNPN (Rel-17, TS 23.501 §5.30): when configured, gate cell selection
        // on the SNPN NID so only the matching SNPN cell is selectable.
        let snpn = task_base.config.snpn_config.as_ref();
        cell_selector
            .set_required_nid(snpn.and_then(nextgsim_common::config::SnpnConfig::nid_value));

        Self {
            task_base,
            state_machine: RrcStateMachine::new(),
            cell_selector,
            measurement_manager: MeasurementManager::new(),
            handover_manager: HandoverManager::new(),
            pdu_id_counter: 0,
            serving_cell_id: None,
            reported_serving_measurement: None,
            reported_serving_cell: None,
            initial_nas_pdu: None,
            initial_nas_nssai: Vec::new(),
            establishment_cause: 3, // mo-Data
            last_cell_selection: None,
            last_camp_category: None,
            is_selection_awaited: false,
            ntn_timing: None,
            serving_ntn: None,
            ntn_no_place_logged: false,
            access_control: AccessControl::default(),
            access_identities: AccessIdentities::default(),
            nas_access_attempt: AccessCategory::MO_SIGNALLING,
            reestablishment_proc: ReestablishmentProcedure::new(),
            reestablishment_awaiting_sib1: None,
            handover_awaiting_sib1: None,
            pinned_frame: None,
            // Starts on the TS 38.331 §7.1.1 defaults and is replaced by the serving cell's
            // broadcast `ue-TimersAndConstants` when SIB1 arrives.
            rlf_detector: RlfDetector::new(),
            resume_proc: ResumeProcedure::new(),
            inactive: None,
            suspended_in_cell_identity: None,
            as_security: None,
            inactive_as_security: None,
            srb1_pdcp: None,
            srb1_suspended_for_reestablishment: false,
            srb2: None,
            held_uplink_nas: Vec::new(),
            security_before_resume: None,
            as_ncc: 0,
            kamf: None,
            nh_chain: None,
            keyed_drbs: Vec::new(),
            drb_sessions: Default::default(),
            handover_source: None,
            handover_awaiting_nas: None,
            handover_attempt: 0,
            pending_kgnb: None,
            nia0_allowed: false,
            security_mode_kgnb: None,
            srb1_config: None,
            rrc_setup_transaction_id: None,
            t300_deadline: None,
            t302_deadline: None,
            barring_informed: AccessCategories::NONE,
            nas_resume_barred: AccessCategories::NONE,
            pending_rna_update: false,
            resume_awaiting_cell: None,
            t300_duration_ms: T300_DEFAULT_MS,
            fallback_nas_deadline: None,
            cells_with_broadcast_si: std::collections::HashSet::new(),
            cells_with_broadcast_sib1: std::collections::HashSet::new(),
            cells_waiting_for_sib1: std::collections::HashMap::new(),
            broadcast_log: BroadcastLog::default(),
            warnings: WarningReceiver::default(),
            #[cfg(test)]
            si_change_lines: Vec::new(),
            cond_reconfig: CondReconfigStore::new(),
            cho_transaction_id: 0,
            paging_s_tmsi: None,
            paging_monitoring: PagingMonitoring::Normal,
            cells_with_extended_drx: std::collections::HashSet::new(),
            registered_identity: None,
            setup_request_s_tmsi: None,
            configured_scells: std::collections::BTreeMap::new(),
            granted_sl_config: None,
            #[cfg(feature = "sidelink")]
            srap: None,
            #[cfg(feature = "sidelink")]
            srap_relay_remote_ids: std::collections::HashMap::new(),
            #[cfg(feature = "sidelink")]
            srap_own_local_id: None,
            #[cfg(feature = "sidelink")]
            relayed_uplink_octets: 0,
            #[cfg(feature = "sidelink")]
            relayed_uplink_pdus: 0,
            #[cfg(feature = "sidelink")]
            sent_sl_interest: None,
        }
    }

    /// Returns the SRB1 configuration recorded from the RRCSetup, if the
    /// serving gNB established SRB1 (Wave-6 C2, TS 38.331 §5.3.5.6.3).
    pub fn srb1_config(&self) -> Option<&Srb1Config> {
        self.srb1_config.as_ref()
    }

    /// Installs the AS security context (called once the AS Security Mode
    /// procedure derives KRRCint). Enables re-establishment with a real
    /// ShortMAC-I per TS 38.331 §5.3.7.4.
    pub fn set_as_security_context(&mut self, ctx: AsSecurityContext) {
        self.as_security = Some(ctx);
    }

    /// Installs the KgNB derived by the NAS plane once NAS security is active
    /// (TS 33.501 §6.9.4.1). The AS SecurityModeCommand handler consumes it to
    /// derive the RRC keys (Wave-6 I5). Called via `RrcMessage::AsSecurityKey`.
    pub fn set_pending_kgnb(&mut self, kgnb: [u8; 32]) {
        self.pending_kgnb = Some(kgnb);
    }

    /// Installs the K_AMF in use by the NAS: the root of the NH chain (#325, TS 33.501
    /// Annex A.10) of the next AS SecurityModeCommand or key change.
    /// Called via `RrcMessage::AsSecurityKey` alongside the KgNB.
    pub fn set_kamf(&mut self, kamf: [u8; 32]) {
        self.kamf = Some(kamf);
    }

    /// Installs the KgNB for a key change with keySetChangeIndicator true (TS 33.501
    /// §6.9.4.4, #941). Called via `RrcMessage::AsSecurityKey` alongside the KgNB.
    pub fn set_security_mode_kgnb(&mut self, kgnb: Option<[u8; 32]>) {
        self.security_mode_kgnb = kgnb;
    }

    /// Sets whether the AS may use NIA0 (TS 33.501 §6.7.3.6, #1080). Called via
    /// `RrcMessage::AsSecurityKey` alongside the KgNB.
    pub fn set_nia0_allowed(&mut self, is_allowed: bool) {
        self.nia0_allowed = is_allowed;
    }

    /// `KgNB*` for a target that signals `ncc` (TS 33.501 §6.9.2.3.3, §6.11,
    /// Annex A.10/A.11; #325).
    ///
    /// - The same NCC as the current KgNB's: **horizontal**, from the current
    ///   KgNB (`current_kgnb`).
    /// - Another NCC: **vertical**. The UE "shall firstly synchronize the locally
    ///   kept NH parameter": it advances its NH chain, NH = KDF(K_AMF,
    ///   SYNC-input) with the KgNB of the AS SecurityModeCommand as the first
    ///   SYNC-input and the previous NH after that, until its NCC is the
    ///   signalled one (NCC counts modulo 8), and keys `KgNB*` from that NH.
    ///
    /// Returns `KgNB*` and the chain to commit once the caller accepts it.
    /// Refused when a vertical derivation has no K_AMF or chain to start from.
    fn kgnb_star_for(&self, ncc: u8, pci: u16, current_kgnb: &[u8; 32]) -> Result<NewKgnb, String> {
        use nextgsim_crypto::kdf::derive_kgnb_star;
        let arfcn = self.task_base.config.dl_arfcn;
        let ncc = ncc % 8;
        if ncc == self.as_ncc {
            return Ok((derive_kgnb_star(current_kgnb, pci, arfcn), None));
        }
        let Some(chain) = self.nh_chain else {
            return Err("no NH chain: AS security was never activated".to_string());
        };
        let chain = chain.advanced_to(ncc)?;
        Ok((derive_kgnb_star(&chain.nh, pci, arfcn), Some(chain)))
    }

    /// `KgNB*` and the NH chain for a handover command's `masterKeyUpdate`
    /// (TS 38.331 §5.3.5.7).
    ///
    /// - keySetChangeIndicator false: [`Self::kgnb_star_for`].
    /// - keySetChangeIndicator true (#941): from the KgNB of the K_AMF that the latest
    ///   NAS security mode procedure, or the NAS container of this command (#1041), took
    ///   into use, associated with NCC 0 (TS 33.501 §6.9.4.4). A new NH chain starts there.
    ///
    /// `Ok(None)` without AS security: there is no key to update. `Err` when the UE
    /// cannot comply with the update.
    fn handover_key(&self, update: KeyUpdate, target_pci: u32) -> Result<Option<NewKgnb>, String> {
        use nextgsim_crypto::kdf::derive_kgnb_star;
        let Some(current) = self.as_security.as_ref() else {
            warn!(
                "Handover carries a masterKeyUpdate but this UE has no AS security \
                 context, so there is no KgNB to chain from"
            );
            return Ok(None);
        };
        let pci = (target_pci % 1008) as u16;
        let ncc = update.next_hop_chaining_count;
        if !update.key_set_change {
            return self.kgnb_star_for(ncc, pci, &current.kgnb).map(Some);
        }
        let Some(kgnb) = self.security_mode_kgnb else {
            return Err("no KgNB of a NAS security mode procedure".to_string());
        };
        let chain = NhChain {
            kamf: self.kamf,
            nh: kgnb,
            ncc: 0,
        }
        .advanced_to(ncc % 8)?;
        let arfcn = self.task_base.config.dl_arfcn;
        Ok(Some((derive_kgnb_star(&chain.nh, pci, arfcn), Some(chain))))
    }

    /// Re-installs the user-plane keys of every DRB keyed so far, from the
    /// current AS context (#325): a re-key changes K_UPenc / K_UPint, and a DRB
    /// that survives it would otherwise keep the old keys while the network
    /// uses the new ones.
    #[allow(clippy::unused_async)]
    async fn rekey_drbs(&mut self) {
        #[cfg(feature = "up-security")]
        {
            use nextgsim_pdcp::{PdcpSecurity, UpSecurity, DIRECTION_UPLINK};
            let Some(as_ctx) = self.as_security.clone() else {
                return;
            };
            for (psi, drb_id, integrity) in self.keyed_drbs.clone() {
                let security = match UpSecurity::new(
                    as_ctx.k_up_enc,
                    as_ctx.k_up_int,
                    as_ctx.ciphering_algorithm.id(),
                    integrity.then(|| as_ctx.integrity_algorithm.id()),
                ) {
                    Ok(sec) => sec,
                    Err(e) => {
                        error!("Refusing to re-key DRB {drb_id} (PSI {psi}): {e}");
                        continue;
                    }
                };
                info!("DRB {drb_id} (PSI {psi}): re-keyed with the new K_UPenc/K_UPint");
                let msg = RlsMessage::InstallDrbSecurity {
                    psi,
                    drb_id: i32::from(drb_id),
                    security: Some(Box::new(PdcpSecurity {
                        security,
                        bearer: drb_id.saturating_sub(1),
                        tx_direction: DIRECTION_UPLINK,
                    })),
                };
                if let Err(e) = self.task_base.rls_tx.send(msg).await {
                    error!("Failed to re-key DRB {drb_id}: {e}");
                }
            }
        }
    }

    /// Installs (or, with `None`, deletes) the 5G-S-TMSI the AS matches PCCH
    /// paging records against. Called via `RrcMessage::PagingIdentity` when the
    /// NAS plane is assigned or drops a 5G-GUTI (TS 24.501 §9.11.3.4).
    ///
    /// Public because it is a real message-handler entry point also driven
    /// directly by the in-process paging harness
    /// (`tests/src/paging_mt_service_request.rs`).
    pub fn set_paging_identity(&mut self, s_tmsi: Option<[u8; FIVE_G_S_TMSI_LEN]>) {
        match s_tmsi {
            Some(_) => debug!("Paging identity installed"),
            None => debug!("Paging identity deleted"),
        }
        self.paging_s_tmsi = s_tmsi;
    }

    /// Installs when the UE listens for a page in RRC_IDLE. Called via
    /// `RrcMessage::PagingMonitoring`, and by the in-process paging harness.
    pub fn set_paging_monitoring(&mut self, monitoring: PagingMonitoring) {
        match monitoring {
            PagingMonitoring::Normal => info!("Listening for pages in each DRX cycle"),
            PagingMonitoring::Extended(drx) => info!("Listening for pages in extended DRX: {drx}"),
            PagingMonitoring::Off => info!("Not listening for pages: MICO mode"),
        }
        self.paging_monitoring = monitoring;
    }

    /// Returns the installed AS security context, if AS security has been
    /// activated (test/observability hook, Wave-6 I5; the in-process cross-end
    /// test in `tests/src/rrc_handshake.rs` checks a re-derived key with it).
    #[cfg(any(test, feature = "testing"))]
    pub fn as_security(&self) -> Option<&AsSecurityContext> {
        self.as_security.as_ref()
    }

    /// Handle the AS SecurityModeCommand (TS 38.331 §5.3.4, TS 33.501 §6.7):
    /// derive K_RRCint/K_RRCenc from the pending KgNB and the gNB-selected
    /// algorithms (byte-identical to the gNB's own `derive_rrc_up_key`),
    /// install the AS security context, and reply SecurityModeComplete on SRB1.
    ///
    /// Fail-closed (TS 33.501 §6.7.2): with no integrity algorithm, an
    /// unsupported cipher (NEA3 has no keystream in the sim), or no KgNB yet,
    /// the UE does NOT activate AS security and sends no SecurityModeComplete
    /// (the network's SMC transaction times out). Only reached when the
    /// `UeConfig::as_security_enabled` wire gate is on.
    async fn handle_as_security_mode_command(
        &mut self,
        smc: SecurityModeCommandData,
        protected_bytes: &[u8],
        mac_i: [u8; 4],
    ) {
        let tid = smc.rrc_transaction_id;

        // Integrity protection is mandatory for AS security.
        let Some(integ_alg) = smc.security_algorithms.integrity_algorithm else {
            warn!(
                "AS SecurityModeCommand (tid {tid}) carries no integrity algorithm; not activating"
            );
            return;
        };
        let integrity = IntegrityAlgorithm::from(integ_alg);
        let ciphering = CipheringAlgorithm::from(smc.security_algorithms.ciphering_algorithm);

        // NEA3 is accepted. It used to be refused here with "unsupported
        // keystream", on the strength of a comment that was never true:
        // `zuc::nea3_encrypt` is complete and `nextgsim-nas` has used it for NAS
        // ciphering all along (issue #31, criterion 6). Refusing it aborted
        // activation against any peer that legitimately selected NEA3, which both
        // ends advertise.

        let Some(kgnb) = self.pending_kgnb else {
            warn!(
                "AS SecurityModeCommand (tid {tid}) received before KgNB is available \
                 (NAS security not active?); not activating (TS 33.501 §6.7)"
            );
            return;
        };

        let ctx =
            AsSecurityContext::derive_from_kgnb(&kgnb, ciphering, integrity, AS_SECURITY_C_RNTI);
        // TS 33.501 §6.9.2.1.1: the KgNB of an initial AS security context "is then
        // considered to be associated with a virtual NH parameter with NCC value
        // equal to zero". It is the SYNC-input of NH(1) (Annex A.10, #325).
        let chain = NhChain {
            kamf: self.kamf,
            nh: kgnb,
            ncc: 0,
        };

        // TS 38.331 §5.3.4.2: verify the SecurityModeCommand's integrity with the
        // FRESHLY DERIVED K_RRCint before replying. On failure the UE continues
        // with its previous configuration and answers SecurityModeFailure
        // (§5.3.4.4).
        //
        // Before this, the command was accepted unverified: any peer that could put
        // bytes on SRB1 could activate AS security with keys of its choosing, and
        // the UE logged "AS security activated" for it.
        //
        // The SMC is integrity protected and NOT ciphered (§5.3.4.2), so the MAC-I
        // is verified over the plaintext with a null cipher — which is why the
        // integrity-only context below is built rather than reusing `ctx` whole.
        match self.verify_security_mode_command(&ctx, protected_bytes, mac_i) {
            Ok(()) => {}
            Err(e) => {
                warn!(
                    "AS SecurityModeCommand (tid {tid}) failed integrity verification \
                     ({e}); keeping the previous configuration and answering \
                     SecurityModeFailure (TS 38.331 §5.3.4.4)"
                );
                self.send_security_mode_failure(tid).await;
                return;
            }
        }

        info!(
            "AS security activated: integrity=NIA{}, ciphering=NEA{}, tid={}",
            integrity.id(),
            ciphering.id(),
            tid
        );
        self.set_as_security_context(ctx);
        self.as_ncc = 0;
        self.nh_chain = Some(chain);
        self.send_security_mode_complete(tid).await;
        // From here SRB1 is protected both ways (§5.3.4.3). The command took DL
        // COUNT 0 and the Complete UL COUNT 0.
        if as_security_enabled(&self.task_base.config) {
            self.srb1_pdcp = Some(Srb1Pdcp {
                tx_count: 1,
                rx_count: 1,
            });
        }
    }

    /// Records the **UE Inactive AS Context** keys from an SMC the UE is refusing
    /// on the wire, so a later RRC resume can compute its `resumeMAC-I`
    /// (TS 38.331 §5.3.13.3, issue #201).
    ///
    /// # Why an SMC this UE refuses still leaves keys behind
    ///
    /// Because wire protection and the `resumeMAC-I` are answered by different
    /// clauses. §5.3.4.2 makes an unprotected SecurityModeCommand
    /// non-compliant, and the caller answers `SecurityModeFailure` for it — this
    /// function does not change that, and it deliberately does **not** call
    /// `set_as_security_context`, so nothing starts protecting or verifying SRB1.
    /// What §5.3.13.3 needs is narrower: "the `K_RRCint` key in the UE Inactive AS
    /// Context and the previously configured integrity protection algorithm", fed
    /// to a MAC over `VarResumeMAC-Input` with COUNT/BEARER/DIRECTION all ones.
    /// That value rides in the `RRCResumeRequest1`'s own `resumeMAC-I` field; it is
    /// not PDCP protection of anything.
    ///
    /// The gNB holds the matching key either way — `activate_as_security`
    /// (nextgsim-gnb/src/ngap/task.rs) derives all four from `KgNB` at Initial
    /// Context Setup and hands `k_rrc_int` to its RRC task in
    /// `RrcMessage::AsSecurityForReestablishment` with **no**
    /// `as_security_enabled` check. So both ends already agreed on `K_RRCint`
    /// before this; the asymmetry was that the UE alone dropped its copy, which is
    /// what made every `ue-suspend` unresumable with `as_security_enabled: false`.
    ///
    /// # Why this changes no byte on the wire
    ///
    /// The wire gate protects PDU FRAMING, not key availability: with
    /// `as_security_enabled` off, `protect_dl_dcch` / `unprotect_ul_dcch`
    /// (nextgsim-gnb) and this UE's uplink path all return early before touching a
    /// PDU, and the UE has no uplink protection site at all. Those early returns
    /// read the CONFIG, never `self.as_security`, so a stored context cannot make
    /// them protect anything. The one field this writes, `inactive_as_security`, is
    /// read only by the resume path.
    ///
    /// `None` integrity is refused rather than defaulted: the algorithm identity is
    /// bound into the MAC, so guessing one produces a `resumeMAC-I` the network
    /// recomputes differently and reads as a forgery. NIA0 is refused as in
    /// [`Self::verify_security_mode_command`] (TS 33.501 §6.7.3.6).
    fn store_inactive_as_context(&mut self, smc: &SecurityModeCommandData) {
        let Some(integ_alg) = smc.security_algorithms.integrity_algorithm else {
            warn!(
                "Not recording inactive AS keys: the SecurityModeCommand named no \
                 integrity algorithm, and the algorithm identity is bound into the \
                 resumeMAC-I (TS 38.331 §5.3.13.3)"
            );
            return;
        };
        let Some(kgnb) = self.pending_kgnb else {
            // No KgNB means NAS security is not active, so there is nothing to
            // derive from. Reported rather than silent: this is the one remaining
            // way a resume can still be impossible, and a UE that could not
            // resume should say why.
            warn!(
                "Not recording inactive AS keys: no KgNB from the NAS plane yet \
                 (NAS security not active?), so no K_RRCint can be derived \
                 (TS 33.501 §6.7)"
            );
            return;
        };
        let integrity = IntegrityAlgorithm::from(integ_alg);
        if integrity == IntegrityAlgorithm::Nia0 && !self.nia0_allowed {
            warn!("Not recording inactive AS keys: NIA0 is not for this registration");
            return;
        }
        let ciphering = CipheringAlgorithm::from(smc.security_algorithms.ciphering_algorithm);
        // The SAME four derivations the gNB makes from the same KgNB (TS 33.501
        // Annex A.8), through the shared constructor — so the K_RRCint this stores
        // is byte-identical to the one the gNB will verify the resumeMAC-I with.
        // `AS_SECURITY_C_RNTI` is the C-RNTI both ends use (== the gNB's
        // `SIMULATED_C_RNTI`) and it is the third field of `VarResumeMAC-Input`.
        let ctx =
            AsSecurityContext::derive_from_kgnb(&kgnb, ciphering, integrity, AS_SECURITY_C_RNTI);
        info!(
            "Recorded the UE Inactive AS Context (integrity=NIA{}, ciphering=NEA{}): \
             SRB1 stays UNPROTECTED, but an RRC resume can now compute its \
             resumeMAC-I (TS 38.331 §5.3.13.3)",
            integrity.id(),
            ciphering.id()
        );
        self.inactive_as_security = Some(ctx);
    }

    /// Verifies a SecurityModeCommand's MAC-I with the freshly derived
    /// `K_RRCint` (TS 38.331 §5.3.4.2, issue #31 criterion 3).
    ///
    /// The SMC is integrity protected but **not ciphered**, so the check is run
    /// with a null cipher over the plaintext. A `Nia0` command is refused, because its
    /// MAC of zeros proves nothing, except when the NAS uses NIA0 too: "The UE shall
    /// under no other circumstances accept selection of null integrity algorithm as the
    /// AS integrity protection algorithm" (TS 33.501 §6.7.3.6).
    fn verify_security_mode_command(
        &self,
        ctx: &AsSecurityContext,
        protected_bytes: &[u8],
        mac_i: [u8; 4],
    ) -> Result<(), AsSecurityError> {
        if ctx.integrity_algorithm == IntegrityAlgorithm::Nia0 && !self.nia0_allowed {
            return Err(AsSecurityError::IntegrityCheckFailed);
        }
        // Integrity-only: the SMC is not ciphered, so the verifying context uses
        // NEA0 whatever cipher the command selected for later PDUs.
        let integrity_only = AsSecurityContext {
            ciphering_algorithm: CipheringAlgorithm::Nea0,
            ..ctx.clone()
        };
        let expected = integrity_only.compute_rrc_mac_i(
            SMC_PDCP_COUNT,
            SRB1_BEARER,
            DIRECTION_DOWNLINK,
            protected_bytes,
        );
        if expected == mac_i {
            Ok(())
        } else {
            Err(AsSecurityError::IntegrityCheckFailed)
        }
    }

    /// Sends a `SecurityModeFailure` (UL-DCCH, SRB1, TS 38.331 §5.3.4.4).
    ///
    /// Unprotected, deliberately: the UE has just established that it cannot agree
    /// with the gNB on keys, so protecting the refusal with those keys would make
    /// it unverifiable too.
    async fn send_security_mode_failure(&mut self, tid: u8) {
        match encode_security_mode_failure(&SecurityModeFailureParams {
            rrc_transaction_id: tid,
        }) {
            Ok(pdu) => {
                warn!("Sending AS SecurityModeFailure (tid={tid})");
                self.send_uplink_rrc(RrcChannel::UlDcch, OctetString::from_slice(&pdu))
                    .await;
            }
            Err(e) => error!("Failed to encode SecurityModeFailure: {e}"),
        }
    }

    /// Build and send the RRC SecurityModeComplete (UL-DCCH, SRB1) echoing the
    /// SecurityModeCommand transaction id (TS 38.331 §5.3.4.3).
    async fn send_security_mode_complete(&mut self, tid: u8) {
        match encode_security_mode_complete(&SecurityModeCompleteParams {
            rrc_transaction_id: tid,
        }) {
            Ok(mut bytes) => {
                // TS 38.331 §5.3.4.3: integrity protection applies immediately,
                // "including the SecurityModeComplete message", while ciphering
                // starts after it, "except for the SecurityModeComplete message
                // which is sent unciphered". So: MAC-I at UL COUNT 0, no cipher.
                // Sent before `srb1_pdcp` is set, so the generic uplink path does
                // not protect it a second time (#285).
                let wire_protection = as_security_enabled(&self.task_base.config);
                if let (true, Some(ctx)) = (wire_protection, self.as_security.as_ref()) {
                    match ctx.srb_security() {
                        Ok(srb) => {
                            bytes = srb.protect_integrity_only(
                                SMC_COMPLETE_PDCP_COUNT,
                                SRB1_BEARER,
                                DIRECTION_UPLINK,
                                &bytes,
                            );
                        }
                        Err(e) => {
                            error!("SecurityModeComplete not sent: {e}");
                            return;
                        }
                    }
                }
                info!("Sending AS SecurityModeComplete (tid={tid}), integrity protected");
                self.send_uplink_rrc(RrcChannel::UlDcch, OctetString::from_slice(&bytes))
                    .await;
            }
            Err(e) => error!("Failed to encode SecurityModeComplete: {e}"),
        }
    }

    /// Get the next PDU ID for RRC message tracking
    fn next_pdu_id(&mut self) -> u32 {
        self.pdu_id_counter = self.pdu_id_counter.wrapping_add(1);
        if self.pdu_id_counter == 0 {
            self.pdu_id_counter = 1;
        }
        self.pdu_id_counter
    }

    /// Check if the given cell is the active serving cell
    fn is_active_cell(&self, cell_id: i32) -> bool {
        self.serving_cell_id == Some(cell_id)
    }

    /// Perform the RRC cycle (cell selection in idle, measurements in connected)
    ///
    /// Public because it is a real message-handler entry point
    /// (`RrcMessage::TriggerCycle`) also driven directly by the in-process
    /// strict-peer harness (`tests/src/rrc_handshake.rs`, Wave-6 C3).
    pub async fn perform_cycle(&mut self) {
        match self.state_machine.state() {
            RrcState::Idle => {
                self.perform_cell_selection().await;
            }
            RrcState::Inactive => {
                // Cell selection first, then the RNAU check, so a reselection that
                // crossed the RAN Notification Area is acted on in the same tick it
                // happened rather than the next one (TS 38.304 §5.5, issue #38).
                self.perform_cell_selection().await;
                // `now` is passed rather than read inside, so a test can drive `t380`
                // to its boundary without waiting minutes for it -- the same rule the
                // PDCP entity and `InactiveContext` follow.
                self.check_rnau(tokio::time::Instant::now().into_std())
                    .await;
            }
            RrcState::Connected => {
                // A handover still trying to reach its target gets another attempt before
                // anything else this tick (TS 38.331 §5.3.5.8.3). Before the measurements,
                // because a handover that completes here changes the serving cell those
                // measurements are relative to.
                self.retry_handover_synchronization().await;
                // In connected state, perform measurements for handover
                self.perform_measurements().await;
                // Radio-link monitoring (TS 38.331 §5.3.10.3, issue #168). AFTER the
                // measurements, so the indication is derived from this tick's level rather
                // than the previous one. Produces the in-sync/out-of-sync indications only;
                // T310's expiry is declared by `check_guard_timers`, with the other guards.
                self.evaluate_radio_link_quality();
            }
        }
        self.report_serving_cell().await;
        // The UE NWDAF reporter's production producer (#459): one serving-cell
        // measurement per cycle, in every state, once a cell is selected.
        #[cfg(feature = "nextgsim-nwdaf")]
        self.report_serving_measurement_to_nwdaf();
    }

    /// Hands the serving cell's latest RSRP to the NWDAF reporter (#459).
    ///
    /// Nothing is sent before a cell is selected or measured, and nothing is
    /// made up: RSRQ and SINR stay `None` because the RLS channel model yields
    /// one received power, and position and velocity stay `None` because the RRC
    /// task does not track the UE's motion. `try_send`, because RRC must never
    /// wait on analytics; a full or closed inbox drops the report.
    #[cfg(feature = "nextgsim-nwdaf")]
    fn report_serving_measurement_to_nwdaf(&self) {
        let Some(ref sixg) = self.task_base.sixg else {
            return;
        };
        // The level the RLS reported for the serving cell, which the cell
        // selector holds from the first heartbeat ack on; the measurement
        // manager only learns a cell once its level changes.
        let Some(rsrp) = self
            .serving_cell_id
            .and_then(|cell_id| self.cell_selector.get_cell(cell_id))
            .map(|cell| cell.dbm)
        else {
            return;
        };
        let msg = NwdafReporterMessage::ReportMeasurement {
            rsrp: rsrp as f32,
            rsrq: None,
            sinr: None,
            position: None,
            velocity: None,
            timestamp_ms: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0),
        };
        if let Err(mpsc::error::TrySendError::Full(_)) = sixg.nwdaf_reporter_tx.try_send(msg) {
            debug!("NWDAF reporter inbox full, serving-cell measurement dropped");
        }
    }

    /// Clears the `CELL_SELECTION_INTERVAL_MS` throttle so the next
    /// [`Self::perform_cycle`] re-evaluates immediately.
    ///
    /// Test-only. `perform_cell_selection` deliberately rate-limits itself, so
    /// without this a reselection test would have to sleep for the interval
    /// between every signal change — and a test that sleeps for real time is the
    /// kind that becomes flaky under load. The alternative was to make the
    /// interval configurable in production for a test's benefit, which is worse.
    #[cfg(test)]
    fn force_cell_selection_now(&mut self) {
        self.last_cell_selection = None;
    }

    /// Perform cell selection
    async fn perform_cell_selection(&mut self) {
        // Check if enough time has passed since last selection
        if let Some(last) = self.last_cell_selection {
            if last.elapsed() < Duration::from_millis(CELL_SELECTION_INTERVAL_MS) {
                return;
            }
        }
        self.last_cell_selection = Some(Instant::now());

        for cell_id in self.cells_without_sib1(tokio::time::Instant::now()) {
            warn!(
                "Cell {cell_id} is heard but has sent no SIB1 for {} s, so this UE does not use \
                 it. SIB1 is needed with as_security_enabled or require_broadcast_sib1 on; the \
                 gNB sends it when its si_broadcast_period_ms is not 0",
                SIB1_WAIT_LOGGED_AFTER.as_secs()
            );
        }

        // Run cell selection algorithm
        let selection = self.cell_selector.perform_cell_selection();
        let camp = self.cell_selector.current_cell().cloned();
        let category = camp.as_ref().map(|camp| camp.category);
        // The same cell can become a suitable one, as when its tracking area is no longer
        // forbidden. NAS has to know: the UE gets normal service there (#1081). It is not told
        // during the cell search of a re-establishment, so a later round has to do it.
        let is_nas_told = self.reestablishment_proc.state() != ReestablishmentState::CellSearch;
        if !is_nas_told && category == Some(CellCategory::AcceptableCell) {
            // "Upon selecting a suitable NR cell" (TS 38.331 §5.3.7.3): the search goes on, and
            // T311 ends it (#1109). The UE camps on this cell once it is in RRC_IDLE.
            debug!("Re-establishment: the cell found is not a suitable one");
            self.cell_selector.clear_camp();
            return;
        }
        let becomes_suitable = is_nas_told
            && self.last_camp_category == Some(CellCategory::AcceptableCell)
            && category == Some(CellCategory::SuitableCell);
        if is_nas_told {
            self.last_camp_category = category.or(self.last_camp_category);
        }
        // So does a NAS that has selected a PLMN, whatever the camp is (#1107).
        let is_awaited = is_nas_told && self.is_selection_awaited;
        let is_news = becomes_suitable || is_awaited;
        if let Some(selected_cell) = selection.or(camp.filter(|_| is_news)) {
            let old_cell = self.serving_cell_id;
            let old_tai = self.get_current_tai();

            // Update serving cell
            self.serving_cell_id = Some(selected_cell.cell_id);

            info!(
                "Cell selection complete: cell_id={}, plmn={}, tac={}, category={:?}",
                selected_cell.cell_id,
                selected_cell.plmn,
                selected_cell.tac,
                selected_cell.category
            );

            // Notify RLS of the new serving cell. Not when the selection only
            // re-confirmed the cell RLS already serves: the §5.2.6 selection on an
            // RRCRelease (`select_cell_on_leaving_connected`) clears the selector's
            // camp, so it reports a pick of the same cell as a change too.
            if old_cell != Some(selected_cell.cell_id) {
                if let Err(e) = self
                    .task_base
                    .rls_tx
                    .send(RlsMessage::AssignCurrentCell {
                        cell_id: selected_cell.cell_id,
                    })
                    .await
                {
                    error!("Failed to notify RLS of cell change: {}", e);
                }
            }

            // A re-establishment searching for a cell (T311) re-establishes on this
            // one; NAS is not involved unless that fails (TS 38.331 §5.3.7.3, #264).
            if self.reestablishment_proc.state() == ReestablishmentState::CellSearch {
                if self.cell_has_sib1(selected_cell.cell_id) {
                    self.send_reestablishment_request(selected_cell.cell_id)
                        .await;
                } else {
                    info!(
                        "Re-establishment: cell {} selected, waiting for its SIB1 before the \
                         request (TS 38.331 §5.3.7.3)",
                        selected_cell.cell_id
                    );
                    self.reestablishment_awaiting_sib1 = Some(selected_cell.cell_id);
                }
                return;
            }

            // If the cell changed, or its category for the better, or NAS waits, notify NAS
            if old_cell != Some(selected_cell.cell_id) || is_news {
                self.is_selection_awaited = false;
                self.report_cell_to_nas(old_tai, selected_cell.plmn, selected_cell.category)
                    .await;
            }
            self.resume_on_selected_cell().await;
        }
    }

    /// Start the resume that has waited for a cell (#1095). It is an access attempt on
    /// this cell, so it takes the access barring check here (TS 38.331 §5.3.13.2).
    async fn resume_on_selected_cell(&mut self) {
        let Some(cause) = self.resume_awaiting_cell.take() else {
            return;
        };
        if cause == ResumeCause::RnaUpdate {
            self.start_rna_update().await;
            return;
        }
        let category = self.nas_access_attempt;
        if let Some(barred) = self.check_access(category) {
            info!("The resume that waited for a cell is barred ({category})");
            self.initial_nas_pdu = None;
            self.report_resume_failure_barred(barred, category).await;
            return;
        }
        self.initiate_resume(cause).await;
    }

    /// Tell NAS of the serving cell, in place of the one in `previous_tai`.
    async fn report_cell_to_nas(
        &self,
        previous_tai: nextgsim_common::types::Tai,
        plmn: super::cell_selection::Plmn,
        cell_category: CellCategory,
    ) {
        let message = NasMessage::ActiveCellChanged {
            previous_tai,
            serving_tai: self.get_current_tai(),
            // Report the PLMNs the UE can currently see so NAS can run TS 23.122 §4.4.3
            // selection over the real radio rather than a hardcoded home-PLMN list.
            available_plmns: self.cell_selector.available_plmns(),
            // The cell's own PLMN from its SIB1, which is what makes the REGISTERED PLMN
            // knowable (issue #49).
            serving_plmn: Some(plmn),
            // TS 38.304 §4.4: a SUITABLE cell gives normal service, an ACCEPTABLE one only
            // limited service. NAS decides which registration to attempt from this (#50).
            cell_category,
        };
        if let Err(e) = self.task_base.nas_tx.send(message).await {
            error!("Failed to notify NAS of cell change: {}", e);
        }
    }

    /// Tell NAS of the cell that a handover or a re-establishment led to, once its SIB1 is there:
    /// NAS registers when its TAI is not in the TAI list (TS 24.501 §5.5.1.3.2 a), TS 23.502
    /// §4.9.1.3.3 step 12).
    async fn report_connected_cell(
        &mut self,
        cell_id: i32,
        previous_tai: nextgsim_common::types::Tai,
    ) {
        self.handover_awaiting_sib1 = Some(cell_id).filter(|id| !self.cell_has_sib1(*id));
        let plmn = self.cell_selector.get_cell(cell_id).map(|c| c.sib1.plmn);
        if let (None, Some(plmn)) = (self.handover_awaiting_sib1, plmn) {
            let category = self.cell_selector.camp_category(cell_id);
            self.report_cell_to_nas(previous_tai, plmn, category).await;
        }
    }

    /// Get the current TAI (Tracking Area Identity)
    fn get_current_tai(&self) -> nextgsim_common::types::Tai {
        if let Some(cell_id) = self.serving_cell_id {
            if let Some(cell) = self.cell_selector.get_cell(cell_id) {
                return nextgsim_common::types::Tai {
                    plmn: Plmn::new(
                        cell.sib1.plmn.mcc,
                        cell.sib1.plmn.mnc,
                        cell.sib1.plmn.long_mnc,
                    ),
                    tac: cell.sib1.tac,
                };
            }
        }
        nextgsim_common::types::Tai::default()
    }

    /// Perform measurements for handover (in connected state)
    async fn perform_measurements(&mut self) {
        // Update measurement manager with serving cell
        self.measurement_manager
            .set_serving_cell(self.serving_cell_id);

        // Update measurements from cell selector
        let cells = self.cell_selector.cells();
        for (&cell_id, cell) in cells.iter() {
            self.measurement_manager
                .update_measurement(cell_id, cell.dbm);
            // The real PCI, so a MeasurementReport names the cell the gNB knows
            // (#324). It used to carry the local RLS index (0, 1, ...).
            if let Some(pci) = self.cell_selector.phys_cell_id_of(cell_id) {
                self.measurement_manager.set_phys_cell_id(cell_id, pci);
            }
        }

        // Inter-RAT (E-UTRA) measurements, for events B1/B2. Configured rather
        // than measured: RLS carries NR cells only.
        self.update_eutra_measurements();

        // Evaluate measurement events
        self.measurement_manager.evaluate_events();

        // Report the serving cell to NAS, which is where an LPP E-CID request is
        // answered from (issue #46).
        self.report_serving_cell_measurement().await;

        // Process any pending measurement reports
        let reports = self.measurement_manager.take_pending_reports();
        for report in reports {
            self.send_measurement_report(&report).await;
        }

        // Conditional reconfiguration evaluation (TS 38.331 §5.3.5.13.4): a
        // stored candidate whose execution condition has held for its
        // time-to-trigger executes without the network ordering it.
        self.evaluate_conditional_handover().await;
    }

    /// Evaluate the stored conditional reconfigurations and execute a triggered
    /// candidate (TS 38.331 §5.3.5.13.4, §5.3.5.13.5).
    ///
    /// Nothing happens while a handover is already in progress: the UE is between
    /// cells, and §5.3.5.13.5's selection is over candidates of the source cell.
    async fn evaluate_conditional_handover(&mut self) {
        if self.cond_reconfig.candidate_count() == 0 || self.handover_manager.is_in_progress() {
            return;
        }
        let Some(triggered) = self.cond_reconfig.evaluate(&self.measurement_manager) else {
            return;
        };
        let Some(source_cell_id) = self.serving_cell_id else {
            return;
        };

        info!(
            "Executing conditional handover: candidate {}/{} -> cell {}",
            triggered.id.config_id,
            triggered.id.candidate_index,
            triggered.candidate.target_cell.phys_cell_id
        );
        let command = handover_command_for(&triggered.candidate, self.cho_transaction_id);
        // §5.3.5.3: applying a reconfigurationWithSync releases every stored
        // candidate, whether or not the execution below succeeds -- they were
        // prepared by the source cell.
        self.cond_reconfig.clear();
        self.handle_handover_command(source_cell_id, command).await;
    }

    /// Stored conditional-reconfiguration candidates, for tests and status
    /// reporting.
    pub fn cho_candidate_count(&self) -> usize {
        self.cond_reconfig.candidate_count()
    }

    /// Send measurement report to the network via RRC
    async fn send_measurement_report(
        &mut self,
        report: &crate::rrc::measurement::MeasurementReport,
    ) {
        // A real UPER `MeasurementReport` on UL-DCCH (TS 38.331 §5.5.5,
        // issue #107). This used to be a hand-built byte format --
        // `[0x0B, meas_id, pci_hi, pci_lo, rsrp, n, ...]` -- whose own comment said
        // "In real implementation, this would be proper ASN.1 encoding", while
        // `nextgsim-rrc`'s complete `measurement_report` codec sat with zero
        // callers. The gNB's parser flips in the SAME change, or measurements
        // stop arriving.
        let pdu = match build_uper_measurement_report(report) {
            Ok(bytes) => OctetString::from_slice(&bytes),
            Err(e) => {
                // Not a silent drop: a report that cannot be encoded is a
                // measurement the network will never see, and the event that
                // triggered it has already been consumed.
                //
                // An inter-RAT (B1/B2) report used to reach here EVERY time: the
                // `measResultListEUTRA` arm of `measResultNeighCells` is past the
                // extension marker and upstream `asn1-codecs` 0.7.2 refused to
                // encode an extended CHOICE. #117 fixed that in the forked codec
                // under `vendor/`, so this arm is now a genuine encode failure
                // rather than a standing ceiling -- which is why the log no longer
                // names a specific cause it can no longer assume.
                error!(
                    "Failed to encode MeasurementReport (meas_id={}): {e}. The \
                     measurement is LOST.",
                    report.meas_id
                );
                return;
            }
        };
        // `triggered_cells` is the event's cellsTriggeredList (TS 38.331
        // §5.5.4.1); the neighbour list above leads with those cells, so the
        // count says how many of the reported neighbours the event fired on.
        info!(
            "Sending measurement report: meas_id={}, serving_rsrp={:?}, neighbors={}, triggered={}",
            report.meas_id,
            report.serving_cell.rsrp,
            report.neighbor_cells.len(),
            report.triggered_cells.len()
        );
        self.send_uplink_rrc(RrcChannel::UlDcch, pdu).await;
    }

    /// Apply a `measConfig` the network signalled (TS 38.331 §5.5.2, issue #170).
    ///
    /// Every A3 binding it carries replaces whatever the UE had under that `measId`
    /// — `MeasurementManager::add_config` inserts by `measId`, which is §5.5.2.5's
    /// "modify an existing entry" for free. Since the gNB signals `measId` 1, the
    /// hard-coded default [`Self::setup_default_measurements`] installs is what gets
    /// replaced, so the UE's A3 *reporting* trigger becomes the gNB's margin instead
    /// of a number it chose for itself.
    ///
    /// # No conversion happens here, deliberately
    ///
    /// `A3MeasConfigRead` is in the **signalled** units — whole-dB offset, 0.5 dB
    /// hysteresis — which are exactly the units `ReportTriggerConfig` works in. The
    /// conditional-handover path converts (`conditional_handover.rs`) because its
    /// container carries half-dB for *both*; this path has nothing to convert, and
    /// a round trip through dB here would introduce rounding the wire did not have.
    ///
    /// Returns how many bindings were installed, for the caller's log and for the
    /// tests: `0` means the message configured no A3 reporting, which is legal.
    fn apply_signalled_meas_config(&mut self, signalled: &AsnMeasConfig) -> usize {
        let bindings = read_a3_meas_configs(signalled);
        for binding in &bindings {
            info!(
                "Applying signalled measConfig: measId={}, a3Offset={} dB, \
                 hysteresis={} dB, timeToTrigger={} ms",
                binding.meas_id,
                f64::from(binding.a3_offset_half_db) / 2.0,
                f64::from(binding.hysteresis_half_db) / 2.0,
                binding.time_to_trigger_ms
            );
            self.measurement_manager.add_config(MeasConfig {
                meas_id: binding.meas_id,
                meas_object_id: binding.meas_object_id,
                report_config_id: binding.report_config_id,
                quantity: crate::rrc::measurement::MeasQuantity::SsRsrp,
                trigger_config: ReportTriggerConfig {
                    trigger_type: ReportTriggerType::Event(MeasEventType::A3),
                    threshold: None,
                    threshold1: None,
                    threshold2: None,
                    a3_offset: Some(i32::from(binding.a3_offset_half_db)),
                    a6_offset: None,
                    hysteresis: i32::from(binding.hysteresis_half_db),
                    time_to_trigger: u64::from(binding.time_to_trigger_ms),
                },
                // `reportAmount: infinity` is `None` on the wire and 0 here, which
                // is what `MeasConfig::report_amount`'s own doc calls infinite.
                report_amount: binding.report_amount.unwrap_or(0),
                report_interval: u64::from(binding.report_interval_ms),
                max_report_cells: binding.max_report_cells,
            });
        }
        if bindings.is_empty() {
            debug!(
                "The signalled measConfig configures no intra-NR A3 reporting; the \
                 UE's current measurement configuration is unchanged"
            );
        }
        bindings.len()
    }

    /// The dedicated sidelink configuration the network has granted, if any
    /// (TS 38.331 §5.8.3; issue #141).
    ///
    /// `Some` only after an `RRCReconfiguration` carrying an `sl-ConfigDedicatedNR-r16`
    /// `setup` was decoded, so this is the positive observable that distinguishes a real
    /// grant from a UE that assumed one. A UE must not transmit sidelink while this is
    /// `None`.
    /// Borrowed rather than returned by value since issue #190: `SlConfigDedicatedParams`
    /// carries the granted relay RLC channels, so it is no longer `Copy`.
    pub fn granted_sl_config(&self) -> Option<&SlConfigDedicatedParams> {
        self.granted_sl_config.as_ref()
    }

    /// Applies a signalled `sl-ConfigDedicatedNR` (TS 38.331 §5.3.5.3, §5.8.3).
    ///
    /// The three cases are distinct, and conflating any two would be a defect:
    ///
    /// * a **`setup`** installs the grant, replacing any previous one;
    /// * a **`release`** revokes it, so the UE must stop transmitting sidelink;
    /// * **absence** leaves it alone — §5.3.5.3 has the UE act only on IEs that are
    ///   present, and every reconfiguration this tree sent before issue #141 carried no
    ///   sidelink IE at all. Treating absence as a release would revoke the grant on the
    ///   next bearer reconfiguration.
    ///
    /// Returns whether the grant changed, for the caller's log and for the tests.
    fn apply_signalled_sl_config(
        &mut self,
        signalled: Option<SlConfigDedicatedParams>,
        released: bool,
    ) -> bool {
        match (signalled, released) {
            (Some(config), _) => {
                info!(
                    "Applying granted sl-ConfigDedicatedNR: t400={:?} ms, PHY/MAC/RLC \
                     config {}, SL-RNTI {:?}, {} relay RLC channel(s)",
                    config.t400_ms,
                    if config.phy_mac_rlc_config {
                        "present"
                    } else {
                        "absent"
                    },
                    config.sl_rnti,
                    config.sl_rlc_bearers.len()
                );
                let changed = self.granted_sl_config.as_ref() != Some(&config);
                self.granted_sl_config = Some(config);
                changed
            }
            (None, true) => {
                let had = self.granted_sl_config.is_some();
                if had {
                    info!(
                        "The network released this UE's sidelink configuration; PC5 \
                         transmission is no longer granted"
                    );
                }
                self.granted_sl_config = None;
                had
            }
            // Absent: §5.3.5.3 leaves what is not signalled untouched.
            (None, false) => false,
        }
    }

    /// Carries a remote UE's SRAP PDU on this relay's own Uu connection
    /// (TS 38.300 §16.12.2.1; issue #190).
    ///
    /// Sent on **SRB1**, the relay's existing uplink signalling channel, because that is the
    /// leg this simulator actually has: the relay's Uu connection is RLS/RRC, and there is
    /// no separate Uu relay RLC channel transport below it. TS 38.300 §16.12.2.1 puts the
    /// SRAP sublayer above RLC on the Uu hop, so a faithful implementation would submit to a
    /// numbered relay RLC channel — which this tree has no MAC multiplexing for. The
    /// **header and the adaptation are real**; the channel it rides is the one that exists.
    /// Stated here rather than implied, and carried in the docs-book row.
    ///
    /// Counted so a test can assert the relay really carried the traffic:
    /// [`RrcTask::relayed_uplink_octets`] is incremented only here.
    #[cfg(feature = "sidelink")]
    async fn handle_relayed_uplink(&mut self, remote_l2_id: u32, pdu: Vec<u8>) {
        info!(
            "Carrying {} octet(s) of relayed uplink from remote UE {remote_l2_id:#08x} on \
             this relay's Uu connection (TS 38.300 §16.12.2.1)",
            pdu.len()
        );
        self.relayed_uplink_octets += pdu.len() as u64;
        self.relayed_uplink_pdus += 1;
        self.send_uplink_rrc(RrcChannel::UlDcch, OctetString::from_slice(&pdu))
            .await;
    }

    /// Octets of relayed uplink this UE has carried on its own Uu connection as an L2
    /// UE-to-Network relay (issue #190).
    ///
    /// The positive observable at the relay's Uu boundary: non-zero only because a SRAP PDU
    /// reached `Self::handle_relayed_uplink`, which requires the sidelink task to have
    /// adapted it, which requires a network-signalled mapping.
    #[cfg(feature = "sidelink")]
    pub fn relayed_uplink_octets(&self) -> u64 {
        self.relayed_uplink_octets
    }

    /// How many relayed-uplink SRAP PDUs this UE has carried (issue #190).
    #[cfg(feature = "sidelink")]
    pub fn relayed_uplink_pdus(&self) -> u64 {
        self.relayed_uplink_pdus
    }

    /// The local Remote UE ID this UE's SRAP entity holds for `remote_l2_id`, if any
    /// (TS 38.300 §16.12.2.1; issue #190).
    ///
    /// The positive observable for the relay half: it is `Some` only because an
    /// `RRCReconfiguration` carrying an `sl-L2RelayUE-Config` was decoded and applied. A UE
    /// that assumed a relay configuration would have `None` here.
    #[cfg(feature = "sidelink")]
    pub fn srap_local_remote_ue_id(&self, remote_l2_id: u32) -> Option<u8> {
        let _ = remote_l2_id;
        // For a relay, the mapping is keyed by the LOCAL id the gNB assigned, and the
        // relay learns the pairing from the same IE. `srap_relay_remote_l2_ids` records it.
        self.srap_relay_remote_ids.get(&remote_l2_id).copied()
    }

    /// The local Remote UE ID this UE writes in its own SRAP headers, when the network has
    /// configured it as a **remote** UE (`sl-SRAP-ConfigRemote-r17`; issue #190).
    ///
    /// TS 38.300 §16.12.2.1: the remote UE *"obtains the local Remote ID from the gNB via
    /// Uu RRC messages"*. Without this it has no identity to put in a header, so this being
    /// `Some` is exactly what makes the remote UE able to transmit at all.
    #[cfg(feature = "sidelink")]
    pub fn srap_own_local_id(&self) -> Option<u8> {
        self.srap_own_local_id
    }

    /// The egress relay RLC channel this UE's SRAP entity maps `bearer` of the remote UE
    /// known as `local_remote_ue_id` onto (issue #190).
    #[cfg(feature = "sidelink")]
    pub fn srap_egress_for(
        &self,
        local_remote_ue_id: u8,
        bearer: nextgsim_rlc::srap::RemoteBearerId,
    ) -> Option<nextgsim_rlc::srap::EgressChannel> {
        self.srap
            .as_ref()?
            .remote_ue(local_remote_ue_id)?
            .egress_for(bearer)
    }

    /// How many remote UEs this UE's SRAP entity is configured for (issue #190).
    #[cfg(feature = "sidelink")]
    pub fn srap_remote_ue_count(&self) -> usize {
        self.srap
            .as_ref()
            .map_or(0, nextgsim_rlc::srap::SrapEntity::remote_ue_count)
    }

    /// **Adapts a remote UE's end-to-end PDCP PDU into a SRAP PDU** and says which egress
    /// relay RLC channel it goes to (TS 38.351; TS 38.300 §16.12.2.1; issue #190).
    ///
    /// Public so the relay's forwarding path and the 3-UE E2E drive the REAL entity this
    /// task configured from the wire, rather than a separately-built one that could pass
    /// while this configuration was wrong.
    ///
    /// `None` when no SRAP entity has been established, which is a UE the network has not
    /// configured for relay operation — such a UE must not adapt anything.
    #[cfg(feature = "sidelink")]
    pub fn srap_adapt(
        &mut self,
        local_remote_ue_id: u8,
        bearer: nextgsim_rlc::srap::RemoteBearerId,
        payload: &[u8],
    ) -> Option<nextgsim_rlc::srap::SrapDecision> {
        Some(
            self.srap
                .as_mut()?
                .adapt(local_remote_ue_id, bearer, payload),
        )
    }

    /// Reads a received SRAP PDU, correlating it to the remote UE and end-to-end bearer it
    /// belongs to (issue #190).
    #[cfg(feature = "sidelink")]
    pub fn srap_deliver<'a>(
        &self,
        pdu: &'a [u8],
    ) -> Option<Result<(nextgsim_rlc::srap::SrapHeader, &'a [u8]), nextgsim_rlc::RlcError>> {
        Some(self.srap.as_ref()?.deliver(pdu))
    }

    /// Applies a signalled `sl-L2RelayUE-Config` or `sl-L2RemoteUE-Config`
    /// (TS 38.331 §5.3.5.17; TS 38.351; issue #190).
    ///
    /// §5.3.5.17: *"if no SRAP entity has been established: establish a SRAP entity as
    /// specified in TS 38.351"*, then configure the signalled parameters into it. So the
    /// entity is created on first use and reconfigured thereafter, which is why a `release`
    /// removes the mappings rather than the entity — a UE reconfigured back into relay
    /// operation re-uses the entity it already established.
    ///
    /// The same three cases as [`Self::apply_signalled_sl_config`], for the same reason:
    /// absence leaves the configuration alone (§5.3.5.3 acts only on IEs that are present),
    /// so a bearer reconfiguration must not silently stop a relay relaying.
    ///
    /// **Validated against the granted relay RLC channels.** A mapping naming a Uu channel
    /// the network never configured in `sl-RLC-BearerToAddModList` is rejected rather than
    /// installed: the relay would otherwise submit a remote UE's traffic to a channel the
    /// gNB is not reading, which fails silently in exactly the way that is hardest to
    /// attribute. This is what makes `sl-RLC-BearerToAddModList` an IE that is *read*.
    ///
    /// Returns whether the SRAP configuration changed.
    #[cfg(feature = "sidelink")]
    async fn apply_signalled_relay_config(
        &mut self,
        relay: Option<nextgsim_rrc::procedures::sidelink_relay_config::L2RelayUeConfigParams>,
        relay_released: bool,
        remote: Option<nextgsim_rrc::procedures::sidelink_relay_config::L2RemoteUeConfigParams>,
        remote_released: bool,
    ) -> bool {
        use nextgsim_rlc::srap::{EgressChannel, SrapEntity};

        let mut changed = false;

        // Which Uu relay RLC channels the network granted. A mapping may only name one of
        // these; an empty set means none were granted, so no Uu mapping is installable.
        let granted_uu_channels: Vec<u8> = self
            .granted_sl_config
            .as_ref()
            .map(|c| {
                c.sl_rlc_bearers
                    .iter()
                    .filter_map(|b| u8::try_from(b.index).ok())
                    .collect()
            })
            .unwrap_or_default();

        if let Some(relay) = relay {
            let srap = self.srap.get_or_insert_with(SrapEntity::new);
            for remote_ue in &relay.remote_ues {
                // Rebuilt rather than installed as received, so a mapping naming a channel
                // the network did not grant is dropped and the rest still applies.
                let mut usable =
                    nextgsim_rlc::srap::RemoteUeMapping::new(remote_ue.srap.local_remote_ue_id);
                for (bearer, egress) in remote_ue.srap.bearers() {
                    match egress {
                        EgressChannel::Uu(channel) if !granted_uu_channels.contains(&channel) => {
                            warn!(
                                "Refusing a SRAP mapping for remote UE {:#08x} bearer {bearer}: \
                                 Uu relay RLC channel {channel} is not among the granted \
                                 channels {granted_uu_channels:?}",
                                remote_ue.remote_l2_id
                            );
                        }
                        usable_egress => usable.map_bearer(bearer, usable_egress),
                    }
                }
                info!(
                    "Establishing SRAP relay mapping for remote UE {:#08x}: local Remote UE \
                     ID {}, {} bearer(s)",
                    remote_ue.remote_l2_id,
                    usable.local_remote_ue_id,
                    usable.mapped_bearer_count()
                );
                let local_id = usable.local_remote_ue_id;
                self.srap_relay_remote_ids
                    .insert(remote_ue.remote_l2_id, local_id);
                srap.configure_remote_ue(usable);
                changed = true;

                // **Push the mapping to the sidelink task**, which is what carries PC5
                // traffic and therefore what needs the SRAP entity. Without this the
                // mapping would live only here, in a task that never sees a relayed
                // payload — "correct but unreachable", which is this tree's most common
                // defect.
                if let Some(rel18) = self.task_base.rel18.as_ref() {
                    let _ = rel18
                        .sidelink_tx
                        .send(crate::tasks::SidelinkMessage::SrapMappingConfigured {
                            remote_l2_id: remote_ue.remote_l2_id,
                            local_remote_ue_id: local_id,
                            is_relay: true,
                        })
                        .await;
                }
            }
            for released in &relay.release_remote_l2_ids {
                if let Some(local_id) = self.srap_relay_remote_ids.remove(released) {
                    srap.release_remote_ue(local_id);
                    changed = true;
                }
            }
        } else if relay_released {
            // The network stopped this UE relaying. The mappings go; the entity stays, per
            // §5.3.5.17's establish-once semantics.
            if let Some(srap) = self.srap.as_mut() {
                for local_id in self.srap_relay_remote_ids.values() {
                    srap.release_remote_ue(*local_id);
                }
            }
            changed = !self.srap_relay_remote_ids.is_empty();
            self.srap_relay_remote_ids.clear();
            if changed {
                info!("The network released this UE's L2 relay configuration");
            }
        }

        if let Some(remote) = remote {
            if let Some(mapping) = remote.srap {
                let local_id = mapping.local_remote_ue_id;
                info!(
                    "This UE is configured as an L2 U2N remote UE with local Remote UE ID \
                     {local_id} (TS 38.300 §16.12.2.1)"
                );
                let srap = self.srap.get_or_insert_with(SrapEntity::new);
                srap.configure_remote_ue(mapping);
                self.srap_own_local_id = Some(local_id);
                changed = true;

                // The remote UE's own mapping reaches its sidelink task too: it has to write
                // this local ID in the headers it sends over PC5.
                if let Some(rel18) = self.task_base.rel18.as_ref() {
                    let _ = rel18
                        .sidelink_tx
                        .send(crate::tasks::SidelinkMessage::SrapMappingConfigured {
                            // A remote UE's mapping describes its OWN traffic, so the
                            // Layer-2 ID is its own.
                            remote_l2_id: self
                                .task_base
                                .config
                                .prose_config
                                .as_ref()
                                .map_or(0, |p| p.local_l2_id),
                            local_remote_ue_id: local_id,
                            is_relay: false,
                        })
                        .await;
                }
            }
        } else if remote_released {
            changed = self.srap_own_local_id.take().is_some();
            if changed {
                info!("The network released this UE's remote-UE configuration");
            }
        }

        changed
    }

    /// Turns the sidelink task's changed interest into a `SidelinkUEInformation`
    /// (TS 38.331 §5.8.3.2; issue #141).
    ///
    /// The translation from `(l2_id, is_unicast)` pairs to `SlTxResourceRequest` happens
    /// here rather than in the sidelink task, so that the sidelink task needs no RRC
    /// dependency — see [`crate::tasks::RrcMessage::SidelinkInterestChanged`].
    ///
    /// Public so the integration test can drive the real handler rather than re-deriving
    /// the request itself: a test that built its own `SidelinkUEInformation` would pass
    /// whether or not this path was ever reached, which is the defect issue #141 is
    /// about.
    ///
    /// `ue_type` is the L2 UE-to-Network relay role the sidelink task declares (issue
    /// #190). It comes from the sidelink task rather than being decided here, because the
    /// task is what knows whether this UE is serving a Relay Service Code — and it is what
    /// makes the gNB's relay grant requested rather than configured on the network side.
    #[cfg(feature = "sidelink")]
    pub async fn handle_sidelink_interest_changed(
        &mut self,
        rx_interested_freqs: Vec<u8>,
        tx_destinations: &[(u32, bool)],
        ue_type: Option<SlUeType>,
    ) -> bool {
        let interest = SidelinkUeInformationParams {
            rx_interested_freqs,
            tx_resource_requests: tx_destinations
                .iter()
                .map(|(l2_id, is_unicast)| SlTxResourceRequest {
                    destination_l2_id: *l2_id,
                    cast_type: if *is_unicast {
                        SlCastType::Unicast
                    } else {
                        SlCastType::Broadcast
                    },
                })
                .collect(),
            ue_type,
        };
        self.send_sidelink_ue_information(interest).await
    }

    /// Sends a `SidelinkUEInformation` if this UE's sidelink interest has changed
    /// (TS 38.331 §5.8.3.2; issue #141).
    ///
    /// §5.8.3.2 triggers the procedure when the UE "is configured by upper layers to
    /// transmit NR sidelink communication" and on a *change* of what it wants — not
    /// periodically. So an unchanged interest sends nothing: `sent_sl_interest` is what
    /// makes this idempotent, and without it the request would go out on every RRC cycle.
    ///
    /// Returns whether a request was sent.
    #[cfg(feature = "sidelink")]
    async fn send_sidelink_ue_information(
        &mut self,
        interest: SidelinkUeInformationParams,
    ) -> bool {
        if self.sent_sl_interest.as_ref() == Some(&interest) {
            return false;
        }
        match encode_sidelink_ue_information(&interest) {
            Ok(bytes) => {
                info!(
                    "Sending SidelinkUEInformation: {} receive carrier(s) {:?}, {} \
                     transmit destination(s)",
                    interest.rx_interested_freqs.len(),
                    interest.rx_interested_freqs,
                    interest.tx_resource_requests.len()
                );
                self.send_uplink_rrc(RrcChannel::UlDcch, OctetString::from_slice(&bytes))
                    .await;
                self.sent_sl_interest = Some(interest);
                true
            }
            Err(e) => {
                // An interest the ASN.1 cannot carry. Logged and not sent: the
                // alternative is sending a PDU the gNB cannot decode, which loses the
                // request anyway and costs an SRB1 transmission.
                warn!("Not sending SidelinkUEInformation: {e}");
                false
            }
        }
    }

    /// Setup default A3 measurement for handover.
    ///
    /// A **pre-signalling** default: it is what the UE measures on between
    /// `RRCSetup` and the first `measConfig`. Since #170 the gNB signals `measId` 1
    /// on the reconfiguration that establishes the user plane, which replaces this
    /// entry — so these numbers govern only the window before that arrives, and
    /// are not the UE's opinion about what the margin should be.
    fn setup_default_measurements(&mut self) {
        // Default A3 event configuration for handover
        let config = MeasConfig {
            meas_id: 1,
            meas_object_id: 1,
            report_config_id: 1,
            quantity: crate::rrc::measurement::MeasQuantity::SsRsrp,
            trigger_config: ReportTriggerConfig {
                trigger_type: ReportTriggerType::Event(MeasEventType::A3),
                threshold: None,
                threshold1: None,
                threshold2: None,
                a3_offset: Some(6), // Neighbor 3 dB better than serving (0.5 dB units)
                a6_offset: None,
                hysteresis: 2,        // 1dB hysteresis
                time_to_trigger: 640, // 640ms
            },
            report_amount: 8,
            report_interval: 480,
            max_report_cells: 4,
        };
        self.measurement_manager.add_config(config);

        // A configured inter-RAT neighbour list needs something evaluating it, or
        // the measurements are stored and never read. TS 38.331 §5.5.4.8: B1
        // enters when an E-UTRA neighbour beats b1-ThresholdEUTRA.
        if !self.task_base.config.eutra_neighbours.is_empty() {
            let threshold = self.task_base.config.eutra_b1_threshold_dbm;
            self.measurement_manager.add_config(MeasConfig {
                meas_id: DEFAULT_B1_MEAS_ID,
                meas_object_id: 2,
                report_config_id: 2,
                quantity: crate::rrc::measurement::MeasQuantity::SsRsrp,
                trigger_config: ReportTriggerConfig {
                    trigger_type: ReportTriggerType::Event(MeasEventType::B1),
                    threshold: Some(threshold),
                    threshold1: None,
                    threshold2: None,
                    a3_offset: None,
                    a6_offset: None,
                    hysteresis: 2,        // 1 dB
                    time_to_trigger: 640, // as for the A3 measId
                },
                report_amount: 8,
                report_interval: 480,
                max_report_cells: 4,
            });
            info!(
                "Inter-RAT measurement configured: {} E-UTRA neighbour(s), \
                 b1-ThresholdEUTRA {} dBm",
                self.task_base.config.eutra_neighbours.len(),
                threshold
            );
        }
    }

    /// Feed the configured inter-RAT (E-UTRA) neighbours into the measurement
    /// manager, so events B1 and B2 have a measurement source.
    ///
    /// A static stand-in, not a radio: RLS models NR cells only, so the level is
    /// whatever the configuration says and never changes. The offsets are set on
    /// every cycle alongside it because they are part of the B1/B2 inequalities
    /// and the manager stores them per cell and per carrier, not per report.
    fn update_eutra_measurements(&mut self) {
        for neighbour in &self.task_base.config.eutra_neighbours {
            let cell = EutraCellKey::new(neighbour.earfcn, neighbour.pci);
            self.measurement_manager
                .update_eutra_measurement(cell, neighbour.rsrp_dbm);
            self.measurement_manager
                .set_eutra_cell_offset(cell, neighbour.cell_individual_offset_db);
            self.measurement_manager
                .set_eutra_frequency_offset(neighbour.earfcn, neighbour.frequency_offset_db);
        }
    }

    /// Tell NAS which cell the UE is on when that has changed (nextgsim#974), in every
    /// RRC state: an area event can happen in RRC_IDLE. A cell counts once its SIB1 is
    /// read, because the cell identity comes from there.
    async fn report_serving_cell(&mut self) {
        let cell = self
            .serving_cell_id
            .and_then(|id| self.cell_selector.get_cell(id))
            .filter(|cell| cell.sib1.has_sib1)
            .map(|cell| crate::nas::lcs::ServingCell {
                tai: self.get_current_tai().encode(),
                nci: cell.sib1.nci as u64,
            });
        if self.reported_serving_cell == cell {
            return;
        }
        self.reported_serving_cell = cell;
        if let Err(e) = self
            .task_base
            .nas_tx
            .send(NasMessage::ServingCell { cell })
            .await
        {
            error!("Failed to report the serving cell to NAS: {e}");
        }
    }

    /// Report the serving cell's PCI and level to NAS, when either has changed.
    ///
    /// The NAS task answers LPP location requests (TS 37.355 E-CID) and has no
    /// measurements of its own -- they live here, in the `MeasurementManager`. Sending
    /// only on a change keeps this to a trickle instead of one message per RRC cycle,
    /// and means the cached value at the NAS end is never older than the last time the
    /// radio actually moved.
    ///
    /// Nothing is sent while the serving cell has no measurement: NAS then reports no
    /// RSRP at all, which is the honest answer, rather than a level left over from a
    /// cell the UE is no longer on.
    async fn report_serving_cell_measurement(&mut self) {
        let Some(cell_id) = self.serving_cell_id else {
            return;
        };
        let Some(rsrp_dbm) = self.measurement_manager.rsrp(cell_id) else {
            return;
        };
        // The serving cell's real physCellId, `nci % 1008` from its SIB1 (#330).
        // It used to be the local RLS cell index, which names no cell the network
        // knows. Before SIB1 is read nothing is reported: no PCI is the honest
        // answer.
        let Some(phys_cell_id) = self.cell_selector.phys_cell_id_of(cell_id) else {
            return;
        };
        if self.reported_serving_measurement == Some((phys_cell_id, rsrp_dbm)) {
            return;
        }
        self.reported_serving_measurement = Some((phys_cell_id, rsrp_dbm));
        if let Err(e) = self
            .task_base
            .nas_tx
            .send(NasMessage::ServingCellMeasurement {
                phys_cell_id,
                rsrp_dbm,
            })
            .await
        {
            error!("Failed to report serving cell measurement to NAS: {}", e);
        }
    }

    /// Handle signal change from RLS
    ///
    /// Public because it is a real message-handler entry point
    /// (`RrcMessage::SignalChanged`) also driven directly by the in-process
    /// strict-peer harness (`tests/src/rrc_handshake.rs`, Wave-6 C3).
    pub async fn handle_signal_changed(&mut self, cell_id: i32, dbm: i32) {
        let event = self.cell_selector.handle_signal_change(cell_id, dbm);
        // A lost cell's broadcast is logged as new when it is heard again (#602).
        if let CellChangeEvent::CellLost(id)
        | CellChangeEvent::ActiveCellLost(super::cell_selection::ActiveCellInfo {
            cell_id: id,
            ..
        }) = &event
        {
            self.broadcast_log.forget(*id);
            self.cells_waiting_for_sib1.remove(id);
        }

        match event {
            CellChangeEvent::CellDetected(id) => {
                debug!("Cell detected: cell_id={}", id);
                // In simulation, we need to provide system info for the cell
                // For now, use default values that make the cell selectable
                self.provide_simulated_system_info(id);
            }
            // The serving cell is lost whatever the selector believes it camps on
            // (#518 review). The two can name different cells: a handover moves
            // `serving_cell_id` to the target and leaves the selector's camp on the
            // source. Losing the serving cell then arrives as a plain `CellLost`, and
            // a UE that kept `serving_cell_id` on a cell it can no longer hear would
            // drop every page from the cell it can hear (TS 38.304 §5.2.5, #514). The
            // selector's camp is stale in that case too, so it is cleared: the next
            // selection then reports its pick as a change and rewrites the serving cell.
            CellChangeEvent::CellLost(id) if self.serving_cell_id == Some(id) => {
                self.cell_selector.clear_camp();
                self.on_serving_cell_lost(id);
            }
            CellChangeEvent::CellLost(id) => {
                debug!("Cell lost: cell_id={}", id);
                // Remove from measurement manager
                self.measurement_manager.remove_measurement(id);
            }
            CellChangeEvent::ActiveCellLost(cell_info) => {
                if self.serving_cell_id == Some(cell_info.cell_id) {
                    self.on_serving_cell_lost(cell_info.cell_id);
                } else {
                    // Only the loss of the SERVING cell takes the serving cell away.
                    // After a handover the selector still camps on the source, and the
                    // source fading must not leave a UE connected to the target with no
                    // serving cell (#518 review). The selector's camp is gone, so it
                    // selects again.
                    debug!(
                        "Cell {} lost: the cell selector camped on it, but the serving cell \
                         is {:?}; reselecting",
                        cell_info.cell_id, self.serving_cell_id
                    );
                    self.measurement_manager
                        .remove_measurement(cell_info.cell_id);
                    self.last_cell_selection = None;
                }
            }
            CellChangeEvent::SignalUpdated(id, dbm) => {
                debug!("Signal updated: cell_id={}, dbm={}", id, dbm);
                // Update measurement manager
                self.measurement_manager.update_measurement(id, dbm);
                if let Some(pci) = self.cell_selector.phys_cell_id_of(id) {
                    self.measurement_manager.set_phys_cell_id(id, pci);
                }
            }
            CellChangeEvent::None => {}
        }
    }

    /// The serving cell has dropped below the lost threshold.
    ///
    /// Its measurement goes in every state. What else happens depends on the state:
    ///
    /// - **RRC_IDLE / RRC_INACTIVE:** the UE is no longer camped (TS 38.304 §5.2.5), so
    ///   `serving_cell_id` is cleared and an immediate cell selection is forced.
    /// - **RRC_CONNECTED:** `serving_cell_id` is the network's PCell, not an idle-mode
    ///   camp, and losing it is a radio link failure. It is kept, so radio link
    ///   monitoring finds no sample for it, raises out-of-sync, and T310 runs to RLF
    ///   (TS 38.331 §5.3.10.1, §5.3.10.3; #518 review round 2). Clearing it made
    ///   `evaluate_radio_link_quality` return early, so T310 never started and the UE
    ///   stayed CONNECTED to nothing.
    fn on_serving_cell_lost(&mut self, cell_id: i32) {
        self.measurement_manager.remove_measurement(cell_id);
        if self.state_machine.state() == RrcState::Connected {
            warn!(
                "Serving cell {cell_id} lost in RRC_CONNECTED: left to radio link monitoring \
                 (T310, TS 38.331 §5.3.10)"
            );
            return;
        }
        warn!("Serving cell lost: cell_id={cell_id}, triggering cell selection");
        self.serving_cell_id = None;
        self.measurement_manager.set_serving_cell(None);
        self.last_cell_selection = None;
    }

    /// Provide simulated system information for a cell.
    ///
    /// A stand-in for the real broadcast: it invents the cell's PLMN (this UE's
    /// own HPLMN), TAC and NCI, so the cell cannot fail to look suitable — the UE
    /// is checking values it made up. Kept because heartbeat-only discovery has
    /// nothing else to go on, and skipped in these cases:
    ///
    /// - the cell has broadcast real system information (#21), which must not be
    ///   overwritten by an assumption;
    /// - `require_broadcast_sib1` is configured, in which case the UE waits for
    ///   the real broadcast instead and an un-broadcasting cell never becomes
    ///   selectable;
    /// - AS security is on: the shortMAC-I, the resumeMAC-I and K_gNB* are computed
    ///   over the cell's identity, which only its SIB1 gives (#972; TS 38.331
    ///   §5.3.7.4, §5.3.13.3, TS 33.501 Annex A.11).
    fn provide_simulated_system_info(&mut self, cell_id: i32) {
        if self.cells_with_broadcast_si.contains(&cell_id) {
            debug!("Cell {cell_id} broadcasts its own system info; not simulating it");
            return;
        }
        let config = &self.task_base.config;
        if config.require_broadcast_sib1 || as_security_enabled(config) {
            debug!("Cell {cell_id} has no broadcast SIB1 yet: waiting for it");
            self.cells_waiting_for_sib1
                .insert(cell_id, tokio::time::Instant::now());
            return;
        }
        // Get HPLMN from config to use for the cell
        let hplmn = self.task_base.config.hplmn;

        // Update MIB - cell not barred
        let mib = MibInfo {
            has_mib: true,
            is_barred: false,
            is_intra_freq_reselect_allowed: true,
        };
        self.cell_selector.update_mib(cell_id, mib);

        // Update SIB1 with PLMN matching our home network
        let sib1 = Sib1Info {
            has_sib1: true,
            is_reserved: false,
            nci: cell_id as i64,
            tac: 1, // Default TAC
            plmn: CellPlmn::new(hplmn.mcc, hplmn.mnc, hplmn.long_mnc),
            q_rx_lev_min: -70, // Reasonable minimum
            q_rx_lev_min_offset: None,
            q_qual_min: None,
            // As the PLMN: the UE's own SNPN, until the cell broadcasts its SIB1.
            nid: self.cell_selector.required_nid(),
            network_index: None,
        };
        self.cell_selector.update_sib1(cell_id, sib1);

        debug!(
            "Simulated system info provided for cell {}: plmn={}-{}",
            cell_id, hplmn.mcc, hplmn.mnc
        );
    }

    /// The cells that have sent no SIB1 for [`SIB1_WAIT_LOGGED_AFTER`], each once.
    fn cells_without_sib1(&mut self, now: tokio::time::Instant) -> Vec<i32> {
        let mut overdue = Vec::new();
        self.cells_waiting_for_sib1.retain(|cell_id, since| {
            let waits = now.duration_since(*since) < SIB1_WAIT_LOGGED_AFTER;
            if !waits {
                overdue.push(*cell_id);
            }
            waits
        });
        overdue
    }

    /// Handle downlink RRC message from RLS
    ///
    /// Public because it is a real message-handler entry point
    /// (`RrcMessage::DownlinkRrcDelivery`) also driven directly by the
    /// in-process strict-peer harness (`tests/src/rrc_handshake.rs`, Wave-6 C3).
    pub async fn handle_downlink_rrc(
        &mut self,
        cell_id: i32,
        channel: RrcChannel,
        pdu: OctetString,
    ) {
        if pdu.is_empty() {
            warn!("Empty downlink RRC PDU");
            return;
        }

        if downlink_rrc_level(channel) == tracing::Level::TRACE {
            trace!(
                "Downlink RRC: cell_id={}, channel={:?}, len={}",
                cell_id,
                channel,
                pdu.len()
            );
        } else {
            debug!(
                "Downlink RRC: cell_id={}, channel={:?}, len={}",
                cell_id,
                channel,
                pdu.len()
            );
        }

        match channel {
            RrcChannel::DlCcch => {
                self.handle_dl_ccch_message(cell_id, &pdu).await;
            }
            RrcChannel::DlDcch => {
                self.handle_dl_dcch_message(cell_id, &pdu).await;
            }
            RrcChannel::DlDcchSrb2 => self.handle_dl_srb2_message(cell_id, &pdu).await,
            RrcChannel::Pcch => {
                self.handle_pcch_message(cell_id, &pdu).await;
            }
            RrcChannel::BcchBch => self.handle_broadcast_mib(cell_id, &pdu),
            // Async since issue #56: a SIB19 on this channel makes the UE push the
            // derived pre-compensation to the RLS task, which is a channel send.
            RrcChannel::BcchDlSch => self.handle_broadcast_bcch_dl_sch(cell_id, &pdu).await,
            // The SIBs it announces come on BCCH-DL-SCH, which this UE always
            // reads: there is nothing to start.
            RrcChannel::ShortMessage => {
                debug!("Short Message from cell {cell_id}: {:02x?}", pdu.data());
            }
            _ => {
                warn!("Unexpected downlink channel: {:?}", channel);
            }
        }
    }

    /// Handles a broadcast MIB on BCCH-BCH (TS 38.331 §5.2.1).
    ///
    /// The decoded `cellBarred` and `intraFreqReselection` replace the values the
    /// UE previously assumed for the cell.
    fn handle_broadcast_mib(&mut self, cell_id: i32, pdu: &OctetString) {
        let mib = match decode_mib(pdu.data()) {
            Ok(mib) => mib,
            Err(e) => {
                warn!("Failed to decode broadcast MIB from cell {cell_id}: {e}");
                return;
            }
        };
        let barred = mib.cell_barred == CellBarredStatus::Barred;
        let intra_freq_reselection = mib.intra_freq_reselection == IntraFreqReselection::Allowed;
        let local_sfn = frame_clock::current_sfn();
        // The SFN changes with every MIB: the line itself is TRACE. The cell's
        // barring and intra-frequency reselection, which decide whether the UE
        // may camp on it, are INFO when first seen or changed (#602).
        trace!(
            "MIB from cell {cell_id}: barred={barred}, sfn(msb6)={}, local sfn={local_sfn}",
            mib.system_frame_number
        );
        if self
            .broadcast_log
            .mib(cell_id, barred, intra_freq_reselection)
        {
            let line = format!(
                "MIB from cell {cell_id}: barred={barred}, intraFreqReselection={}",
                if intra_freq_reselection {
                    "allowed"
                } else {
                    "notAllowed"
                }
            );
            #[cfg(test)]
            self.si_change_lines.push(line.clone());
            info!("{line}");
        }

        // The broadcast SFN is the CROSS-CHECK on the shared frame clock
        // (issue #99). Both ends derive the SFN from the wall clock, which is an
        // assumption rather than a protocol; the MIB's 6 MSBs are the one place it
        // can be tested at runtime, so a mismatch is reported loudly instead of
        // leaving paging to fail silently at the occasion check.
        if !frame_clock::msb6_matches(
            mib.system_frame_number,
            local_sfn,
            PAGING_OCCASION_MIN_TOLERANCE_FRAMES,
        ) {
            warn!(
                "Frame clock disagreement with cell {cell_id}: MIB says SFN>>4 = {}, this UE \
                 derives {} from its own clock. Paging occasions will not line up; the two \
                 processes are not sharing a clock (different hosts?).",
                mib.system_frame_number,
                frame_clock::sfn_msb6(local_sfn)
            );
        }
        self.cells_with_broadcast_si.insert(cell_id);
        self.cell_selector.update_mib(
            cell_id,
            MibInfo {
                has_mib: true,
                is_barred: barred,
                is_intra_freq_reselect_allowed: intra_freq_reselection,
            },
        );
    }

    /// Dispatches a BCCH-DL-SCH PDU on the arm of its `BCCH-DL-SCH-Message`
    /// CHOICE (issue #50).
    ///
    /// SIB1 and `SystemInformation` (which carries SIB2/SIB3/SIB4) share this
    /// channel. Before SIB2/3/4 existed the handler called `decode_sib1`
    /// unconditionally, so every `SystemInformation` broadcast would have been
    /// logged as a SIB1 decode failure -- a warning per SI period, and the
    /// reselection parameters silently never read.
    async fn handle_broadcast_bcch_dl_sch(&mut self, cell_id: i32, pdu: &OctetString) {
        let msg: BCCH_DL_SCH_Message = match decode_rrc(pdu.data()) {
            Ok(msg) => msg,
            Err(e) => {
                warn!("Failed to decode BCCH-DL-SCH PDU from cell {cell_id}: {e}");
                return;
            }
        };
        if is_system_information(&msg) {
            self.handle_broadcast_system_information(cell_id, &msg)
                .await;
        } else {
            self.handle_broadcast_sib1_message(cell_id, &msg);
            if self
                .handover_awaiting_sib1
                .take_if(|id| *id == cell_id)
                .is_some()
                && self.serving_cell_id == Some(cell_id)
            {
                self.report_connected_cell(cell_id, Default::default())
                    .await;
            }
            // The SIB1 a re-establishment was waiting for (#349 review): the
            // request goes now, if T311 is still running and the cell still the
            // one selected.
            if self.reestablishment_awaiting_sib1 == Some(cell_id) && self.cell_has_sib1(cell_id) {
                self.reestablishment_awaiting_sib1 = None;
                if self.reestablishment_proc.state() == ReestablishmentState::CellSearch
                    && self.serving_cell_id == Some(cell_id)
                {
                    if self.cell_selector.camp_category(cell_id) == CellCategory::SuitableCell {
                        self.send_reestablishment_request(cell_id).await;
                    } else {
                        // As in `perform_cell_selection`: the search goes on (#1109).
                        self.serving_cell_id = None;
                        self.cell_selector.clear_camp();
                    }
                }
            } else if self.reestablishment_proc.state() == ReestablishmentState::CellSearch
                && self.serving_cell_id.is_none()
            {
                // T311 runs, and a cell's essential system information has just
                // arrived: select now rather than at the next throttled cycle.
                // T311 is as short as 1 s (the gNB broadcasts ms1000), less than
                // the selection interval, so waiting for the cycle let it expire
                // with a suitable cell in hand (seen on real binaries, #348).
                self.last_cell_selection = None;
                self.perform_cell_selection().await;
            }
        }
    }

    /// Whether this UE has read `cell_id`'s SIB1 from its broadcast. A simulated
    /// SIB1 does not count: its cell identity is the local cell index, which the
    /// network does not hold.
    fn cell_has_sib1(&self, cell_id: i32) -> bool {
        self.cells_with_broadcast_sib1.contains(&cell_id)
            && self
                .cell_selector
                .get_cell(cell_id)
                .is_some_and(|cell| cell.sib1.has_sib1)
    }

    /// Handles a broadcast `SystemInformation` carrying SIB2/SIB3/SIB4
    /// (TS 38.331 §6.3.1, issue #50).
    ///
    /// This is where the UE stops assuming its reselection parameters. Before
    /// this, `Q_hyst` and `Treselection` were the compile-time constants
    /// `DEFAULT_Q_HYST_DB` and `CELL_RESELECTION_TIME_TO_TRIGGER_MS`, and there
    /// was no per-cell `Qoffset` or reselection priority at all.
    ///
    /// Only the SERVING cell's SI is applied. A neighbour's SIB2 describes that
    /// neighbour's reselection behaviour, and applying it would let whichever cell
    /// broadcast most recently set this UE's hysteresis. While no cell is camped
    /// the first SI read is applied, because a UE that has not camped yet has no
    /// serving cell to prefer and needs some parameters to camp with.
    async fn handle_broadcast_system_information(
        &mut self,
        cell_id: i32,
        msg: &BCCH_DL_SCH_Message,
    ) {
        let serving = self.serving_cell_id;
        if serving.is_some_and(|serving| serving != cell_id) {
            debug!(
                "Ignoring SystemInformation from non-serving cell {cell_id} \
                 (camped on {serving:?}): a neighbour's SIB2 describes that \
                 neighbour's reselection behaviour, not this UE's"
            );
            return;
        }

        let si = match parse_system_information(msg) {
            Ok(si) => si,
            Err(e) => {
                warn!("Failed to parse SystemInformation from cell {cell_id}: {e}");
                return;
            }
        };
        if si.is_empty() {
            // Legal: a cell may schedule only SIB5 or SIB9 in a message. Not a
            // warning, or a cell that broadcast SIB5 would log an error per period.
            debug!("SystemInformation from cell {cell_id} carried no SIB this UE models");
            return;
        }

        self.receive_warnings(cell_id, &si);

        if let Some(sib2) = si.sib2.as_ref() {
            let changed = self.broadcast_log.sib2(
                cell_id,
                sib2.q_hyst_db,
                sib2.t_reselection_s,
                sib2.cell_reselection_priority,
            );
            log_broadcast!(
                self,
                changed,
                info,
                "SIB2 from cell {cell_id}: q-Hyst={} dB, t-ReselectionNR={} s, \
                 cellReselectionPriority={} (reselection parameters now come from \
                 the network, not from this UE's constants)",
                sib2.q_hyst_db,
                sib2.t_reselection_s,
                sib2.cell_reselection_priority
            );
            self.cell_selector.apply_sib2(
                sib2.q_hyst_db,
                sib2.t_reselection_s,
                sib2.cell_reselection_priority,
            );
        }
        if let Some(sib3) = si.sib3.as_ref() {
            let offsets: Vec<(u16, i32)> = sib3
                .intra_freq_neighbours
                .iter()
                .map(|n| (n.phys_cell_id, n.q_offset_db))
                .collect();
            let changed = self.broadcast_log.sib3(cell_id, &offsets);
            log_broadcast!(
                self,
                changed,
                debug,
                "SIB3 from cell {cell_id}: {} intra-frequency neighbour offsets {offsets:?}",
                offsets.len()
            );
            self.cell_selector.apply_sib3(&offsets);
        }
        if let Some(sib4) = si.sib4.as_ref() {
            let carriers: Vec<(u32, u8)> = sib4
                .inter_freq_carriers
                .iter()
                .map(|c| (c.dl_carrier_freq, c.cell_reselection_priority))
                .collect();
            debug!(
                "SIB4 from cell {cell_id}: {} inter-frequency carrier priorities",
                carriers.len()
            );
            self.cell_selector.apply_sib4(&carriers);
        }
        // SIB19: the serving cell's NTN configuration (TS 38.300 §16.4, §16.14.2.2,
        // issue #56). This is where the ephemeris enters the UE, and the only place
        // it can: nothing else on this simulator's air interface carries one.
        if let Some(sib19) = si.sib19.as_ref() {
            match sib19.ntn_config {
                Some(cfg) => {
                    debug!(
                        "SIB19 from cell {cell_id}: NTN serving-cell configuration \
                         (epochTime SFN {}, ta-Common {:.3} us, K_offset {} slots, \
                         validity {:?} s)",
                        cfg.epoch_sfn,
                        cfg.ta_common_us(),
                        cfg.cell_specific_k_offset,
                        cfg.ul_sync_validity_duration_s()
                    );
                    self.apply_ntn_precompensation(cell_id, cfg).await;
                }
                None => {
                    // Legal: a SIB19 may carry only neighbour-cell configurations, or
                    // an ephemeris arm this codec does not model. Not applying
                    // anything is the correct response -- §16.14.2.2 has a UE without
                    // a valid ephemeris not transmit rather than guess.
                    debug!(
                        "SIB19 from cell {cell_id} carries no usable serving-cell \
                         ntn-Config; no uplink pre-compensation derived"
                    );
                }
            }
        } else if si.sib2.is_some() && self.serving_ntn.is_some() {
            // The cell's own system information, not a warning, and without SIB19: the
            // cell is on the ground now (#1066).
            self.clear_ntn_precompensation("the cell sends no SIB19")
                .await;
        }
    }

    /// Shows the public warning messages that `si` completes (TS 38.331
    /// §5.2.2.4.7 to §5.2.2.4.9): in the log, and through the App task in the
    /// CLI. A UE that is not registered or not even camped shows them too.
    fn receive_warnings(&mut self, cell_id: i32, si: &SystemInformationData) {
        if si.sib6.is_none() && si.sib7.is_none() && si.sib8.is_none() {
            return;
        }
        let now = tokio::time::Instant::now();
        let plmn = self
            .cell_selector
            .get_cell(cell_id)
            .map(|cell| cell.sib1.plmn)
            .unwrap_or_default();
        let messages = [
            si.sib6
                .as_ref()
                .and_then(|sib6| self.warnings.on_sib6(plmn, sib6, now)),
            si.sib7
                .as_ref()
                .and_then(|segment| self.warnings.on_sib7(cell_id, plmn, segment, now)),
            si.sib8
                .as_ref()
                .and_then(|segment| self.warnings.on_sib8(cell_id, plmn, segment, now)),
        ];
        for message in messages.into_iter().flatten() {
            info!(
                "Public warning from cell {cell_id}: {:?} {:#06x}/{:#06x}, warning type {:04x?}, \
                 text {:?}",
                message.kind,
                message.message_identifier,
                message.serial_number,
                message.warning_type,
                message.text
            );
            // Not awaited: the App task waits for NAS, and NAS for this task.
            if let Err(e) = self.task_base.app_tx.try_send(AppMessage::StatusUpdate(
                UeStatusUpdate::WarningReceived(message),
            )) {
                warn!("Public warning not handed to the App task: {e}");
            }
        }
    }

    /// Derives the NTN uplink pre-compensation from a received `ntn-Config` and
    /// installs it on the uplink transmit path (TS 38.300 §16.14.2.2, issue #56).
    ///
    /// **This is the read site criterion 2 asks for**, and the derivation criterion 3
    /// asks for. The `ntn-Config` may have arrived in a broadcast SIB19 or in an
    /// RRCReconfiguration's `dedicatedSystemInformationDelivery`; both land here, so
    /// there is one application path and the two cannot diverge (§5.3.5.3: a dedicated
    /// delivery has the UE "perform the action upon reception of System Information").
    ///
    /// # Why a missing GNSS position applies nothing
    ///
    /// §16.14.2.2 requires the UE to "have valid GNSS position as well as ephemeris
    /// and Common TA before connecting to an NTN cell". A UE that does not know where
    /// it is applies NO pre-compensation and says so, rather than one for a place where
    /// it is not. That such a UE shall not transmit either is not simulated.
    async fn apply_ntn_precompensation(&mut self, cell_id: i32, config: NtnServingCellConfig) {
        self.serving_ntn = Some((cell_id, config, tokio::time::Instant::now()));
        self.derive_ntn_precompensation().await;
    }

    /// Calculates the pre-compensation from the serving cell's `ntn-Config` and the
    /// place of the UE now, and installs it if it is another one.
    async fn derive_ntn_precompensation(&mut self) {
        let Some((cell_id, config, _)) = self.serving_ntn else {
            return;
        };
        let Some(position) = self.task_base.whereabouts.position_m() else {
            if !std::mem::replace(&mut self.ntn_no_place_logged, true) {
                warn!(
                    "Cell {cell_id} is on a satellite, but this UE does not know where it is \
                     (location, or gnss_position_ecef_m). TS 38.300 §16.14.2.2 requires a \
                     valid GNSS position to compute the RTT and Doppler, so NO uplink \
                     pre-compensation is applied."
                );
            }
            return;
        };

        let carrier_hz = self.task_base.config.ntn_uplink_carrier_hz;
        let timing = UeNtnTiming::derive(config, position, carrier_hz);
        // Each SI period repeats SIB19, with another epochTime.
        let applied = |t: &UeNtnTiming| (t.applied_ta_us, t.applied_doppler_hz, t.k_offset);
        let before = self.ntn_timing.replace(timing);
        if before.as_ref().map(applied) == Some(applied(&timing)) {
            return;
        }
        // A satellite that moves gives another value each time; that is not news.
        let jumped = before.is_none_or(|before| {
            (before.applied_ta_us - timing.applied_ta_us).abs() > NTN_TA_JUMP_US
        });
        let line = format!(
            "NTN uplink pre-compensation derived from cell {cell_id}'s ephemeris: \
             T_TA={:.3} us (slant range {:.1} km, ta-Common {:.3} us), \
             Doppler={:.1} Hz at {carrier_hz:.0} Hz carrier (TS 38.300 §16.14.2.2)",
            timing.applied_ta_us,
            config.slant_range_m(position) / 1000.0,
            config.ta_common_us(),
            timing.applied_doppler_hz,
        );
        if jumped {
            info!("{line}");
        } else {
            debug!("{line}");
        }
        self.task_base.whereabouts.set_timing(Some(AppliedTiming {
            ta_us: timing.applied_ta_us,
            doppler_hz: timing.applied_doppler_hz,
        }));

        // Hand the APPLIED values to the task that owns the transmitter.
        if let Err(e) = self
            .task_base
            .rls_tx
            .send(RlsMessage::ApplyNtnPrecompensation {
                ta_us: timing.applied_ta_us,
                doppler_hz: timing.applied_doppler_hz,
                k_offset: timing.k_offset,
            })
            .await
        {
            error!("Failed to install the NTN uplink pre-compensation: {e}");
        }
    }

    /// Drops the pre-compensation when the UE is on another cell now, or when the last
    /// SIB19 is older than its `ntn-UlSyncValidityDuration` (T430, TS 38.331 §5.2.2.6).
    async fn expire_ntn_precompensation(&mut self, now: tokio::time::Instant) {
        let Some((cell_id, config, received)) = self.serving_ntn else {
            return;
        };
        if self
            .serving_cell_id
            .is_some_and(|serving| serving != cell_id)
        {
            self.clear_ntn_precompensation("the UE left the cell").await;
            return;
        }
        let validity = config.ul_sync_validity_duration_s().unwrap_or(0);
        if now.duration_since(received) >= std::time::Duration::from_secs(validity.into()) {
            self.clear_ntn_precompensation("the last SIB19 is no longer valid")
                .await;
        }
    }

    async fn clear_ntn_precompensation(&mut self, why: &str) {
        self.serving_ntn = None;
        self.ntn_no_place_logged = false;
        if self.ntn_timing.take().is_none() {
            return;
        }
        info!("No NTN uplink pre-compensation any more: {why}");
        self.task_base.whereabouts.set_timing(None);
        let msg = RlsMessage::ClearNtnPrecompensation;
        if let Err(e) = self.task_base.rls_tx.send(msg).await {
            error!("Failed to clear the NTN uplink pre-compensation: {e}");
        }
    }

    /// The NTN pre-compensation this UE has derived and applied, if any.
    ///
    /// Exposed so a test can assert the APPLIED timing advance rather than a log
    /// line (issue #56, criterion 5).
    pub fn ntn_timing(&self) -> Option<UeNtnTiming> {
        self.ntn_timing
    }

    /// Handles a broadcast SIB1 on BCCH-DL-SCH (TS 38.331 §6.3.2).
    ///
    /// This is where the UE learns what the cell actually is: its PLMN, TAC and
    /// NR Cell Identity, rather than the values `provide_simulated_system_info`
    /// invents from the UE's own configuration.
    fn handle_broadcast_sib1_message(&mut self, cell_id: i32, msg: &BCCH_DL_SCH_Message) {
        let sib1 = match parse_sib1(msg) {
            Ok(sib1) => sib1,
            Err(e) => {
                warn!("Failed to parse broadcast SIB1 from cell {cell_id}: {e}");
                return;
            }
        };
        let Some(info) = sib1.plmn_identity_info_list.first() else {
            warn!("Broadcast SIB1 from cell {cell_id} carries no PLMN identity info");
            return;
        };
        let Some(plmn) = info.plmn_identity_list.first().and_then(broadcast_plmn) else {
            warn!("Broadcast SIB1 from cell {cell_id} carries no usable PLMN");
            return;
        };

        // TS 38.331 §5.2.2.4.2: the UE goes on with the values of the entry of its selected
        // SNPN, or else with those of the PLMN. An SNPN that is not the UE's own is kept too,
        // so that the cell selection can say why the cell is not suitable.
        let required_nid = self.cell_selector.required_nid();
        let snpn = required_nid.and_then(|nid| {
            let own_plmn = self.cell_selector.selected_plmn();
            let is_own = |snpn: &&SnpnIdentityInfo| {
                snpn.nid == nid && broadcast_plmn(&snpn.plmn_identity) == own_plmn
            };
            let own = sib1.snpns.iter().find(is_own);
            own.or(sib1.snpns.first())
        });
        let (plmn, tac, nci, nid, network_index) = match snpn {
            Some(snpn) => (
                broadcast_plmn(&snpn.plmn_identity).unwrap_or(plmn),
                Some(snpn.tracking_area_code),
                snpn.cell_identity,
                Some(snpn.nid),
                snpn.npn_index,
            ),
            None => (plmn, info.tracking_area_code, info.cell_identity, None, 1),
        };
        // TS 38.304 §5.3.1: "true" for other use bars the cell for all but a UE in SNPN access
        // mode in a cell of an SNPN. This UE has no CAG.
        let is_reserved =
            sib1.is_reserved_for_future_use || (sib1.is_reserved_for_other_use && snpn.is_none());

        let q_rx_lev_min = sib1
            .cell_selection_info
            .as_ref()
            .map_or(DEFAULT_Q_RX_LEV_MIN, |info| info.q_rx_lev_min);
        let changed = self.broadcast_log.sib1(cell_id, plmn, tac, nci);
        log_broadcast!(
            self,
            changed,
            info,
            "SIB1 from cell {cell_id}: plmn={}-{}, tac={tac:?}, nci={nci:#x}{}",
            plmn.mcc,
            plmn.mnc,
            nid.map_or(String::new(), |nid| format!(", nid={nid:011X}"))
        );
        // `ue-TimersAndConstants` (TS 38.331 §7.1.1): the CELL decides these and SIB1
        // carries them. Before #168 the UE read none of them -- the gNB broadcasts all
        // seven and the UE ran on its own constants, which agreed only because both sides
        // happened to pick the same numbers. #168 took t310/n310/n311 and #176 the
        // remaining four, so the whole IE is now consumed.
        //
        // Applied for the serving cell, or during acquisition when there is no serving cell
        // yet and this is the cell being selected. A neighbour's SIB1 must not reconfigure
        // the timers of the link the UE is actually on.
        //
        // Each timer goes through its OWNER's setter rather than being written into the
        // owning struct's fields from here: T300 is the task's own guard, T301/T311 belong
        // to the re-establishment procedure and T319 to the resume procedure, and each of
        // those arms its deadline inside its own module.
        if self
            .serving_cell_id
            .is_none_or(|serving| serving == cell_id)
        {
            if let Some(timers) = sib1.ue_timers_and_constants.as_ref() {
                self.rlf_detector.apply_broadcast_constants(
                    u32::from(timers.n310),
                    u32::from(timers.n311),
                    u64::from(timers.t310_ms),
                );
                self.apply_broadcast_t300(u64::from(timers.t300_ms));
                self.reestablishment_proc
                    .apply_broadcast_timers(u64::from(timers.t301_ms), u64::from(timers.t311_ms));
                self.resume_proc
                    .apply_broadcast_t319(u64::from(timers.t319_ms));
                let changed = self.broadcast_log.sib1_timers(
                    cell_id,
                    [
                        u32::from(timers.t300_ms),
                        u32::from(timers.t301_ms),
                        u32::from(timers.t310_ms),
                        u32::from(timers.n310),
                        u32::from(timers.t311_ms),
                        u32::from(timers.n311),
                        u32::from(timers.t319_ms),
                    ],
                );
                log_broadcast!(
                    self,
                    changed,
                    debug,
                    "Cell {cell_id} broadcasts t300={} ms, t301={} ms, t310={} ms, n310={}, \
                     t311={} ms, n311={}, t319={} ms (TS 38.331 §7.1.1)",
                    timers.t300_ms,
                    timers.t301_ms,
                    timers.t310_ms,
                    timers.n310,
                    timers.t311_ms,
                    timers.n311,
                    timers.t319_ms
                );
            }
        }

        self.access_control.set_cell_barring(
            cell_id,
            sib1.uac_barring.clone(),
            Some(network_index),
        );
        self.cells_with_broadcast_si.insert(cell_id);
        self.cells_with_broadcast_sib1.insert(cell_id);
        if sib1.edrx_allowed_idle {
            self.cells_with_extended_drx.insert(cell_id);
        } else {
            self.cells_with_extended_drx.remove(&cell_id);
        }
        self.cells_waiting_for_sib1.remove(&cell_id);
        self.cell_selector.update_sib1(
            cell_id,
            Sib1Info {
                has_sib1: true,
                is_reserved,
                nci: nci as i64,
                tac: tac.unwrap_or(0),
                plmn,
                q_rx_lev_min,
                q_rx_lev_min_offset: None,
                q_qual_min: None,
                nid,
                network_index: Some(network_index),
            },
        );
    }

    /// Handles a PCCH `Paging` message (TS 38.331 §5.3.2.3).
    ///
    /// The UE monitors PCCH in RRC_IDLE and RRC_INACTIVE only (TS 38.304 §7.1);
    /// a paging message received while RRC_CONNECTED is discarded, since a
    /// connected UE is reached over its own SRB and answering it would start a
    /// service request for a connection it already has.
    ///
    /// Each `PagingRecord` is compared with the UE's own 5G-S-TMSI, and only the
    /// records that match are reported to NAS. A message with no matching record
    /// is a normal event — PCCH is a broadcast channel, so most paging a UE
    /// receives is for somebody else.
    /// This UE's paging frames (TS 38.304 §7.1, §7.4), or `None` before it has a
    /// 5G-S-TMSI to derive `UE_ID` from.
    ///
    /// The DRX cycle comes from configuration, which has to match the cell's:
    /// this UE never receives `PCCH-Config` because SIB1's `pcch-Config` is not
    /// modelled, so the two ends agree by configuration rather than by signalling.
    /// Recorded here because a mismatch would look like paging being dropped at
    /// random.
    ///
    /// Extended DRX counts in RRC_IDLE, in a cell that allows it. In RRC_INACTIVE the UE
    /// also listens for the RAN, which gives no extended cycle here.
    fn paging_frames(&self) -> Option<PagingFrames> {
        let s_tmsi = self.paging_s_tmsi?;
        let t = self.task_base.config.paging_default_cycle_frames;
        let config = PagingCycleConfig::with_default_spreading(t).ok()?;
        let is_allowed = self.state_machine.state() == RrcState::Idle
            && self
                .serving_cell_id
                .is_some_and(|cell| self.cells_with_extended_drx.contains(&cell));
        let extended_drx = match self.paging_monitoring {
            PagingMonitoring::Extended(drx) if is_allowed => Some(drx),
            _ => None,
        };
        Some(PagingFrames::new(s_tmsi, &config, extended_drx))
    }

    /// Whether the current frame is within this UE's paging occasion.
    fn is_own_paging_occasion(&self) -> bool {
        self.is_own_paging_occasion_at(self.current_frame())
    }

    /// The current radio frame, whose number holds the SFN and the Hyper-SFN.
    ///
    /// One place, so a test can pin it (issue #171). In production this is always the live
    /// clock; the override exists only under `cfg(test)` and defaults to `None`, so the
    /// production path is byte-identical to reading `frame_clock::current_frame()` directly.
    fn current_frame(&self) -> u64 {
        self.pinned_frame.unwrap_or_else(frame_clock::current_frame)
    }

    /// Pins the SFN `Self::is_own_paging_occasion` reads.
    ///
    /// A harness hook, not a production knob: see `Self::pinned_frame` for why it is not
    /// `#[cfg(test)]`. Nothing in production calls it, so the occasion check reads the live
    /// clock exactly as it did before.
    pub fn pin_sfn(&mut self, sfn: u16) {
        self.pin_frame(u64::from(sfn));
    }

    /// [`Self::pin_sfn`] with the Hyper-SFN too: a frame since the start of the GPS time.
    pub fn pin_frame(&mut self, frame: u64) {
        self.pinned_frame = Some(frame);
    }

    /// Whether `frame` is within this UE's paging occasion.
    ///
    /// The frame is a parameter so the decision is deterministically testable; the
    /// live-clock caller above is the only production path.
    ///
    /// A UE with no 5G-S-TMSI has no occasion, and answers `true`: it cannot be
    /// the addressee of a matching record anyway (the identity check has already
    /// returned), so refusing here would only mask that.
    pub(crate) fn is_own_paging_occasion_at(&self, frame: u64) -> bool {
        match self.paging_frames() {
            Some(paging) => {
                let tolerance = (paging.occasion().t() / PAGING_OCCASION_TOLERANCE_DIVISOR)
                    .max(PAGING_OCCASION_MIN_TOLERANCE_FRAMES);
                paging.is_near(frame, tolerance)
            }
            None => true,
        }
    }

    async fn handle_pcch_message(&mut self, cell_id: i32, pdu: &OctetString) {
        let state = self.state_machine.state();
        if state == RrcState::Connected {
            debug!("PCCH Paging ignored: UE is RRC_CONNECTED");
            return;
        }

        // TS 38.304 §5.2.5 (camped normally) and §7.1: the UE monitors the
        // paging channel OF THE CELL IT CAMPS ON (issue #514). PCCH reaches
        // every UE in radio range of a gNB (it is an RLS broadcast), so a page
        // from a neighbour is heard here and must not be acted on: answering it
        // would start the service request towards a cell this UE is not camped
        // on, and would make page-all and targeted paging (TS 23.502 §4.2.3.3)
        // indistinguishable. With no camped cell ("any cell selection") there
        // is no paging channel to monitor, so that page is dropped too.
        if !self.is_active_cell(cell_id) {
            debug!(
                "PCCH Paging from cell {cell_id} ignored: not the camped cell ({:?})",
                self.serving_cell_id
            );
            return;
        }

        // TS 38.304 §5.2.8 (#521): camped on an acceptable cell ("Camped on Any
        // Cell", limited service) the UE monitors Short Messages, system
        // information and measurements, and searches for a suitable cell. Paging
        // channel monitoring is a task of §5.2.5 (camped normally) only, so a page
        // here is not acted on. Judged on the selector's camp when that is this
        // cell; a serving cell the selector does not camp on (after a handover)
        // was reached on a suitable cell and is judged as before.
        if self
            .cell_selector
            .current_cell()
            .is_some_and(|camp| camp.cell_id == cell_id)
            && self.cell_selector.camp_category(cell_id) != CellCategory::SuitableCell
        {
            debug!(
                "PCCH Paging from cell {cell_id} ignored: camped on an acceptable cell \
                 (TS 38.304 §5.2.8 Camped on Any Cell monitors no paging channel)"
            );
            return;
        }

        let records = match decode_paging(pdu.data()) {
            Ok(records) => records,
            Err(e) => {
                warn!("Failed to decode PCCH Paging from cell {cell_id}: {e}");
                return;
            }
        };

        // TS 38.331 §5.3.2.3 (#739): in RRC_INACTIVE a record naming the stored
        // fullI-RNTI is RAN paging, checked first; a record naming the identity the
        // upper layers allocated (the 5G-S-TMSI) is CN paging. In RRC_IDLE there is
        // no I-RNTI, so only CN paging can match.
        let own_i_rnti = match (state, self.inactive.as_ref()) {
            (RrcState::Inactive, Some(ctx)) => Some(i_rnti_octets(ctx.full_i_rnti())),
            _ => None,
        };
        let ran_paged = own_i_rnti.is_some_and(|own| {
            records
                .iter()
                .any(|record| record.ue_identity == PagedUeIdentity::FullIRnti(own))
        });
        let cn_matched: Vec<[u8; FIVE_G_S_TMSI_LEN]> = match self.paging_s_tmsi {
            Some(own) => records
                .iter()
                .filter_map(|record| match record.ue_identity {
                    PagedUeIdentity::FiveGSTmsi(s_tmsi) if s_tmsi == own => Some(s_tmsi),
                    _ => None,
                })
                .collect(),
            None => Vec::new(),
        };

        if !ran_paged && cn_matched.is_empty() {
            if self.paging_s_tmsi.is_none() && own_i_rnti.is_none() {
                debug!(
                    "PCCH Paging with {} record(s) ignored: UE has no 5G-S-TMSI yet",
                    records.len()
                );
            } else {
                debug!(
                    "PCCH Paging from cell {cell_id}: none of {} record(s) match this UE",
                    records.len().min(MAX_PAGE_RECORDS)
                );
            }
            return;
        }

        // The gNB pages without knowing that the UE sleeps: the AMF does (nextgcore #3632).
        if state == RrcState::Idle && self.paging_monitoring == PagingMonitoring::Off {
            info!("PCCH Paging from cell {cell_id} not heard: the UE sleeps in MICO mode");
            return;
        }

        // TS 38.304 §7.1: a UE monitors ONE paging occasion per DRX cycle, so a
        // record addressed to this UE arriving outside its own occasion did not
        // come from a conformant network and is not acted on (issue #99). Before
        // this the UE accepted a matching record whenever it arrived, so the
        // occasion could not be got wrong. RAN paging uses the same occasion: its
        // UE_ID is the 5G-S-TMSI's too (§7.1).
        if !self.is_own_paging_occasion() {
            let occasion = self.paging_frames().map(|paging| paging.occasion());
            debug!(
                "PCCH Paging from cell {cell_id} matched this UE but arrived outside its \
                 paging occasion (SFN {}, PF residue {:?} mod {:?}); ignored",
                frame_clock::current_sfn(),
                occasion.map(|o| o.pf_residue()),
                occasion.map(|o| o.t())
            );
            return;
        }

        if ran_paged {
            // RAN paging: the network holds this UE's context and pages it by the
            // I-RNTI its suspendConfig assigned. The UE resumes with mt-Access
            // (§5.3.13.2, #38); nothing is forwarded to the NAS, which sees the
            // resume itself (TS 24.501 §5.3.1.4).
            info!(
                "RAN paging by cell {cell_id}: I-RNTI {:#x}, resuming (TS 38.331 §5.3.2.3)",
                self.inactive
                    .as_ref()
                    .map_or(0, InactiveContext::full_i_rnti)
            );
            self.initiate_resume(ResumeCause::MtAccess).await;
            return;
        }

        info!(
            "Paged by cell {cell_id} in {state}: 5G-S-TMSI {:02x?}",
            cn_matched[0]
        );

        if let Err(e) = self
            .task_base
            .nas_tx
            .send(NasMessage::Paging {
                paging_s_tmsi: cn_matched,
            })
            .await
        {
            error!("Failed to deliver paging indication to NAS: {}", e);
        }

        // CN paging of a UE in RRC_INACTIVE (§5.3.2.3, #739): the core network,
        // not the RAN, is looking for it, so the UE goes to RRC_IDLE (§5.3.11,
        // release cause 'other') and the NAS answers from 5GMM-IDLE with a
        // SERVICE REQUEST (TS 24.501 §5.3.1.4). Before #739 the UE resumed here,
        // so this path was never exercised.
        if state == RrcState::Inactive {
            self.leave_rrc_inactive_on_cn_paging().await;
        }
    }

    /// The actions upon going to RRC_IDLE from RRC_INACTIVE on CN paging
    /// (TS 38.331 §5.3.11, release cause 'other', #739).
    ///
    /// The UE Inactive AS context goes, with its I-RNTI, its `t380` and its keys;
    /// so does a resume in progress, whose T319 stops (§5.3.11 stops every timer
    /// but a listed few), and the NAS message it carried. The gNB learns the
    /// I-RNTI is abandoned when the SERVICE REQUEST sets up a new connection
    /// (TS 38.300 §9.2.2.2).
    ///
    /// The NAS is not sent a separate release indication: the paging indication
    /// sent just before is, for a NAS in 5GMM-CONNECTED mode with RRC inactive
    /// indication, the AMF paging indication that moves it to 5GMM-IDLE (TS
    /// 24.501 §5.3.1.4). A release indication arriving after it would abort the
    /// SERVICE REQUEST the NAS has already started in answer (#316).
    async fn leave_rrc_inactive_on_cn_paging(&mut self) {
        if self.resume_proc.is_in_progress() {
            info!("CN paging while a resume is in progress: the resume is abandoned");
        }
        self.resume_proc.reset();
        self.initial_nas_pdu = None;
        if let Err(e) = self.state_machine.on_rrc_release() {
            warn!("Could not leave RRC_INACTIVE for RRC_IDLE on CN paging: {e}");
            return;
        }
        self.discard_connection_context().await;
        info!("CN paging in RRC_INACTIVE: UE Inactive AS context discarded, RRC_IDLE (TS 38.331 §5.3.11)");
    }

    /// Handle DL-CCCH message (RRC Setup, RRC Reject)
    async fn handle_dl_ccch_message(&mut self, cell_id: i32, pdu: &OctetString) {
        let bytes = pdu.data();
        if bytes.is_empty() {
            return;
        }

        // TYPED dispatch on the decoded `DL-CCCH-MessageType.c1` (TS 38.331
        // §6.2.1), not on `bytes[0] & 0x0F` (issue #151). The nibble it replaces
        // read a real `RRCReject` -- which carries no transaction identifier and
        // so leads with 0x00 -- as an `RRCSetup`, and would have dropped an
        // `RRCSetup` at tid 1 or 3 outright once tids stopped being pinned.
        //
        // No DL-CCCH arm for an RRCReestablishment: TS 38.331 §6.2.1 puts it on
        // DL-DCCH/SRB1, which is where it is handled (issue #37).
        match dispatch_dl_ccch(bytes) {
            Ok(DlCcchMessage::RrcSetup(setup)) => {
                info!(
                    "Received RRC Setup from cell {} (tid {})",
                    cell_id, setup.rrc_transaction_id
                );
                // A fallback when it answers a re-establishment or a resume
                // (§5.3.3.4, #669): `handle_rrc_setup` tells them apart.
                self.handle_rrc_setup(cell_id, Some(&setup)).await;
            }
            Ok(DlCcchMessage::RrcReject { wait_time_s }) => {
                warn!(
                    "Received RRC Reject from cell {} (waitTime {:?} s)",
                    cell_id, wait_time_s
                );
                self.handle_rrc_reject(cell_id, wait_time_s).await;
            }
            Ok(DlCcchMessage::Unsupported) => {
                debug!(
                    "Unhandled DL-CCCH message from cell {} (a spare or \
                     messageClassExtension arm)",
                    cell_id
                );
            }
            Err(e) => {
                // Not a decodable DL-CCCH-Message. The only such PDU in this tree
                // is the gNB's hand-built RRCSetup fallback, emitted when the ASN.1
                // encode fails (`build_rrc_setup`, retired with issue #107): keep
                // establishment working rather than stranding the UE, and let
                // `handle_rrc_setup` warn about the undecodable payload.
                if bytes[0] & 0x80 == 0 {
                    warn!(
                        "DL-CCCH from cell {} is not a decodable DL-CCCH-Message \
                         ({}); treating it as the peer's RRCSetup fallback framing",
                        cell_id, e
                    );
                    self.handle_rrc_setup(cell_id, None).await;
                } else {
                    debug!("Undecodable DL-CCCH message from cell {}: {}", cell_id, e);
                }
            }
        }
    }

    /// Handle a DL-DCCH message on SRB2 (#937): a DLInformationTransfer. The other
    /// messages this UE reads come on SRB1 (TS 38.331 §6.2.2).
    async fn handle_dl_srb2_message(&mut self, cell_id: i32, pdu: &OctetString) {
        if !self.is_active_cell(cell_id) {
            debug!("Ignoring a message on SRB2 from non-active cell {cell_id}");
            return;
        }
        if self.srb2.is_none_or(|srb2| srb2.suspended) {
            warn!("Discarding a message on SRB2, which is suspended or not set up");
            return;
        }
        let plain = match self.unprotect_dl_dcch(RrcChannel::DlDcchSrb2, pdu.data()) {
            Ok(Some(plain)) => plain,
            Ok(None) => return,
            Err(SrbIntegrityFailure) => {
                self.handle_srb1_integrity_failure(cell_id).await;
                return;
            }
        };
        match dispatch_dl_dcch(&plain) {
            Ok(DlDcchMessage::DlInformationTransfer(transfer)) => {
                if let Some(nas) = transfer.dedicated_nas_message {
                    self.forward_nas_to_nas_task(OctetString::from_slice(&nas))
                        .await;
                }
            }
            Ok(_) => warn!("A message on SRB2 that belongs on SRB1; discarded"),
            Err(e) => debug!("Undecodable message on SRB2 from cell {cell_id}: {e}"),
        }
    }

    /// Handle DL-DCCH message on SRB1 (DL Information Transfer, RRC Release, etc.)
    async fn handle_dl_dcch_message(&mut self, cell_id: i32, pdu: &OctetString) {
        if !self.is_active_cell(cell_id) {
            debug!("Ignoring DL-DCCH from non-active cell {}", cell_id);
            return;
        }

        // Wave-6 C2 model assertion: DCCH signalling rides SRB1, which the
        // RRCSetup must have established (TS 38.331 §5.3.5.6.3) and which
        // handle_rrc_setup records BEFORE any DL-DCCH message (e.g. the
        // SecurityModeCommand) is handled. Tolerated as a warning until
        // C5/C6 make DCCH framing fail-closed.
        if self.srb1_config.is_none() {
            warn!(
                "DL-DCCH message from cell {} but no SRB1 was recorded from \
                 the RRCSetup (peer sent no srb-ToAddModList?)",
                cell_id
            );
        }

        // §5.3.7.4/§5.3.7.5 (#285 review): with SRB1 suspended for a
        // re-establishment, the only DL-DCCH PDU acted on is the RRCReestablishment,
        // integrity protected and not ciphered, and only once its MAC-I verifies
        // with the key it re-derives.
        if self.srb1_suspended_for_reestablishment {
            self.handle_suspended_srb1_pdu(cell_id, pdu.data()).await;
            return;
        }

        // SRB1 PDCP (#285): once AS security is active every DL-DCCH PDU is
        // verified and deciphered first, because everything below reads its
        // leading bytes and a ciphered PDU has none worth reading.
        let plain = match self.unprotect_dl_dcch(RrcChannel::DlDcch, pdu.data()) {
            Ok(Some(plain)) => plain,
            Ok(None) => return,
            Err(SrbIntegrityFailure) => {
                self.handle_srb1_integrity_failure(cell_id).await;
                return;
            }
        };
        let bytes = plain.as_slice();
        if bytes.is_empty() {
            return;
        }

        // The INTEGRITY-PROTECTED AS SecurityModeCommand is recognised before the
        // typed dispatch below, and the reason is not routing: its PDCP payload is
        // `header || smc_uper || MAC-I`, which is not a bare DL-DCCH-Message, so the typed
        // decode would reject it (or, worse, accept a prefix). Default-off: with
        // the AS-security wire gate off this whole block is skipped and an
        // unprotected SMC is answered by the dispatch arm below (TS 38.331
        // §5.3.4.2 requires the protection, so "unprotected" is not compliant).
        if as_security_enabled(&self.task_base.config)
            && bytes.len() > SRB_HEADER_LEN + MAC_I_LEN
            && bytes[..SRB_HEADER_LEN] == [0, 0]
        {
            // The SecurityModeCommand arrives INTEGRITY PROTECTED and unciphered
            // (TS 38.331 §5.3.4.2) at COUNT 0, so the PDCP PDU is
            // `header || smc_uper || MAC-I`, and the header is covered by the MAC-I.
            // Split explicitly rather than relying on the UPER decoder to tolerate
            // trailing octets: the MAC-I must be verified over exactly the bytes the
            // gNB signed, and "whatever the decoder did not consume" is not that.
            let (signed, mac) = bytes.split_at(bytes.len() - MAC_I_LEN);
            if let Ok(smc) = decode_security_mode_command(&signed[SRB_HEADER_LEN..]) {
                info!(
                    "Received AS SecurityModeCommand from cell {} (tid {})",
                    cell_id, smc.rrc_transaction_id
                );
                let mac_i: [u8; MAC_I_LEN] =
                    mac.try_into().expect("split_at yields exactly MAC_I_LEN");
                self.handle_as_security_mode_command(smc, signed, mac_i)
                    .await;
                return;
            }
        }

        // Simulator framing, matched on the WHOLE first byte and before the typed
        // dispatch. Both codes sit in the `messageClassExtension` space (top bit
        // set), so neither can collide with a real `c1` message at any transaction
        // identifier -- which the 0x0D/0x0E pair they replaced did, and which is
        // what made unpinning the tid unsafe (issue #151). Issue #107 replaces the
        // envelopes with real UPER; the CHO container also needs a Rel-16 schema
        // (issue #105).
        if bytes[0] == SIM_RECONFIGURATION_WITH_CHO {
            self.handle_conditional_reconfiguration(bytes).await;
            return;
        }
        if bytes[0] == SIM_RECONFIGURATION_WITH_SCELL {
            self.handle_scell_reconfiguration(bytes).await;
            return;
        }

        // TYPED dispatch on the decoded `DL-DCCH-MessageType.c1` (TS 38.331
        // §6.2.1), replacing `bytes[0] & 0x0F` (issue #151). The nibble was a
        // function of the message index AND the transaction identifier, so it
        // routed `DLInformationTransfer` (0x28) into the RRCResume arm -- dropping
        // downlink NAS silently -- reached `UECapabilityEnquiry` only through a
        // bespoke envelope byte, and forced every gNB->UE tid to 0.
        match dispatch_dl_dcch(bytes) {
            Ok(DlDcchMessage::RrcReconfiguration(reconfiguration)) => {
                debug!(
                    "Received RRC Reconfiguration from cell {} (tid {})",
                    cell_id, reconfiguration.rrc_transaction_id
                );
                self.handle_rrc_reconfiguration(cell_id, bytes, &reconfiguration)
                    .await;
            }
            Ok(DlDcchMessage::RrcResume(resume)) => {
                self.handle_rrc_resume(cell_id, &resume).await;
            }
            Ok(DlDcchMessage::RrcRelease(release)) => {
                self.handle_rrc_release_message(cell_id, Some(&release))
                    .await;
            }
            Ok(DlDcchMessage::RrcReestablishment(reestablishment)) => {
                self.handle_rrc_reestablishment(cell_id, &reestablishment)
                    .await;
            }
            Ok(DlDcchMessage::SecurityModeCommand(smc)) => {
                // An SMC that decodes as a BARE DL-DCCH-Message carried no MAC-I,
                // so it was not integrity protected -- which TS 38.331 §5.3.4.2
                // requires. The protected form is handled above. Either the peer
                // sent it unprotected, or this UE's AS-security wire gate is off
                // and it has no context to verify with; both are "unable to
                // comply", which §5.3.4.3 answers with a SecurityModeFailure
                // rather than with silence.
                warn!(
                    "Received an UNPROTECTED AS SecurityModeCommand from cell {} \
                     (tid {}, as_security_enabled={}); answering SecurityModeFailure \
                     (TS 38.331 §5.3.4.3)",
                    cell_id,
                    smc.rrc_transaction_id,
                    as_security_enabled(&self.task_base.config)
                );
                // The refusal stands -- and the KEYS are still recorded, because
                // those are two different questions (issue #201).
                //
                // Refusing the command is about the WIRE: an unprotected SMC cannot
                // be verified, so this UE will not start protecting SRB1 on the
                // strength of it. But TS 38.331 §5.3.13.3 needs `K_RRCint` for
                // something the wire never carries -- the `resumeMAC-I` of an
                // `RRCResumeRequest1` -- and the gNB derives that key regardless
                // (`activate_as_security` sends `AsSecurityForReestablishment`
                // unconditionally, nextgsim-gnb/src/ngap/task.rs). So both ends
                // already hold the same K_RRCint here; only the UE was throwing its
                // copy away.
                //
                // That is what made RRC_INACTIVE unreachable in every SHIPPED
                // configuration: `initiate_resume` requires `self.as_security`, and
                // with the gate off nothing ever set it, so every `ue-suspend`
                // ended in a fallback to RRC_IDLE and a fresh `InitialUEMessage`.
                self.store_inactive_as_context(&smc);
                self.send_security_mode_failure(smc.rrc_transaction_id)
                    .await;
            }
            Ok(DlDcchMessage::DlInformationTransfer(transfer)) => {
                match transfer.dedicated_nas_message {
                    Some(nas) => {
                        debug!(
                            "DLInformationTransfer from cell {} (tid {}): forwarding \
                             {} NAS octets",
                            cell_id,
                            transfer.rrc_transaction_id,
                            nas.len()
                        );
                        self.forward_nas_to_nas_task(OctetString::from_slice(&nas))
                            .await;
                    }
                    // `dedicatedNAS-Message` is OPTIONAL (TS 38.331 §6.2.2). An
                    // empty transfer is well-formed and carries nothing to deliver.
                    None => debug!(
                        "DLInformationTransfer from cell {} carried no dedicatedNAS-Message",
                        cell_id
                    ),
                }
            }
            Ok(DlDcchMessage::UeCapabilityEnquiry(enquiry)) => {
                info!("Received UECapabilityEnquiry from cell {}", cell_id);
                self.handle_ue_capability_enquiry(&enquiry).await;
            }
            Ok(DlDcchMessage::CounterCheck(check)) => self.handle_counter_check(check).await,
            Ok(DlDcchMessage::Unsupported) => {
                debug!(
                    "Unhandled DL-DCCH message from cell {}: \
                     mobilityFromNRCommand, a spare or messageClassExtension",
                    cell_id
                );
            }
            Err(e) => {
                // Not a decodable DL-DCCH-Message. A raw NAS PDU (5GMM EPD 0x7E,
                // 5GSM 0x2E) is the one such payload this tree still delivers.
                if bytes.len() >= 2 && (bytes[0] == 0x7E || bytes[0] == 0x2E) {
                    debug!("Received raw NAS PDU, forwarding to NAS task");
                    self.forward_nas_to_nas_task(pdu.clone()).await;
                } else {
                    debug!(
                        "Undecodable DL-DCCH message from cell {} (leading byte \
                         {:#04x}): {}",
                        cell_id, bytes[0], e
                    );
                }
            }
        }
    }

    /// CounterCheck (TS 38.331 §5.3.6.3, #938): the COUNTs are in the RLS task, which
    /// answers with [`RrcMessage::DrbCounts`].
    async fn handle_counter_check(&mut self, check: CounterCheckData) {
        // It is always integrity protected (TS 33.501 §6.13), and the answer tells how
        // much the UE has sent.
        if self.srb1_pdcp.is_none() {
            warn!("Ignoring a CounterCheck: AS security is not active");
            return;
        }
        let established = self.drb_sessions.drb_ids();
        self.send_rls(RlsMessage::ReadDrbCounts { check, established })
            .await;
    }

    /// Answers a CounterCheck with the COUNTs of the DRBs, unless the connection it came
    /// on has ended.
    async fn answer_counter_check(
        &mut self,
        check: &CounterCheckData,
        established: &[u8],
        counts: &[CountInfo],
    ) {
        if self.srb1_pdcp.is_none() {
            debug!("A CounterCheck is not answered: the connection has ended");
            return;
        }
        let answer = check.answer(established, counts);
        info!(
            "CounterCheck: {} DRBs asked for, {} differ",
            check.drbs.len(),
            answer.drbs.len()
        );
        match encode_counter_check_response(&answer) {
            Ok(pdu) => {
                self.send_uplink_rrc(RrcChannel::UlDcch, OctetString::from_slice(&pdu))
                    .await;
            }
            Err(e) => error!("Failed to encode CounterCheckResponse: {e}"),
        }
    }

    /// Act on an `RRCResume` (TS 38.331 §5.3.13.4): leave RRC_INACTIVE, spend the
    /// suspend configuration and answer `RRCResumeComplete`.
    ///
    /// The transaction identifier comes from the DECODED message. The nibble
    /// dispatcher read it from `bytes[1]`, which is a byte of `RRCResume-IEs`
    /// content, not the tid -- the tid is in bits 5-6 of the leading byte.
    async fn handle_rrc_resume(&mut self, cell_id: i32, resume: &RrcResumeData) {
        info!(
            "Received RRCResume from cell {} (tid {})",
            cell_id, resume.rrc_transaction_id
        );
        // An RRCResume answers an RRCResumeRequest (§5.3.13.4). With none waiting
        // (a resume CN paging abandoned, #739, or one T319 already failed) it is
        // stale: acting on it would take the NAS message of the connection being
        // set up meanwhile and report a failure that aborts its procedure.
        if !self.resume_proc.is_in_progress() {
            warn!("RRCResume with no resume in progress: ignored");
            return;
        }

        // The NAS that TRIGGERED the resume rides the Complete (TS 38.331
        // §5.3.13.4). `initiate_resume` stores it in `initial_nas_pdu` precisely so
        // it can, and issue #38's comment there says so -- but the argument here was
        // hardcoded `None`, so the MO data that caused the resume was never sent and
        // the UE went to CONNECTED with nothing to show for it. Found by a test
        // written for the encoding, which is the only reason it was visible at all:
        // the bespoke framing appended a NAS that was always absent.
        let pending_nas = self.initial_nas_pdu.take().map(|pdu| pdu.data().to_vec());
        match self.resume_proc.on_resume_received(
            resume.rrc_transaction_id,
            pending_nas,
            &mut self.state_machine,
        ) {
            Ok(complete_params) => {
                // The suspend configuration is spent: the network has resumed
                // this UE and will assign a NEW I-RNTI if it suspends it again
                // (TS 38.331 §5.3.13.3). Keeping the old one would have the UE
                // authenticate a later resume against a context that no longer
                // exists -- or, worse, another UE's.
                self.inactive = None;
                self.suspended_in_cell_identity = None;
                self.security_before_resume = None;
                self.serving_cell_id = Some(cell_id);

                // §5.3.13.4: apply the resume's `measConfig` (issue #170). The
                // resume carries `fullConfig`, so this is not a nicety — the UE has
                // just been told to release its stored configuration, and this is
                // the measurement configuration it is to have instead.
                if let Some(signalled) = resume.meas_config.as_ref() {
                    self.apply_signalled_meas_config(signalled);
                }
                // And the serving cell the events are written against: the
                // measurement manager's is stale after a suspend.
                self.measurement_manager.set_serving_cell(Some(cell_id));

                // §5.3.13.4: "if the RRCResume includes the fullConfig: perform the
                // full configuration procedure as specified in 5.3.5.11", and "if
                // the RRCResume includes the radioBearerConfig: perform the radio
                // bearer configuration according to 5.3.5.6" (#671). The DRBs the
                // UE kept across the suspend are released, the ones named are set
                // up, and the NAS learns each session whose user plane that
                // released or established, before the RrcConnectionResumed below.
                // A fullConfig resume naming no radio bearer releases them all.
                // Before the Complete, as for a reconfiguration: the network may
                // send on the DRBs as soon as it arrives.
                match resume.radio_bearer_config.as_ref() {
                    Some(rbc) => {
                        self.apply_radio_bearer_config(
                            rbc,
                            resume.master_cell_group.as_deref(),
                            resume.full_config,
                        )
                        .await
                    }
                    None if resume.full_config => {
                        self.apply_radio_bearer_config(&no_radio_bearers(), None, true)
                            .await
                    }
                    None => {}
                }
                if !resume.full_config {
                    // The DRBs that stay run on the keys of the resume (#922)
                    self.rekey_drbs().await;
                }

                // A real UPER `RRCResumeComplete` (TS 38.331 §6.2.2). It used to be
                // hand-built as `[0x08, tid, 0x00, NAS…]`, which put the tid and the
                // NAS at byte offsets no decoder reads: the gNB recovered the NAS
                // only through its matching bespoke slice.
                match encode_rrc_resume_complete(&RrcResumeCompleteParams {
                    rrc_transaction_id: complete_params.rrc_transaction_id,
                    dedicated_nas_message: complete_params.dedicated_nas_message.clone(),
                    selected_plmn_identity: complete_params.selected_plmn_identity,
                }) {
                    Ok(bytes) => {
                        self.send_uplink_rrc(RrcChannel::UlDcch, OctetString::from_slice(&bytes))
                            .await;
                        self.resume_drbs().await;
                    }
                    Err(e) => {
                        error!("Failed to encode RRCResumeComplete: {e}");
                        self.resume_drbs().await;
                        return;
                    }
                }

                // Notify NAS that the suspended connection is back: a resume, not a
                // new connection, so NAS restores its secure exchange (#603).
                if let Err(e) = self
                    .task_base
                    .nas_tx
                    .send(NasMessage::RrcConnectionResumed)
                    .await
                {
                    error!("Failed to notify NAS after RRC resume: {}", e);
                }
                info!("RRC resume complete on cell {}", cell_id);
            }
            Err(e) => {
                warn!("RRCResume handling failed ({}), falling back to idle", e);
                // Resume failed; ensure NAS is told the connection is gone
                if let Err(ne) = self
                    .task_base
                    .nas_tx
                    .send(NasMessage::RrcEstablishmentFailure)
                    .await
                {
                    error!("Failed to send RrcEstablishmentFailure: {}", ne);
                }
            }
        }
    }

    /// Handle RRC Setup message
    ///
    /// `setup` is the message the typed DL-CCCH dispatch already decoded, so it
    /// is decoded ONCE; `None` means the peer sent its undecodable fallback
    /// framing, which is tolerated (warn + legacy behaviour) so the matched sim
    /// stays default-safe -- no config flag.
    async fn handle_rrc_setup(&mut self, cell_id: i32, setup: Option<&RrcSetupData>) {
        // TS 38.331 §5.3.3.4: an RRCSetup answers an RRCSetupRequest, or it is
        // the fallback of an RRCReestablishmentRequest or an RRCResumeRequest
        // (§5.3.13.7, #669). Checked before anything is applied: an RRCSetup
        // that answers none of them, in RRC_CONNECTED or in RRC_INACTIVE with
        // no resume in flight, is ignored, not half-applied.
        let reestablishing = self.reestablishment_proc.is_in_progress();
        let resuming = self.resume_proc.is_in_progress();
        let state = self.state_machine.state();
        let answers_something = match state {
            RrcState::Idle => true,
            RrcState::Inactive => resuming,
            RrcState::Connected => false,
        };
        if !answers_something {
            warn!("RRCSetup in {state} answers no request of this UE: ignored");
            return;
        }
        let fallback = reestablishing || resuming;

        // RRCSetup received: stop the T300 establishment guard (TS 38.331
        // §5.3.3.4) before applying the configuration.
        self.stop_t300();
        if fallback {
            self.discard_context_for_setup_fallback(reestablishing, resuming);
        }

        // Wave-6 C2: per TS 38.331 §5.3.3.4 the UE shall apply the
        // radioBearerConfig (SRB1 establishment, §5.3.5.6.3) and the
        // masterCellGroup.
        //
        // The echoed transaction identifier is recorded even when the
        // radioBearerConfig is unusable: the gNB verifies the echo fail-closed
        // (TS 38.331 §5.3.3, `RrcProcedure::Setup`), so a UE that answered 0
        // because SRB1 was missing would have its Complete DISCARDED and the
        // establishment would fail for the wrong reason.
        self.rrc_setup_transaction_id = setup.map(|s| s.rrc_transaction_id);
        match setup {
            Some(setup) => self.apply_rrc_setup_config(setup),
            None => warn!(
                "RRCSetup payload not decodable as ASN.1 DL-CCCH; \
                 proceeding with legacy connection setup"
            ),
        }

        // Transition to connected state
        if let Err(e) = self.state_machine.on_rrc_setup() {
            warn!("Failed to transition to connected state: {}", e);
            return;
        }

        self.serving_cell_id = Some(cell_id);
        info!("RRC connection established with cell {}", cell_id);

        // Set up default measurements for handover
        self.setup_default_measurements();
        self.measurement_manager.set_serving_cell(Some(cell_id));

        // A new connection carries no DRB yet (§5.3.3.4: only SRB1): whatever
        // L2 state an earlier connection left on the RLS task goes, so the DRBs
        // this connection sets up start at COUNT 0 like the gNB's (#315).
        self.send_rls(RlsMessage::ReleaseDrbs).await;
        self.keyed_drbs.clear();
        self.drb_sessions.clear();
        // A new connection: SRB1 is unprotected until this connection's own
        // SecurityModeCommand (§5.3.3.4, #285).
        self.srb1_pdcp = None;
        self.srb2 = None;
        self.report_held_nas_unsent().await;
        // A suspension for a re-establishment does not outlive the connection it
        // was for: the next connection's SRB1 starts afresh (#348 run).
        self.srb1_suspended_for_reestablishment = false;

        if fallback {
            // §5.3.3.4: "indicate to upper layers fallback of the RRC
            // connection". The NAS enters 5GMM-IDLE and answers with the message
            // the RRCSetupComplete carries (TS 24.501 §5.3.1.2), which
            // `handle_uplink_nas_delivery` puts in it.
            self.fallback_nas_deadline =
                Some(tokio::time::Instant::now() + Duration::from_millis(self.t300_duration_ms));
            if let Err(e) = self
                .task_base
                .nas_tx
                .send(NasMessage::RrcConnectionFallback)
                .await
            {
                error!("Failed to indicate the fallback to NAS: {}", e);
            }
            return;
        }
        self.fallback_nas_deadline = None;
        self.complete_rrc_setup().await;
    }

    /// Send the RRCSetupComplete with the initial NAS message and tell the NAS
    /// the connection is set up.
    async fn complete_rrc_setup(&mut self) {
        // Send RRC Setup Complete with initial NAS
        self.send_rrc_setup_complete().await;

        // Notify NAS of connection setup
        if let Err(e) = self
            .task_base
            .nas_tx
            .send(NasMessage::RrcConnectionSetup)
            .await
        {
            error!("Failed to notify NAS of RRC setup: {}", e);
        }
    }

    /// TS 38.331 §5.3.3.4 (#669), for an RRCSetup that answers a
    /// re-establishment or a resume: the procedure ends, the UE "discard[s] any
    /// stored UE Inactive AS context and suspendConfig" and "any current AS
    /// security context", and an RRC_INACTIVE UE leaves it (the setup then
    /// moves it to RRC_CONNECTED from RRC_IDLE, as for any new connection).
    ///
    /// The NAS message a resume was carrying goes too: the NAS proceeds with its
    /// procedure on the fallback indication (TS 24.501 §5.3.1.2) and sends the
    /// message again, for this new connection.
    fn discard_context_for_setup_fallback(&mut self, reestablishing: bool, resuming: bool) {
        info!(
            "RRCSetup answers the {}: fallback of the RRC connection (TS 38.331 §5.3.3.4)",
            if reestablishing {
                "re-establishment"
            } else {
                "resume"
            }
        );
        if reestablishing {
            self.reestablishment_proc.on_rrc_setup_fallback();
        }
        if resuming {
            self.resume_proc.on_setup_fallback();
        }
        self.inactive = None;
        self.suspended_in_cell_identity = None;
        self.as_security = None;
        self.inactive_as_security = None;
        self.security_before_resume = None;
        self.initial_nas_pdu = None;
        if self.state_machine.state() == RrcState::Inactive {
            if let Err(e) = self.state_machine.on_rrc_release() {
                warn!("Could not leave RRC_INACTIVE for the fallback: {e}");
            }
        }
    }

    /// Applies the decoded RRCSetup configuration (Wave-6 C2, TS 38.331
    /// §5.3.3.4): records the transaction id, the SRB1 RadioBearerConfig and
    /// the decoded CellGroupConfig on the UE RRC state — BEFORE any SRB1
    /// (DL-DCCH) message can be handled.
    ///
    /// Tolerance: a decodable RRCSetup that does NOT establish SRB1 (e.g. the
    /// pre-Wave-6 placeholder `[0x20, 0x00, 0x04, 0x00]`) is warned about and
    /// records nothing; external behavior is unchanged.
    fn apply_rrc_setup_config(&mut self, setup: &RrcSetupData) {
        let radio_bearer_config: RadioBearerConfig = match decode_rrc(&setup.radio_bearer_config) {
            Ok(config) => config,
            Err(e) => {
                warn!(
                    "RRCSetup radioBearerConfig not decodable ({}); tolerated",
                    e
                );
                return;
            }
        };

        let has_srb1 = radio_bearer_config
            .srb_to_add_mod_list
            .as_ref()
            .is_some_and(|list| list.0.iter().any(|srb| srb.srb_identity.0 == 1));
        if !has_srb1 {
            warn!(
                "RRCSetup radioBearerConfig does not establish SRB1 \
                 (TS 38.331 §5.3.5.6.3 violation by the peer); tolerated, no SRB1 recorded"
            );
            return;
        }

        // masterCellGroup is OCTET STRING (CONTAINING CellGroupConfig).
        let cell_group_config: Option<CellGroupConfig> = match decode_rrc(&setup.master_cell_group)
        {
            Ok(config) => Some(config),
            Err(e) => {
                warn!(
                    "RRCSetup masterCellGroup not decodable as CellGroupConfig ({}); \
                     SRB1 recorded from radioBearerConfig only",
                    e
                );
                None
            }
        };

        let lcid = cell_group_config.as_ref().and_then(|cgc| {
            cgc.rlc_bearer_to_add_mod_list
                .as_ref()
                .and_then(|list| list.0.first())
                .map(|bearer| bearer.logical_channel_identity.0)
        });

        info!(
            "SRB1 established (LCID {}), rrc_transaction_id={}",
            lcid.unwrap_or(1),
            setup.rrc_transaction_id
        );

        self.srb1_config = Some(Srb1Config {
            rrc_transaction_id: setup.rrc_transaction_id,
            radio_bearer_config,
            cell_group_config,
        });
    }

    /// Send RRC Setup Complete message using proper ASN.1 UPER encoding
    async fn send_rrc_setup_complete(&mut self) {
        let nas_pdu = if let Some(pdu) = self.initial_nas_pdu.take() {
            pdu
        } else {
            warn!("send_rrc_setup_complete called but initial_nas_pdu is None — ignoring");
            return;
        };
        let nas_data = nas_pdu.data().to_vec();

        // No RedCap indication is signalled here. It used to be, as a private 0xFE
        // marker TLV inside `lateNonCriticalExtension`; #105 established that TS
        // 38.331 defines no `redCapIndication` IE in any release, and that the
        // conformant declaration is `supportOfRedCap-r17` in
        // `UE-NR-Capability-v1700`. This UE now declares RedCap in the capability
        // transfer the gNB triggers right after setup -- see
        // `handle_ue_capability_enquiry`.

        // TS 38.331 §5.3.3.4: "if upper layers provide one or more S-NSSAI", for the
        // gNB's choice of an AMF (TS 38.413 §8.6.1.2)
        let s_nssai_list: Option<Vec<RrcSNssai>> =
            (!self.initial_nas_nssai.is_empty()).then(|| {
                self.initial_nas_nssai
                    .iter()
                    .map(|s| RrcSNssai {
                        sst: s.sst,
                        sd: s.sd_as_u32(),
                    })
                    .collect()
            });
        if let Some(ref list) = s_nssai_list {
            info!("Signalling {} S-NSSAI(s) in RRCSetupComplete", list.len());
        }

        // TS 38.331 §5.3.3.4: the 5G-S-TMSI, of which the RRCSetupRequest may have
        // carried the first part, or the registered AMF
        let part1_of = self.setup_request_s_tmsi.take();
        let ng_5g_s_tmsi_value = match (part1_of, self.registered_identity) {
            (Some(s_tmsi), _) => Some(Ng5gSTmsiValue::Part2((s_tmsi >> 39) as u16)),
            (None, Some(RegisteredIdentity::STmsi(s_tmsi))) => {
                Some(Ng5gSTmsiValue::Full(s_tmsi_value(s_tmsi)))
            }
            _ => None,
        };
        let registered_amf = match self.registered_identity {
            Some(RegisteredIdentity::Guami {
                plmn,
                amf_region_id,
                amf_set_id,
                amf_pointer,
            }) if ng_5g_s_tmsi_value.is_none() => Some(RegisteredAmfParams {
                plmn: self.plmn_unless_selected(plmn),
                amf_region_id,
                amf_set_id,
                amf_pointer,
            }),
            _ => None,
        };

        let camp = self
            .serving_cell_id
            .and_then(|id| self.cell_selector.get_cell(id));
        let selected_plmn_identity = camp.and_then(|cell| cell.sib1.network_index).unwrap_or(1);
        let params = RrcSetupCompleteParams {
            guami_type: registered_amf.as_ref().map(|_| GuamiType::Native),
            registered_amf,
            // The tid the RRCSetup carried, echoed as TS 38.331 §5.3.3.4
            // requires. No longer pinned to 0 (issue #151): the gNB now cycles
            // 0..3 per UE and verifies this echo FAIL-CLOSED, so a pinned 0
            // would have its Complete discarded for every tid but one. 0 only
            // when the peer's RRCSetup was undecodable and no tid was learned.
            rrc_transaction_id: self.rrc_setup_transaction_id.unwrap_or(0),
            selected_plmn_identity,
            s_nssai_list,
            dedicated_nas_message: nas_data.clone(),
            ng_5g_s_tmsi_value,
        };

        let pdu = match encode_rrc_setup_complete(&params) {
            Ok(bytes) => {
                debug!("ASN.1 RRCSetupComplete encoded: {} bytes", bytes.len());
                OctetString::from_slice(&bytes)
            }
            Err(e) => {
                warn!(
                    "ASN.1 RRCSetupComplete encoding failed ({}), using fallback",
                    e
                );
                let mut rrc_pdu = Vec::with_capacity(nas_data.len() + 3);
                rrc_pdu.push(0x04);
                rrc_pdu.push(0x00);
                rrc_pdu.push(0x01);
                rrc_pdu.extend_from_slice(&nas_data);
                OctetString::from_slice(&rrc_pdu)
            }
        };

        self.send_uplink_rrc(RrcChannel::UlDcch, pdu).await;
    }

    /// The PLMN of a registered AMF, which is left out when it is the selected PLMN
    /// (TS 38.331 §5.3.3.4).
    fn plmn_unless_selected(&self, bcd: [u8; 3]) -> Option<RegisteredAmfPlmn> {
        let plmn = plmn_from_bcd(&bcd);
        let selected = self
            .serving_cell_id
            .and_then(|id| self.cell_selector.get_cell(id))
            .map(|cell| cell.sib1.plmn);
        if selected == Some(plmn) {
            return None;
        }
        let digit = |value: u16, unit: u16| (value / unit % 10) as u8;
        let mcc = [100, 10, 1].map(|unit| digit(plmn.mcc, unit));
        let mnc_units: &[u16] = if plmn.long_mnc {
            &[100, 10, 1]
        } else {
            &[10, 1]
        };
        Some(RegisteredAmfPlmn {
            mcc: Some(mcc),
            mnc: mnc_units
                .iter()
                .map(|unit| digit(plmn.mnc, *unit))
                .collect(),
        })
    }

    /// Handle RRC Reject message
    ///
    /// TS 38.331 §5.3.15.2: T300 and T319 stop, T302 starts with the
    /// `waitTime`, and the upper layers are told access barring is applicable
    /// for all access categories except '0' and '2'. A reject of a resume
    /// leaves the UE in RRC_INACTIVE (nextgsim#738); the NAS is told the resume
    /// failed only when it asked for the resume (§5.3.13.2 upper-layer
    /// triggers), not for a RAN-paging or RNA-update resume.
    async fn handle_rrc_reject(&mut self, _cell_id: i32, wait_time_s: Option<u8>) {
        // RRCReject ends the establishment attempt: stop T300 (TS 38.331
        // §5.3.3.2 stops it on RRCReject, not only on RRCSetup) and drop the
        // pending initial NAS so a later spurious expiry can't fire.
        self.stop_t300();
        self.initial_nas_pdu = None;
        match wait_time_s {
            Some(secs) => self.start_t302(secs),
            // §6.2.2: "The field is always included." Without it there is no
            // T302, so nothing bars the next attempt.
            None => warn!("RRCReject without waitTime: T302 not started"),
        }
        let barred = AccessCategories::BARRED_BY_T302;

        if self.state_machine.state() == RrcState::Inactive && self.resume_proc.is_in_progress() {
            let cause = self.resume_proc.on_reject_received();
            if let Some(before) = self.security_before_resume.take() {
                // §5.3.15.2: the keys derived for the resume go, and the UE
                // Inactive AS context is as it was suspended (#922).
                self.as_security = before.as_security;
                self.inactive_as_security = before.inactive_as_security;
                self.as_ncc = before.as_ncc;
                self.nh_chain = before.nh_chain;
            }
            if cause == Some(ResumeCause::RnaUpdate) {
                // §5.3.15.2: the RNA update is still owed (nextgsim#745).
                info!("RRCReject of an RNA update: pendingRNA-Update set");
                self.pending_rna_update = true;
            }
            if !cause.is_some_and(ResumeCause::is_triggered_by_upper_layers) {
                info!(
                    "RRCReject of a {} resume: staying in RRC_INACTIVE; the NAS did not ask \
                     for it and is not told",
                    cause.map_or_else(|| "?".to_string(), |c| c.to_string())
                );
                return;
            }
            self.report_resume_failure_barred(barred, self.nas_access_attempt)
                .await;
            if self.t302_deadline.is_none() {
                // No T302 runs, so the barring is alleviated at once (§5.3.14.4).
                self.end_t302().await;
            }
            return;
        }

        // §5.3.15.2 (#744): an RRCReject of a setup the upper layers asked for
        // tells them that access barring is applicable for all access
        // categories except '0' and '2', and that the setup failed. The NAS
        // takes one from the other by the access category of its attempt.
        self.report_access_barred(barred, self.nas_access_attempt)
            .await;
        if self.t302_deadline.is_none() {
            // No T302 runs, so the barring is alleviated at once (§5.3.14.4).
            self.end_t302().await;
        }
    }

    /// Handle an `RRCReestablishment` (TS 38.331 §5.3.7.5): the network verified
    /// the `shortMAC-I` and restored the context.
    ///
    /// The reply arrives on **DL-DCCH / SRB1** and the completion goes out on
    /// UL-DCCH, per §6.2.1 — only the preceding request rides CCCH. Both were on
    /// CCCH before, in a bespoke framing neither end recognised.
    ///
    /// The `nextHopChainingCount` is recorded but not yet acted on: deriving the
    /// new KgNB from the {NH, NCC} pair (TS 33.501 §6.9.4.1) needs the NH, which
    /// only reaches a gNB through a Path Switch Request Acknowledge — a path that
    /// is not wired (issue #39). The count is logged so a mismatch is visible.
    async fn handle_rrc_reestablishment(
        &mut self,
        cell_id: i32,
        reestablishment: &nextgsim_rrc::procedures::rrc_reestablishment::RrcReestablishmentData,
    ) {
        info!(
            "Received RRCReestablishment from cell {} (tid {}, ncc {})",
            cell_id, reestablishment.rrc_transaction_id, reestablishment.next_hop_chaining_count
        );

        // If a re-establishment was not already in WaitingForResponse, the UE
        // could have crashed and recovered; treat cell as found first.
        if self.reestablishment_proc.state() == ReestablishmentState::CellSearch {
            let _ = self.reestablishment_proc.on_cell_found();
        }

        match self.reestablishment_proc.on_reestablishment_received(
            reestablishment.rrc_transaction_id,
            &mut self.state_machine,
        ) {
            Ok(complete_params) => {
                match encode_rrc_reestablishment_complete(&RrcReestablishmentCompleteParams {
                    rrc_transaction_id: complete_params.rrc_transaction_id,
                }) {
                    Ok(bytes) => {
                        self.send_uplink_rrc(RrcChannel::UlDcch, OctetString::from_slice(&bytes))
                            .await;
                    }
                    Err(e) => {
                        warn!("RRCReestablishmentComplete encoding failed: {}", e);
                        return;
                    }
                }

                // Notify NAS that connection is restored
                if let Err(e) = self
                    .task_base
                    .nas_tx
                    .send(NasMessage::RrcConnectionSetup)
                    .await
                {
                    error!("Failed to notify NAS after re-establishment: {}", e);
                }
                self.serving_cell_id = Some(cell_id);
                info!("RRC re-establishment complete on cell {}", cell_id);
                self.report_connected_cell(cell_id, Default::default())
                    .await;
            }
            Err(e) => {
                warn!("RRCReestablishment handling failed: {}", e);
            }
        }
    }

    /// Applies (or clears) the dedicated `cellReselectionPriorities` an RRCRelease
    /// carried (TS 38.331 §6.3.2, TS 38.304 §5.2.4.1, issue #50).
    ///
    /// Three distinct cases, and conflating any two of them is the trap:
    ///
    /// - **IE absent** — the network said nothing about priorities, so the UE keeps
    ///   whatever it has. NOT the same as being told to forget them.
    /// - **IE present with entries** — dedicated priorities that override the
    ///   broadcast ones while they are valid.
    /// - **IE present and empty** — TS 38.304 has the UE DELETE its stored
    ///   dedicated priorities and fall back to broadcast. This is why an empty list
    ///   cannot be treated as absent.
    fn apply_dedicated_reselection_priorities(
        &mut self,
        priorities: Option<CellReselectionPrioritiesParams>,
    ) {
        let Some(priorities) = priorities else {
            debug!("RRCRelease carried no cellReselectionPriorities; keeping current priorities");
            return;
        };
        let carriers: Vec<(u32, u8)> = priorities
            .freq_priority_list_nr
            .iter()
            .map(|f| (f.carrier_freq, f.priority))
            .collect();
        if carriers.is_empty() {
            info!(
                "RRCRelease carried an EMPTY cellReselectionPriorities: deleting the \
                 dedicated priorities and falling back to broadcast (TS 38.304 §5.2.4.1)"
            );
        } else {
            info!(
                "RRCRelease assigned {} dedicated carrier reselection priorities",
                carriers.len()
            );
        }
        self.cell_selector
            .apply_dedicated_carrier_priorities(&carriers);
    }

    /// Act on an `RRCRelease`: suspend to RRC_INACTIVE when it carries a
    /// `suspendConfig`, otherwise go to RRC_IDLE (TS 38.331 §5.3.8.3).
    ///
    /// `release` is the message the typed dispatch already decoded. `None` means the
    /// peer sent its hand-built fallback PDU, which is a legitimate release this UE
    /// must still act on -- what is lost is only the optional IEs, including
    /// `suspendConfig`, so a fallback release always means RRC_IDLE.
    async fn handle_rrc_release_message(&mut self, cell_id: i32, release: Option<&RrcReleaseData>) {
        info!("Received RRC Release from cell {cell_id}");
        // Dedicated cellReselectionPriorities, when the release carries them
        // (TS 38.331 §6.3.2, TS 38.304 §5.2.4.1, issue #50). Applied BEFORE the release
        // is processed, because the list governs the idle mode the UE is about to enter.
        let suspend_config = match release {
            Some(release) => {
                self.apply_dedicated_reselection_priorities(
                    release.cell_reselection_priorities.clone(),
                );
                release.suspend_config.clone()
            }
            None => None,
        };
        if self.resume_proc.is_in_progress() {
            // The answer to an RRCResumeRequest: T319 stops, and the release does
            // what it does on any connection (§5.3.8.3, §5.3.11, #935). The keys
            // stay those derived for the resume.
            self.resume_proc.on_release_received();
            self.security_before_resume = None;
            self.initial_nas_pdu = None;
        }
        if let Some(config) = suspend_config {
            // TS 38.331 §5.3.8.3: a release CARRYING a suspendConfig moves the UE to
            // RRC_INACTIVE; the same message without one moves it to RRC_IDLE. This
            // branch is what made `RrcState::Inactive` reachable at all (issue #38).
            self.enter_rrc_inactive(&config).await;
        } else {
            self.handle_rrc_release().await;
            // §5.3.8.3: T302 runs for the `waitTime`, and access is barred for all
            // categories except '0' and '2'. The NAS hears of it after the release,
            // when its attempt has ended (#874).
            if let Some(wait_time) = release.and_then(|release| release.wait_time) {
                self.start_t302(wait_time);
                self.report_access_barred(
                    AccessCategories::BARRED_BY_T302,
                    self.nas_access_attempt,
                )
                .await;
            }
        }
        // §5.3.8.3: the release stops T390, also when it suspends the UE again.
        self.stop_t390().await;
    }

    /// Enter RRC_INACTIVE from an `RRCRelease` carrying a `suspendConfig`
    /// (TS 38.331 §5.3.8.3, issue #38).
    ///
    /// Falls through to a plain release when the `suspendConfig` cannot be read. That
    /// is §5.3.8.3's own rule — a release the UE cannot act on as a suspension is a
    /// release — and it is the safe direction: a UE that stayed CONNECTED would be
    /// talking to a gNB that had already suspended it.
    async fn enter_rrc_inactive(&mut self, suspend_config_bytes: &[u8]) {
        let config = match decode_suspend_config(suspend_config_bytes) {
            Ok(config) => config,
            Err(e) => {
                warn!("Could not read the suspendConfig ({e}); treating it as a release");
                self.handle_rrc_release().await;
                return;
            }
        };
        let cell_identity = self.serving_cell_identity();
        // The SOURCE PCI: the cell the suspendConfig arrived in, which is what the
        // resumeMAC-I will cover. Derived from the NCI so both ends agree, the same way
        // re-establishment does.
        let source_pci = phys_cell_id_from_nci(cell_identity);

        let suspended = if self.state_machine.state().is_inactive() {
            // The answer to a resume, such as an RNA update: the UE stays here
            Ok(())
        } else {
            self.state_machine.on_rrc_suspend().map(|_| ())
        };
        if let Err(e) = suspended {
            // Only reachable from a state that is not CONNECTED. Reported and treated
            // as a release rather than left half-applied: a UE holding an I-RNTI it
            // never transitioned into INACTIVE for would resume from a state the
            // network has no context for.
            warn!("Cannot suspend to RRC_INACTIVE ({e}); treating it as a release");
            self.handle_rrc_release().await;
            return;
        }

        // The released connection's configuration goes, exactly as on a release: the
        // candidates and SCells belonged to a connection that is over, and a resumed UE
        // is given a fresh configuration with `fullConfig` (issue #107).
        self.cond_reconfig.clear();
        self.release_all_scells();
        // §5.2.6 covers a release to RRC_INACTIVE as well as to RRC_IDLE.
        self.select_cell_on_leaving_connected();

        info!(
            "Suspended to RRC_INACTIVE: I-RNTI={:#x}, t380={:?} min, RNA of {} cell(s), NCC={}",
            config.full_i_rnti,
            config.t380_minutes,
            config
                .ran_notification_area
                .as_ref()
                .map(RanNotificationArea::len)
                .unwrap_or(0),
            config.next_hop_chaining_count
        );
        self.suspended_in_cell_identity = Some(cell_identity);
        self.inactive = Some(InactiveContext::new(
            config,
            source_pci,
            tokio::time::Instant::now().into_std(),
        ));

        // NAS is told the RRC connection is suspended: RRC_INACTIVE has no SRB1 to
        // carry a NAS message. NAS stays CM-CONNECTED as far as the core is
        // concerned, and that is the AMF's view, not the UE's RRC layer's. Its own
        // message rather than a release, so NAS keeps the secure exchange of the N1
        // connection for the resume (TS 24.501 §5.3.1.4, §4.4.5, #603).
        if let Err(e) = self
            .task_base
            .nas_tx
            .send(NasMessage::RrcConnectionSuspended)
            .await
        {
            error!("Failed to notify NAS of the suspension: {e}");
        }
    }

    /// The 36-bit NCI of the serving cell, or 0 when there is none.
    ///
    /// 0 rather than an `Option` at the call sites because it feeds the
    /// `VarResumeMAC-Input`: a UE with no serving cell cannot resume anyway, and the
    /// network's own recomputation over cell 0 will simply not match.
    fn serving_cell_identity(&self) -> u64 {
        self.serving_cell_id
            .and_then(|id| self.cell_selector.get_cell(id))
            .map(|cell| cell.sib1.nci as u64)
            .unwrap_or(0)
    }

    /// Evaluate the RNAU triggers while in RRC_INACTIVE (TS 38.304 §5.5, issue #38).
    ///
    /// Called from the INACTIVE arm of [`Self::perform_cycle`], after cell selection,
    /// so a reselection that crossed the RAN Notification Area is seen in the same tick
    /// it happened rather than on the next one.
    async fn check_rnau(&mut self, now: std::time::Instant) {
        // A resume already in flight is the RNAU; starting another would present the
        // same single-use I-RNTI twice.
        if self.resume_proc.is_in_progress() {
            return;
        }
        let current = self.serving_cell_id.map(|_| self.serving_cell_identity());
        let suspended_in = self.suspended_in_cell_identity.unwrap_or(0);
        let Some(trigger) = self
            .inactive
            .as_ref()
            .and_then(|ctx| ctx.rnau_trigger(now, current, suspended_in))
        else {
            return;
        };
        info!("RAN Notification Area Update triggered by {trigger}");
        // Re-arm t380 now rather than on completion: TS 38.304 §5.5 restarts the timer
        // when the update is *performed*, and a UE that only restarted it on a
        // successful resume would re-trigger every tick while the resume was failing.
        if let Some(ctx) = self.inactive.as_mut() {
            ctx.restart_t380(now);
        }
        // Both triggers resume with `rna-Update` (TS 38.331 §5.3.13.2): the cause tells
        // the network this is a location report and not user traffic, which is what
        // lets it suspend the UE again immediately instead of keeping it connected.
        // The trigger itself is only ever logged -- a periodic update and a crossing
        // carry the same cause on the wire, and the log line is the only place the two
        // can be told apart.
        debug!("RNAU cause is rna-Update for both triggers; this one was {trigger}");
        self.start_rna_update().await;
    }

    /// Resumes the connection for an RNA update (TS 38.331 §5.3.13.2), if the
    /// access is not barred.
    ///
    /// An RNA update selects access category '8' for the unified access control
    /// check. Barred, it sets pendingRNA-Update and the procedure ends, until the
    /// barring is alleviated (§5.3.13.8, nextgsim#745). How RRC knows of an
    /// ongoing emergency service, for which it would select '2', is left to the
    /// implementation (NOTE 1); this RRC does not, so it always selects '8'. An
    /// RNA crossing fires on every cycle while the UE is outside its area, so
    /// only the first barred one is logged.
    async fn start_rna_update(&mut self) {
        if self
            .check_access(AccessCategory::MO_SIGNALLING_RRC)
            .is_some()
        {
            if !self.pending_rna_update {
                info!(
                    "RNA update barred ({}): pendingRNA-Update set",
                    AccessCategory::MO_SIGNALLING_RRC
                );
            }
            self.pending_rna_update = true;
            return;
        }
        self.initiate_resume(ResumeCause::RnaUpdate).await;
    }

    /// Send an `RRCResumeRequest`, deriving the `resumeMAC-I` at run time
    /// (TS 38.331 §5.3.13.3, issue #38).
    ///
    /// This is the production caller `ResumeProcedure::initiate` did not have, and
    /// therefore the reason `compute_resume_mac_i` now runs outside tests.
    async fn initiate_resume(&mut self, cause: ResumeCause) {
        let Some(ctx) = self.inactive.as_ref() else {
            warn!("Cannot resume: no suspend configuration stored");
            return;
        };
        // Without a cell nothing can be sent, and the resumeMAC-I covers the identity of
        // the cell. An RNA update does not take the place of what the NAS waits for.
        if self.serving_cell_id.is_none() {
            info!("Resume ({cause}) waits for a cell");
            if cause != ResumeCause::RnaUpdate || self.resume_awaiting_cell.is_none() {
                self.resume_awaiting_cell = Some(cause);
            }
            return;
        }
        self.resume_awaiting_cell = None;
        // The ACTIVE AS security context when there is one, otherwise the UE Inactive
        // AS Context recorded from an SMC this UE refused on the wire (issue #201).
        //
        // `as_security` first, not merely as a preference: after a handover it holds a
        // re-keyed `KgNB*` chain (§6.9.2.3.1) and its `K_RRCint` is the one the
        // TARGET gNB verifies against, so preferring the stored copy would resume
        // against a key the network has moved on from.
        //
        // The fallback is what makes RRC_INACTIVE reachable with
        // `as_security_enabled: false`: `as_security` is never populated then, and
        // every resume used to take the IDLE arm below.
        // The gNB's key does not depend on that flag, so the two ends agree here.
        let Some(security) = self
            .as_security
            .clone()
            .or_else(|| self.inactive_as_security.clone())
        else {
            // Neither: there is no K_RRCint, so no resumeMAC-I and nothing the network
            // could verify. Falling back to IDLE is §5.3.13.5's behaviour for a resume
            // the UE cannot perform, and it is honest: an unauthenticatable resume is
            // worse than an honest re-establishment.
            warn!("Cannot resume: no AS security context; falling back to RRC_IDLE");
            self.leave_rrc_inactive_to_idle().await;
            return;
        };
        // The identity the UE presents: the FULL form, because this simulator's SIB1
        // carries no `useFullResumeID` for the network to signal the short one with, and
        // the full identity is the one the gNB stores its context under. The short form
        // is derivable from it, so a gNB that indexed either finds the same context.
        let identity = ResumeIdentity::Full(ctx.full_i_rnti());
        let source_pci = ctx.source_phys_cell_id();
        // The TARGET cell identity is the cell the UE is resuming ON, which after a
        // reselection is not the one it was suspended in -- and the network computes
        // over the resuming cell too, so both ends agree.
        let target_cell_identity = self.serving_cell_identity();

        let params = match self.resume_proc.initiate(
            cause,
            identity,
            &security,
            source_pci,
            target_cell_identity,
            &self.state_machine,
        ) {
            Ok(params) => params,
            Err(e) => {
                warn!("RRC Resume could not be initiated: {e}");
                return;
            }
        };
        // Encoded before the keys change, so that a failure leaves them as they are.
        let request_params = RrcResumeRequest1Params {
            resume_identity: ctx.full_i_rnti(),
            resume_mac_i: params.resume_mac_i,
            resume_cause: resume_cause_to_asn(cause),
        };
        let pdu = match encode_rrc_resume_request1(&request_params) {
            Ok(bytes) => OctetString::from_slice(&bytes),
            Err(e) => {
                error!("Could not encode the RRCResumeRequest1: {e}; falling back to RRC_IDLE");
                self.resume_proc.reset();
                self.leave_rrc_inactive_to_idle().await;
                return;
            }
        };
        // §5.3.13.3: the resumeMAC-I above is over the old K_RRCint. All that
        // follows runs on the keys of a new KgNB (TS 33.501 §6.8.2.1.3, #922).
        let ncc = ctx.next_hop_chaining_count();
        let full_i_rnti = ctx.full_i_rnti();
        let pci = phys_cell_id_from_nci(target_cell_identity);
        let (kgnb_star, chain) = match self.kgnb_star_for(ncc, pci, &security.kgnb) {
            Ok(derived) => derived,
            Err(e) => {
                warn!("Cannot resume: no KgNB for NCC {ncc} ({e}); falling back to RRC_IDLE");
                self.resume_proc.reset();
                self.leave_rrc_inactive_to_idle().await;
                return;
            }
        };
        let resumed = AsSecurityContext::derive_from_kgnb(
            &kgnb_star,
            security.ciphering_algorithm,
            security.integrity_algorithm,
            security.c_rnti,
        );
        self.security_before_resume = Some(SecurityBeforeResume {
            as_security: self.as_security.clone(),
            inactive_as_security: self.inactive_as_security.clone(),
            as_ncc: self.as_ncc,
            nh_chain: self.nh_chain,
        });
        if self.as_security.is_some() {
            self.as_security = Some(resumed);
        } else {
            self.inactive_as_security = Some(resumed);
        }
        self.as_ncc = ncc % 8;
        if chain.is_some() {
            self.nh_chain = chain;
        }
        // §5.3.13.2: with T319 started, whatever the resume cause, the pending
        // RNA update is no longer owed (nextgsim#745).
        self.pending_rna_update = false;

        info!(
            "Sending RRCResumeRequest1: cause={cause}, I-RNTI={:#x}",
            full_i_rnti
        );
        // §5.3.13.3: "re-establish PDCP entities for SRB1" -- the RRCResume is the
        // first DL PDU of the re-established SRB1, ciphered and integrity protected
        // when AS security was active (#285).
        self.reestablish_srb1_pdcp();
        // UL-CCCH1, which is what carries `RRCResumeRequest1` (TS 38.331 §6.2.1).
        self.send_uplink_rrc(RrcChannel::UlCcch1, pdu).await;
    }

    /// Leave RRC_INACTIVE for RRC_IDLE, discarding the stored suspend configuration.
    ///
    /// The I-RNTI goes with it: the network may reassign it, and a UE that kept
    /// presenting a stale one would be authenticating against another UE's context.
    ///
    /// # Telling the network (issue #201, criterion 4)
    ///
    /// The gNB must learn that its I-RNTI-keyed context has been abandoned, or it keeps
    /// `K_RRCint` for a UE that has moved on. 3GPP defines no UE→network "I am dropping
    /// this I-RNTI" message; TS 38.300 §9.2.2.2 makes the *new RRC connection* the
    /// network's cue ("the receiving gNB can perform establishment of a new RRC
    /// connection instead of resumption of the previous RRC connection"), and
    /// `process_rrc_setup_request` (nextgsim-gnb) discards the stale context on it.
    ///
    /// So the fallback ESTABLISHES rather than merely going quiet — which also rescues
    /// the message that caused the attempt. `initiate_resume` stored the triggering NAS
    /// in `initial_nas_pdu` so it could ride an `RRCResumeComplete`; on this path it
    /// rides the `RRCSetupComplete` instead. Without this the PDU sat in
    /// `initial_nas_pdu` and nothing was sent at all until NAS retransmitted on T3517,
    /// so the gNB was told late or not at all.
    ///
    /// A fallback with nothing pending (an RNAU that could not be performed, where the
    /// resume itself WAS the message) goes to IDLE quietly. Establishing a connection to
    /// say nothing on it would be worse than waiting for the next real trigger, and the
    /// gNB's context is then discarded whenever that trigger arrives.
    async fn leave_rrc_inactive_to_idle(&mut self) {
        self.discard_connection_context().await;
        if let Err(e) = self.state_machine.on_rrc_release() {
            warn!("Could not leave RRC_INACTIVE for RRC_IDLE: {e}");
            return;
        }
        let Some(pending) = self.initial_nas_pdu.clone() else {
            debug!(
                "Fell back to RRC_IDLE with no pending NAS; the gNB learns the I-RNTI is \
                 abandoned on the next establishment (TS 38.300 §9.2.2.2)"
            );
            return;
        };
        info!(
            "Establishing a new RRC connection after the failed resume, carrying the {} \
             NAS octets that triggered it (TS 38.331 §5.3.13.5)",
            pending.len()
        );
        // `start_connection_establishment` requires RRC_IDLE, which the transition above
        // has just reached, and it leaves `initial_nas_pdu` in place for
        // `send_rrc_setup_complete` to spend -- hence the clone rather than a take.
        self.start_connection_establishment(pending).await;
    }

    /// Send `msg` to the RLS task, logging (not failing) a closed channel.
    async fn send_rls(&self, msg: RlsMessage) {
        if let Err(e) = self.task_base.rls_tx.send(msg).await {
            error!("Failed to reach the RLS task: {e}");
        }
    }

    /// TS 38.304 §5.2.6: at an RRCRelease to RRC_IDLE or RRC_INACTIVE the UE
    /// "shall attempt to select a suitable cell", rather than stay on the PCell
    /// it was connected on (#518 review).
    ///
    /// The selector's camp is cleared and the throttle reset, so the next idle
    /// cycle runs a fresh selection and reports its pick as a change, which
    /// rewrites `serving_cell_id`. Without this the camp could be stale: a
    /// handover moves `serving_cell_id` to the target but leaves the selector on
    /// the source, `perform_cell_selection` then reports "no change" for ever,
    /// and the PCCH guard (#514) drops the pages of the cell the selector is on.
    ///
    /// `serving_cell_id` is kept until that selection runs: the UE is still on
    /// the cell it was released in, and a page from it in the meantime is
    /// legitimate.
    fn select_cell_on_leaving_connected(&mut self) {
        self.cell_selector.clear_camp();
        self.last_cell_selection = None;
    }

    async fn handle_rrc_release(&mut self) {
        // Transition to idle state
        if let Err(e) = self.state_machine.on_rrc_release() {
            warn!("Failed to transition to idle state: {}", e);
        }

        self.discard_connection_context().await;
        self.select_cell_on_leaving_connected();

        info!("RRC connection released");

        // Notify NAS of connection release
        if let Err(e) = self
            .task_base
            .nas_tx
            .send(NasMessage::RrcConnectionRelease)
            .await
        {
            error!("Failed to notify NAS of RRC release: {}", e);
        }
    }

    /// Handle RRC Reconfiguration message (for handover)
    /// The two simulator envelopes (conditional and secondary-cell
    /// reconfiguration) are matched by the DL-DCCH dispatcher before this is
    /// reached, because they are not `DL-DCCH-Message`s at all.
    async fn handle_rrc_reconfiguration(
        &mut self,
        cell_id: i32,
        bytes: &[u8],
        reconfiguration: &RrcReconfigurationData,
    ) {
        // Check if this is a handover reconfiguration
        if let Some(ho_command) = parse_handover_command(bytes) {
            // The levels the last measurement cycle saw, the same ones the A3
            // evaluation and its `MEAS: A3 entering` line used.
            let (serving_dbm, target_dbm) = self
                .measurement_manager
                .serving_and_target_rsrp(self.serving_cell_id, ho_command.target_cell.pci);
            info!(
                "{}",
                handover_command_log_line(ho_command.target_cell.pci, serving_dbm, target_dbm)
            );
            self.handle_handover_command(cell_id, ho_command).await;
            return;
        }

        // Regular reconfiguration (no handover)
        debug!("RRC Reconfiguration (no handover) - sending RRC Reconfiguration Complete");

        // The DRBs that end and start, before what the message configures for them (#988)
        self.change_drbs_of(reconfiguration).await;

        // Each DRB's PDCP, RLC and logical channel configuration (#681), first:
        // the keys below create a DRB's PDCP entity when it has none, and that
        // entity has to be the one the network configured.
        self.apply_drb_l2_configuration(bytes).await;

        // Apply the DRBs' user-plane security before acknowledging, so the gNB's
        // first protected downlink PDU -- which it may send as soon as the
        // Complete arrives -- meets an entity that can verify it (issue #32).
        self.apply_drb_user_plane_security(bytes).await;

        // And the QoS-flow-to-DRB mapping (issue #44), before the acknowledgement for
        // the same reason: the Complete tells the gNB the configuration is in force, and
        // the gNB may send a downlink SDU on the session's second DRB as soon as it
        // arrives. A UE that had not yet recorded that bearer's PSI would deliver those
        // SDUs to the wrong session. AFTER the security above so the ordering matches
        // the stack: a bearer is keyed before it is mapped.
        self.apply_drb_sdap_mapping(bytes).await;

        // §5.3.5.6: tell the NAS which PDU sessions this gave their first DRB or
        // took their last (TS 24.501 §5.6.1.1 NOTE 1, #605). Queued to the NAS
        // before any NAS message that follows this reconfiguration, such as the
        // SERVICE ACCEPT of a connected-mode Service Request.
        self.indicate_user_plane_changes(reconfiguration).await;

        // §5.3.5.3: apply the `measConfig` if the message carried one (issue #170).
        // BEFORE the acknowledgement, for the same reason the DRB security is: the
        // Complete tells the gNB the configuration is in force, and a gNB that then
        // acted on a report would be acting on the margin it believes it configured.
        if let Some(signalled) = reconfiguration.meas_config.as_ref() {
            self.apply_signalled_meas_config(signalled);
        }

        // §5.3.5.3: "forward each element of the dedicatedNAS-MessageList to upper
        // layers in the same order as listed" (#627), after the radio bearer
        // configuration above. A PDU SESSION RELEASE COMMAND that rides a DRB
        // release so reaches the NAS behind the release's user-plane indication.
        //
        // That order opens a short window in the NAS, mandated by §5.3.5.3 and not
        // a defect: between `UserPlaneIndication(psi, false)` and the release
        // command, `on_user_plane_indication` marks the still-active session's
        // user plane down (`up_down`), so uplink for that PSI arriving in the gap
        // makes `uplink_pending` start a connected-mode SERVICE REQUEST naming a
        // session that is being released. The release command clears the bit
        // right after (`on_pdu_session_released`). Any UE that follows §5.3.5.3
        // has the same window; a stray SERVICE REQUEST after a release in a log is
        // this, not a regression (#627).
        for nas in &reconfiguration.dedicated_nas_message_list {
            self.forward_nas_to_nas_task(OctetString::from_slice(nas))
                .await;
        }

        // §5.3.5.3: if the message carried a `dedicatedSystemInformationDelivery`,
        // "perform the action upon reception of System Information as specified in
        // 5.2.2.4" — which for a SIB19 means derive and apply the NTN uplink
        // pre-compensation (TS 38.300 §16.14.2.2, issue #56). This is the
        // connected-mode update path: §16.14.2.2 requires a connected UE to "be able
        // to continuously update the Timing Advance and frequency pre-compensation",
        // and a connected UE need not keep reading BCCH to do it.
        //
        // BEFORE the acknowledgement, and for a sharper reason than the measConfig's:
        // the Complete is itself an uplink transmission, so the refreshed advance must
        // be in force by the time it leaves.
        if let Some(cfg) = reconfiguration
            .ntn_config
            .as_ref()
            .and_then(|sib19| sib19.ntn_config)
        {
            let cell_id = self.serving_cell_id.unwrap_or(-1);
            self.apply_ntn_precompensation(cell_id, cfg).await;
        }

        // §5.3.5.3: apply the `sl-ConfigDedicatedNR` if the message carried one
        // (TS 38.331 §5.8.3, issue #141). Before this the IE was neither sent nor read,
        // so a UE using PC5 held no network grant at all.
        //
        // BEFORE the acknowledgement, for the same reason the `measConfig` is: the
        // Complete tells the gNB the configuration is in force, and a gNB that then
        // expected sidelink traffic on the granted carriers would be expecting it from a
        // UE that had not recorded the grant.
        self.apply_signalled_sl_config(
            reconfiguration.sl_config.clone(),
            reconfiguration.sl_config_released,
        );

        // §5.3.5.17: establish and configure the SRAP entity if the message carried an L2
        // relay configuration (TS 38.351, issue #190). **This is the production caller of
        // the SRAP bearer mapping** — the relay's mapping arrives here, on the wire, from
        // the gNB.
        //
        // AFTER `apply_signalled_sl_config`, and that order is load-bearing: the mapping is
        // validated against the relay RLC channels `sl-RLC-BearerToAddModList` granted, so
        // the grant has to be recorded first. Reversed, every mapping would be rejected for
        // naming a channel the UE did not yet know it had.
        #[cfg(feature = "sidelink")]
        self.apply_signalled_relay_config(
            reconfiguration.sl_l2_relay_ue_config.clone(),
            reconfiguration.sl_l2_relay_ue_config_released,
            reconfiguration.sl_l2_remote_ue_config.clone(),
            reconfiguration.sl_l2_remote_ue_config_released,
        )
        .await;

        // The tid comes from the DECODED message. It used to be read from
        // `bytes[1]`, which is a byte of RRCReconfiguration-IEs content: the real
        // tid is in bits 5-6 of the leading byte, so the echo was wrong for every
        // message and only worked because the gNB pinned the tid to 0 (issue #151).
        self.send_reconfiguration_complete(reconfiguration.rrc_transaction_id)
            .await;
        if reconfiguration.radio_bearer_config.is_some() {
            self.resume_drbs().await;
        }
        self.send_held_uplink_nas().await;
    }

    /// End the hold of [`Self::change_drbs`] or of a handover (#988). Not while a handover
    /// is in progress: its own end does it.
    async fn resume_drbs(&mut self) {
        if self.handover_source.is_none() {
            self.send_rls(RlsMessage::ResumeDrbs).await;
        }
    }

    /// [`Self::change_drbs`] for a reconfiguration without sync.
    async fn change_drbs_of(&mut self, reconfiguration: &RrcReconfigurationData) {
        if let Some(rbc) = reconfiguration
            .radio_bearer_config
            .as_ref()
            .and_then(|bytes| decode_rrc::<RadioBearerConfig>(bytes).ok())
        {
            self.change_drbs(&rbc, reconfiguration.full_config).await;
        }
    }

    /// Set up, re-establish or resume SRB2 as `rbc` says (TS 38.331 §5.3.5.6.3, #937).
    /// `fullConfig` releases it when `rbc` does not name it (§5.3.5.11).
    fn apply_srb2(&mut self, rbc: &RadioBearerConfig, full_config: bool) {
        match (read_srb2(rbc), self.srb2.as_mut()) {
            (Some(false), Some(srb2)) if !full_config => srb2.suspended = false,
            (Some(_), old) => {
                if old.is_none() {
                    info!("SRB2 is set up: NAS messages go on it from now on");
                }
                self.srb2 = Some(Srb2::ESTABLISHED);
            }
            (None, _) if full_config => self.srb2 = None,
            (None, _) => {}
        }
    }

    /// Release the DRBs that `rbc` releases, with their entities and keys, and set up
    /// the new ones (TS 38.331 §5.3.5.6.4, §5.3.5.6.5, #988). The same for SRB2
    /// (§5.3.5.6.3, #937). User data waits from here: the caller ends that with
    /// [`Self::resume_drbs`] when the DRBs have their configuration and keys.
    async fn change_drbs(&mut self, rbc: &RadioBearerConfig, full_config: bool) {
        self.apply_srb2(rbc, full_config);
        let changes = self.drb_sessions.changes(rbc, full_config);
        if changes == Default::default() {
            return;
        }
        // A later re-key keys the DRBs that are left only.
        self.keyed_drbs
            .retain(|(_, drb_id, _)| !changes.released.contains(&i32::from(*drb_id)));
        self.send_rls(RlsMessage::HoldDrbs).await;
        self.send_rls(RlsMessage::ChangeDrbs(changes)).await;
    }

    /// Apply a reconfiguration's DRB releases and additions to
    /// [`Self::drb_sessions`], and tell the NAS each PDU session whose user plane
    /// that established or released (TS 38.331 §5.3.5.6.1, §5.3.5.6.5; TS 24.501
    /// §5.6.1.1 NOTE 1; nextgsim #605). Before this the NAS guessed it from the
    /// SERVICE ACCEPT, so a session the network set up after a page, or released
    /// on its own, was invisible to it.
    async fn indicate_user_plane_changes(&mut self, reconfiguration: &RrcReconfigurationData) {
        let Some(rbc_bytes) = reconfiguration.radio_bearer_config.as_ref() else {
            return;
        };
        let Ok(rbc) = decode_rrc::<RadioBearerConfig>(rbc_bytes) else {
            warn!("Could not decode the RadioBearerConfig; no user-plane indication to NAS");
            return;
        };
        self.indicate_user_plane_changes_of(&rbc, reconfiguration.full_config)
            .await;
    }

    /// [`Self::indicate_user_plane_changes`] on a decoded `RadioBearerConfig`
    /// (#671).
    async fn indicate_user_plane_changes_of(&mut self, rbc: &RadioBearerConfig, full_config: bool) {
        for change in self.drb_sessions.apply(rbc, full_config) {
            info!(
                "PSI {}: user plane {} (TS 38.331 §5.3.5.6)",
                change.psi,
                if change.established {
                    "established"
                } else {
                    "released"
                }
            );
            if let Err(e) = self
                .task_base
                .nas_tx
                .send(NasMessage::UserPlaneIndication {
                    psi: change.psi,
                    established: change.established,
                })
                .await
            {
                error!("Failed to send the user-plane indication to NAS: {e}");
            }
        }
    }

    /// Apply the user-plane security configured for each DRB in an
    /// RRCReconfiguration (TS 38.331 §6.3.2 `PDCP-Config.drb.integrityProtection`,
    /// TS 33.501 §6.6.1; issue #32).
    ///
    /// The UE is **told** what to do rather than configured to match: the gNB derived
    /// the policy from the SMF's `SecurityIndication` and put `integrityProtection`
    /// in the DRB's `PDCP-Config`, and this reads it back. That is what makes the two
    /// ends agree without a shared config file.
    ///
    /// Ciphering is not signalled and cannot be: `PDCP-Config.cipheringDisabled`
    /// sits in an ASN.1 `[[ ]]` extension addition group, and `asn1-compiler` does
    /// not emit struct fields for those, so the generated `PDCP_Config` has no
    /// member to carry it. #105 upgrading the schema to Rel-19 does NOT fix this --
    /// the limit is in the code generator, not the schema, and it is unchanged. So
    /// the UE ciphers whenever it has keys, which is the same decision the gNB makes
    /// from the same absent IE.
    #[allow(unused_variables)]
    async fn apply_drb_user_plane_security(&mut self, bytes: &[u8]) {
        #[cfg(feature = "up-security")]
        {
            use nextgsim_rrc::procedures::rrc_reconfiguration::decode_rrc_reconfiguration;

            let Ok(data) = decode_rrc_reconfiguration(bytes) else {
                return;
            };
            let Some(rbc_bytes) = data.radio_bearer_config else {
                return;
            };
            let Ok(rbc) = decode_rrc::<RadioBearerConfig>(&rbc_bytes) else {
                warn!("Could not decode the RadioBearerConfig; DRB security not applied");
                return;
            };
            self.apply_drb_security_config(&rbc).await;
        }
    }

    /// [`Self::apply_drb_user_plane_security`] on a decoded `RadioBearerConfig`,
    /// for the messages that carry one other than an RRCReconfiguration: an
    /// RRCResume (#671).
    #[cfg(feature = "up-security")]
    async fn apply_drb_security_config(&mut self, rbc: &RadioBearerConfig) {
        {
            use nextgsim_pdcp::{PdcpSecurity, UpSecurity, DIRECTION_UPLINK};
            use nextgsim_rrc::procedures::rrc_reconfiguration::{
                drb_integrity_protection, DrbIntegrityProtection,
            };

            let Some(as_ctx) = self.as_security.clone() else {
                // No AS security context means the reconfiguration arrived before
                // the SecurityModeCommand. Nothing to key with, and nothing to say:
                // a DRB set up before AS security is already covered by the gNB's
                // own gate (issue #31).
                return;
            };
            let Some(drbs) = rbc.drb_to_add_mod_list.as_ref() else {
                return;
            };
            for drb in &drbs.0 {
                let drb_id = drb.drb_identity.0;
                // No `pdcp-Config`: a DRB the UE already has, reconfigured in some
                // other respect -- its QoS flow mapping, say (#701). The field is
                // Need M there (TS 38.331 §6.3.2, Cond PDCP), so the PDCP entity
                // keeps its configuration and its keys; reading the absent IE as
                // "no integrity protection" would re-key it without (§5.3.5.6.5
                // re-keys an existing DRB only on reestablishPDCP).
                if drb.pdcp_config.is_none() {
                    continue;
                }
                // The PSI keys the UE's PDCP and RLC entities. It comes from the
                // DRB's own SDAP config rather than from the DRB identity, because
                // the two are only equal by this simulator's one-DRB-per-session
                // convention and the wire carries both.
                let psi = match drb.cn_association.as_ref() {
                    Some(
                        nextgsim_rrc::codec::generated::DRB_ToAddModCnAssociation::Sdap_Config(
                            sdap,
                        ),
                    ) => i32::from(sdap.pdu_session.0),
                    _ => i32::from(drb_id),
                };
                let integrity =
                    drb_integrity_protection(rbc, drb_id) == DrbIntegrityProtection::Enabled;
                let security = match UpSecurity::new(
                    as_ctx.k_up_enc,
                    as_ctx.k_up_int,
                    as_ctx.ciphering_algorithm.id(),
                    integrity.then(|| as_ctx.integrity_algorithm.id()),
                ) {
                    Ok(sec) => sec,
                    Err(e) => {
                        error!("Refusing to key DRB {drb_id} (PSI {psi}): {e}");
                        continue;
                    }
                };
                info!(
                    "DRB {drb_id} (PSI {psi}): user-plane integrity={}, ciphering=NEA{}",
                    integrity,
                    as_ctx.ciphering_algorithm.id()
                );
                // Remembered, so a re-key re-installs this DRB's keys (#325)
                self.keyed_drbs
                    .retain(|(p, d, _)| (*p, *d) != (psi, drb_id));
                self.keyed_drbs.push((psi, drb_id, integrity));
                let msg = RlsMessage::InstallDrbSecurity {
                    psi,
                    // The DRB identity keys the RLS task's PDCP entity since issue #44,
                    // and it has to be THIS DRB's: `bearer` below is derived from it, so
                    // a binding installed on another bearer's entity would carry a
                    // BEARER the gNB does not use on that bearer and fail every MAC-I
                    // with no other symptom.
                    drb_id: i32::from(drb_id),
                    security: Some(Box::new(PdcpSecurity {
                        security,
                        // BEARER is the radio bearer identity minus one
                        // (TS 33.501 Annex D.3.1.2) -- the `drb-Identity` the gNB put
                        // on the wire, which is the only value both ends can agree on
                        // without a shared convention.
                        bearer: drb_id.saturating_sub(1),
                        tx_direction: DIRECTION_UPLINK,
                    })),
                };
                if let Err(e) = self.task_base.rls_tx.send(msg).await {
                    error!("Failed to install DRB security on the RLS task: {e}");
                }
            }
        }
    }

    /// Configure each DRB's L2 entities from an RRCReconfiguration (#681): see
    /// [`Self::apply_drb_l2_config`]. Not gated on any feature, unlike the keys
    /// and the SDAP mapping: every build has an RLC entity per DRB.
    async fn apply_drb_l2_configuration(&mut self, bytes: &[u8]) {
        use nextgsim_rrc::procedures::rrc_reconfiguration::decode_rrc_reconfiguration;

        let Ok(data) = decode_rrc_reconfiguration(bytes) else {
            return;
        };
        let Some(rbc_bytes) = data.radio_bearer_config else {
            return;
        };
        let Ok(rbc) = decode_rrc::<RadioBearerConfig>(&rbc_bytes) else {
            warn!("Could not decode the RadioBearerConfig; DRB L2 configuration not applied");
            return;
        };
        let cell_group = data.master_cell_group.as_ref().and_then(|mcg| {
            decode_rrc::<CellGroupConfig>(mcg)
                .inspect_err(|e| {
                    warn!("Could not decode the CellGroupConfig; DRB RLC configuration not applied: {e:?}")
                })
                .ok()
        });
        self.apply_drb_l2_config(&rbc, cell_group.as_ref()).await;
    }

    /// Configure each DRB's L2 entities from what the network sent (#681): the
    /// `pdcp-Config` of each `DRB-ToAddMod` (TS 38.331 §5.3.5.6.5, "establish a
    /// PDCP entity and configure it in accordance with the received
    /// pdcp-Config"), and the `rlc-Config` and `mac-LogicalChannelConfig` of the
    /// `RLC-BearerConfig` whose `servedRadioBearer` is the DRB (§5.3.5.5.4). One
    /// [`RlsMessage::ConfigureDrbL2`] per DRB that has any of them.
    ///
    /// Before this the UE built its entities from its own defaults and
    /// `rlc_am_psis`, so a one-sided `rlc_am_psis`, or any change to the gNB's
    /// DRB configuration, left the two ends parsing each other's PDUs with
    /// different header shapes.
    ///
    /// A field this UE cannot run (a spare code point, UL and DL SN lengths that
    /// differ, a unidirectional RLC UM) is left out with a warning, so the DRB
    /// keeps the configuration it had. §5.3.5.8.2 would have the UE refuse the
    /// whole reconfiguration and re-establish; this simulator's gNB sends none.
    /// An `RLC-BearerConfig` without `servedRadioBearer` modifies a logical
    /// channel configured earlier (§5.3.5.5.4 NOTE 1); the UE keeps no logical
    /// channel to DRB map, so it is not applied, and this gNB sends none either.
    async fn apply_drb_l2_config(
        &mut self,
        rbc: &RadioBearerConfig,
        cell_group: Option<&CellGroupConfig>,
    ) {
        use nextgsim_rrc::codec::generated::RLC_BearerConfigServedRadioBearer;
        use nextgsim_rrc::procedures::{
            received_logical_channel_config, received_pdcp_config, received_rlc_config,
            ReceivedLogicalChannelConfig, ReceivedPdcpConfig, ReceivedRlcConfig,
        };

        type Received = (
            Option<ReceivedPdcpConfig>,
            Option<ReceivedRlcConfig>,
            Option<ReceivedLogicalChannelConfig>,
        );
        let mut drbs: std::collections::BTreeMap<u8, Received> = Default::default();
        for drb in rbc.drb_to_add_mod_list.iter().flat_map(|list| &list.0) {
            let drb_id = drb.drb_identity.0;
            let pdcp = drb.pdcp_config.as_ref().and_then(|config| {
                received_pdcp_config(config)
                    .inspect_err(|e| {
                        warn!("DRB {drb_id}: pdcp-Config not applied: {e}");
                    })
                    .ok()
                    .flatten()
            });
            drbs.entry(drb_id).or_default().0 = pdcp;
        }
        for bearer in cell_group
            .and_then(|cgc| cgc.rlc_bearer_to_add_mod_list.as_ref())
            .iter()
            .flat_map(|list| &list.0)
        {
            let drb_id = match bearer.served_radio_bearer.as_ref() {
                Some(RLC_BearerConfigServedRadioBearer::Drb_Identity(id)) => id.0,
                Some(RLC_BearerConfigServedRadioBearer::Srb_Identity(_)) => continue,
                None => {
                    debug!(
                        "RLC bearer of LCID {} names no radio bearer; not applied",
                        bearer.logical_channel_identity.0
                    );
                    continue;
                }
            };
            let rlc = bearer.rlc_config.as_ref().and_then(|config| {
                received_rlc_config(config)
                    .inspect_err(|e| warn!("DRB {drb_id}: rlc-Config not applied: {e}"))
                    .ok()
            });
            let logical_channel = bearer
                .mac_logical_channel_config
                .as_ref()
                .and_then(|config| {
                    received_logical_channel_config(config)
                        .inspect_err(|e| {
                            warn!("DRB {drb_id}: mac-LogicalChannelConfig not applied: {e}")
                        })
                        .ok()
                        .flatten()
                });
            let entry = drbs.entry(drb_id).or_default();
            entry.1 = rlc;
            entry.2 = logical_channel;
        }
        for (drb_id, (pdcp, rlc, logical_channel)) in drbs {
            if pdcp.is_none() && rlc.is_none() && logical_channel.is_none() {
                continue;
            }
            self.send_rls(RlsMessage::ConfigureDrbL2 {
                drb_id: i32::from(drb_id),
                pdcp,
                rlc,
                logical_channel,
            })
            .await;
        }
    }

    /// Apply the QoS-flow-to-DRB mapping each DRB of an RRCReconfiguration states
    /// (issue #44, TS 37.324 §5.1).
    ///
    /// The UE is **told** the mapping: the gNB derived it from the 5QIs the core
    /// admitted and put the result in each DRB's `SDAP-Config.mappedQoS-FlowsToAdd`,
    /// and this reads it back. Recomputing `nextgsim_gtp::qfi_drb`'s policy locally
    /// would put a second copy of it in the tree, and the two would drift the first
    /// time the network's policy changed — which is the whole reason the mapping is
    /// signalled at all.
    ///
    /// # Why this is a separate function from `apply_drb_user_plane_security`
    ///
    /// That one is entirely inside `#[cfg(feature = "up-security")]`, and SDAP must not
    /// be gated on it: SDAP works perfectly well with no ciphering, and a UE built with
    /// `sdap-dataplane` but not `up-security` would otherwise never learn the mapping
    /// and would send every uplink packet on the wrong bearer, unstamped. Hoisting the
    /// shared `RadioBearerConfig` decode out into a third helper was the alternative,
    /// and it was rejected: the two functions need *different* things out of the message
    /// (one wants `integrityProtection` and the AS keys, the other wants
    /// `mappedQoS-FlowsToAdd` and the `CellGroupConfig`'s LCIDs), so a shared decode
    /// would return a union neither wants and couple two independently-gated features
    /// through it. Decoding twice costs one UPER pass per reconfiguration, which is not
    /// on the data path.
    #[allow(unused_variables)]
    async fn apply_drb_sdap_mapping(&mut self, bytes: &[u8]) {
        #[cfg(feature = "sdap-dataplane")]
        {
            use nextgsim_rrc::procedures::rrc_reconfiguration::decode_rrc_reconfiguration;

            let Ok(data) = decode_rrc_reconfiguration(bytes) else {
                return;
            };
            let Some(rbc_bytes) = data.radio_bearer_config else {
                // No radio bearer configuration: a reconfiguration that changes
                // something else (a measConfig, say), and it establishes no DRB whose
                // mapping there would be to record.
                return;
            };
            let Ok(rbc) = nextgsim_rrc::codec::decode_rrc::<
                nextgsim_rrc::codec::generated::RadioBearerConfig,
            >(&rbc_bytes) else {
                warn!("Could not decode the RadioBearerConfig; SDAP mapping not applied");
                return;
            };

            // The `CellGroupConfig`, which is where the LCIDs live -- a DRB's
            // `logicalChannelIdentity` is in its `RLC-BearerConfig` and NOT in the
            // `RadioBearerConfig`, which is why `read_drb_specs` returns `lcid: 0`.
            // Optional here: the LCID is used only to check that the network gave each
            // DRB a logical channel (below), and this simulator's RLS transport carries
            // the DRB identity rather than an LCID, so a missing `CellGroupConfig`
            // costs the check and nothing else.
            let cell_group = data.master_cell_group.as_ref().and_then(|mcg| {
                nextgsim_rrc::codec::decode_rrc::<nextgsim_rrc::codec::generated::CellGroupConfig>(
                    mcg,
                )
                .inspect_err(|e| {
                    warn!("Could not decode the CellGroupConfig; DRB LCIDs unchecked: {e:?}")
                })
                .ok()
            });
            self.apply_sdap_mapping_rules(&rbc, cell_group.as_ref(), data.full_config)
                .await;
        }
    }

    /// Apply a radio bearer configuration's QoS flow to DRB mapping to the RLS
    /// task's SDAP rules (issue #44, TS 37.324 §5.3.1; #704), in TS 38.331
    /// §5.3.5.6's order: DRB release (§5.3.5.6.4, which indicates it to SDAP)
    /// before DRB addition and modification (§5.3.5.6.5). A full configuration
    /// releases every SDAP entity first (§5.3.5.11). `cell_group` is the message's
    /// `CellGroupConfig`, when it carried one, for the LCID check below.
    #[cfg(feature = "sdap-dataplane")]
    async fn apply_sdap_mapping_rules(
        &mut self,
        rbc: &nextgsim_rrc::codec::generated::RadioBearerConfig,
        cell_group: Option<&nextgsim_rrc::codec::generated::CellGroupConfig>,
        full_config: bool,
    ) {
        {
            use nextgsim_rrc::procedures::rrc_reconfiguration::{
                lcid_for_drb, read_drb_released_qfis, read_drb_specs,
            };

            let released_drbs = if full_config {
                Some(None)
            } else {
                rbc.drb_to_release_list
                    .as_ref()
                    .map(|list| Some(list.0.iter().map(|id| i32::from(id.0)).collect::<Vec<_>>()))
            };
            if let Some(drb_ids) = released_drbs {
                self.send_rls(RlsMessage::ReleaseSdapRules { drb_ids })
                    .await;
            }

            // Which PDU sessions this message configures. Collected from the message
            // rather than assumed, because `read_drb_specs` filters by PSI and the UE
            // has no other way to know which ones to ask about -- a hard-coded list
            // would silently skip any session the gNB added later.
            let Some(drbs) = rbc.drb_to_add_mod_list.as_ref() else {
                return;
            };
            let mut sessions: Vec<u8> = drbs
                .0
                .iter()
                .filter_map(|drb| match drb.cn_association.as_ref() {
                    Some(
                        nextgsim_rrc::codec::generated::DRB_ToAddModCnAssociation::Sdap_Config(
                            sdap,
                        ),
                    ) => Some(sdap.pdu_session.0),
                    // An `eps-BearerIdentity` association is an EPS bearer, not a 5GS
                    // QoS-flow mapping, so it has no QFIs to read and no SDAP entity.
                    _ => None,
                })
                .collect();
            sessions.sort_unstable();
            sessions.dedup();

            for psi in sessions {
                let released = read_drb_released_qfis(rbc, psi);
                for spec in read_drb_specs(rbc, psi) {
                    // A DRB with no `RLC-BearerConfig` naming it has no logical channel
                    // to ride (TS 38.331 §6.3.2), so nothing would ever carry it. Noted
                    // and still installed: this simulator's RLS transport keys on the
                    // DRB identity and never reads an LCID, so the bearer does in fact
                    // work here -- but a real UE could not use it, and a silent pass
                    // would hide a gNB that forgot the cell group.
                    if let Some(cgc) = cell_group {
                        if lcid_for_drb(cgc, spec.drb_id).is_none() {
                            warn!(
                                "DRB {} (PSI {psi}) has no RLC bearer in the CellGroupConfig; a \
                                 real UE would have no logical channel for it",
                                spec.drb_id
                            );
                        }
                    }
                    let released_qfis = released
                        .iter()
                        .find(|(drb_id, _)| *drb_id == spec.drb_id)
                        .map(|(_, qfis)| qfis.clone())
                        .unwrap_or_default();
                    let msg = RlsMessage::InstallSdapMapping {
                        psi: i32::from(psi),
                        drb_id: i32::from(spec.drb_id),
                        qfis: spec.qfis,
                        default_drb: spec.default_drb,
                        released_qfis,
                    };
                    if let Err(e) = self.task_base.rls_tx.send(msg).await {
                        error!("Failed to install the SDAP mapping on the RLS task: {e}");
                    }
                }
            }
        }
    }

    /// Handle an RRCReconfiguration carrying a conditional-reconfiguration
    /// container (TS 38.331 §5.3.5.13.3).
    ///
    /// The container is decoded whatever the configuration says, so a malformed
    /// one is reported rather than silently ignored, and the message is always
    /// acknowledged with an RRCReconfigurationComplete — the reconfiguration
    /// itself is accepted. Whether the candidates are *stored* is what
    /// `UeConfig::conditional_handover` gates.
    async fn handle_conditional_reconfiguration(&mut self, bytes: &[u8]) {
        let transaction_id = bytes.get(1).copied().unwrap_or(0);

        match decode_cho_config(&bytes[CHO_CONTAINER_OFFSET.min(bytes.len())..]) {
            Ok(config) => {
                if self.task_base.config.conditional_handover {
                    self.cho_transaction_id = transaction_id;
                    let stored = self.cond_reconfig.add_config(&config);
                    info!(
                        "Conditional reconfiguration stored: config {} now holds {} candidate(s), {} not armed",
                        config.config_id,
                        stored,
                        self.cond_reconfig.unevaluated_count()
                    );
                } else {
                    info!(
                        "Conditional reconfiguration ignored: config {} carries {} candidate(s) \
                         but conditional_handover is off",
                        config.config_id,
                        config.candidate_cells.len()
                    );
                }
            }
            Err(e) => warn!(
                "Failed to decode conditional reconfiguration container: {}",
                e
            ),
        }

        self.send_reconfiguration_complete(transaction_id).await;
    }

    /// Handle an RRCReconfiguration carrying a secondary-cell configuration
    /// (TS 38.331 §5.3.5.5.9).
    ///
    /// Releases are applied before additions, which is the order §5.3.5.5.9
    /// itself uses, so a message that releases index 1 and adds a new cell at
    /// index 1 ends with the new cell rather than nothing.
    ///
    /// A cell the UE has never measured is still recorded: RLS may report it on a
    /// later heartbeat, and A6 simply cannot enter until it does — the same
    /// posture as a CHO candidate targeting an unmeasured cell.
    async fn handle_scell_reconfiguration(&mut self, bytes: &[u8]) {
        let transaction_id = bytes.get(1).copied().unwrap_or(0);

        match decode_scell_config(&bytes[SCELL_CONTAINER_OFFSET.min(bytes.len())..]) {
            Ok(config) => {
                for index in &config.to_release {
                    match self.configured_scells.remove(index) {
                        Some(cell_id) => {
                            info!("SCell released: sCellIndex={}, cell={}", index, cell_id)
                        }
                        None => warn!(
                            "sCellToReleaseList names sCellIndex {}, which is not configured",
                            index
                        ),
                    }
                }
                for addition in &config.to_add {
                    // The SCell is named by its physCellId; the measured cell
                    // carrying it is found by PCI (#324). A cell not heard yet
                    // keeps the PCI as its key, so it matches nothing until then.
                    let cell_id = self
                        .resolve_target_cell(u32::from(addition.phys_cell_id))
                        .unwrap_or(i32::from(addition.phys_cell_id));
                    self.configured_scells.insert(addition.scell_index, cell_id);
                    info!(
                        "SCell configured: sCellIndex={}, physCellId={}, measured={}",
                        addition.scell_index,
                        addition.phys_cell_id,
                        self.measurement_manager.rsrp(cell_id).is_some()
                    );
                }
                self.apply_scell_reference();
            }
            Err(e) => warn!("Failed to decode secondary cell configuration: {}", e),
        }

        self.send_reconfiguration_complete(transaction_id).await;
    }

    /// Point the measurement manager's A6 reference at the lowest-index
    /// configured SCell, or at nothing when none is configured.
    ///
    /// See `configured_scells` for why it is the lowest index rather than a
    /// per-event one.
    fn apply_scell_reference(&mut self) {
        let scell = self
            .configured_scells
            .values()
            .next()
            .copied()
            .filter(|cell_id| Some(*cell_id) != self.serving_cell_id);
        self.measurement_manager.set_scell(scell);
    }

    /// Release every configured secondary cell (TS 38.331 §5.3.11: the UE
    /// releases the RRC configuration on going to RRC_IDLE).
    fn release_all_scells(&mut self) {
        if !self.configured_scells.is_empty() {
            info!(
                "Releasing {} configured SCell(s) on leaving RRC_CONNECTED",
                self.configured_scells.len()
            );
            self.configured_scells.clear();
        }
        self.measurement_manager.set_scell(None);
    }

    /// The simulator cell ids of the configured secondary cells, lowest
    /// `sCellIndex` first — for tests and status reporting.
    /// The cell this UE is currently served by, for tests and status reporting.
    ///
    /// `None` before the first camp. Read-only: the field is set by cell selection,
    /// handover and resume, and a setter would give a caller a way to claim a cell the
    /// UE never selected.
    pub fn serving_cell_id(&self) -> Option<i32> {
        self.serving_cell_id
    }

    pub fn configured_scells(&self) -> Vec<i32> {
        self.configured_scells.values().copied().collect()
    }

    /// The A3 offset and hysteresis this UE is evaluating under `meas_id`, as
    /// `(offset_half_db, hysteresis_half_db)` — the signalled 0.5 dB units
    /// (issue #170, #359).
    ///
    /// `None` when nothing is installed under that `measId` or its trigger is not
    /// an A3. Read-only, and the single question #170 is about: after this change
    /// the numbers here must be the **gNB's**, not the UE's own defaults, and only
    /// an accessor makes an end-to-end test able to say so.
    pub fn a3_margin(&self, meas_id: u8) -> Option<(i32, i32)> {
        let config = self.measurement_manager.config(meas_id)?;
        if !matches!(
            config.trigger_config.trigger_type,
            ReportTriggerType::Event(MeasEventType::A3)
        ) {
            return None;
        }
        Some((
            config.trigger_config.a3_offset?,
            config.trigger_config.hysteresis,
        ))
    }

    /// Take the `KgNB*` of [`Self::handover_key`] and its four AS keys into use for a
    /// handover target (TS 33.501 §6.9.2.3.1, Annex A.11; TS 38.331 §5.3.5.7; #39).
    ///
    /// The gNB derives the same key from the target's `physCellId` in the command and
    /// the downlink ARFCN, which is config on both ends because the RLS is
    /// single-carrier (see `UeConfig::dl_arfcn`). With another value on one end every
    /// PDCP MAC on the target fails, so both are logged.
    fn apply_master_key_update(
        &mut self,
        update: KeyUpdate,
        target_pci: u32,
        (kgnb_star, chain): NewKgnb,
    ) {
        let Some(current) = self.as_security.as_ref() else {
            return;
        };
        let ncc = update.next_hop_chaining_count;
        info!(
            "Handover: re-derived KgNB* {} for PCI {}, ARFCN-DL {} (NCC {ncc})",
            if update.key_set_change {
                "from the K_AMF of the latest NAS security context"
            } else if chain.is_some() {
                "VERTICALLY from NH"
            } else {
                "horizontally"
            },
            target_pci % 1008,
            self.task_base.config.dl_arfcn
        );
        // The next handover chains from `KgNB*`, which is now this context's own `kgnb`.
        let rekeyed = AsSecurityContext::derive_from_kgnb(
            &kgnb_star,
            current.ciphering_algorithm,
            current.integrity_algorithm,
            current.c_rnti,
        );
        self.as_security = Some(rekeyed);
        // TS 38.331 §5.3.5.7: "store the nextHopChainingCount value".
        self.as_ncc = ncc % 8;
        if chain.is_some() {
            self.nh_chain = chain;
        }
    }

    /// Handle handover command from RRC Reconfiguration. One with a NAS container goes on when
    /// the NAS has checked it ([`Self::handover_container_checked`]).
    async fn handle_handover_command(&mut self, source_cell_id: i32, mut command: HandoverCommand) {
        // It replaces one that is not complete, and starts from the keys of the source.
        self.leave_nas_keys_of_target().await;
        let Some(contents) = command.nas_container.take() else {
            self.start_handover(source_cell_id, command, None).await;
            return;
        };
        self.handover_attempt = self.handover_attempt.wrapping_add(1);
        let attempt = self.handover_attempt;
        self.handover_awaiting_nas = Some((source_cell_id, command));
        let container = NasMessage::HandoverContainer { attempt, contents };
        if self.task_base.nas_tx.send(container).await.is_err() {
            self.handover_container_checked(attempt, None).await;
        }
    }

    /// The NAS has checked the container of the handover command `attempt` (#1041): `keys` are
    /// those of the target, `None` for an invalid container.
    async fn handover_container_checked(&mut self, attempt: u32, keys: Option<HandoverKeys>) {
        if attempt != self.handover_attempt {
            return;
        }
        let Some((source_cell_id, command)) = self.handover_awaiting_nas.take() else {
            return;
        };
        let Some(keys) = keys else {
            self.fail_handover_command("its nas-Container is invalid")
                .await;
            return;
        };
        let before = KeysFromNas {
            kamf: self.kamf,
            security_mode_kgnb: self.security_mode_kgnb,
        };
        self.set_kamf(keys.kamf);
        self.set_security_mode_kgnb(keys.security_mode_kgnb);
        self.start_handover(source_cell_id, command, Some(before))
            .await;
    }

    /// Back to the keys from NAS of before a handover with a NAS container that did not get
    /// to the target; tells the NAS so.
    async fn leave_nas_keys_of_target(&mut self) {
        let is_awaited = self.handover_awaiting_nas.take().is_some();
        let source = self.handover_source.as_mut();
        let before = source.and_then(|s| Some((s.from_nas.take()?, s.clone())));
        let was_taken = before.is_some();
        if let Some((from_nas, source)) = before {
            self.kamf = from_nas.kamf;
            self.security_mode_kgnb = from_nas.security_mode_kgnb;
            self.as_security = source.as_security;
            self.as_ncc = source.as_ncc;
            self.nh_chain = source.nh_chain;
            self.rekey_drbs().await;
        }
        if is_awaited || was_taken {
            self.tell_nas_of_handover_end(false).await;
        }
    }

    async fn tell_nas_of_handover_end(&self, is_complete: bool) {
        let ended = NasMessage::HandoverEnded { is_complete };
        if self.task_base.nas_tx.send(ended).await.is_err() {
            error!("Failed to tell the NAS that the handover has ended");
        }
    }

    /// TS 38.331 §5.3.5.8.2: "continue using the configuration used prior to the reception of
    /// RRCReconfiguration message", and re-establish.
    async fn fail_handover_command(&mut self, why: &str) {
        warn!("Cannot comply with the handover command: {why} (TS 38.331 §5.3.5.8.2)");
        self.handover_manager.reset();
        self.initiate_reestablishment(ReestablishmentTrigger::ReconfigurationFailure)
            .await;
    }

    /// Starts the handover of `command`. `from_nas` are the keys that those of its NAS
    /// container replaced.
    async fn start_handover(
        &mut self,
        source_cell_id: i32,
        mut command: HandoverCommand,
        from_nas: Option<KeysFromNas>,
    ) {
        // Resolve the target's `physCellId` to a cell this UE can actually hear
        // (issue #107). The command names the target by PCI, which is the 3GPP
        // identity; the simulator's cell index is not on the wire and must not be,
        // because a UE handed an index it cannot verify would trust a number the
        // network invented. `phys_cell_id_of` derives each known cell's PCI from
        // the NCI its SIB1 broadcast, which is the convention both ends share.
        //
        // Resolved here for the log and the stored command, and resolved AGAIN on every
        // synchronisation attempt: a PCI the UE cannot match yet is a target it has not
        // acquired yet, not one that does not exist, and `cells` gains an entry the moment
        // the cell becomes audible.
        let target_pci = command.target_cell.pci;
        command.target_cell.cell_id = self.resolve_target_cell(target_pci);
        let key_update = command.key_update;
        let new_key = match key_update.map(|update| self.handover_key(update, target_pci)) {
            None => None,
            Some(Ok(key)) => key,
            Some(Err(e)) => {
                if let Some(before) = from_nas {
                    self.kamf = before.kamf;
                    self.security_mode_kgnb = before.security_mode_kgnb;
                    self.tell_nas_of_handover_end(false).await;
                }
                self.fail_handover_command(&e).await;
                return;
            }
        };

        // T304 comes from the command, not from `HandoverManager`'s default. The value is
        // signalled in the `reconfigurationWithSync` and was being decoded and thrown
        // away, so the UE ran on 100 ms while the gNB signalled 1000 ms -- see
        // `HandoverCommand::t304_ms`. Set BEFORE `start_synchronization` arms the timer,
        // or the first handover after a command would still use the previous duration.
        self.handover_manager
            .set_t304_duration(Duration::from_millis(u64::from(command.t304_ms)));

        // Start handover in the handover manager
        self.handover_manager
            .start_handover(source_cell_id, command);

        // TS 38.331 §5.3.5.5.2 / §5.3.5.7: applying a `reconfigurationWithSync` with a
        // `masterKeyUpdate` re-derives `KgNB*` for the target BEFORE the UE uses the new
        // cell, because everything it protects there hangs off that key. Done here rather
        // than after the sync, so a UE that reaches the target already holds the right
        // keys (issue #39).
        // §5.3.5.8.3: T304 expiry reverts to the source PCell's configuration,
        // so it is kept before the target's replaces it (#399). A second
        // command while the first is still synchronising keeps the snapshot:
        // the source PCell's is the configuration to revert to, not the first
        // target's (#415 review).
        match self.handover_source.as_mut() {
            None => {
                self.handover_source = Some(HandoverSourceSecurity {
                    as_security: self.as_security.clone(),
                    as_ncc: self.as_ncc,
                    nh_chain: self.nh_chain,
                    rekeyed: key_update.is_some(),
                    from_nas,
                });
            }
            Some(source) => {
                source.rekeyed |= key_update.is_some();
                source.from_nas = from_nas;
            }
        }
        // §5.3.5.5.2: a reconfigurationWithSync stops T310; while T304 runs the
        // source's radio link is not monitored (§5.3.10.3, #415 review).
        self.rlf_detector.reset();
        // The target's keys start at COUNT 0 in the target cell, so no user data leaves
        // with them before (#988). Until the handover completes or T304 expires.
        self.send_rls(RlsMessage::HoldDrbs).await;
        if let Some(update) = key_update {
            if let Some(key) = new_key {
                self.apply_master_key_update(update, target_pci, key);
            }
            // The DRBs this UE keeps run on the target's K_UP keys (#325)
            self.rekey_drbs().await;
        }

        // TS 38.331 §5.3.5.8.3: T304 starts when the UE begins synchronising with the
        // target and runs until synchronisation succeeds or the timer expires. Armed
        // unconditionally, whether or not the target is audible yet, which is the change.
        //
        // It used to be armed only on the branch that completed in the same breath, so it
        // was cleared microseconds later and could never expire. The other branch failed
        // the handover ON THE SPOT with an invented `TargetCellUnreachable` cause -- and
        // note that the two branches tested the SAME condition, because
        // `has_signal_to_cell` is `cells.contains_key` and the PCI was resolved out of
        // `cells`. So "the UE cannot hear the target" was decided once, permanently, from
        // one sample.
        //
        // §5.3.5.8.3 names exactly one failure for this phase: T304 expiry. A target the
        // UE cannot hear on the first attempt is a target it has not ACQUIRED yet, and the
        // network already said how long to keep trying.
        self.handover_manager.start_synchronization();
        self.attempt_target_synchronization().await;
    }

    /// Resolve a target `physCellId` to one of the cells this UE can currently hear.
    ///
    /// `None` when no detected cell carries that PCI, which means "not acquired yet"
    /// rather than "does not exist" — see [`Self::attempt_target_synchronization`].
    fn resolve_target_cell(&self, target_pci: u32) -> Option<i32> {
        let pci = (target_pci % 1008) as u16;
        self.cell_selector
            .cells()
            .keys()
            .copied()
            .find(|id| self.cell_selector.phys_cell_id_of(*id) == Some(pci))
    }

    /// One attempt to synchronise with the target cell of the handover in progress.
    ///
    /// §5.3.5.8.3 has the UE keep trying until synchronisation succeeds or T304 expires.
    /// In this simulator "synchronised" means the target cell is audible, so an attempt is
    /// a resolution of the target PCI against the detected cells — but it is an attempt PER
    /// RRC CYCLE rather than a single pass/fail, and that is what makes T304 a real guard
    /// instead of a decoration.
    ///
    /// Does nothing observable when the target is still silent: the UE stays in
    /// `Synchronizing` with T304 running, and either a later cycle acquires the cell or
    /// [`Self::check_guard_timers`] declares the failure.
    async fn attempt_target_synchronization(&mut self) {
        // Re-resolved rather than taken from the stored command, because that is the whole
        // point of retrying: a cell that was not in `cells` when the command arrived can be
        // there now. `handle_signal_change` inserts on detection and REMOVES below
        // `CELL_LOST_THRESHOLD_DBM`, so the answer genuinely changes over time.
        let Some(target_pci) = self.handover_manager.target_cell().map(|cell| cell.pci) else {
            return;
        };
        let Some(target_cell_id) = self.resolve_target_cell(target_pci) else {
            debug!(
                "Handover: target PCI {target_pci} not acquired yet, T304 still running \
                 (TS 38.331 §5.3.5.8.3)"
            );
            return;
        };

        // Write the resolved index back: `complete()` returns the STORED one, and the
        // command may have arrived before the UE could hear the cell.
        self.handover_manager.resolve_target_cell(target_cell_id);

        // Read before completing: `complete()` clears the stored command, so the identifier
        // to echo has to be recovered first. On a retry this is also the only place it
        // survives — the cycle that completes the handover is not the one that received
        // the command.
        let Some(transaction_id) = self.handover_manager.transaction_id() else {
            return;
        };
        // The C-RNTI the target allocated (`newUE-Identity`), read before
        // `complete()` clears the command: RLS stamps it on the uplink, as the
        // C-RNTI MAC CE identifies the arriving UE to the target (#355 review).
        let new_c_rnti = self
            .handover_manager
            .target_cell()
            .and_then(|cell| cell.new_ue_id)
            .and_then(|id| u16::try_from(id).ok());
        // And the radio bearers the command stated (#626), for the same reason.
        let bearer_reconfiguration = self
            .handover_manager
            .bearer_reconfiguration()
            .map(<[u8]>::to_vec);

        self.handover_manager.sync_complete();

        // Complete handover
        if let Some(new_cell_id) = self.handover_manager.complete() {
            // The target's configuration is the UE's now (#399)
            let source = self.handover_source.take();
            if source.is_some_and(|source| source.from_nas.is_some()) {
                self.tell_nas_of_handover_end(true).await;
            }
            // Update serving cell
            let old_cell_id = self.serving_cell_id;
            let old_tai = self.get_current_tai();
            self.serving_cell_id = Some(new_cell_id);

            // Update measurement manager
            self.measurement_manager.set_serving_cell(Some(new_cell_id));

            // The N310/N311 counters describe the cell just left. Carrying them into the
            // target would let a run of out-of-syncs on the source start T310 on a cell the
            // UE has not measured yet (issue #168).
            self.rlf_detector.reset();

            // §5.3.5.5.2: applying a reconfigurationWithSync replaces the
            // cell group configuration, so the source cell's secondary cells
            // are gone. The target names its own in a later reconfiguration.
            self.release_all_scells();

            // A reconfiguration with sync re-establishes the DRBs' PDCP and RLC
            // (TS 38.323 §5.1.2, TS 38.322 §5.1.2): the target's entities start
            // fresh, so the UE's must too (#315). Before the cell switch, so no
            // PDU reaches the target from the source's COUNT space.
            self.send_rls(RlsMessage::ReestablishDrbs).await;
            // §5.3.5.8.3 / §5.3.5.6.3: the reconfiguration with sync re-establishes
            // PDCP for SRB1 under the refreshed keys (#285); the
            // RRCReconfigurationComplete is its first UL PDU.
            self.reestablish_srb1_pdcp();

            // Notify RLS of new serving cell
            if let Err(e) = self
                .task_base
                .rls_tx
                .send(RlsMessage::AssignCurrentCell {
                    cell_id: new_cell_id,
                })
                .await
            {
                error!("Failed to notify RLS of handover: {}", e);
            }
            if let Some(c_rnti) = new_c_rnti {
                if let Err(e) = self
                    .task_base
                    .rls_tx
                    .send(RlsMessage::SetCRnti { c_rnti })
                    .await
                {
                    error!("Failed to give RLS the target C-RNTI: {}", e);
                }
            }
            if let Some(bytes) = bearer_reconfiguration {
                self.apply_handover_bearer_configuration(&bytes).await;
            }

            info!(
                "Handover successful: {} -> {}",
                old_cell_id.unwrap_or(-1),
                new_cell_id
            );

            // Send RRC Reconfiguration Complete
            self.send_reconfiguration_complete(transaction_id).await;
            self.resume_drbs().await;
            self.send_held_uplink_nas().await;
            self.report_connected_cell(new_cell_id, old_tai).await;
        }
    }

    /// Apply the radio bearers a completed handover's command stated (nextgsim
    /// #626) with the functions an ordinary reconfiguration's go through
    /// (TS 38.331 §5.3.5.3): the DRBs' user-plane keys (the target's, which
    /// the command's `masterKeyUpdate` derived), their QoS flow mapping, and
    /// the NAS indication of each PDU session whose user plane that established
    /// or released (§5.3.5.6). With `fullConfig` the UE's DRBs are released
    /// first and the stated ones set up as new (§5.3.5.11), so a session the
    /// target did not admit loses its user plane, and a DRB the target added
    /// is set up. A `fullConfig` command that states no radio bearer releases
    /// them all (#725): every gNB in this tree restates the UE's DRBs in its
    /// handover commands, so the UE no longer keeps DRBs §5.3.5.11 releases.
    /// Before the Complete, like an ordinary reconfiguration's: the target may
    /// send on the DRBs as soon as it arrives.
    ///
    /// At completion rather than on reception: T304 expiry reverts to the
    /// source's configuration (§5.3.5.8.3), and applied at completion there is
    /// no bearer configuration to revert.
    async fn apply_handover_bearer_configuration(&mut self, bytes: &[u8]) {
        let decoded =
            nextgsim_rrc::procedures::rrc_reconfiguration::decode_rrc_reconfiguration(bytes)
                .ok()
                .and_then(|data| {
                    let rbc = match data.radio_bearer_config.as_ref() {
                        Some(bytes) => decode_rrc::<RadioBearerConfig>(bytes).ok()?,
                        // §5.3.5.11 with nothing restated (#725).
                        None if data.full_config => no_radio_bearers(),
                        None => return None,
                    };
                    Some((rbc, data.master_cell_group, data.full_config))
                });
        let Some((rbc, master_cell_group, full_config)) = decoded else {
            warn!("The handover command's radio bearer configuration does not decode; not applied");
            return;
        };
        self.apply_radio_bearer_config(&rbc, master_cell_group.as_deref(), full_config)
            .await;
    }

    /// Apply a `radioBearerConfig` that is not an RRCReconfiguration's own: a
    /// handover command's at completion (#626), an RRCResume's (#671). The same
    /// steps the reconfiguration path takes (TS 38.331 §5.3.5.3, §5.3.5.6): the
    /// DRBs' L2 configuration (#681), their user-plane keys, their QoS flow mapping (with `master_cell_group`,
    /// the message's `CellGroupConfig`, for the LCIDs), and the NAS indication of
    /// each PDU session whose user plane that established or released. With
    /// `fullConfig` every DRB is released first and the named ones set up as
    /// new (§5.3.5.11), so the keyed-DRB list starts again too.
    async fn apply_radio_bearer_config(
        &mut self,
        rbc: &RadioBearerConfig,
        master_cell_group: Option<&[u8]>,
        full_config: bool,
    ) {
        let cell_group = master_cell_group.and_then(|mcg| {
            decode_rrc::<CellGroupConfig>(mcg)
                .inspect_err(|e| warn!("Could not decode the CellGroupConfig: {e:?}"))
                .ok()
        });
        self.change_drbs(rbc, full_config).await;
        // Before the keys, as on the reconfiguration path (#681).
        self.apply_drb_l2_config(rbc, cell_group.as_ref()).await;
        #[cfg(feature = "up-security")]
        self.apply_drb_security_config(rbc).await;
        #[cfg(feature = "sdap-dataplane")]
        self.apply_sdap_mapping_rules(rbc, cell_group.as_ref(), full_config)
            .await;
        self.indicate_user_plane_changes_of(rbc, full_config).await;
    }

    /// Give a handover that is still synchronising another attempt (§5.3.5.8.3).
    ///
    /// Driven from [`Self::perform_cycle`] rather than from a timer of its own, because the
    /// thing an attempt depends on — whether the target cell is audible — only changes when
    /// the cycle re-reads the radio.
    async fn retry_handover_synchronization(&mut self) {
        if self.handover_manager.state() != HandoverState::Synchronizing {
            return;
        }
        self.attempt_target_synchronization().await;
    }

    /// TS 38.331 §5.3.5.8.3, T304 expiry: revert to the source PCell's
    /// security configuration (#399) -- the AS context, the NCC and the NH chain
    /// the handover command's `masterKeyUpdate` replaced -- and give the DRBs the
    /// source keys back. A no-op when no handover command was applied.
    async fn revert_to_source_security(&mut self) {
        self.leave_nas_keys_of_target().await;
        let Some(source) = self.handover_source.take() else {
            return;
        };
        self.as_security = source.as_security;
        self.as_ncc = source.as_ncc;
        self.nh_chain = source.nh_chain;
        if source.rekeyed {
            info!(
                "T304 expired: reverted to the source PCell's KgNB and NCC {} \
                 (TS 38.331 §5.3.5.8.3)",
                self.as_ncc
            );
            self.rekey_drbs().await;
        }
        self.resume_drbs().await;
    }

    /// Sends an `RRCReconfigurationComplete` echoing `transaction_id`
    /// (TS 38.331 §5.3.5.3).
    ///
    /// One sender for all four reconfiguration paths -- ordinary, handover,
    /// conditional and secondary-cell -- so they cannot diverge on the encoding.
    /// It replaces `build_reconfiguration_complete`, which emitted the bespoke
    /// `[0x08, tid]`: a well-formed RRCReconfigurationComplete at tid 0 followed by
    /// a trailing octet, so the tid was carried where no decoder reads it and every
    /// echo was really a 0 (issue #151).
    async fn send_reconfiguration_complete(&mut self, transaction_id: u8) {
        match encode_rrc_reconfiguration_complete(&RrcReconfigurationCompleteParams {
            rrc_transaction_id: transaction_id,
        }) {
            Ok(bytes) => {
                self.send_uplink_rrc(RrcChannel::UlDcch, OctetString::from_slice(&bytes))
                    .await;
            }
            // Only reachable for a tid outside INTEGER(0..3), which a decoded
            // message cannot carry. Reported rather than sent as a fallback: a
            // reconfiguration the gNB cannot pair to its transaction is worse than
            // one it retransmits.
            Err(e) => {
                error!("Failed to encode RRCReconfigurationComplete (tid {transaction_id}): {e}")
            }
        }
    }

    /// Handles a UECapabilityEnquiry (TS 38.331 §5.6.1) and responds with
    /// UECapabilityInformation carrying a real UE-NR-Capability container.
    async fn handle_ue_capability_enquiry(&mut self, enquiry: &UeCapabilityEnquiryData) {
        // Provide a capability container for each requested RAT we support
        // (NR only for this UE)
        let mut containers = Vec::new();
        for rat in &enquiry.rat_types {
            if *rat == RatType::Nr {
                // `supportOfRedCap-r17` in `UE-NR-Capability-v1700` is the IE TS
                // 38.331 actually defines for declaring a RedCap UE -- the spec has
                // no `redCapIndication` at all (#105). So the declaration travels
                // here, in capability transfer (§5.6.1), not in RRCSetupComplete.
                match build_nr_capability_container(DEFAULT_NR_BAND, self.task_base.config.redcap) {
                    Ok(container) => containers.push(UeCapabilityRatContainer {
                        rat_type: RatType::Nr,
                        container,
                    }),
                    Err(e) => {
                        error!("Failed to build UE-NR-Capability container: {}", e);
                    }
                }
            } else {
                debug!(
                    "UECapabilityEnquiry for unsupported RAT {:?} — skipping",
                    rat
                );
            }
        }

        let params = UeCapabilityInformationParams {
            rrc_transaction_id: enquiry.rrc_transaction_id,
            containers,
        };

        match encode_ue_capability_information(&params) {
            // Sent as a bare UL-DCCH-Message. The `0x06` envelope byte this used to
            // prepend was simulator framing that COLLIDED with a conformant
            // RRCReconfiguration at tid 3 (issue #151), and the gNB reads the real
            // encoding through its typed dispatch.
            Ok(uper) => {
                info!(
                    "Sending UECapabilityInformation (transaction {}, {} containers)",
                    params.rrc_transaction_id,
                    params.containers.len()
                );
                self.send_uplink_rrc(RrcChannel::UlDcch, OctetString::from_slice(&uper))
                    .await;
            }
            Err(e) => {
                error!("Failed to encode UECapabilityInformation: {}", e);
            }
        }
    }

    /// Forward NAS PDU to NAS task
    async fn forward_nas_to_nas_task(&self, pdu: OctetString) {
        if let Err(e) = self
            .task_base
            .nas_tx
            .send(NasMessage::NasDelivery { pdu })
            .await
        {
            error!("Failed to forward NAS to NAS task: {}", e);
        }
    }

    /// Handle uplink NAS delivery from NAS task
    ///
    /// Public because it is a real message-handler entry point
    /// (`RrcMessage::UplinkNasDelivery`) also driven directly by the
    /// in-process strict-peer harness (`tests/src/rrc_handshake.rs`, Wave-6 C3).
    pub async fn handle_uplink_nas_delivery(&mut self, pdu_id: u32, pdu: OctetString) {
        self.deliver_uplink_nas(pdu_id, pdu, None).await;
    }

    /// [`Self::deliver_uplink_nas`] with the NSSAI for the RRCSetupComplete (#1103).
    async fn deliver_uplink_nas_of(
        &mut self,
        pdu_id: u32,
        pdu: OctetString,
        access_category: Option<AccessCategory>,
        nssai: Vec<SNssai>,
    ) {
        self.initial_nas_nssai = nssai;
        self.deliver_uplink_nas(pdu_id, pdu, access_category).await;
    }

    /// [`Self::handle_uplink_nas_delivery`] with the access category the NAS
    /// determined for the access attempt (TS 24.501 §4.5.4, nextgsim#743). From
    /// RRC_IDLE or RRC_INACTIVE the message makes an access attempt, which takes
    /// the access barring check (TS 38.331 §5.3.14.2); a barred attempt is
    /// reported to the NAS and its message is not sent. With no category given,
    /// the attempt counts as mobile originated signalling.
    pub async fn deliver_uplink_nas(
        &mut self,
        pdu_id: u32,
        pdu: OctetString,
        access_category: Option<AccessCategory>,
    ) {
        let category = access_category.unwrap_or(AccessCategory::MO_SIGNALLING);
        // The NAS answer to a fallback indication (#669, TS 24.501 §5.3.1.2):
        // the RRCSetupComplete was waiting for it (TS 38.331 §5.3.3.4).
        if self.fallback_nas_deadline.is_some() && self.state_machine.state() == RrcState::Connected
        {
            self.fallback_nas_deadline = None;
            self.initial_nas_pdu = Some(pdu);
            self.complete_rrc_setup().await;
            return;
        }
        if self.state_machine.state() == RrcState::Idle && is_ciphered_nas(&pdu) {
            info!("An uplink NAS message comes after its connection has ended: not sent");
            self.report_unsent_nas(pdu).await;
            return;
        }
        // If not connected, this is initial NAS - start connection establishment
        if self.state_machine.state() == RrcState::Idle {
            self.nas_access_attempt = category;
            if let Some(barred) = self.check_access(category) {
                // §5.3.3.2: the unified access control check (§5.3.14) bars the
                // attempt, and the procedure ends (#744).
                info!("RRC setup for an uplink NAS message barred ({category})");
                self.report_access_barred(barred, category).await;
                return;
            }
            self.initial_nas_pdu = Some(pdu.clone());
            self.start_connection_establishment(pdu).await;
        } else if self.state_machine.state() == RrcState::Inactive {
            // MO trigger for a resume (TS 38.331 §5.3.13.2, issue #38): a suspended UE
            // with something to send resumes rather than establishing afresh, which is
            // the point of RRC_INACTIVE. The NAS PDU is kept so it can ride the
            // `RRCResumeComplete` once the resume lands -- dropping it would lose the
            // very message that caused the resume.
            self.nas_access_attempt = category;
            if let Some(barred) = self.check_access(category) {
                // §5.3.13.2: the unified access control check bars the attempt,
                // and the procedure ends (nextgsim#738). The NAS message is not
                // sent; the NAS's procedure fails with it.
                info!("Resume for an uplink NAS message barred ({category})");
                self.report_resume_failure_barred(barred, category).await;
                return;
            }
            self.initial_nas_pdu = Some(pdu);
            self.initiate_resume(ResumeCause::MoData).await;
        } else if self.state_machine.state() == RrcState::Connected {
            // A real UPER `ULInformationTransfer` (TS 38.331 §5.7.1 / §6.2.1). The
            // bespoke `[0x08, 0x00, NAS…]` this replaces decoded as a well-formed
            // `RRCReconfigurationComplete` (UL-DCCH c1 index 1, tid 0) at any peer
            // that typed its dispatch -- so the uplink NAS was silently swallowed by
            // the wrong handler, the mirror image of issue #151's downlink defect.
            match encode_ul_information_transfer(&UlInformationTransferParams {
                dedicated_nas_message: Some(pdu.data().to_vec()),
            }) {
                Ok(bytes) => {
                    self.send_uplink_nas(pdu_id, OctetString::from_slice(&bytes))
                        .await;
                }
                Err(e) => error!("Failed to encode ULInformationTransfer: {e}"),
            }
        }
    }

    /// Send a ULInformationTransfer: on SRB2, or on SRB1 while the UE has no SRB2
    /// (TS 38.331 §5.7.2.3, §6.2.2, #937).
    ///
    /// It waits while SRB2 is suspended, and while a handover runs: the UE has the
    /// target's key by then, and the COUNTs are still those of the source.
    async fn send_uplink_nas(&mut self, pdu_id: u32, pdu: OctetString) {
        if self.srb2.is_some_and(|srb2| srb2.suspended) || self.handover_source.is_some() {
            debug!("An uplink NAS message waits for the reconfiguration under way");
            self.held_uplink_nas.push((pdu_id, pdu));
            return;
        }
        let channel = if self.srb2.is_some() {
            RrcChannel::UlDcchSrb2
        } else {
            RrcChannel::UlDcch
        };
        self.send_uplink_rrc_with_id(channel, pdu_id, pdu).await;
    }

    /// Send what [`Self::send_uplink_nas`] has kept, in order. What still has to wait is
    /// kept again.
    async fn send_held_uplink_nas(&mut self) {
        for (pdu_id, pdu) in std::mem::take(&mut self.held_uplink_nas) {
            self.send_uplink_nas(pdu_id, pdu).await;
        }
    }

    /// The connection ends: tell the NAS what [`Self::send_uplink_nas`] still keeps.
    async fn report_held_nas_unsent(&mut self) {
        for (_, pdu) in std::mem::take(&mut self.held_uplink_nas) {
            self.report_unsent_nas(pdu).await;
        }
    }

    /// Tell the NAS that `pdu` was not sent (`NasMessage::UplinkNasNotSent`).
    async fn report_unsent_nas(&self, pdu: OctetString) {
        let message = NasMessage::UplinkNasNotSent { pdu };
        if let Err(e) = self.task_base.nas_tx.send(message).await {
            error!("Failed to tell the NAS of a message not sent: {e}");
        }
    }

    /// The NAS asks for the suspended connection back (TS 24.501 §5.3.1.4 b),
    /// nextgsim #726): uplink user data is held for a PDU session whose user
    /// plane is suspended, and no NAS message goes with it.
    ///
    /// - RRC_INACTIVE: resume with cause mo-data (TS 38.331 §5.3.13.2). A
    ///   resume already under way (T319 running, for paging or an uplink NAS
    ///   message) is not started again: `ResumeProcedure::initiate` refuses it,
    ///   and the NAS learns the outcome of the one under way.
    /// - RRC_IDLE: the suspended connection is already gone (a resume gave up
    ///   without telling the NAS, `Self::leave_rrc_inactive_to_idle`), and the
    ///   NAS still holds it suspended. It is told the connection was released,
    ///   so it enters 5GMM-IDLE and asks for the user plane with a service
    ///   request instead.
    /// - RRC_CONNECTED: nothing to do; the NAS learns the resume from
    ///   `NasMessage::RrcConnectionResumed`.
    ///
    /// A resume that cannot be performed falls back to RRC_IDLE in
    /// `Self::initiate_resume`; with no NAS message pending that is silent, so
    /// the NAS is told here as well.
    pub async fn handle_resume_request_from_nas(&mut self) {
        match self.state_machine.state() {
            RrcState::Inactive => {
                self.nas_access_attempt = AccessCategory::MO_DATA;
                if let Some(barred) = self.check_access(AccessCategory::MO_DATA) {
                    info!("Resume for uplink user data barred (TS 38.331 §5.3.14.2)");
                    self.report_resume_failure_barred(barred, AccessCategory::MO_DATA)
                        .await;
                    return;
                }
                info!("NAS asks to resume the RRC connection for uplink user data (TS 24.501 §5.3.1.4)");
                self.initiate_resume(ResumeCause::MoData).await;
                if self.state_machine.state() == RrcState::Idle {
                    self.notify_nas_connection_gone().await;
                }
            }
            RrcState::Idle => {
                info!("Resume requested by NAS in RRC_IDLE: the suspended connection is gone");
                self.notify_nas_connection_gone().await;
            }
            RrcState::Connected => {
                debug!("Resume requested by NAS in RRC_CONNECTED: nothing to resume");
            }
        }
    }

    /// Tell the NAS its RRC connection is gone (`NasMessage::RrcConnectionRelease`).
    async fn notify_nas_connection_gone(&self) {
        if let Err(e) = self
            .task_base
            .nas_tx
            .send(NasMessage::RrcConnectionRelease)
            .await
        {
            error!(
                "Failed to notify NAS that the RRC connection is gone: {}",
                e
            );
        }
    }

    /// Start RRC connection establishment using proper ASN.1 UPER encoding
    async fn start_connection_establishment(&mut self, _nas_pdu: OctetString) {
        if self.state_machine.state() != RrcState::Idle {
            warn!("Cannot start connection establishment: not in idle state");
            self.handle_establishment_failure().await;
            return;
        }

        if self.serving_cell_id.is_none() {
            warn!("Cannot start connection establishment: no serving cell");
            self.handle_establishment_failure().await;
            return;
        }

        info!("Starting RRC connection establishment");

        // TS 38.331 §5.3.3.3: the 39 rightmost bits of the 5G-S-TMSI if the NAS gave
        // one, otherwise a random value
        self.setup_request_s_tmsi = match self.registered_identity {
            Some(RegisteredIdentity::STmsi(s_tmsi)) => Some(s_tmsi_value(s_tmsi)),
            _ => None,
        };
        let initial_id = self.setup_request_s_tmsi.unwrap_or_else(rand::random) & 0x7F_FFFF_FFFF;
        let ue_identity = if self.setup_request_s_tmsi.is_some() {
            UeIdentity::Ng5gSTmsiPart1(initial_id)
        } else {
            UeIdentity::RandomValue(initial_id)
        };

        let establishment_cause = match self.establishment_cause {
            0 => AsnEstablishmentCause::Emergency,
            1 => AsnEstablishmentCause::HighPriorityAccess,
            2 => AsnEstablishmentCause::MtAccess,
            3 => AsnEstablishmentCause::MoSignalling,
            5 => AsnEstablishmentCause::MoVoiceCall,
            6 => AsnEstablishmentCause::MoVideoCall,
            7 => AsnEstablishmentCause::MoSms,
            8 => AsnEstablishmentCause::MpsPriorityAccess,
            9 => AsnEstablishmentCause::McsPriorityAccess,
            _ => AsnEstablishmentCause::MoData, // 4 or default
        };

        let params = RrcSetupRequestParams {
            ue_identity,
            establishment_cause,
        };

        let pdu = match encode_rrc_setup_request(&params) {
            Ok(bytes) => {
                debug!("ASN.1 RRCSetupRequest encoded: {} bytes", bytes.len());
                OctetString::from_slice(&bytes)
            }
            Err(e) => {
                warn!(
                    "ASN.1 RRCSetupRequest encoding failed ({}), using fallback",
                    e
                );
                let mut rrc_pdu = Vec::with_capacity(8);
                rrc_pdu.push(0x00);
                rrc_pdu.extend_from_slice(&initial_id.to_be_bytes()[3..8]);
                rrc_pdu.push(self.establishment_cause as u8);
                OctetString::from_slice(&rrc_pdu)
            }
        };

        self.send_uplink_rrc(RrcChannel::UlCcch, pdu).await;

        // Start the T300 establishment guard (TS 38.331 §5.3.3.2): if no
        // RRCSetup arrives before it expires, the run loop aborts the attempt.
        self.start_t300();
    }

    /// Handle establishment failure
    async fn handle_establishment_failure(&self) {
        if let Err(e) = self
            .task_base
            .nas_tx
            .send(NasMessage::RrcEstablishmentFailure)
            .await
        {
            error!("Failed to notify NAS of establishment failure: {}", e);
        }
    }

    /// Starts the T300 establishment guard on transmission of an
    /// RRCSetupRequest (TS 38.331 §5.3.3.2).
    fn start_t300(&mut self) {
        self.t300_deadline =
            Some(tokio::time::Instant::now() + Duration::from_millis(self.t300_duration_ms));
        debug!("T300 started ({} ms)", self.t300_duration_ms);
    }

    /// Applies the T300 value the serving cell broadcast in `ue-TimersAndConstants`
    /// (TS 38.331 §7.1.1).
    ///
    /// T300 has no procedure module of its own -- the task arms it directly when the
    /// RRCSetupRequest goes out -- so the setter lives here beside `start_t300` rather
    /// than the SIB1 handler reaching into the field from across the impl.
    fn apply_broadcast_t300(&mut self, t300_ms: u64) {
        self.t300_duration_ms = t300_ms;
    }

    /// The T300 duration currently in force, in milliseconds.
    ///
    /// Exists so a test can assert the BROADCAST value reached the timer; waiting the
    /// timer out would pass identically for the hardcoded default.
    #[cfg(test)]
    fn t300_duration_ms(&self) -> u64 {
        self.t300_duration_ms
    }

    /// Time left on the armed T300, or `None` when it is not running.
    ///
    /// [`Self::t300_duration_ms`] alone cannot tell whether `start_t300` reads the field
    /// or still reads [`T300_DEFAULT_MS`]: a stored value nobody arms from is exactly the
    /// defect #176 exists to fix. This observes the DEADLINE.
    #[cfg(test)]
    fn t300_remaining(&self) -> Option<Duration> {
        self.t300_deadline
            .map(|d| d.saturating_duration_since(tokio::time::Instant::now()))
    }

    /// Stops T300 on reception of RRCSetup (TS 38.331 §5.3.3.4).
    fn stop_t300(&mut self) {
        if self.t300_deadline.take().is_some() {
            debug!("T300 stopped (RRCSetup received)");
        }
    }

    /// True while the T300 establishment guard is running.
    #[cfg(test)]
    fn t300_running(&self) -> bool {
        self.t300_deadline.is_some()
    }

    /// Starts T302 with the `waitTime` of an RRCReject (TS 38.331 §5.3.15.2).
    fn start_t302(&mut self, wait_time_s: u8) {
        self.t302_deadline =
            Some(tokio::time::Instant::now() + Duration::from_secs(u64::from(wait_time_s)));
        info!("T302 started ({wait_time_s} s): access barred except categories 0 and 2");
    }

    /// True while T302 runs: access is barred for every access category except
    /// '0' and '2' (TS 38.331 §5.3.14.2).
    fn access_barred_by_t302(&self) -> bool {
        self.t302_deadline
            .is_some_and(|deadline| tokio::time::Instant::now() < deadline)
    }

    /// The unified access control check of an access attempt (TS 38.331
    /// §5.3.14.2): `None` when it is allowed, else the access categories for
    /// which the upper layers are told that access is barred.
    fn check_access(&mut self, category: AccessCategory) -> Option<AccessCategories> {
        let t302_running = self.access_barred_by_t302();
        self.access_control.check(
            category,
            self.access_identities,
            self.serving_cell_id,
            self.state_machine.state(),
            t302_running,
            rand::random::<f64>,
        )
    }

    /// Tells the NAS that its access attempt from RRC_IDLE is barred, access
    /// barring being applicable for the categories in `barred` (TS 38.331
    /// §5.3.14.2, §5.3.15.2, nextgsim#744).
    async fn report_access_barred(&mut self, barred: AccessCategories, attempt: AccessCategory) {
        self.barring_informed = self.barring_informed.union(barred);
        if let Err(e) = self
            .task_base
            .nas_tx
            .send(NasMessage::AccessBarred { barred, attempt })
            .await
        {
            error!("Failed to notify NAS of the access barring: {e}");
        }
    }

    /// Tells the NAS that the resume it asked for failed with access barring
    /// applicable for the categories in `barred` (TS 38.331 §5.3.14.2,
    /// §5.3.15.2), so it stays in 5GMM-CONNECTED mode with RRC inactive
    /// indication (TS 24.501 §5.3.1.4 a), nextgsim#738).
    async fn report_resume_failure_barred(
        &mut self,
        barred: AccessCategories,
        attempt: AccessCategory,
    ) {
        self.barring_informed = self.barring_informed.union(barred);
        self.nas_resume_barred = self
            .nas_resume_barred
            .union(AccessCategories::only(attempt));
        if let Err(e) = self
            .task_base
            .nas_tx
            .send(NasMessage::RrcResumeFailure { barred, attempt })
            .await
        {
            error!("Failed to notify NAS of the failed resume: {e}");
        }
    }

    /// T302 expired or stopped: the barring is alleviated for each access
    /// category whose T390 does not run (TS 38.331 §5.3.14.4).
    async fn end_t302(&mut self) {
        self.t302_deadline = None;
        let alleviated = AccessCategories::ALL.minus(self.access_control.t390_running());
        self.alleviate_barring(alleviated).await;
    }

    /// T390 expired or stopped for `categories` (TS 38.331 §5.3.14.4): while
    /// T302 runs, it still bars them, except category '2'.
    async fn end_t390(&mut self, categories: AccessCategories) {
        let alleviated = if self.access_barred_by_t302() {
            categories.minus(AccessCategories::BARRED_BY_T302)
        } else {
            categories
        };
        self.alleviate_barring(alleviated).await;
    }

    /// Stops T390 for all access categories.
    async fn stop_t390(&mut self) {
        let stopped = self.access_control.stop_t390();
        self.end_t390(stopped).await;
    }

    /// Stops T390 when the UE has left the cell or the RRC state it was barred
    /// in. Runs after the event was handled, so the NAS knows of it when it is
    /// told that the barring is alleviated.
    async fn stop_t390_after_a_move(&mut self) {
        if self
            .access_control
            .has_moved(self.serving_cell_id, self.state_machine.state())
        {
            info!("T390 stopped: the UE left the cell or the state in which it was barred");
            self.stop_t390().await;
        }
    }

    /// The barring of `categories` is alleviated: the NAS is told of those that
    /// it was told are barred, and a pending RNA update goes (TS 38.331
    /// §5.3.14.4).
    async fn alleviate_barring(&mut self, categories: AccessCategories) {
        let nas_resumes = self.nas_resume_barred.intersects(categories);
        self.nas_resume_barred = self.nas_resume_barred.minus(categories);
        let informed = self.barring_informed.intersection(categories);
        self.barring_informed = self.barring_informed.minus(categories);
        if !informed.is_empty() {
            info!("Access barring alleviated for {informed} (TS 38.331 §5.3.14.4)");
            if let Err(e) = self
                .task_base
                .nas_tx
                .send(NasMessage::AccessBarringAlleviated {
                    categories: informed,
                })
                .await
            {
                error!("Failed to notify NAS of barring alleviation: {e}");
            }
        }
        if categories.contains(AccessCategory::MO_SIGNALLING_RRC)
            || categories.contains(AccessCategory::EMERGENCY)
        {
            self.perform_pending_rna_update(nas_resumes).await;
        }
    }

    /// TS 38.331 §5.3.13.8 (nextgsim#745): when the barring of access category
    /// '8' is alleviated, a pending RNA update is performed with resumeCause
    /// rna-Update, unless the upper layers ask for the resumption. They do
    /// when they were told the resume they asked for was barred
    /// (`nas_resumes`): at the alleviation the NAS asks again for its held
    /// uplink (TS 24.501 §5.3.1.4, nextgsim#742). That resume clears the
    /// pending RNA update when it is initiated (§5.3.13.2).
    async fn perform_pending_rna_update(&mut self, nas_resumes: bool) {
        if !self.pending_rna_update {
            return;
        }
        if self.state_machine.state() != RrcState::Inactive || self.inactive.is_none() {
            // §5.3.11 cleared it on going to RRC_IDLE; this is a safety net.
            self.pending_rna_update = false;
            return;
        }
        if nas_resumes {
            info!("Barring alleviated: the NAS resumes the connection, which also reports the UE's RNA");
            return;
        }
        info!("Barring alleviated: performing the pending RNA update (TS 38.331 §5.3.13.8)");
        self.start_rna_update().await;
    }

    /// Handles T302 expiry (TS 38.331 §5.3.14.4).
    async fn on_t302_expiry(&mut self) {
        debug!("T302 expired");
        self.end_t302().await;
    }

    /// Handles T390 expiry (TS 38.331 §5.3.14.4).
    async fn on_t390_expiry(&mut self) {
        let expired = self.access_control.take_expired();
        debug!("T390 expired for {expired}");
        self.end_t390(expired).await;
    }

    /// Handles T300 expiry (TS 38.331 §5.3.3.2): the RRC connection
    /// establishment attempt is abandoned — the guard is cleared, the pending
    /// initial NAS is dropped, and the upper layers (NAS) are informed of the
    /// establishment failure so registration can be retried or failed. The RRC
    /// state machine stays in RRC_IDLE (establishment does not leave Idle until
    /// an RRCSetup is received), so no state transition is required here.
    async fn on_t300_expiry(&mut self) {
        warn!("T300 expired: RRC connection establishment failed (TS 38.331 §5.3.3.2)");
        self.t300_deadline = None;
        self.initial_nas_pdu = None;
        self.handle_establishment_failure().await;
        // §5.3.3.7, §5.3.11: the UE goes to RRC_IDLE, which stops T390.
        self.stop_t390().await;
    }

    /// Check the guard timers armed inside the resume and re-establishment
    /// procedures, and run each expiry's existing handler (issue #158).
    ///
    /// T319 (TS 38.331 §5.3.13.5) and T301/T311 (§5.3.7.6) were armed and never
    /// checked, so a resume or re-establishment the network ignored left the UE stuck
    /// in the procedure instead of falling back to RRC_IDLE -- the opposite of what a
    /// guard timer is for. T300 already had its own `select!` arm; this is the same
    /// job for the three that did not.
    ///
    /// Public because it is the run loop's timer entry point, and a test that had to
    /// wait real seconds for a 1000 ms guard would be a slow test that still could not
    /// say which timer fired.
    pub async fn check_guard_timers(&mut self) {
        // #669: the NAS never answered the fallback indication, so the
        // RRCSetupComplete has nothing to carry. The connection is released
        // locally and the NAS told the establishment failed.
        if self
            .fallback_nas_deadline
            .is_some_and(|d| tokio::time::Instant::now() >= d)
        {
            warn!(
                "No NAS message for the RRCSetupComplete after the fallback: the connection \
                 is released locally"
            );
            self.handle_local_release_connection(false).await;
            self.handle_establishment_failure().await;
        }

        // T319: the network never answered the RRCResumeRequest.
        if self.resume_proc.t319_expired() {
            warn!("T319 expired: the resume was not answered (TS 38.331 §5.3.13.5)");
            self.fail_resume().await;
        }

        // T301 (no RRCReestablishment arrived) and T311 (no suitable cell found) share
        // one handler because §5.3.7.6 gives them one outcome: go to RRC_IDLE.
        let t301 = self.reestablishment_proc.t301_expired();
        let t311 = self.reestablishment_proc.t311_expired();
        if t301 || t311 {
            warn!(
                "{} expired: re-establishment failed (TS 38.331 §5.3.7.6)",
                if t301 { "T301" } else { "T311" }
            );
            self.reestablishment_proc
                .on_timer_expired(&mut self.state_machine);
            // §5.3.7.6: "the actions upon going to RRC_IDLE ... with release
            // cause 'RRC connection failure'". RRC_IDLE means NAS is CM-IDLE too,
            // and the UE selects a cell again (issue #264). Before, only an
            // establishment failure went to NAS, which left it CM-CONNECTED on
            // a connection that no longer existed.
            self.enter_idle_after_radio_link_failure().await;
        }

        // T304 (TS 38.331 §5.3.5.8.3): the UE could not synchronise with the target within
        // the time the network allowed. Read the source cell FIRST -- `check_t304_expired`
        // calls `fail`, which clears `source_cell_id`, and §5.3.5.8.3's first action is to
        // revert to the configuration used in the source PCell.
        let handover_source = self.handover_manager.source_cell_id();
        if self.handover_manager.check_t304_expired() {
            warn!(
                "T304 expired: could not synchronise with the target cell, reverting to the \
                 source PCell (TS 38.331 §5.3.5.8.3)"
            );
            if let Some(source_cell) = handover_source {
                self.serving_cell_id = Some(source_cell);
            }
            self.revert_to_source_security().await;
            // §5.3.5.8.3 then "initiate[s] the connection re-establishment
            // procedure", keyed from the source KgNB restored above (#399). Without
            // AS security there is none to initiate (§5.3.7.2), so the UE goes to
            // RRC_IDLE and NAS hears of the failure.
            self.initiate_reestablishment(ReestablishmentTrigger::HandoverFailure)
                .await;
        }

        // T310 (TS 38.331 §5.3.10.3, issue #168): N310 consecutive out-of-sync indications
        // started it and no run of N311 in-syncs cancelled it, so the radio link has failed.
        // Polled here rather than from a `select!` arm of its own, for the reason #158 gives
        // for T319/T301/T311: one clock in this path rather than two that can disagree.
        if self.rlf_detector.check_t310_expired() {
            warn!("T310 expired: radio link failure on the serving cell (TS 38.331 §5.3.10.3)");
            // Reset BEFORE handling, or the next poll finds the same expired timer and
            // declares a second failure for the same event.
            self.rlf_detector.reset();
            self.handle_radio_link_failure(RlfCause::RadioLinkQualityLost)
                .await;
        }
    }

    /// Turn the serving cell's measured level into one in-sync or out-of-sync indication
    /// (TS 38.331 §5.3.10.3, issue #168).
    ///
    /// This is the producer that did not exist. `RlfDetector` implements N310/N311 filtering
    /// and T310 in full, and nothing ever called it, so the counters were never advanced by
    /// anything.
    ///
    /// Reads `MeasurementManager`, not `CellSelector`, so the level driving RLF is the same
    /// measurement of record the A3 evaluation uses — two sources could disagree about the
    /// serving cell and only one of them would be the one reported to the network.
    fn evaluate_radio_link_quality(&mut self) {
        let Some(serving) = self.serving_cell_id else {
            return;
        };
        let Some(rsrp) = self.measurement_manager.rsrp(serving) else {
            // No measurement for the cell the UE is camped on at all. Out-of-sync by any
            // reading: the UE cannot hear its serving cell. Not silently skipped, because
            // "no sample" is the worst case, not a neutral one.
            self.rlf_detector.on_out_of_sync();
            return;
        };

        if rsrp <= QOUT_RSRP_DBM {
            self.rlf_detector.on_out_of_sync();
        } else if rsrp >= QIN_RSRP_DBM {
            self.rlf_detector.on_in_sync();
        }
        // Between the two thresholds: neither indication, which is the whole point of
        // having two. See `QOUT_RSRP_DBM`.
    }

    /// Leaves RRC_CONNECTED for RRC_IDLE after a radio link failure that is
    /// not (or no longer) being recovered by re-establishment (TS 38.331
    /// §5.3.10.3, §5.3.7.6). The UE then performs cell selection
    /// (TS 38.304 §5.2.6). The camp is cleared and the selection throttle reset,
    /// so the next cycle selects a cell and hands it to RLS and NAS
    /// (`AssignCurrentCell`, `ActiveCellChanged`). That is how service comes
    /// back, through the NAS registration update that follows (issue #264).
    /// NAS is told the connection is gone, so it enters CM-IDLE.
    async fn enter_idle_after_radio_link_failure(&mut self) {
        let _ = self.state_machine.on_rrc_release();
        self.discard_connection_context().await;
        self.serving_cell_id = None;
        self.measurement_manager.set_serving_cell(None);
        self.cell_selector.clear_camp();
        self.last_cell_selection = None;
        if let Err(e) = self
            .task_base
            .nas_tx
            .send(NasMessage::RadioLinkFailure)
            .await
        {
            error!("Failed to notify NAS of radio link failure: {}", e);
        }
    }

    /// Handle radio link failure (TS 38.331 §5.3.10.3).
    ///
    /// Public because it is a real message-handler entry point
    /// (`RrcMessage::RadioLinkFailure`) also driven directly by the in-process
    /// gNB<->UE harness (`tests/src/rrc_handshake.rs`, #264).
    pub async fn handle_radio_link_failure(&mut self, cause: RlfCause) {
        if self.handover_manager.is_in_progress() {
            // TS 38.331 §5.3.10.3: no radio link failure of the source is
            // declared while T304 runs; T304 decides the handover, and its
            // expiry re-establishes from the source keys (§5.3.5.8.3). Taken
            // here, the re-establishment would be keyed from the target's
            // KgNB* (#415 review).
            warn!(
                "Radio link failure ({cause:?}) while T304 runs: ignored, the handover's \
                 T304 governs (TS 38.331 §5.3.10.3)"
            );
            return;
        }
        // TS 38.331 §5.3.10.3 is for a UE in RRC_CONNECTED. An RLC entity goes on
        // repeating after its indication, so one more can come while the
        // re-establishment for the first runs, and must not end it (#921).
        let state = self.state_machine.state();
        if cause == RlfCause::MaxRetransmissions && state != RrcState::Connected {
            debug!("Radio link failure ({cause:?}) without a connection to lose: ignored");
            return;
        }
        // Nor has a suspended connection a radio link that could fail. The UE keeps its
        // UE Inactive AS context and looks for a cell again (TS 38.304 §5.2.7), and the
        // NAS hears nothing of it (#1095). A resume under way is left to T319.
        if state == RrcState::Inactive {
            info!("Radio link lost in RRC_INACTIVE ({cause:?}): the UE stays suspended");
            return;
        }
        warn!("Radio link failure: {:?}", cause);

        // Map RLF cause to re-establishment trigger
        let trigger = match cause {
            RlfCause::PduIdExists
            | RlfCause::PduIdFull
            | RlfCause::MaxRetransmissions
            | RlfCause::SignalLostToConnectedCell
            | RlfCause::RadioLinkQualityLost => ReestablishmentTrigger::RadioLinkFailure,
        };
        self.initiate_reestablishment(trigger).await;
    }

    /// Initiates the RRC re-establishment procedure for `trigger` (TS 38.331
    /// §5.3.7.2), or, with no AS security to re-establish under, goes to
    /// RRC_IDLE. Shared by a radio link failure and a T304 expiry (#399).
    async fn initiate_reestablishment(&mut self, trigger: ReestablishmentTrigger) {
        // A re-establishment always keys from the source PCell's configuration
        // when a handover command replaced it (§5.3.5.8.3, §5.3.7.4); a no-op
        // when none did, or when the T304 path already reverted.
        self.revert_to_source_security().await;
        // Per TS 38.331 §5.3.7.1 and §5.3.10.3 re-establishment is only initiated when
        // AS security has been activated and SRB2 and a DRB are set up (#937); otherwise
        // the UE goes to RRC_IDLE.
        let security = if self.state_machine.state().has_connection_context()
            && !self.reestablishment_proc.is_in_progress()
            && self.srb2.is_some()
            && !self.drb_sessions.is_empty()
        {
            self.as_security.clone()
        } else {
            None
        };
        if let Some(security) = security {
            let c_rnti = security.c_rnti;
            // physCellId is the SOURCE PCell's: the cell in which the trigger
            // occurred (TS 38.331 §5.3.7.4), derived from its broadcast NCI the way
            // the network derives it (`phys_cell_id_from_nci`).
            let source_pci = self
                .serving_cell_id
                .and_then(|id| self.cell_selector.get_cell(id))
                .map(|cell| phys_cell_id_from_nci(cell.sib1.nci as u64))
                .unwrap_or(0);

            match self.reestablishment_proc.initiate(
                trigger,
                c_rnti,
                source_pci,
                // The shortMAC-I covers the cell the UE re-establishes ON, which is
                // not known until cell selection picks one; computed then.
                0,
                &mut self.state_machine,
            ) {
                Ok(params) => {
                    // TS 38.331 §5.3.7.3: T311 runs while the UE performs cell
                    // selection (TS 38.304); the request goes to the cell it
                    // selects (§5.3.7.4), not to the cell that just failed -- which
                    // after a radio link failure the UE usually cannot reach at all
                    // (#264). The failed cell's camp is cleared so selection
                    // re-evaluates it like any other, and NAS is not told anything
                    // yet: the connection may still be recovered.
                    info!(
                        "Re-establishment initiated (cause={}, c_rnti={:#06x}, source \
                         pci={}); T311 running, selecting a cell",
                        params.trigger, params.c_rnti, params.pci
                    );
                    self.serving_cell_id = None;
                    self.measurement_manager.set_serving_cell(None);
                    self.cell_selector.clear_camp();
                    self.last_cell_selection = None;
                }
                Err(e) => {
                    warn!(
                        "Could not initiate re-establishment: {} — falling back to idle",
                        e
                    );
                    self.enter_idle_after_radio_link_failure().await;
                }
            }
        } else {
            // Already idle, re-establishment in progress, no SRB2 and DRB, or AS
            // security never activated (TS 38.331 §5.3.7.2: go to RRC_IDLE) — just notify NAS
            self.enter_idle_after_radio_link_failure().await;
        }
    }

    /// Cell selection picked `cell_id` while a re-establishment searches (T311):
    /// send the RRCReestablishmentRequest on it and start T301 (TS 38.331
    /// §5.3.7.3, §5.3.7.4, #264).
    ///
    /// `VarShortMAC-Input` is the SOURCE PCI and C-RNTI (stored when the procedure
    /// started) and the identity of the cell selected here.
    async fn send_reestablishment_request(&mut self, cell_id: i32) {
        // §5.3.7.3: a UE not configured with attemptCondReconfig (this UE never
        // is) "remove[s] all the entries within the MCG VarConditionalReconfig"
        // on selecting a cell; the candidates were the source cell's (#399).
        self.cond_reconfig.clear();
        let Some(security) = self.as_security.clone() else {
            warn!("Re-establishment lost its AS security context; going to idle");
            self.reestablishment_proc.on_rrc_setup_fallback();
            self.enter_idle_after_radio_link_failure().await;
            return;
        };
        let target_cell_identity = self
            .cell_selector
            .get_cell(cell_id)
            .map(|cell| cell.sib1.nci as u64)
            .unwrap_or(0);
        let (c_rnti, source_pci) = self.reestablishment_proc.ue_identity();
        let short_mac_i = match compute_short_mac_i(&security, source_pci, target_cell_identity) {
            Ok(mac) => mac,
            Err(e) => {
                error!("ShortMAC-I derivation failed: {} — going to idle", e);
                self.reestablishment_proc.on_rrc_setup_fallback();
                self.enter_idle_after_radio_link_failure().await;
                return;
            }
        };
        let cause = match self.reestablishment_proc.trigger() {
            Some(ReestablishmentTrigger::ReconfigurationFailure) => {
                ReestablishmentCauseValue::ReconfigurationFailure
            }
            Some(ReestablishmentTrigger::HandoverFailure) => {
                ReestablishmentCauseValue::HandoverFailure
            }
            _ => ReestablishmentCauseValue::OtherFailure,
        };
        // A real UPER UL-CCCH RRCReestablishmentRequest (TS 38.331 §6.2.2).
        match encode_rrc_reestablishment_request(&RrcReestablishmentRequestParams {
            ue_identity: ReestablishmentUeIdentity {
                c_rnti,
                phys_cell_id: source_pci,
                short_mac_i,
            },
            reestablishment_cause: cause,
        }) {
            Ok(bytes) => {
                let _ = self.reestablishment_proc.on_cell_found();
                info!(
                    "Re-establishment: cell {cell_id} selected; sending RRCReestablishmentRequest \
                     (c_rnti={c_rnti:#06x}, source pci={source_pci}), T301 started"
                );
                // §5.3.7.4: "re-establish PDCP for SRB1", then "configure lower
                // layers to suspend integrity protection and ciphering for SRB1".
                // The RRCReestablishment answering this is the first DL PDU of the
                // re-established SRB1, verified integrity-only with the re-derived
                // key (#285).
                self.suspend_srb1_for_reestablishment();
                self.send_uplink_rrc(RrcChannel::UlCcch, OctetString::from_slice(&bytes))
                    .await;
            }
            Err(e) => {
                error!(
                    "RRCReestablishmentRequest encoding failed: {} -- going to idle",
                    e
                );
                self.reestablishment_proc.on_rrc_setup_fallback();
                self.enter_idle_after_radio_link_failure().await;
            }
        }
    }

    /// Handle local release connection request from NAS
    async fn handle_local_release_connection(&mut self, treat_barred: bool) {
        info!("Local release connection requested (cell treated as barred: {treat_barred})");
        if let Some(cell_id) = self.serving_cell_id.filter(|_| treat_barred) {
            self.cell_selector.bar_cell(cell_id);
        }

        // Upper-layer abort of the connection: stop T300 if establishment was
        // in flight (TS 38.331 §5.3.3.2 stops T300 on abort by upper layers) so
        // the guard can't fire a spurious expiry after the attempt is dropped.
        self.stop_t300();
        // So does a fallback's wait for the NAS message (#669).
        self.fallback_nas_deadline = None;

        // Transition to idle
        let _ = self.state_machine.on_rrc_release();
        self.resume_proc.reset();
        self.discard_connection_context().await;
        self.serving_cell_id = None;

        // Reset STI in RLS
        if let Err(e) = self.task_base.rls_tx.send(RlsMessage::ResetSti).await {
            error!("Failed to send ResetSti to RLS: {}", e);
        }
        // The RLS layer forgets its cells with the STI and rediscovers them under
        // new IDs, so the selector forgets them too and camps on what comes back
        // (nextgsim #275).
        self.cell_selector.forget_cells();
        // The cell ids are reassigned with the STI, so what was read from a cell
        // under an old id says nothing about the cell under that id now.
        self.cells_with_broadcast_sib1.clear();
        self.cells_with_extended_drx.clear();
        self.access_control.forget_cells();
        self.cells_waiting_for_sib1.clear();
        // So does what each cell last broadcast: a cell rediscovered under a
        // reused id is logged as new (#602).
        self.broadcast_log = BroadcastLog::default();
        self.last_cell_selection = None;
    }

    /// Send uplink RRC message
    async fn send_uplink_rrc(&mut self, channel: RrcChannel, pdu: OctetString) {
        let pdu_id = self.next_pdu_id();
        self.send_uplink_rrc_with_id(channel, pdu_id, pdu).await;
    }

    /// PDCP-protect an UL-DCCH PDU of SRB1 or SRB2 when SRB1 protection is on (TS 38.323
    /// §5.8/§5.9, #285): ciphered and integrity protected at the next UL COUNT.
    /// Returns `None` only when the PDU must be dropped (an unusable security
    /// state); sending it in the clear to a gNB that verifies would be discarded
    /// anyway, and would be a security regression besides.
    fn protect_ul_dcch(&mut self, channel: RrcChannel, pdu: OctetString) -> Option<OctetString> {
        if !channel.is_ul_dcch() {
            return Some(pdu);
        }
        let Some(srb1) = self.srb1_pdcp.as_mut() else {
            return Some(pdu);
        };
        let (counts, bearer) = if channel == RrcChannel::UlDcchSrb2 {
            (&mut self.srb2.as_mut()?.pdcp, SRB2_BEARER)
        } else {
            (srb1, SRB1_BEARER)
        };
        let Some(ctx) = self.as_security.as_ref() else {
            error!("Dropping an UL-DCCH PDU: SRB1 protection is on but no AS security context");
            return None;
        };
        match ctx.protect_srb(counts.tx_count, bearer, DIRECTION_UPLINK, pdu.data()) {
            Ok(protected) => {
                counts.tx_count = counts.tx_count.wrapping_add(1);
                Some(OctetString::from_slice(&protected))
            }
            Err(e) => {
                error!("Dropping an UL-DCCH PDU: SRB1 protection failed ({e})");
                None
            }
        }
    }

    /// Verify and decipher a DL-DCCH PDU of SRB1 or SRB2 when SRB1 protection is on (#285).
    /// `None` means discard. A PDU that fails integrity is never acted on
    /// (TS 33.501 §6.5), and the expected COUNT does not advance for it.
    fn unprotect_dl_dcch(
        &mut self,
        channel: RrcChannel,
        pdu: &[u8],
    ) -> Result<Option<Vec<u8>>, SrbIntegrityFailure> {
        let Some(srb1) = self.srb1_pdcp.as_mut() else {
            return Ok(Some(pdu.to_vec()));
        };
        let (counts, bearer) = match (channel, self.srb2.as_mut()) {
            (RrcChannel::DlDcchSrb2, Some(srb2)) => (&mut srb2.pdcp, SRB2_BEARER),
            (RrcChannel::DlDcchSrb2, None) => return Ok(None),
            _ => (srb1, SRB1_BEARER),
        };
        let Some(ctx) = self.as_security.as_ref() else {
            warn!("Discarding a DL-DCCH PDU: SRB1 protection is on but no AS security context");
            return Ok(None);
        };
        match ctx.receive_srb(counts.rx_count, bearer, DIRECTION_DOWNLINK, pdu) {
            Ok((count, plain)) => {
                counts.rx_count = count.wrapping_add(1);
                Ok(Some(plain))
            }
            Err(e @ (AsSecurityError::AlreadyReceived | AsSecurityError::PduTooShort)) => {
                debug!("Discarding a DL-DCCH PDU: {e}");
                Ok(None)
            }
            Err(e) => {
                warn!(
                    "Discarding a DL-DCCH PDU: SRB{} integrity check failed at COUNT {} ({e}) \
                     -- TS 33.501 §6.5",
                    bearer + 1,
                    counts.rx_count
                );
                Err(SrbIntegrityFailure)
            }
        }
    }

    /// Lower layers indicate an integrity check failure on SRB1 or SRB2 from `cell_id`
    /// (#926). During a resume the UE goes to RRC_IDLE (TS 38.331 §5.3.13.5),
    /// otherwise it re-establishes the connection (§5.3.7.2).
    async fn handle_srb1_integrity_failure(&mut self, cell_id: i32) {
        if self.resume_proc.is_in_progress() {
            warn!("The answer to the resume fails its integrity check: the resume has failed");
            self.fail_resume().await;
            return;
        }
        if self.serving_cell_id != Some(cell_id) {
            // A late PDU of the cell a handover has left, under its old keys
            debug!("SRB1 integrity failure on cell {cell_id}, which does not serve this UE");
            return;
        }
        self.initiate_reestablishment(ReestablishmentTrigger::IntegrityCheckFailure)
            .await;
    }

    /// The resume in progress has failed: RRC_IDLE with the release cause 'RRC
    /// Resume failure' (TS 38.331 §5.3.13.5).
    async fn fail_resume(&mut self) {
        self.resume_proc.on_t319_expired(&mut self.state_machine);
        self.discard_connection_context().await;
        self.handle_establishment_failure().await;
    }

    /// What the UE discards on going to RRC_IDLE, whatever the reason (TS 38.331
    /// §5.3.11): the AS keys, the UE Inactive AS context, the radio bearers and
    /// the configuration of the connection (#934). The KgNB that NAS handed over
    /// stays: it can already be the one for the next connection.
    async fn discard_connection_context(&mut self) {
        self.leave_nas_keys_of_target().await;
        self.as_security = None;
        self.inactive_as_security = None;
        self.security_before_resume = None;
        self.as_ncc = 0;
        self.nh_chain = None;
        self.handover_source = None;
        self.srb1_pdcp = None;
        self.srb1_suspended_for_reestablishment = false;
        self.srb2 = None;
        self.report_held_nas_unsent().await;
        self.reestablishment_awaiting_sib1 = None;
        self.handover_awaiting_sib1 = None;
        self.inactive = None;
        self.suspended_in_cell_identity = None;
        self.pending_rna_update = false;
        self.resume_awaiting_cell = None;
        self.cond_reconfig.clear();
        self.release_all_scells();
        self.keyed_drbs.clear();
        self.drb_sessions.clear();
        self.send_rls(RlsMessage::ReleaseDrbs).await;
    }

    /// PDCP for SRB1 is (re-)established (§5.3.7.4, §5.3.13.3, §5.3.5.8.3):
    /// both COUNTs restart at 0, and protection stays on when AS security is
    /// active (#285). SRB2 runs on the same keys, so its COUNTs restart with them (#937).
    fn reestablish_srb1_pdcp(&mut self) {
        if let Some(srb2) = self.srb2.as_mut() {
            srb2.pdcp = Srb1Pdcp::RE_ESTABLISHED;
        }
        if as_security_enabled(&self.task_base.config) && self.as_security.is_some() {
            self.srb1_pdcp = Some(Srb1Pdcp::RE_ESTABLISHED);
        } else {
            self.srb1_pdcp = None;
        }
    }

    /// §5.3.7.4 on sending an RRCReestablishmentRequest: SRB1's PDCP is
    /// re-established and its integrity protection and ciphering are suspended
    /// (#285 review). Without AS security there is nothing to suspend.
    fn suspend_srb1_for_reestablishment(&mut self) {
        self.reestablish_srb1_pdcp();
        if let Some(srb2) = self.srb2.as_mut() {
            srb2.suspended = true;
        }
        if self.srb1_pdcp.is_some() {
            self.srb1_pdcp = None;
            self.srb1_suspended_for_reestablishment = true;
        }
    }

    /// A DL-DCCH PDU while SRB1 is suspended for a re-establishment (§5.3.7.5,
    /// #285 review). It must be an RRCReestablishment followed by its MAC-I:
    /// - `KgNB*` is derived from the current `KgNB`, the cell's PCI and the
    ///   ARFCN-DL ("update the K_(gNB) key based on the current K_(gNB) key or the
    ///   NH, using the received nextHopChainingCount value"), and K_RRCint/K_RRCenc
    ///   from it with the previously configured algorithms;
    /// - the MAC-I is verified integrity-only at DL COUNT 0 with the new K_RRCint;
    ///   a failure goes to RRC_IDLE ("RRC connection failure");
    /// - integrity protection and ciphering resume "immediately": the
    ///   RRCReestablishmentComplete is the first protected UL PDU (COUNT 0), and
    ///   the next DL PDU is COUNT 1.
    ///
    /// Anything else is discarded: nothing else is expected, and nothing unverified
    /// is acted on.
    async fn handle_suspended_srb1_pdu(&mut self, cell_id: i32, pdu: &[u8]) {
        use nextgsim_rrc::procedures::rrc_reestablishment::decode_rrc_reestablishment;

        if pdu.len() <= SRB_HEADER_LEN + MAC_I_LEN {
            warn!("Discarding a DL-DCCH PDU while SRB1 is suspended: too short for a MAC-I");
            return;
        }
        let body = &pdu[SRB_HEADER_LEN..pdu.len() - MAC_I_LEN];
        let Ok(reestablishment) = decode_rrc_reestablishment(body) else {
            warn!(
                "Discarding a DL-DCCH PDU while SRB1 is suspended for re-establishment: \
                 not an RRCReestablishment (TS 38.331 §5.3.7.4)"
            );
            return;
        };
        let Some(current) = self.as_security.clone() else {
            warn!("RRCReestablishment under suspended SRB1 but no AS security context");
            return;
        };
        let Some(pci) = self.cell_selector.phys_cell_id_of(cell_id) else {
            warn!("RRCReestablishment from cell {cell_id}, whose PCI is unknown; discarded");
            return;
        };
        // TS 33.501 §6.11: "The UE shall firstly synchronize the locally kept NH
        // parameter as defined in Annex A.10 if the received NCC value is different
        // from the current NCC value in the UE itself", and Annex A.11 then keys
        // KgNB* from that NH (#325, see `kgnb_star_for`). With no K_AMF to advance
        // the chain the UE refuses, rather than verify with a key that cannot match
        // (#348 review).
        //
        // ARFCN-DL of the selected cell (Annex A.11 P1). This simulator is
        // single-carrier: RLS carries no carrier frequency, so every cell is on the
        // UE's configured `dl_arfcn`, which must therefore equal each gNB's
        // `dl_arfcn` (docs-book/src/configuration.md). A gNB on another value derives a
        // different KgNB* and the re-establishment fails its integrity check.
        let arfcn = self.task_base.config.dl_arfcn;
        let ncc = reestablishment.next_hop_chaining_count;
        let (kgnb_star, chain) = match self.kgnb_star_for(ncc, pci, &current.kgnb) {
            Ok(derived) => derived,
            Err(e) => {
                warn!(
                    "RRCReestablishment signals NCC {ncc}: no KgNB* for it ({e}) \
                     (TS 33.501 §6.11, Annex A.10/A.11); going to RRC_IDLE"
                );
                self.srb1_suspended_for_reestablishment = false;
                self.enter_idle_after_radio_link_failure().await;
                return;
            }
        };
        let rekeyed = AsSecurityContext::derive_from_kgnb(
            &kgnb_star,
            current.ciphering_algorithm,
            current.integrity_algorithm,
            current.c_rnti,
        );
        // Integrity only: the RRCReestablishment is not ciphered (§5.3.7.4 NOTE).
        let verified = rekeyed.srb_security().is_ok_and(|srb| {
            srb.verify_integrity_only(0, SRB1_BEARER, DIRECTION_DOWNLINK, pdu)
                .is_ok()
        });
        if !verified {
            warn!(
                "RRCReestablishment failed its integrity check with the re-derived K_RRCint \
                 (PCI {pci}, ARFCN-DL {arfcn}); going to RRC_IDLE, 'RRC connection failure' \
                 (TS 38.331 §5.3.7.5)"
            );
            self.srb1_suspended_for_reestablishment = false;
            self.enter_idle_after_radio_link_failure().await;
            return;
        }
        info!(
            "RRCReestablishment verified with KgNB* (PCI {pci}, ARFCN-DL {arfcn}, NCC {}); \
             SRB1 integrity protection and ciphering resumed",
            reestablishment.next_hop_chaining_count
        );
        self.as_security = Some(rekeyed);
        // §5.3.7.5 "store the nextHopChainingCount value", and the NH reached
        self.as_ncc = ncc % 8;
        if let Some(chain) = chain {
            self.nh_chain = Some(chain);
        }
        self.srb1_suspended_for_reestablishment = false;
        self.srb1_pdcp = Some(Srb1Pdcp {
            tx_count: 0,
            rx_count: 1,
        });
        // The DRBs that survive re-establishment run on the new K_UP keys (#325)
        self.rekey_drbs().await;
        self.handle_rrc_reestablishment(cell_id, &reestablishment)
            .await;
    }

    /// Route AI/ML inference request to SHE Client task
    #[cfg(feature = "nextgsim-she")]
    async fn route_6g_inference(&self, model_id: String, input_data: Vec<f32>) {
        if let Some(ref sixg) = self.task_base.sixg {
            let msg = SheClientMessage::InferenceRequest {
                model_id,
                input: input_data,
                input_shape: vec![],
                deadline_ms: 0,
                response_tx: None,
            };
            if let Err(e) = sixg.she_client_tx.send(msg).await {
                error!("Failed to route inference to SHE Client: {}", e);
            }
        } else {
            warn!("6G tasks not initialized, dropping inference request");
        }
    }

    /// Route sensing measurement to ISAC Sensor task
    #[cfg(feature = "nextgsim-isac")]
    async fn route_6g_sensing(&self, measurement_type: String, measurements: Vec<f32>) {
        if let Some(ref sixg) = self.task_base.sixg {
            let meas_type = match measurement_type.as_str() {
                "toa" | "ToA" => IsacMeasurementType::ToA,
                "aoa" | "AoA" => IsacMeasurementType::AoA,
                "doppler" | "Doppler" => IsacMeasurementType::Doppler,
                "csi" | "CSI" => IsacMeasurementType::Csi,
                _ => IsacMeasurementType::MultiPath,
            };
            let msg = IsacSensorMessage::SensingMeasurement {
                measurement_type: meas_type,
                data: measurements,
                timestamp_ms: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .expect("value expected")
                    .as_millis() as u64,
            };
            if let Err(e) = sixg.isac_sensor_tx.send(msg).await {
                error!("Failed to route sensing data to ISAC: {}", e);
            }
        } else {
            warn!("6G tasks not initialized, dropping sensing measurement");
        }
    }

    /// Route semantic communication data to Semantic Codec task
    #[cfg(feature = "nextgsim-semantic")]
    async fn route_6g_semantic(&self, content_type: String, data: Vec<u8>) {
        if let Some(ref sixg) = self.task_base.sixg {
            let task_type = match content_type.as_str() {
                "image" => SemanticTaskType::ImageClassification,
                "object" => SemanticTaskType::ObjectDetection,
                "speech" => SemanticTaskType::SpeechRecognition,
                "sensor" => SemanticTaskType::SensorFusion,
                "video" => SemanticTaskType::VideoAnalytics,
                "text" => SemanticTaskType::TextUnderstanding,
                _ => SemanticTaskType::Custom(0),
            };
            // Convert raw bytes to f32 features for the codec
            let features: Vec<f32> = data.iter().map(|&b| b as f32 / 255.0).collect();
            let dims = vec![features.len()];
            let msg = SemanticCodecMessage::Encode {
                task_type,
                data: features,
                dimensions: dims,
                channel_quality: None,
                response_tx: None,
            };
            if let Err(e) = sixg.semantic_codec_tx.send(msg).await {
                error!("Failed to route semantic data to codec: {}", e);
            }
        } else {
            warn!("6G tasks not initialized, dropping semantic data");
        }
    }

    /// Send uplink RRC message with specific PDU ID
    async fn send_uplink_rrc_with_id(
        &mut self,
        channel: RrcChannel,
        pdu_id: u32,
        pdu: OctetString,
    ) {
        let Some(pdu) = self.protect_ul_dcch(channel, pdu) else {
            return;
        };
        let msg = RlsMessage::RrcPduDelivery {
            channel: if self.task_base.config.redcap {
                channel.for_redcap_ue()
            } else {
                channel
            },
            pdu_id,
            pdu,
        };
        if let Err(e) = self.task_base.rls_tx.send(msg).await {
            error!("Failed to send RRC message to RLS: {}", e);
        }
    }
}

/// How often the RRC run loop checks the guard timers that are armed inside the
/// resume and re-establishment procedures (issue #158).
///
/// A poll rather than a deadline-driven `select!` arm like T300's, because those
/// deadlines live in `ResumeProcedure` and `ReestablishmentProcedure` behind their own
/// predicates -- exposing three `Instant`s so the loop could take their minimum would
/// spread one procedure's timing across two modules and let the two drift.
///
/// 100 ms against timers that default to 1000 ms (`T319_DEFAULT_MS`,
/// `T301_DEFAULT_MS`, `T311_DEFAULT_MS`): a tenth of the shortest guard, so an expiry
/// is acted on within 10% of its deadline. Not shorter, because this wakes the task
/// with nothing to do the rest of the time.
///
/// Since #176 those durations come from the serving cell's broadcast, and TS 38.331
/// §7.1.1 enumerates values below the defaults -- T301 and T319 go down to 100 ms
/// (T311's floor is 1000 ms). A cell imposing 100 ms therefore gets a guard whose
/// expiry is acted on up to one full period late rather than within 10% of it. The
/// timer still fires and the outcome is unchanged; only the latency is. Left as a
/// poll rather than tracked as three deadlines for the reason above -- exposing the
/// `Instant`s so this loop could take their minimum is what spreads one procedure's
/// timing across two modules.
const GUARD_TIMER_POLL_MS: u64 = 100;

/// Resolves when a timer deadline (T300, T302) is reached; pends forever when it is not
/// running, so the RRC run loop's `select!` arm only fires on a real expiry.
async fn wait_deadline(deadline: Option<tokio::time::Instant>) {
    match deadline {
        Some(d) => tokio::time::sleep_until(d).await,
        None => std::future::pending::<()>().await,
    }
}

#[async_trait::async_trait]
impl Task for RrcTask {
    type Message = RrcMessage;

    async fn run(&mut self, mut rx: mpsc::Receiver<TaskMessage<Self::Message>>) {
        info!("RRC task started");

        let mut cycle_timer = interval(Duration::from_millis(RRC_CYCLE_INTERVAL_MS));
        // The guard timers armed inside the resume and re-establishment procedures
        // (issue #158). Separate from `cycle_timer`, whose 2500 ms would act on a
        // 1000 ms guard up to 1.5 s late.
        let mut guard_timer_poll = interval(Duration::from_millis(GUARD_TIMER_POLL_MS));
        guard_timer_poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        loop {
            tokio::select! {
                Some(msg) = rx.recv() => {
                    match msg {
                        TaskMessage::Message(rrc_msg) => match rrc_msg {
                            RrcMessage::LocalReleaseConnection { treat_barred } => {
                                self.handle_local_release_connection(treat_barred).await;
                            }
                            RrcMessage::UplinkNasDelivery {
                                pdu_id,
                                pdu,
                                access_category,
                                nssai,
                            } => {
                                self.deliver_uplink_nas_of(pdu_id, pdu, access_category, nssai)
                                    .await;
                            }
                            RrcMessage::LocationChanged => {
                                self.derive_ntn_precompensation().await;
                            }
                            RrcMessage::RrcNotify => {
                                debug!("RRC notify received");
                            }
                            RrcMessage::ResumeRrcConnection => {
                                self.handle_resume_request_from_nas().await;
                            }
                            RrcMessage::SetSelectedPlmn {
                                plmn,
                                is_result_wanted,
                            } => {
                                // TS 23.122 §4.4.3 (issue #49): the PLMN NAS chose
                                // becomes the one cell selection searches for. Before
                                // this the RRC selector kept the configured home
                                // PLMN forever, so a UE that selected another
                                // available PLMN still could not camp on its cells.
                                info!("Cell selection will now search for PLMN {plmn}");
                                self.cell_selector.set_selected_plmn(Some(plmn));
                                self.is_selection_awaited |= is_result_wanted;
                            }
                            RrcMessage::SetRegisteredPlmns {
                                registered,
                                equivalent,
                            } => {
                                // TS 38.304 §4.5 (#567): cells of the registered
                                // PLMN and of its equivalents are suitable too.
                                info!(
                                    "Cell selection now also treats as suitable the \
                                     registered PLMN {registered:?} and {} equivalent \
                                     PLMN(s)",
                                    equivalent.len()
                                );
                                self.cell_selector
                                    .set_registered_plmns(registered, equivalent);
                            }
                            RrcMessage::SetForbiddenTais {
                                roaming,
                                regional_service,
                            } => {
                                info!(
                                    "Forbidden TAs now {} for roaming, {} for regional \
                                     provision of service",
                                    roaming.len(),
                                    regional_service.len()
                                );
                                self.cell_selector
                                    .set_forbidden_tais(roaming, regional_service);
                                // Re-evaluate now: the serving cell may be in a TA
                                // that just became forbidden (nextgsim #322).
                                self.last_cell_selection = None;
                            }
                            RrcMessage::AsSecurityKey {
                                kgnb,
                                kamf,
                                security_mode_kgnb,
                                nia0_allowed,
                            } => {
                                debug!("Received KgNB for AS security from NAS plane");
                                self.set_nia0_allowed(nia0_allowed);
                                self.set_pending_kgnb(kgnb);
                                self.set_security_mode_kgnb(security_mode_kgnb);
                                if let Some(kamf) = kamf {
                                    self.set_kamf(kamf);
                                }
                            }
                            RrcMessage::HandoverContainerChecked { attempt, keys } => {
                                self.handover_container_checked(attempt, keys).await;
                            }
                            #[cfg(feature = "sidelink")]
                            RrcMessage::SidelinkInterestChanged {
                                rx_interested_freqs,
                                tx_destinations,
                                relay_role,
                            } => {
                                // TS 38.331 §5.8.3.2 (issue #141): the sidelink task's
                                // destination set changed, so request resources for it.
                                // The RRC layer owns the request because SRB1 is its
                                // channel, and the sidelink task owns the trigger
                                // because it is what knows the PC5 state.
                                //
                                // The relay role is converted at this boundary (issue
                                // #190): `tasks` names it without an RRC dependency, and
                                // this is where it becomes the `ue-Type-r17` that goes on
                                // the wire.
                                let ue_type = relay_role.map(|role| match role {
                                    crate::tasks::SidelinkRelayRole::Relay => SlUeType::RelayUe,
                                    crate::tasks::SidelinkRelayRole::Remote => SlUeType::RemoteUe,
                                });
                                self.handle_sidelink_interest_changed(
                                    rx_interested_freqs,
                                    &tx_destinations,
                                    ue_type,
                                )
                                .await;
                            }
                            #[cfg(feature = "sidelink")]
                            RrcMessage::RelayedUplink { remote_l2_id, pdu } => {
                                // TS 38.300 §16.12.2.1 (issue #190): a remote UE's SRAP PDU
                                // leaves on this relay's OWN Uu connection. RRC owns that
                                // leg, which is why the sidelink task hands it here rather
                                // than sending it itself.
                                self.handle_relayed_uplink(remote_l2_id, pdu).await;
                            }
                            RrcMessage::AccessIdentities { identities } => {
                                self.access_identities = identities;
                            }
                            RrcMessage::PagingIdentity { s_tmsi } => {
                                self.set_paging_identity(s_tmsi);
                            }
                            RrcMessage::PagingMonitoring { monitoring } => {
                                self.set_paging_monitoring(monitoring);
                            }
                            RrcMessage::RegisteredIdentity { identity } => {
                                self.registered_identity = identity;
                            }
                            RrcMessage::DrbCounts {
                                check,
                                established,
                                counts,
                            } => {
                                self.answer_counter_check(&check, &established, &counts)
                                    .await;
                            }
                            RrcMessage::DownlinkRrcDelivery { cell_id, channel, pdu } => {
                                self.handle_downlink_rrc(cell_id, channel, pdu).await;
                            }
                            RrcMessage::SignalChanged { cell_id, dbm } => {
                                self.handle_signal_changed(cell_id, dbm).await;
                            }
                            RrcMessage::RadioLinkFailure { cause } => {
                                self.handle_radio_link_failure(cause).await;
                            }
                            RrcMessage::TriggerCycle => {
                                self.perform_cycle().await;
                            }
                            // `RrcMessage::NtnTimingAdvanceReceived` was RETIRED by
                            // issue #56. Its handler wrote `self.ntn_timing` and
                            // nothing read it -- and the message had no sender
                            // anywhere in the tree, so even the write never happened.
                            // The NTN configuration now arrives in SIB19 off BCCH
                            // (`handle_broadcast_system_information`) or in an
                            // RRCReconfiguration's
                            // `dedicatedSystemInformationDelivery` in connected mode,
                            // and `apply_ntn_precompensation` derives and installs the
                            // pre-compensation on the uplink transmit path.
                            // 6G message routing
                            #[cfg(feature = "nextgsim-she")]
                            RrcMessage::SixgInferenceRequest { model_id, input_data } => {
                                self.route_6g_inference(model_id, input_data).await;
                            }
                            #[cfg(feature = "nextgsim-isac")]
                            RrcMessage::SixgSensingMeasurement { measurement_type, measurements } => {
                                self.route_6g_sensing(measurement_type, measurements).await;
                            }
                            #[cfg(feature = "nextgsim-semantic")]
                            RrcMessage::SixgSemanticData { content_type, data } => {
                                self.route_6g_semantic(content_type, data).await;
                            }
                        },
                        TaskMessage::Shutdown => {
                            info!("RRC task received shutdown signal");
                            break;
                        }
                    }
                }
                _ = cycle_timer.tick() => {
                    self.perform_cycle().await;
                }
                _ = wait_deadline(self.t300_deadline) => {
                    self.on_t300_expiry().await;
                }
                _ = wait_deadline(self.t302_deadline) => {
                    self.on_t302_expiry().await;
                }
                _ = wait_deadline(self.access_control.next_expiry()) => {
                    self.on_t390_expiry().await;
                }
                _ = guard_timer_poll.tick() => {
                    self.expire_ntn_precompensation(tokio::time::Instant::now()).await;
                    self.check_guard_timers().await;
                }
            }
            self.stop_t390_after_a_move().await;
        }

        info!(
            "RRC task stopped in {:?} state with {} cells",
            self.state_machine.state(),
            self.cell_selector.cells().len()
        );
    }
}

/// Whether an uplink NAS message is ciphered. An initial NAS message never is (TS 24.501
/// §4.4.6), so such a message belongs to a connection that exists.
fn is_ciphered_nas(pdu: &OctetString) -> bool {
    match pdu.data() {
        [0x7E, header, ..] => nextgsim_nas::enums::SecurityHeaderType::try_from(header & 0x0F)
            .is_ok_and(|header| header.is_ciphered()),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nextgsim_rrc::procedures::extended_drx::ExtendedDrx;
    use nextgsim_rrc::procedures::paging_occasion::{paging_occasion, ue_id_from_s_tmsi};

    /// #451 S1: the handover command line keeps its old text as a prefix, so
    /// existing greps still match, and appends the two levels.
    #[test]
    fn the_handover_command_line_appends_the_levels_to_the_old_text_451() {
        let line = handover_command_log_line(32, Some(-71), Some(-64));
        assert_eq!(
            line,
            "Received handover command: target_pci=32 (local cell resolved later) serving=-71 \
             target=-64"
        );
        assert!(line
            .starts_with("Received handover command: target_pci=32 (local cell resolved later)"));
        assert_eq!(
            handover_command_log_line(5, None, Some(-80)),
            "Received handover command: target_pci=5 (local cell resolved later) serving=none \
             target=-80",
            "a level never measured is named, not invented"
        );
    }
    use nextgsim_common::config::UeConfig;
    // The pre-SIB1 defaults, named in the #176 assertions so a reader can see that the
    // fixture values are deliberately NOT them.
    use super::super::reestablishment::{T301_DEFAULT_MS, T311_DEFAULT_MS};
    use super::super::resume::T319_DEFAULT_MS;

    /// AS security off: most tests here hand the UE its RRC PDUs, and read its
    /// answers, in the clear. The tests of AS security turn it on.
    fn test_config() -> UeConfig {
        UeConfig {
            as_security_enabled: false,
            ..UeConfig::default()
        }
    }

    #[test]
    fn test_rrc_task_creation() {
        let config = test_config();
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let task = RrcTask::new(task_base);
        assert_eq!(task.state_machine.state(), RrcState::Idle);
        assert!(task.serving_cell_id.is_none());
    }

    #[test]
    fn test_pdu_id_generation() {
        let config = test_config();
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        assert_eq!(task.next_pdu_id(), 1);
        assert_eq!(task.next_pdu_id(), 2);
        assert_eq!(task.next_pdu_id(), 3);
    }

    // ── Issue #190: applying the gNB's L2 relay configuration ────────────────

    /// The UE applies a `sl-L2RelayUE-Config` decoded from a **real UPER
    /// `RRCReconfiguration`**, and its SRAP entity ends up holding the mapping.
    ///
    /// This is the criterion-2 production path end to end on the UE side: the builder makes
    /// the IE, the codec carries it, `parse_rrc_reconfiguration` decodes it, and
    /// `apply_signalled_relay_config` installs it. Every assertion is on a value only
    /// reachable by having decoded those bytes.
    ///
    /// The grant is applied **first**, because the mapping is validated against the relay
    /// RLC channels it granted — which is what makes `sl-RLC-BearerToAddModList` an IE that
    /// is read rather than merely sent.
    #[cfg(feature = "sidelink")]
    #[tokio::test]
    async fn a_signalled_l2_relay_config_reaches_the_ues_srap_entity() {
        use nextgsim_rlc::srap::{EgressChannel, RemoteBearerId, RemoteUeMapping};
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            encode_rrc_reconfiguration, parse_rrc_reconfiguration, RrcReconfigurationParams,
        };
        use nextgsim_rrc::procedures::sidelink_relay_config::{
            L2RelayUeConfigParams, RelayRemoteUeConfig,
        };
        use nextgsim_rrc::procedures::sidelink_ue_information::SlRlcBearerConfig;

        const REMOTE_L2_ID: u32 = 0x00_0A_00_01;
        const LOCAL_REMOTE_UE_ID: u8 = 42;
        const UU_CHANNEL: u8 = 1;
        let bearer = RemoteBearerId::srb(1).expect("SRB1");

        let mut mapping = RemoteUeMapping::new(LOCAL_REMOTE_UE_ID);
        mapping.map_bearer(bearer, EgressChannel::Uu(UU_CHANNEL));

        let params = RrcReconfigurationParams {
            rrc_transaction_id: 1,
            radio_bearer_config: None,
            secondary_cell_group: None,
            master_cell_group: None,
            full_config: false,
            master_key_update: None,
            meas_config: None,
            ntn_config: None,
            sl_config: Some(SlConfigDedicatedParams {
                t400_ms: Some(400),
                phy_mac_rlc_config: true,
                sl_rnti: Some(0x4601),
                // The channel the mapping above names. Without it the mapping is rejected,
                // which `a_mapping_naming_an_ungranted_channel_is_rejected` asserts.
                sl_rlc_bearers: vec![SlRlcBearerConfig {
                    index: u16::from(UU_CHANNEL),
                    served_radio_bearer: Some(1),
                }],
            }),
            sl_l2_relay_ue_config: Some(L2RelayUeConfigParams {
                remote_ues: vec![RelayRemoteUeConfig {
                    remote_l2_id: REMOTE_L2_ID,
                    srap: mapping,
                }],
                release_remote_l2_ids: Vec::new(),
            }),
            sl_l2_remote_ue_config: None,
            dedicated_nas_message_list: Vec::new(),
        };

        let bytes = encode_rrc_reconfiguration(&params).expect(
            "an RRCReconfiguration carrying the v1700 relay config must encode; if this \
             fails, the vendored codec's extended-SEQUENCE gap has started to bite",
        );
        // Through the REAL bytes: decoded from UPER, then parsed. A test that built the
        // `RrcReconfigurationData` directly would pass whether or not the v1700 extension
        // survived the codec, which is the thing most worth proving here.
        let message: nextgsim_rrc::codec::generated::DL_DCCH_Message =
            nextgsim_rrc::codec::decode_rrc(&bytes).expect("the reconfiguration decodes");
        let decoded = parse_rrc_reconfiguration(&message).expect("parse");

        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        assert_eq!(
            task.srap_remote_ue_count(),
            0,
            "precondition: no SRAP entity"
        );

        task.apply_signalled_sl_config(decoded.sl_config.clone(), decoded.sl_config_released);
        task.apply_signalled_relay_config(
            decoded.sl_l2_relay_ue_config.clone(),
            decoded.sl_l2_relay_ue_config_released,
            decoded.sl_l2_remote_ue_config.clone(),
            decoded.sl_l2_remote_ue_config_released,
        )
        .await;

        assert_eq!(task.srap_remote_ue_count(), 1);
        assert_eq!(
            task.srap_local_remote_ue_id(REMOTE_L2_ID),
            Some(LOCAL_REMOTE_UE_ID),
            "the UE must hold the local Remote UE ID the gNB assigned"
        );
        assert_eq!(
            task.srap_egress_for(LOCAL_REMOTE_UE_ID, bearer),
            Some(EgressChannel::Uu(UU_CHANNEL)),
            "and the bearer must be mapped onto the granted Uu relay RLC channel"
        );

        // The entity really adapts: a payload comes back out as a SRAP PDU that decodes,
        // carrying the same identity and the same octets.
        const PAYLOAD: &[u8] = &[0x11, 0x22, 0x33];
        let decision = task
            .srap_adapt(LOCAL_REMOTE_UE_ID, bearer, PAYLOAD)
            .expect("a SRAP entity has been established");
        assert!(decision.is_submitted());
        let nextgsim_rlc::srap::SrapDecision::Submit { pdu, .. } = decision else {
            panic!("a mapped bearer must be submitted");
        };
        let (header, carried) = task
            .srap_deliver(&pdu)
            .expect("a SRAP entity has been established")
            .expect("the entity's own PDU must deliver");
        assert_eq!(header.local_remote_ue_id, LOCAL_REMOTE_UE_ID);
        assert_eq!(carried, PAYLOAD, "SRAP must carry the payload unaltered");
    }

    /// A mapping naming a Uu relay RLC channel the grant did **not** include is rejected.
    ///
    /// This is what makes `sl-RLC-BearerToAddModList` an IE that is *read*: without the
    /// check the relay would submit a remote UE's traffic to a channel the gNB is not
    /// reading for it, which fails silently.
    #[cfg(feature = "sidelink")]
    #[tokio::test]
    async fn a_mapping_naming_an_ungranted_channel_is_rejected() {
        use nextgsim_rlc::srap::{EgressChannel, RemoteBearerId, RemoteUeMapping};
        use nextgsim_rrc::procedures::sidelink_relay_config::{
            L2RelayUeConfigParams, RelayRemoteUeConfig,
        };
        use nextgsim_rrc::procedures::sidelink_ue_information::SlRlcBearerConfig;

        const LOCAL_ID: u8 = 9;
        let bearer = RemoteBearerId::srb(1).expect("SRB1");
        let mut mapping = RemoteUeMapping::new(LOCAL_ID);
        // Channel 7, while the grant below names only channel 1.
        mapping.map_bearer(bearer, EgressChannel::Uu(7));

        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        task.apply_signalled_sl_config(
            Some(SlConfigDedicatedParams {
                t400_ms: Some(400),
                phy_mac_rlc_config: true,
                sl_rnti: Some(0x4601),
                sl_rlc_bearers: vec![SlRlcBearerConfig {
                    index: 1,
                    served_radio_bearer: Some(1),
                }],
            }),
            false,
        );
        task.apply_signalled_relay_config(
            Some(L2RelayUeConfigParams {
                remote_ues: vec![RelayRemoteUeConfig {
                    remote_l2_id: 0x00_0A_00_01,
                    srap: mapping,
                }],
                release_remote_l2_ids: Vec::new(),
            }),
            false,
            None,
            false,
        )
        .await;

        // The remote UE is configured, but the bearer is NOT mapped: the channel was not
        // granted. So adapting refuses rather than submitting to a channel nobody reads.
        assert_eq!(task.srap_remote_ue_count(), 1);
        assert_eq!(
            task.srap_egress_for(LOCAL_ID, bearer),
            None,
            "a mapping naming an ungranted Uu channel must not be installed"
        );
        let decision = task
            .srap_adapt(LOCAL_ID, bearer, &[0xAA])
            .expect("the entity exists");
        assert!(
            !decision.is_submitted(),
            "nothing may be submitted for an unmapped bearer: {decision:?}"
        );
    }

    /// A UE with no relay configuration has no SRAP entity at all, so it adapts nothing.
    ///
    /// The negative control: TS 38.331 §5.3.5.17 establishes the entity *on* receiving the
    /// configuration, so a UE that never got one must not have one.
    #[cfg(feature = "sidelink")]
    #[test]
    fn a_ue_with_no_relay_configuration_has_no_srap_entity() {
        use nextgsim_rlc::srap::RemoteBearerId;
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        assert_eq!(task.srap_remote_ue_count(), 0);
        assert_eq!(task.srap_own_local_id(), None);
        assert!(
            task.srap_adapt(0, RemoteBearerId::srb(1).expect("SRB1"), &[0xAA])
                .is_none(),
            "no SRAP entity has been established, so there is nothing to adapt with"
        );
        assert_eq!(task.relayed_uplink_octets(), 0);
        assert_eq!(task.relayed_uplink_pdus(), 0);
    }

    #[test]
    fn test_is_active_cell() {
        let config = test_config();
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        assert!(!task.is_active_cell(1));

        task.serving_cell_id = Some(1);
        assert!(task.is_active_cell(1));
        assert!(!task.is_active_cell(2));
    }

    // ========================================================================
    // Wave-6 C2: UE-side RRCSetup ASN.1 decode + tolerance verification.
    // The golden literal is the C1 hand-derived RRCSetup(SRB1, tid 0) — see
    // nextgsim-rrc rrc_setup.rs `golden_rrc_setup_srb1_bytes` for the
    // bit-by-bit derivation from tools/rrc-19.3.0.asn1.
    // ========================================================================

    use nextgsim_rrc::procedures::rrc_setup::decode_rrc_setup_complete;

    /// C1 golden RRCSetup: SRB1 RadioBearerConfig + CellGroupConfig(LCID 1),
    /// tid 0 (hand-derived, strict-peer fixture).
    const GOLDEN_RRC_SETUP_SRB1_TID0: [u8; 8] = [0x20, 0x40, 0x00, 0x22, 0x00, 0x04, 0x00, 0x00];

    /// The pre-Wave-6 gNB placeholder RRCSetup: valid ASN.1 (empty
    /// RadioBearerConfig, 1-byte garbage masterCellGroup) but establishes NO
    /// SRB1 — the C2 tolerance fixture.
    const LEGACY_PLACEHOLDER_RRC_SETUP: [u8; 4] = [0x20, 0x00, 0x04, 0x00];

    fn run_async<F: std::future::Future>(fut: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("tokio runtime")
            .block_on(fut)
    }

    /// Pops the next uplink RRC PDU handed to the RLS (skipping non-PDU RLS
    /// traffic such as cell assignment).
    fn next_uplink_rrc(
        rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
    ) -> (RrcChannel, OctetString) {
        loop {
            match rx.try_recv() {
                Ok(TaskMessage::Message(RlsMessage::RrcPduDelivery { channel, pdu, .. })) => {
                    return (channel, pdu)
                }
                Ok(_) => continue,
                Err(e) => panic!("expected an uplink RRC PDU, got none: {e}"),
            }
        }
    }

    /// The next uplink RRC PDU, if any (non-panicking `next_uplink_rrc`).
    fn next_uplink_rrc_opt(
        rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
    ) -> Option<(RrcChannel, OctetString)> {
        loop {
            match rx.try_recv() {
                Ok(TaskMessage::Message(RlsMessage::RrcPduDelivery { channel, pdu, .. })) => {
                    return Some((channel, pdu))
                }
                Ok(_) => continue,
                Err(_) => return None,
            }
        }
    }

    /// Camps the UE on cell 1 via the real cell-detection path and hands it
    /// the initial NAS so a real RRCSetupRequest goes out (the same
    /// real-handler flow as the strict-peer harness in
    /// tests/src/rrc_handshake.rs). Returns the initial NAS bytes.
    async fn camp_and_request(
        task: &mut RrcTask,
        rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
    ) -> Vec<u8> {
        task.handle_signal_changed(1, -60).await;
        if as_security_enabled(&task.task_base.config) {
            // The UE waits for the broadcast then (#972).
            let plmn = task.task_base.config.hplmn;
            let (mib, sib1) = broadcast_si(1, 1, plmn.mcc, plmn.mnc, plmn.long_mnc);
            for (channel, pdu) in [(RrcChannel::BcchBch, mib), (RrcChannel::BcchDlSch, sib1)] {
                task.handle_downlink_rrc(1, channel, OctetString::from_slice(&pdu))
                    .await;
            }
        }
        task.perform_cycle().await;

        let nas = vec![0x7E, 0x00, 0x41, 0x79, 0x00, 0x0D];
        task.handle_uplink_nas_delivery(1, OctetString::from_slice(&nas))
            .await;
        let (ch, _setup_req) = next_uplink_rrc(rls_rx);
        assert_eq!(ch, RrcChannel::UlCcch, "RRCSetupRequest must go on UL-CCCH");
        nas
    }

    /// The L2 messages RRC sent RLS, in order (#364 review).
    fn drb_l2_messages(rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>) -> Vec<&'static str> {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            match msg {
                TaskMessage::Message(RlsMessage::ReleaseDrbs) => out.push("release"),
                TaskMessage::Message(RlsMessage::ReestablishDrbs) => out.push("reestablish"),
                TaskMessage::Message(RlsMessage::AssignCurrentCell { .. }) => out.push("cell"),
                _ => {}
            }
        }
        out
    }

    /// #315 / #364 review: a new RRC connection releases the DRB L2 entities an
    /// earlier connection left on the RLS task, on the RRCSetup itself (TS 38.331
    /// §5.3.3.4: the connection carries SRB1 only, so its DRBs start fresh).
    #[test]
    fn an_rrc_setup_releases_the_drb_entities() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camp_and_request(&mut task, &mut rls_rx).await;
            while rls_rx.try_recv().is_ok() {}
            task.handle_downlink_rrc(
                1,
                RrcChannel::DlCcch,
                OctetString::from_slice(&GOLDEN_RRC_SETUP_SRB1_TID0),
            )
            .await;
            assert_eq!(drb_l2_messages(&mut rls_rx), vec!["release"]);
        });
    }

    /// #315 / #364 review: an RRCRelease takes every radio bearer's PDCP and RLC
    /// entity with the connection (TS 38.331 §5.3.11), so RLS releases the DRBs.
    #[test]
    fn an_rrc_release_releases_the_drb_entities() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            while rls_rx.try_recv().is_ok() {}
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, plain_release())
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Idle);
            assert_eq!(drb_l2_messages(&mut rls_rx), vec!["release"]);
        });
    }

    /// #315 / #364 review: a radio link failure that ends in RRC_IDLE (no AS
    /// security, so no re-establishment) releases the radio bearers too
    /// (§5.3.10.3, §5.3.11).
    #[test]
    fn going_idle_after_a_radio_link_failure_releases_the_drb_entities() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_and_connected_without_keys(&mut task, &mut rls_rx).await;
            while rls_rx.try_recv().is_ok() {}
            task.handle_radio_link_failure(RlfCause::RadioLinkQualityLost)
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Idle);
            let seen = drb_l2_messages(&mut rls_rx);
            assert_eq!(
                seen.iter().filter(|m| **m == "release").count(),
                1,
                "{seen:?}"
            );
        });
    }

    /// #315 / #364 review: a completed handover (a reconfiguration with sync)
    /// re-establishes the DRBs' PDCP and RLC (TS 38.323 §5.1.2, TS 38.322 §5.1.2),
    /// before the UE switches to the target cell.
    #[test]
    fn a_completed_handover_reestablishes_the_drb_entities_before_the_switch() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_signal_changed(2, -70).await;
            while rls_rx.try_recv().is_ok() {}
            let pdu = handover_command_pdu(2, 500);
            task.handle_handover_command(1, parse_handover_command(&pdu).expect("parse"))
                .await;
            assert_eq!(task.serving_cell_id, Some(2), "precondition: completed");
            assert_eq!(drb_l2_messages(&mut rls_rx), vec!["reestablish", "cell"]);
        });
    }

    // ========================================================================
    // Inter-gNB handover key derivation (issue #39)
    // ========================================================================

    /// #39, criterion 5: after a handover the UE and the gNB hold the **same** keys.
    ///
    /// The gNB's side is computed here with `nextgsim_crypto::derive_kgnb_star` and
    /// `nextgsim_gnb`'s own `AsSecurityContext::from_kgnb` shape, so this is a
    /// cross-endpoint assertion and not a UE-only round trip: a one-sided change to
    /// either derivation fails here. Both bind the target `physCellId` from the command
    /// and the `dl_arfcn` from config.
    #[test]
    fn the_ue_and_the_gnb_derive_the_same_keys_after_a_handover() {
        use nextgsim_crypto::kdf::{
            derive_kgnb_star, derive_rrc_up_key, AlgorithmTypeDistinguisher,
        };
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            encode_handover_command, HandoverCommandParams, MasterKeyUpdateParams,
        };

        const TARGET_PCI: u16 = 407;
        let config = test_config();
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(config.clone(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            let before = task
                .as_security
                .as_ref()
                .expect("AS security was installed")
                .clone();

            let pdu = encode_handover_command(&HandoverCommandParams {
                rrc_transaction_id: 0,
                target_phys_cell_id: TARGET_PCI,
                new_ue_identity: 1,
                t304_ms: 1000,
                full_config: true,
                master_key_update: Some(MasterKeyUpdateParams {
                    key_set_change_indicator: false,
                    next_hop_chaining_count: 0,
                    nas_container: None,
                }),
            })
            .expect("the gNB's own encoder");
            task.handle_handover_command(1, parse_handover_command(&pdu).expect("parse"))
                .await;

            let after = task
                .as_security
                .as_ref()
                .expect("the UE must still hold an AS security context")
                .clone();

            // What the gNB computes for the same target.
            let expected_kgnb = derive_kgnb_star(&before.kgnb, TARGET_PCI, config.dl_arfcn);
            assert_eq!(
                after.kgnb, expected_kgnb,
                "the UE's KgNB* must equal the gNB's, or every PDCP MAC on the target \
                 fails with nothing to say a key was the problem"
            );
            assert_eq!(
                after.k_rrc_int,
                derive_rrc_up_key(
                    &expected_kgnb,
                    AlgorithmTypeDistinguisher::RrcInt,
                    before.integrity_algorithm.id()
                ),
                "and so must K_RRCint, which is what actually protects SRB1"
            );
            assert_eq!(
                after.k_up_enc,
                derive_rrc_up_key(
                    &expected_kgnb,
                    AlgorithmTypeDistinguisher::UpEnc,
                    before.ciphering_algorithm.id()
                ),
                "and K_UPenc, which protects the DRBs (issue #32) -- asserted in the \
                 default build too, because the derivation is not feature-gated even \
                 though its use on the data path is"
            );

            assert_ne!(
                after.kgnb, before.kgnb,
                "the handover must actually re-key: keeping the source's KgNB is the \
                 forward-security loss this issue reports"
            );
            assert_ne!(after.k_rrc_int, before.k_rrc_int);
            // The algorithms are NOT renegotiated (TS 33.501 §6.9.2.3.1).
            assert_eq!(after.integrity_algorithm, before.integrity_algorithm);
            assert_eq!(after.ciphering_algorithm, before.ciphering_algorithm);
        });
    }

    /// A handover command with **no** `masterKeyUpdate` leaves the keys alone.
    ///
    /// The negative control: without it, an `apply_master_key_update` that ran
    /// unconditionally would pass the test above.
    #[test]
    fn a_handover_without_a_master_key_update_keeps_the_ues_keys() {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            encode_handover_command, HandoverCommandParams,
        };
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            let before = task.as_security.as_ref().expect("keyed").clone();

            let pdu = encode_handover_command(&HandoverCommandParams {
                rrc_transaction_id: 0,
                target_phys_cell_id: 407,
                new_ue_identity: 1,
                t304_ms: 1000,
                full_config: true,
                master_key_update: None,
            })
            .expect("encode");
            task.handle_handover_command(1, parse_handover_command(&pdu).expect("parse"))
                .await;

            let after = task.as_security.as_ref().expect("still keyed").clone();
            assert_eq!(
                after.kgnb, before.kgnb,
                "no masterKeyUpdate means no re-key (TS 38.331 §5.3.5.5.2)"
            );
            assert_eq!(after.k_rrc_int, before.k_rrc_int);
        });
    }

    /// The K_AMF the NH-chain tests root the chain on (#325).
    const TEST_KAMF: [u8; 32] = [0x24; 32];

    /// A handover command to PCI 407 with `masterKeyUpdate` NCC `ncc`.
    fn keyed_handover_command(ncc: u8) -> HandoverCommand {
        handover_command_with_key(false, ncc, None)
    }

    fn handover_command_with_key(
        key_set_change_indicator: bool,
        ncc: u8,
        nas_container: Option<Vec<u8>>,
    ) -> HandoverCommand {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            encode_handover_command, HandoverCommandParams, MasterKeyUpdateParams,
        };
        let pdu = encode_handover_command(&HandoverCommandParams {
            rrc_transaction_id: 0,
            target_phys_cell_id: 407,
            new_ue_identity: 1,
            t304_ms: 1000,
            full_config: true,
            master_key_update: Some(MasterKeyUpdateParams {
                key_set_change_indicator,
                next_hop_chaining_count: ncc,
                nas_container,
            }),
        })
        .expect("encode");
        parse_handover_command(&pdu).expect("parse")
    }

    /// #325, TS 33.501 §6.9.2.3.3 / Annex A.10: a handover that signals a NEW
    /// NCC keys vertically. The UE advances its NH chain from the KgNB of the AS
    /// SecurityModeCommand (NH(1) = KDF(K_AMF, KgNB), then NH(n+1) = KDF(K_AMF,
    /// NH(n))) to the signalled NCC and derives KgNB* from that NH, which is the
    /// key an N2 target holds from the AMF's {NH, NCC}. Two handovers, NCC 1 then
    /// NCC 3, so the chain is shown to continue from where it stopped.
    #[test]
    fn a_new_ncc_keys_the_handover_vertically_from_the_nh_chain() {
        use nextgsim_crypto::kdf::{derive_kgnb_star, derive_nh};
        let config = test_config();
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(config.clone(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.set_kamf(TEST_KAMF);
            task.nh_chain = Some(NhChain {
                kamf: Some(TEST_KAMF),
                nh: [0x5A; 32],
                ncc: 0,
            });

            task.handle_handover_command(1, keyed_handover_command(1))
                .await;
            let nh1 = derive_nh(&TEST_KAMF, &[0x5A; 32]);
            assert_eq!(
                task.as_security.as_ref().expect("keyed").kgnb,
                derive_kgnb_star(&nh1, 407, config.dl_arfcn),
                "KgNB* from NH(1)"
            );
            assert_eq!(task.as_ncc, 1);

            task.handle_handover_command(1, keyed_handover_command(3))
                .await;
            let nh3 = derive_nh(&TEST_KAMF, &derive_nh(&TEST_KAMF, &nh1));
            assert_eq!(
                task.as_security.as_ref().expect("keyed").kgnb,
                derive_kgnb_star(&nh3, 407, config.dl_arfcn),
                "KgNB* from NH(3), chained on from NH(1)"
            );
            assert_eq!(task.as_ncc, 3);

            // NCC 0 again: five more steps (4, 5, 6, 7, 0) from NH(3), not the KgNB
            // the chain started from
            task.handle_handover_command(1, keyed_handover_command(0))
                .await;
            let mut nh8 = nh3;
            for _ in 0..5 {
                nh8 = derive_nh(&TEST_KAMF, &nh8);
            }
            assert_eq!(
                task.as_security.as_ref().expect("keyed").kgnb,
                derive_kgnb_star(&nh8, 407, config.dl_arfcn),
                "the chain continues past NCC 7"
            );
        });
    }

    /// #325: NCC counts modulo 8 (it is 3 bits, TS 38.331 NextHopChainingCount):
    /// from NCC 6 a handover to NCC 1 takes three NH steps (7, 0, 1).
    #[test]
    fn the_nh_chain_wraps_its_ncc_modulo_8() {
        use nextgsim_crypto::kdf::{derive_kgnb_star, derive_nh};
        let config = test_config();
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(config.clone(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            let nh6 = [0x66; 32];
            task.nh_chain = Some(NhChain {
                kamf: Some(TEST_KAMF),
                nh: nh6,
                ncc: 6,
            });
            task.as_ncc = 6;
            task.handle_handover_command(1, keyed_handover_command(1))
                .await;
            let nh1 = derive_nh(
                &TEST_KAMF,
                &derive_nh(&TEST_KAMF, &derive_nh(&TEST_KAMF, &nh6)),
            );
            assert_eq!(
                task.as_security.as_ref().expect("keyed").kgnb,
                derive_kgnb_star(&nh1, 407, config.dl_arfcn)
            );
            assert_eq!(task.as_ncc, 1);
        });
    }

    /// #325: a new NCC with no K_AMF cannot be keyed; the UE keeps its keys and
    /// says so rather than deriving horizontally into a key the target does not
    /// hold.
    #[test]
    fn a_new_ncc_without_k_amf_keeps_the_keys() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            give_srb2_and_a_drb(&mut task);
            task.nh_chain = Some(NhChain {
                kamf: None,
                nh: [0x5A; 32],
                ncc: 0,
            });
            let before = task.as_security.as_ref().expect("keyed").kgnb;
            task.handle_handover_command(1, keyed_handover_command(1))
                .await;
            assert_eq!(task.as_security.as_ref().expect("keyed").kgnb, before);
            assert_eq!(task.as_ncc, 0);
            assert_eq!(
                task.reestablishment_proc.trigger(),
                Some(ReestablishmentTrigger::ReconfigurationFailure)
            );
        });
    }

    /// #941, TS 33.501 §6.9.4.4: with keySetChangeIndicator true the UE keys from the
    /// KgNB of the latest NAS security mode procedure, and a new NH chain with the new
    /// K_AMF starts there. Before that command the chain stays on the old K_AMF.
    #[test]
    fn a_key_set_change_keys_from_the_new_k_amf_941() {
        use nextgsim_crypto::kdf::{derive_kgnb_star, derive_nh};
        const NEW_KAMF: [u8; 32] = [0x77; 32];
        const NEW_KGNB: [u8; 32] = [0x78; 32];
        let config = test_config();
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(config.clone(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            let nh1 = [0x66; 32];
            task.nh_chain = Some(NhChain {
                kamf: Some(TEST_KAMF),
                nh: nh1,
                ncc: 1,
            });
            task.as_ncc = 1;
            task.set_kamf(NEW_KAMF);
            task.set_security_mode_kgnb(Some(NEW_KGNB));
            for (key_set_change, ncc, base) in [
                (false, 2, derive_nh(&TEST_KAMF, &nh1)),
                (true, 0, NEW_KGNB),
                (false, 1, derive_nh(&NEW_KAMF, &NEW_KGNB)),
                // Again, with the NCC of an NH that follows the KgNB
                (true, 1, derive_nh(&NEW_KAMF, &NEW_KGNB)),
            ] {
                task.handle_handover_command(
                    1,
                    handover_command_with_key(key_set_change, ncc, None),
                )
                .await;
                let keys = task.as_security.as_ref().expect("keyed");
                assert_eq!(
                    keys.kgnb,
                    derive_kgnb_star(&base, 407, config.dl_arfcn),
                    "{key_set_change} {ncc}"
                );
                assert_eq!(task.as_ncc, ncc);
            }
        });
    }

    /// #941, TS 38.331 §5.3.5.8.2: a key update that the UE cannot apply leaves its
    /// configuration as it was, and the UE re-establishes the connection.
    #[test]
    fn a_key_update_that_the_ue_cannot_apply_is_a_reconfiguration_failure_941() {
        // The answer of the NAS to a container: invalid, or without a K_gNB.
        let no_kgnb = HandoverKeys {
            kamf: [0x24; 32],
            security_mode_kgnb: None,
        };
        for (container, kgnb, answer) in [
            (None, None, None),
            (Some(vec![0x7E; 7]), Some([0x78; 32]), None),
            (Some(vec![0x7E; 7]), Some([0x78; 32]), Some(no_kgnb)),
        ] {
            let command = handover_command_with_key(true, 0, container.clone());
            let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(test_config(), 32);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                camped_connected_and_keyed(&mut task, &mut rls_rx).await;
                give_srb2_and_a_drb(&mut task);
                while rls_rx.try_recv().is_ok() {}
                task.set_security_mode_kgnb(kgnb);
                let before = task.as_security.as_ref().expect("keyed").kgnb;
                task.handle_handover_command(1, command).await;
                if container.is_some() {
                    let has_keys = answer.is_some();
                    task.handover_container_checked(1, answer).await;
                    // It keeps a context that it did not take for an invalid container.
                    let told = nas_of_handover_1041(&mut nas_rx);
                    let ended = has_keys.then_some(Err(false));
                    assert_eq!(
                        told,
                        [Some(Ok(1)), ended]
                            .into_iter()
                            .flatten()
                            .collect::<Vec<_>>()
                    );
                    assert_eq!(task.security_mode_kgnb, kgnb);
                }
                assert_eq!(task.as_security.as_ref().expect("keyed").kgnb, before);
                assert!(!task.handover_manager.is_in_progress());
                assert_eq!(
                    task.reestablishment_proc.trigger(),
                    Some(ReestablishmentTrigger::ReconfigurationFailure)
                );
                // No RRCReconfigurationComplete
                while let Ok(msg) = rls_rx.try_recv() {
                    assert!(!matches!(
                        msg,
                        TaskMessage::Message(RlsMessage::RrcPduDelivery { .. })
                    ));
                }
            });
        }
    }

    /// What the NAS got of a handover: the number of a container, or whether it is complete.
    fn nas_of_handover_1041(
        nas_rx: &mut mpsc::Receiver<TaskMessage<NasMessage>>,
    ) -> Vec<Result<u32, bool>> {
        let mut told = Vec::new();
        while let Ok(message) = nas_rx.try_recv() {
            match message {
                TaskMessage::Message(NasMessage::HandoverContainer { attempt, contents }) => {
                    assert_eq!(contents, [0x7E; 7]);
                    told.push(Ok(attempt));
                }
                TaskMessage::Message(NasMessage::HandoverEnded { is_complete }) => {
                    told.push(Err(is_complete));
                }
                _ => {}
            }
        }
        told
    }

    /// #1041, TS 33.501 §6.9.2.3.4: a handover with a NAS container waits for the NAS, and
    /// goes on with the K_AMF that it gives. Whatever ends it before the target cell brings
    /// the keys of the source back, here and in the NAS.
    #[test]
    fn a_handover_with_a_nas_container_waits_for_the_nas_1041() {
        use nextgsim_crypto::kdf::{derive_kgnb_star, derive_nh};
        const OLD: ([u8; 32], [u8; 32]) = ([0x24; 32], [0x25; 32]);
        const NEW: ([u8; 32], [u8; 32]) = ([0x77; 32], [0x78; 32]);
        #[derive(Debug, Clone, Copy, PartialEq)]
        enum Then {
            Completes,
            T304Expires,
            /// With this `nextHopChainingCount`
            OtherCommand(u8),
            OtherCommandBeforeTheAnswer,
            Released,
        }
        for then in [
            Then::Completes,
            Then::T304Expires,
            Then::OtherCommand(0),
            Then::OtherCommand(1),
            Then::OtherCommandBeforeTheAnswer,
            Then::Released,
        ] {
            let config = test_config();
            let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(config.clone(), 64);
            let mut task = RrcTask::new(task_base);
            let star = |key: &[u8; 32]| derive_kgnb_star(key, 407, config.dl_arfcn);
            run_async(async {
                camped_connected_and_keyed(&mut task, &mut rls_rx).await;
                give_srb2_and_a_drb(&mut task);
                task.set_kamf(OLD.0);
                task.set_security_mode_kgnb(Some(OLD.1));
                let source = NhChain {
                    kamf: Some(OLD.0),
                    nh: [0x5A; 32],
                    ncc: 0,
                };
                task.nh_chain = Some(source);
                nas_of_handover_1041(&mut nas_rx);
                let with_container = || handover_command_with_key(true, 0, Some(vec![0x7E; 7]));
                let answer = || {
                    Some(HandoverKeys {
                        kamf: NEW.0,
                        security_mode_kgnb: Some(NEW.1),
                    })
                };
                let kgnb = |task: &RrcTask| task.as_security.as_ref().expect("keyed").kgnb;

                task.handle_handover_command(1, with_container()).await;
                assert!(
                    !task.handover_manager.is_in_progress(),
                    "{then:?}: it waits"
                );
                assert_eq!(kgnb(&task), [0x5A; 32]);
                assert_eq!(nas_of_handover_1041(&mut nas_rx), [Ok(1)]);
                task.handover_container_checked(7, None).await;
                assert_eq!(task.reestablishment_proc.trigger(), None, "not its answer");
                if then == Then::OtherCommandBeforeTheAnswer {
                    task.handle_handover_command(1, with_container()).await;
                    assert_eq!(nas_of_handover_1041(&mut nas_rx), [Err(false), Ok(2)]);
                    task.handover_container_checked(1, answer()).await;
                    assert!(!task.handover_manager.is_in_progress());
                    task.handover_container_checked(2, answer()).await;
                } else {
                    task.handover_container_checked(1, answer()).await;
                }
                assert!(task.handover_manager.is_in_progress());
                assert_eq!(kgnb(&task), star(&NEW.1));
                assert_eq!(task.nh_chain.unwrap().kamf, Some(NEW.0));
                assert!(nas_of_handover_1041(&mut nas_rx).is_empty());

                let (keys, kgnb_then, told) = match then {
                    Then::Completes | Then::OtherCommandBeforeTheAnswer => {
                        task.handle_signal_changed(407, -70).await;
                        task.attempt_target_synchronization().await;
                        assert!(!task.handover_manager.is_in_progress());
                        (NEW, Some(star(&NEW.1)), true)
                    }
                    Then::T304Expires => {
                        task.handover_manager.expire_t304_for_test();
                        task.check_guard_timers().await;
                        (OLD, Some([0x5A; 32]), false)
                    }
                    Then::OtherCommand(ncc) => {
                        let command = handover_command_with_key(false, ncc, None);
                        task.handle_handover_command(1, command).await;
                        let key = match ncc {
                            0 => [0x5A; 32],
                            _ => derive_nh(&OLD.0, &[0x5A; 32]),
                        };
                        (OLD, Some(star(&key)), false)
                    }
                    Then::Released => {
                        task.discard_connection_context().await;
                        (OLD, None, false)
                    }
                };
                assert_eq!(
                    task.as_security.as_ref().map(|s| s.kgnb),
                    kgnb_then,
                    "{then:?}"
                );
                assert_eq!(
                    (task.kamf, task.security_mode_kgnb),
                    (Some(keys.0), Some(keys.1)),
                    "{then:?}"
                );
                assert_eq!(nas_of_handover_1041(&mut nas_rx), [Err(told)], "{then:?}");
            });
        }
    }

    /// #325: a handover that re-keys re-installs the user-plane keys of the DRBs
    /// the UE keeps, from the new K_UPenc / K_UPint.
    #[cfg(feature = "up-security")]
    #[test]
    fn a_handover_re_key_re_installs_the_drb_keys() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.keyed_drbs = vec![(1, 1, true), (2, 2, false)];
            while rls_rx.try_recv().is_ok() {}
            task.handle_handover_command(1, keyed_handover_command(0))
                .await;
            let after = task.as_security.clone().expect("keyed");
            let mut rekeyed = Vec::new();
            while let Ok(msg) = rls_rx.try_recv() {
                if let TaskMessage::Message(RlsMessage::InstallDrbSecurity {
                    psi,
                    drb_id,
                    security,
                }) = msg
                {
                    let security = security.expect("a binding");
                    let expected = nextgsim_pdcp::UpSecurity::new(
                        after.k_up_enc,
                        after.k_up_int,
                        after.ciphering_algorithm.id(),
                        (drb_id == 1).then(|| after.integrity_algorithm.id()),
                    )
                    .expect("legal");
                    let (hdr, data) = ([0x80, 0x00], b"payload");
                    assert_eq!(
                        security.security.protect(0, 0, 0, &hdr, data),
                        expected.protect(0, 0, 0, &hdr, data),
                        "DRB {drb_id} runs on the new K_UP keys"
                    );
                    rekeyed.push((psi, drb_id));
                }
            }
            assert_eq!(rekeyed, vec![(1, 1), (2, 2)]);
        });
    }

    /// #399, TS 38.331 §5.3.5.8.3 NOTE 1: the source configuration a T304
    /// expiry reverts to includes each radio bearer's. The DRBs the handover
    /// re-keyed to the target's K_UP keys are re-installed with the source's.
    #[cfg(feature = "up-security")]
    #[test]
    fn a_t304_expiry_gives_the_drbs_the_source_keys_back() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            let source = task.as_security.clone().expect("keyed");
            task.keyed_drbs = vec![(1, 1, true), (2, 2, false)];
            task.handle_handover_command(1, keyed_handover_command(0))
                .await;
            assert_ne!(task.as_security.as_ref().unwrap().k_up_enc, source.k_up_enc);
            while rls_rx.try_recv().is_ok() {}
            task.handover_manager.expire_t304_for_test();
            task.check_guard_timers().await;
            let mut reverted = Vec::new();
            while let Ok(msg) = rls_rx.try_recv() {
                if let TaskMessage::Message(RlsMessage::InstallDrbSecurity {
                    psi,
                    drb_id,
                    security,
                }) = msg
                {
                    let security = security.expect("a binding");
                    let expected = nextgsim_pdcp::UpSecurity::new(
                        source.k_up_enc,
                        source.k_up_int,
                        source.ciphering_algorithm.id(),
                        (drb_id == 1).then(|| source.integrity_algorithm.id()),
                    )
                    .expect("legal");
                    let (hdr, data) = ([0x80, 0x00], b"payload");
                    assert_eq!(
                        security.security.protect(0, 0, 0, &hdr, data),
                        expected.protect(0, 0, 0, &hdr, data),
                        "DRB {drb_id} is back on the source K_UP keys"
                    );
                    reverted.push((psi, drb_id));
                }
            }
            assert_eq!(reverted, vec![(1, 1), (2, 2)]);
        });
    }

    /// A UE with **no** AS security context refuses to re-key rather than deriving from
    /// zeros — a `KgNB*` built on an invented key would fail every MAC on the target.
    #[test]
    fn a_handover_on_an_unkeyed_ue_does_not_invent_a_key() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 32);
        let task = RrcTask::new(task_base);
        assert!(task.as_security.is_none(), "precondition: unkeyed");
        let key = task.handover_key(
            crate::rrc::handover::KeyUpdate {
                key_set_change: false,
                next_hop_chaining_count: 0,
            },
            407,
        );
        assert!(matches!(key, Ok(None)));
        assert!(
            task.as_security.is_none(),
            "an unkeyed UE must stay unkeyed rather than gain a context derived from zeros"
        );
    }

    // ========================================================================
    // RRC_INACTIVE: suspend, resume and RNAU (issue #38)
    // ========================================================================

    /// An `RRCRelease` carrying a `suspendConfig` with the given parameters.
    fn suspending_release(t380_minutes: Option<u16>, rna_cells: Vec<u64>) -> OctetString {
        use nextgsim_rrc::procedures::rrc_release::{encode_rrc_release, RrcReleaseParams};
        use nextgsim_rrc::procedures::suspend_config::{
            encode_suspend_config, RanNotificationArea, SuspendConfigParams,
        };
        let suspend_config = encode_suspend_config(&SuspendConfigParams {
            full_i_rnti: 0x12_3456_789A,
            ran_paging_cycle_rf: 64,
            ran_notification_area: Some(RanNotificationArea::CellList(rna_cells)),
            t380_minutes,
            next_hop_chaining_count: 0,
        })
        .expect("encode the suspendConfig");
        OctetString::from_slice(
            &encode_rrc_release(&RrcReleaseParams {
                rrc_transaction_id: 0,
                cell_reselection_priorities: None,
                redirected_carrier_info: None,
                suspend_config: Some(suspend_config),
                deprioritisation_req: None,
                wait_time: None,
            })
            .expect("encode the release"),
        )
    }

    /// A plain `RRCRelease` with no `suspendConfig`.
    fn plain_release() -> OctetString {
        use nextgsim_rrc::procedures::rrc_release::{encode_rrc_release, RrcReleaseParams};
        OctetString::from_slice(
            &encode_rrc_release(&RrcReleaseParams {
                rrc_transaction_id: 0,
                cell_reselection_priorities: None,
                redirected_carrier_info: None,
                suspend_config: None,
                deprioritisation_req: None,
                wait_time: None,
            })
            .expect("encode the release"),
        )
    }

    /// #874, TS 38.331 §5.3.8.3: a release with a `waitTime` starts T302. The NAS
    /// hears of the release first and then of the barring, and the next setup waits
    /// until T302 expires. A release without one bars nothing.
    #[test]
    fn a_release_with_a_wait_time_bars_the_next_setup_874() {
        use nextgsim_rrc::procedures::rrc_release::{encode_rrc_release, RrcReleaseParams};
        let release = |wait_time| {
            let params = RrcReleaseParams {
                rrc_transaction_id: 0,
                cell_reselection_priorities: None,
                redirected_carrier_info: None,
                suspend_config: None,
                deprioritisation_req: None,
                wait_time,
            };
            OctetString::from_slice(&encode_rrc_release(&params).expect("encode"))
        };
        for (wait_time, told) in [(Some(10), &["other", "barred"][..]), (None, &["other"][..])] {
            let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(test_config(), 32);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                camp_and_request(&mut task, &mut rls_rx).await;
                task.handle_downlink_rrc(
                    1,
                    RrcChannel::DlCcch,
                    OctetString::from_slice(&GOLDEN_RRC_SETUP_SRB1_TID0),
                )
                .await;
                assert_eq!(task.state_machine.state(), RrcState::Connected);
                while nas_rx.try_recv().is_ok() {}
                while rls_rx.try_recv().is_ok() {}

                task.handle_downlink_rrc(1, RrcChannel::DlDcch, release(wait_time))
                    .await;
                assert_eq!(task.state_machine.state(), RrcState::Idle);
                assert_eq!(barring_reports_738(&mut nas_rx), told);
                assert_eq!(task.access_barred_by_t302(), wait_time.is_some());

                let sr = OctetString::from_slice(&[0x7E, 0x00, 0x4C, 0x01]);
                task.deliver_uplink_nas(2, sr, Some(AccessCategory::MO_DATA))
                    .await;
                let sent = next_uplink_rrc_opt(&mut rls_rx).is_some();
                assert_eq!(sent, wait_time.is_none());
            });
        }
    }

    /// The RRCSetupRequest and the RRCSetupComplete of a UE that has `identity`.
    fn setup_with_identity(
        identity: Option<RegisteredIdentity>,
    ) -> (
        UeIdentity,
        nextgsim_rrc::procedures::rrc_setup::RrcSetupCompleteData,
    ) {
        use nextgsim_rrc::procedures::rrc_setup::decode_rrc_setup_request;
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        task.registered_identity = identity;
        run_async(async {
            task.handle_signal_changed(1, -60).await;
            task.perform_cycle().await;
            let nas = OctetString::from_slice(&[0x7E, 0x00, 0x4C, 0x01]);
            task.handle_uplink_nas_delivery(1, nas).await;
            let (_, request) = next_uplink_rrc(&mut rls_rx);
            task.handle_downlink_rrc(
                1,
                RrcChannel::DlCcch,
                OctetString::from_slice(&GOLDEN_RRC_SETUP_SRB1_TID0),
            )
            .await;
            let (_, complete) = next_uplink_rrc(&mut rls_rx);
            (
                decode_rrc_setup_request(request.data())
                    .expect("request")
                    .ue_identity,
                decode_rrc_setup_complete(complete.data()).expect("complete"),
            )
        })
    }

    /// #1103, TS 38.331 §5.3.3.4: the RRCSetupComplete has the S-NSSAIs that the NAS gave with
    /// its message, not those of the configuration file, and no list without one.
    #[test]
    fn the_setup_complete_has_the_nssai_of_the_nas_1103() {
        let mut config = test_config();
        config.configured_nssai.slices = vec![SNssai::new(5)];
        for nssai in [vec![], vec![SNssai::new(1), SNssai::with_sd(2, [0, 1, 2])]] {
            let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(config.clone(), 32);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                task.handle_signal_changed(1, -60).await;
                task.perform_cycle().await;
                let nas = OctetString::from_slice(&[0x7E, 0x00, 0x41, 0x01]);
                task.deliver_uplink_nas_of(1, nas, None, nssai.clone())
                    .await;
                next_uplink_rrc(&mut rls_rx);
                let setup = OctetString::from_slice(&GOLDEN_RRC_SETUP_SRB1_TID0);
                task.handle_downlink_rrc(1, RrcChannel::DlCcch, setup).await;
                let (_, complete) = next_uplink_rrc(&mut rls_rx);
                let complete = decode_rrc_setup_complete(complete.data()).expect("complete");
                let sent = complete.s_nssai_list.map(|list| {
                    let slices = list.iter().map(|s| (s.sst, s.sd));
                    slices.collect::<Vec<_>>()
                });
                let wanted = (!nssai.is_empty()).then(|| vec![(1, None), (2, Some(0x0102))]);
                assert_eq!(sent, wanted);
            });
        }
    }

    /// #871, TS 38.331 §5.3.3.3, §5.3.3.4: the 5G-S-TMSI goes in two parts, the
    /// GUAMI goes as the registered AMF, with its PLMN when that is not the selected
    /// one.
    #[test]
    fn a_setup_names_the_amf_of_the_ue_871() {
        let s_tmsi = [0xFF, 0x42, 0xC0, 0xA8, 0x00, 0x01];
        let (request, complete) = setup_with_identity(Some(RegisteredIdentity::STmsi(s_tmsi)));
        assert_eq!(request, UeIdentity::Ng5gSTmsiPart1(0x42_C0A8_0001));
        assert_eq!(
            complete.ng_5g_s_tmsi_value,
            Some(Ng5gSTmsiValue::Part2(0xFF42 >> 7))
        );
        assert_eq!(complete.registered_amf, None);

        let hplmn = test_config().hplmn.to_nas_octets();
        for (plmn, sent) in [
            (hplmn, None),
            (
                [0x13, 0x40, 0x62],
                Some(RegisteredAmfPlmn {
                    mcc: Some([3, 1, 0]),
                    mnc: vec![2, 6, 4],
                }),
            ),
        ] {
            let (request, complete) = setup_with_identity(Some(RegisteredIdentity::Guami {
                plmn,
                amf_region_id: 2,
                amf_set_id: 0x3FD,
                amf_pointer: 5,
            }));
            assert!(matches!(request, UeIdentity::RandomValue(_)));
            assert_eq!(complete.ng_5g_s_tmsi_value, None);
            assert_eq!(
                complete.registered_amf,
                Some(RegisteredAmfParams {
                    plmn: sent,
                    amf_region_id: 2,
                    amf_set_id: 0x3FD,
                    amf_pointer: 5,
                })
            );
            assert_eq!(complete.guami_type, Some(GuamiType::Native));
        }

        let (request, complete) = setup_with_identity(None);
        assert!(matches!(request, UeIdentity::RandomValue(_)));
        assert_eq!(complete.ng_5g_s_tmsi_value, None);
        assert_eq!(complete.registered_amf, None);
    }

    /// The identity is not written to a log.
    #[test]
    fn a_registered_identity_is_not_in_its_debug_output_871() {
        let identity = RegisteredIdentity::STmsi([0xFF, 0x42, 0xC0, 0xA8, 0x00, 0x01]);
        assert_eq!(format!("{identity:?}"), "5G-S-TMSI");
    }

    /// Camp, connect and install AS security, so the UE can be suspended.
    async fn camped_connected_and_keyed(
        task: &mut RrcTask,
        rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
    ) {
        camp_and_request(task, rls_rx).await;
        // The real RRCSetup path, so the UE is CONNECTED for the reason production is.
        task.handle_downlink_rrc(
            1,
            RrcChannel::DlCcch,
            OctetString::from_slice(&GOLDEN_RRC_SETUP_SRB1_TID0),
        )
        .await;
        assert_eq!(
            task.state_machine.state(),
            RrcState::Connected,
            "precondition: the UE is CONNECTED"
        );
        task.set_as_security_context(AsSecurityContext::derive_from_kgnb(
            &[0x5A; 32],
            CipheringAlgorithm::Nea2,
            IntegrityAlgorithm::Nia2,
            AS_SECURITY_C_RNTI,
        ));
    }

    /// SRB2 and DRB 1 of PDU session 5, without which a UE does not re-establish (#937).
    fn give_srb2_and_a_drb(task: &mut RrcTask) {
        let rbc: RadioBearerConfig =
            decode_rrc(&drb_setup_937().radio_bearer_config.expect("bearers")).expect("decode");
        let _ = task.drb_sessions.apply(&rbc, false);
        task.srb2 = Some(Srb2::ESTABLISHED);
    }

    /// The set-up of DRB 1 for PDU session 5.
    fn drb_setup_937() -> nextgsim_rrc::procedures::rrc_reconfiguration::RrcReconfigurationParams {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            build_drb_reconfiguration_params, DrbIntegrityProtection, DrbRlcMode,
        };
        build_drb_reconfiguration_params(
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
        .expect("build")
    }

    /// `pdu` as the gNB protects it for `task` on the SRB with `bearer`, at `count`.
    fn from_the_gnb_937(task: &RrcTask, count: u32, bearer: u8, pdu: &[u8]) -> OctetString {
        let keys = task.as_security().expect("keyed");
        let pdu = keys.protect_srb(count, bearer, DIRECTION_DOWNLINK, pdu);
        OctetString::from_slice(&pdu.expect("protect"))
    }

    /// The NAS message of the next uplink PDU, which is on `channel` at `count`.
    fn uplink_nas_937(
        task: &RrcTask,
        rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
        channel: RrcChannel,
        count: u32,
    ) -> Vec<u8> {
        use nextgsim_rrc::procedures::information_transfer::decode_ul_information_transfer;
        let (sent_on, pdu) = next_uplink_rrc(rls_rx);
        assert_eq!(sent_on, channel);
        let bearer = if channel == RrcChannel::UlDcchSrb2 {
            SRB2_BEARER
        } else {
            SRB1_BEARER
        };
        let keys = task.as_security().expect("keyed");
        let received = keys.receive_srb(count, bearer, DIRECTION_UPLINK, pdu.data());
        let (at, plain) = received.expect("the gNB verifies it");
        assert_eq!(at, count);
        let transfer = decode_ul_information_transfer(&plain).expect("ULInformationTransfer");
        transfer.dedicated_nas_message.expect("a NAS message")
    }

    /// #937, TS 38.331 §5.3.1.1, §4.2.2: SRB2 comes with the first DRB. NAS messages are
    /// on SRB1 before and on SRB2 after, at COUNTs of its own, both ways. Another message
    /// on SRB2 is discarded.
    #[test]
    fn nas_messages_go_on_srb2_once_it_is_set_up_937() {
        use nextgsim_rrc::procedures::information_transfer::{
            encode_dl_information_transfer, DlInformationTransferParams,
        };
        use nextgsim_rrc::procedures::rrc_reconfiguration::encode_rrc_reconfiguration;
        use nextgsim_rrc::procedures::srb2::add_srb2;
        let setup = encode_rrc_reconfiguration(&drb_setup_937()).expect("encode");
        let setup = add_srb2(&setup).expect("decodes").expect("a new DRB");
        let accept = vec![0x7E, 0x02, 0x44];
        let transfer = encode_dl_information_transfer(&DlInformationTransferParams {
            rrc_transaction_id: 0,
            dedicated_nas_message: Some(accept.clone()),
        })
        .expect("encode");
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(as_security_on_config(), 64);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.reestablish_srb1_pdcp();
            while rls_rx.try_recv().is_ok() {}
            let early = from_the_gnb_937(&task, 0, SRB2_BEARER, &transfer);
            task.handle_downlink_rrc(1, RrcChannel::DlDcchSrb2, early)
                .await;
            task.handle_uplink_nas_delivery(2, OctetString::from_slice(&[0x7E, 0, 1]))
                .await;
            let nas = uplink_nas_937(&task, &mut rls_rx, RrcChannel::UlDcch, 0);
            assert_eq!(nas, [0x7E, 0, 1]);

            let pdu = from_the_gnb_937(&task, 0, SRB1_BEARER, &setup);
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, pdu).await;
            assert_eq!(task.srb2, Some(Srb2::ESTABLISHED));
            let (channel, _complete) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlDcch);
            for count in 0..2u8 {
                task.handle_uplink_nas_delivery(3, OctetString::from_slice(&[0x7E, 0, count]))
                    .await;
                let nas = uplink_nas_937(&task, &mut rls_rx, RrcChannel::UlDcchSrb2, count.into());
                assert_eq!(nas, [0x7E, 0, count]);
            }

            while nas_rx.try_recv().is_ok() {}
            let pdu = from_the_gnb_937(&task, 0, SRB2_BEARER, &transfer);
            task.handle_downlink_rrc(1, RrcChannel::DlDcchSrb2, pdu)
                .await;
            let release = from_the_gnb_937(&task, 1, SRB2_BEARER, plain_release().data());
            task.handle_downlink_rrc(1, RrcChannel::DlDcchSrb2, release)
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Connected);
            let mut got = Vec::new();
            while let Ok(msg) = nas_rx.try_recv() {
                if let TaskMessage::Message(NasMessage::NasDelivery { pdu }) = msg {
                    got.push(pdu.data().to_vec());
                }
            }
            assert_eq!(got, [accept], "once: there was no SRB2 for the first one");
        });
    }

    /// #937, TS 38.331 §5.3.7.1: with AS security but without SRB2 and a DRB the UE goes
    /// to RRC_IDLE instead of re-establishing.
    #[test]
    fn a_ue_without_srb2_and_a_drb_does_not_reestablish_937() {
        for (srb2, drb) in [(false, false), (true, false), (false, true)] {
            let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(test_config(), 64);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                camped_connected_and_keyed(&mut task, &mut rls_rx).await;
                give_srb2_and_a_drb(&mut task);
                if !srb2 {
                    task.srb2 = None;
                }
                if !drb {
                    task.drb_sessions.clear();
                }
                task.handle_radio_link_failure(RlfCause::RadioLinkQualityLost)
                    .await;
                assert!(!task.reestablishment_proc.is_in_progress(), "{srb2} {drb}");
                assert_eq!(task.state_machine.state(), RrcState::Idle);
                let told = std::iter::from_fn(|| nas_rx.try_recv().ok())
                    .any(|m| matches!(m, TaskMessage::Message(NasMessage::RadioLinkFailure)));
                assert!(told, "the NAS is told");
            });
        }
    }

    /// #937, TS 38.331 §5.3.7.4, §5.3.5.6.3: a NAS message waits while SRB2 is suspended.
    /// The first RRCReconfiguration after the re-establishment resumes SRB2 at COUNT 0, and
    /// the message goes behind the Complete.
    #[test]
    fn a_nas_message_waits_until_srb2_is_resumed_937() {
        use nextgsim_rrc::procedures::information_transfer::{
            encode_dl_information_transfer, DlInformationTransferParams,
        };
        use nextgsim_rrc::procedures::srb2::encode_bearers_after_reestablishment;
        let transfer = encode_dl_information_transfer(&DlInformationTransferParams {
            rrc_transaction_id: 0,
            dedicated_nas_message: Some(vec![0x7E, 0, 8]),
        })
        .expect("encode");
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(as_security_on_config(), 64);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            give_srb2_and_a_drb(&mut task);
            task.srb2.as_mut().expect("SRB2").pdcp.tx_count = 5;
            task.suspend_srb1_for_reestablishment();
            // Nothing protects SRB1 now, so nothing may come in on SRB2
            while nas_rx.try_recv().is_ok() {}
            let plain = OctetString::from_slice(&transfer);
            task.handle_downlink_rrc(1, RrcChannel::DlDcchSrb2, plain)
                .await;
            assert!(nas_rx.try_recv().is_err(), "SRB2 is suspended");
            // SRB1 is back with the RRCReestablishment, SRB2 is not
            task.srb1_suspended_for_reestablishment = false;
            task.reestablish_srb1_pdcp();
            let srb2 = task.srb2.expect("SRB2");
            assert!(srb2.suspended);
            assert_eq!(srb2.pdcp, Srb1Pdcp::RE_ESTABLISHED, "with the new key");
            while rls_rx.try_recv().is_ok() {}
            task.handle_uplink_nas_delivery(2, OctetString::from_slice(&[0x7E, 0, 9]))
                .await;
            assert!(next_uplink_rrc_opt(&mut rls_rx).is_none(), "it waits");

            let pdu = encode_bearers_after_reestablishment(2, &[1]).expect("encode");
            let pdu = from_the_gnb_937(&task, 0, SRB1_BEARER, &pdu);
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, pdu).await;
            let (channel, _complete) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlDcch);
            let nas = uplink_nas_937(&task, &mut rls_rx, RrcChannel::UlDcchSrb2, 0);
            assert_eq!(nas, [0x7E, 0, 9]);
            assert_eq!(task.drb_sessions.sessions(), 1 << 5, "the DRB stays");
        });
    }

    /// #937: a NAS message during a handover waits too: the UE has the target's key, and
    /// the COUNTs of the source.
    #[test]
    fn a_nas_message_waits_for_the_end_of_a_handover_937() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 64);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            give_srb2_and_a_drb(&mut task);
            let used = Srb1Pdcp {
                tx_count: 5,
                rx_count: 6,
            };
            task.srb2.as_mut().expect("SRB2").pdcp = used;
            let pdu = bearer_handover_command_626(NEIGHBOUR_CELL as u16);
            task.handle_handover_command(1, parse_handover_command(&pdu).expect("parse"))
                .await;
            assert!(task.handover_manager.is_in_progress(), "not heard yet");
            while rls_rx.try_recv().is_ok() {}
            task.handle_uplink_nas_delivery(2, OctetString::from_slice(&[0x7E, 0, 7]))
                .await;
            assert!(next_uplink_rrc_opt(&mut rls_rx).is_none(), "it waits");

            task.handle_signal_changed(NEIGHBOUR_CELL, -70).await;
            task.perform_cycle().await;
            assert_eq!(task.serving_cell_id, Some(NEIGHBOUR_CELL));
            let (complete, nas) = (next_uplink_rrc(&mut rls_rx), next_uplink_rrc(&mut rls_rx));
            assert_eq!(complete.0, RrcChannel::UlDcch);
            assert_eq!(nas.0, RrcChannel::UlDcchSrb2);
            // The COUNTs restart with the new key; AS security is off, so none is used up
            assert_eq!(task.srb2, Some(Srb2::ESTABLISHED));
        });
    }

    /// #38, criterion 5: an `RRCRelease` carrying a `suspendConfig` drives the UE into
    /// RRC_INACTIVE through the **production** DL-DCCH handler, and a plain release
    /// does not.
    #[test]
    fn a_release_with_a_suspend_config_reaches_rrc_inactive() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;

            task.handle_downlink_rrc(1, RrcChannel::DlDcch, suspending_release(Some(30), vec![1]))
                .await;

            assert_eq!(
                task.state_machine.state(),
                RrcState::Inactive,
                "a release carrying a suspendConfig moves the UE to RRC_INACTIVE \
                 (TS 38.331 §5.3.8.3) -- this state used to be unreachable"
            );
            let ctx = task
                .inactive
                .as_ref()
                .expect("the suspend configuration must be stored");
            assert_eq!(ctx.full_i_rnti(), 0x12_3456_789A);
            assert_eq!(ctx.short_i_rnti(), 0x0056_789A);
            assert_eq!(ctx.t380_minutes(), Some(30));
            assert_eq!(ctx.next_hop_chaining_count(), 0);
            assert!(ctx.ran_notification_area().is_some());
        });
    }

    /// The positive control: a release with **no** `suspendConfig` still goes to
    /// RRC_IDLE. Without this, an `enter_rrc_inactive` that ran unconditionally would
    /// pass the test above.
    #[test]
    fn a_release_without_a_suspend_config_still_goes_to_rrc_idle() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, plain_release())
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Idle);
            assert!(
                task.inactive.is_none(),
                "and no I-RNTI is stored, or the UE would try to resume from IDLE"
            );
        });
    }

    /// #943: a RedCap UE sets up and resumes on the channels of a RedCap UE, and uses the
    /// same UL-DCCH as others.
    #[test]
    fn a_redcap_ue_marks_its_ccch_messages() {
        let (setup, resume) = (RrcChannel::UlCcch, RrcChannel::UlCcch1);
        let marked = (RrcChannel::UlCcchRedCap, RrcChannel::UlCcch1RedCap);
        for (redcap, expected) in [(false, (setup, resume)), (true, marked)] {
            let mut config = test_config();
            config.redcap = redcap;
            let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(config, 32);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                for (channel, on_air) in [
                    (setup, expected.0),
                    (resume, expected.1),
                    (RrcChannel::UlDcch, RrcChannel::UlDcch),
                ] {
                    task.send_uplink_rrc(channel, OctetString::from_slice(&[0, 1]))
                        .await;
                    assert_eq!(next_uplink_rrc(&mut rls_rx).0, on_air);
                }
            });
        }
    }

    /// nextgsim#1098, TS 24.501 §4.4.6: a ciphered NAS message is for a connection that
    /// exists. When that has ended, the NAS gets it back, and no connection starts with it.
    #[test]
    fn a_nas_message_for_an_ended_connection_goes_back_1098() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            // One waits in RRC while the connection ends, one comes after that.
            let waits = OctetString::from_slice(&[0x7E, 0x02, 1, 2, 3, 4, 5, 6]);
            task.held_uplink_nas.push((1, waits.clone()));
            task.handle_rrc_release().await;
            while rls_rx.try_recv().is_ok() {}
            let late = OctetString::from_slice(&[0x7E, 0x02, 1, 2, 3, 4, 6, 6]);
            task.deliver_uplink_nas(2, late.clone(), None).await;
            assert_eq!(task.state_machine.state(), RrcState::Idle);
            assert!(task.initial_nas_pdu.is_none() && !task.t300_running());
            let mut back = Vec::new();
            while let Ok(TaskMessage::Message(m)) = nas_rx.try_recv() {
                if let NasMessage::UplinkNasNotSent { pdu } = m {
                    back.push(pdu);
                }
            }
            assert_eq!(back, [waits, late]);

            // A SERVICE REQUEST, not ciphered, starts one.
            let initial = OctetString::from_slice(&[0x7E, 0x01, 1, 2, 3, 4, 7, 0x7E, 0, 0x4C]);
            task.deliver_uplink_nas(3, initial.clone(), None).await;
            assert_eq!(task.initial_nas_pdu, Some(initial));
        });
    }

    /// **#726**, TS 24.501 §5.3.1.4 b): the NAS asks for the suspended connection
    /// back for uplink user data, with no NAS message. In RRC_INACTIVE that is one
    /// `RRCResumeRequest1`, cause mo-Data, carrying no NAS; a second request while
    /// the resume is under way (T319) sends nothing more. In RRC_IDLE the
    /// suspended connection is already gone, and the NAS, which still holds it
    /// suspended, is told it was released.
    ///
    /// REVERT-VERIFIED (specs/evidence-726): with the RRC_INACTIVE arm not
    /// resuming, this fails at "expected an uplink RRC PDU"; without the RRC_IDLE
    /// notification, at "told the connection is gone"; with
    /// `ResumeProcedure::initiate` not refusing a resume under T319, at "not
    /// requested again". There is no separate T319 guard here: one that only
    /// spared the refusal's warning was removed (#736 review).
    #[test]
    fn a_resume_request_from_nas_resumes_with_mo_data_726() {
        use nextgsim_rrc::procedures::rrc_resume::{decode_rrc_resume_request1, ResumeCauseValue};
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, suspending_release(Some(30), vec![1]))
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Inactive);
            while rls_rx.try_recv().is_ok() {}
            while nas_rx.try_recv().is_ok() {}

            task.handle_resume_request_from_nas().await;
            let (channel, pdu) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlCcch1, "one RRCResumeRequest1");
            let request = decode_rrc_resume_request1(pdu.data())
                .expect("the emitted PDU must be a real UPER RRCResumeRequest1");
            assert_eq!(request.resume_cause, ResumeCauseValue::MoData);
            assert!(
                task.initial_nas_pdu.is_none(),
                "no NAS message rides the resume's RRCResumeComplete"
            );

            task.handle_resume_request_from_nas().await;
            assert!(
                rls_rx.try_recv().is_err(),
                "a resume under way is not requested again"
            );
            assert!(nas_rx.try_recv().is_err(), "the NAS is told nothing yet");
        });

        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, plain_release())
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Idle);
            while nas_rx.try_recv().is_ok() {}

            task.handle_resume_request_from_nas().await;
            assert!(
                matches!(
                    nas_rx.try_recv(),
                    Ok(TaskMessage::Message(NasMessage::RrcConnectionRelease))
                ),
                "RRC_IDLE: the NAS is told the connection is gone"
            );
            assert_eq!(task.state_machine.state(), RrcState::Idle);
        });
    }

    /// What RRC told the NAS about a failed resume and its barring (#738).
    fn barring_reports_738(
        nas_rx: &mut mpsc::Receiver<TaskMessage<NasMessage>>,
    ) -> Vec<&'static str> {
        let mut out = Vec::new();
        while let Ok(msg) = nas_rx.try_recv() {
            out.push(match msg {
                TaskMessage::Message(NasMessage::RrcResumeFailure { barred, .. }) => {
                    if barred.is_empty() {
                        "resume failed"
                    } else {
                        "resume failed, barred"
                    }
                }
                TaskMessage::Message(NasMessage::AccessBarringAlleviated { .. }) => "alleviated",
                TaskMessage::Message(NasMessage::AccessBarred { .. }) => "barred",
                TaskMessage::Message(NasMessage::RrcEstablishmentFailure) => "establishment failed",
                _ => "other",
            });
        }
        out
    }

    /// A suspended UE whose resume, asked for by the NAS for uplink user data,
    /// is under way (T319 running) (#738).
    async fn resuming_for_the_nas_738(
        task: &mut RrcTask,
        rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
        nas_rx: &mut mpsc::Receiver<TaskMessage<NasMessage>>,
    ) {
        camped_connected_and_keyed(task, rls_rx).await;
        task.handle_downlink_rrc(1, RrcChannel::DlDcch, suspending_release(Some(30), vec![1]))
            .await;
        task.handle_resume_request_from_nas().await;
        assert!(task.resume_proc.is_in_progress(), "precondition: resuming");
        while rls_rx.try_recv().is_ok() {}
        while nas_rx.try_recv().is_ok() {}
    }

    /// **#738**, TS 38.331 §5.3.15.2 and TS 24.501 §5.3.1.4 a): an RRCReject of
    /// a resume the NAS asked for stops T319 and keeps the UE in RRC_INACTIVE,
    /// with its UE Inactive AS context. T302 starts with the `waitTime`, and the
    /// NAS is told the resume failed with access barring applicable. While T302
    /// runs, a resume the NAS asks for, for user data or for a NAS message, is
    /// barred (§5.3.14.2): nothing goes on the air and the NAS is told again. At
    /// T302's expiry the NAS is told the barring is alleviated (§5.3.14.4), and
    /// the next request resumes.
    ///
    /// Before, the reject left T319 running and the resume "in progress", and
    /// the NAS was told an establishment failed, which took it to 5GMM-IDLE.
    ///
    /// REVERT-VERIFIED (specs/evidence-738): see the spec note's table.
    #[test]
    fn a_rejected_resume_stays_inactive_and_bars_until_t302_expires_738() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            resuming_for_the_nas_738(&mut task, &mut rls_rx, &mut nas_rx).await;
            let reject = nextgsim_rrc::procedures::encode_rrc_reject(Some(5)).expect("encodes");
            task.handle_downlink_rrc(1, RrcChannel::DlCcch, OctetString::from_slice(&reject))
                .await;

            assert_eq!(
                task.state_machine.state(),
                RrcState::Inactive,
                "stays inactive"
            );
            assert!(
                task.inactive.is_some(),
                "the UE Inactive AS context is kept"
            );
            assert!(!task.resume_proc.is_in_progress(), "T319 stopped");
            assert!(task.access_barred_by_t302(), "T302 runs");
            assert_eq!(barring_reports_738(&mut nas_rx), ["resume failed, barred"]);

            task.handle_resume_request_from_nas().await;
            task.handle_uplink_nas_delivery(3, OctetString::from_slice(&[0x7E, 0x00, 0x4C]))
                .await;
            assert!(rls_rx.try_recv().is_err(), "barred: nothing on the air");
            assert!(
                task.initial_nas_pdu.is_none(),
                "the barred NAS message is not kept"
            );
            assert_eq!(
                barring_reports_738(&mut nas_rx),
                ["resume failed, barred", "resume failed, barred"],
                "each barred request is reported"
            );

            task.on_t302_expiry().await;
            assert_eq!(barring_reports_738(&mut nas_rx), ["alleviated"]);
            task.on_t302_expiry().await;
            assert!(
                barring_reports_738(&mut nas_rx).is_empty(),
                "alleviated once"
            );

            task.handle_resume_request_from_nas().await;
            let (channel, _) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlCcch1, "alleviated: the resume goes");
        });
    }

    /// **#738**: the NAS is told only about a resume it asked for (TS 38.331
    /// §5.3.15.2 "if resume is triggered by upper layers"). A RAN-paging resume
    /// (mt-Access) that is rejected keeps the UE in RRC_INACTIVE and starts T302,
    /// but the NAS hears nothing, so it hears no alleviation either. A reject
    /// without `waitTime` (non-conformant, §6.2.2) starts no T302: the barring
    /// it reports is alleviated at once.
    #[test]
    fn only_a_resume_the_nas_asked_for_is_reported_738() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, suspending_release(Some(30), vec![1]))
                .await;
            task.initiate_resume(ResumeCause::MtAccess).await;
            assert!(task.resume_proc.is_in_progress(), "precondition: resuming");
            while nas_rx.try_recv().is_ok() {}
            let reject = nextgsim_rrc::procedures::encode_rrc_reject(Some(2)).expect("encodes");
            task.handle_downlink_rrc(1, RrcChannel::DlCcch, OctetString::from_slice(&reject))
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Inactive);
            assert!(task.access_barred_by_t302());
            assert!(
                barring_reports_738(&mut nas_rx).is_empty(),
                "paging resume: NAS not told"
            );
            task.on_t302_expiry().await;
            assert!(
                barring_reports_738(&mut nas_rx).is_empty(),
                "nor of an alleviation"
            );
        });

        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            resuming_for_the_nas_738(&mut task, &mut rls_rx, &mut nas_rx).await;
            let reject = nextgsim_rrc::procedures::encode_rrc_reject(None).expect("encodes");
            task.handle_downlink_rrc(1, RrcChannel::DlCcch, OctetString::from_slice(&reject))
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Inactive);
            assert!(!task.access_barred_by_t302(), "no waitTime: no T302");
            assert_eq!(
                barring_reports_738(&mut nas_rx),
                ["resume failed, barred", "alleviated"]
            );
        });
    }

    /// #38, criterion 6: an MO NAS message from a suspended UE emits a real
    /// `RRCResumeRequest1` on UL-CCCH1, with a `resumeMAC-I` derived at run time.
    ///
    /// Driven entirely through `handle_uplink_nas_delivery` — the production entry
    /// point — so `ResumeProcedure::initiate` and `compute_resume_mac_i` are reached
    /// without the test calling either.
    #[test]
    fn an_mo_nas_message_from_rrc_inactive_emits_a_real_resume_request() {
        use nextgsim_rrc::procedures::rrc_resume::{decode_rrc_resume_request1, ResumeCauseValue};
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, suspending_release(Some(30), vec![1]))
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Inactive);
            // Drain whatever the suspension put on the RLS channel.
            while rls_rx.try_recv().is_ok() {}

            task.handle_uplink_nas_delivery(2, OctetString::from_slice(&[0x7E, 0x00, 0x4D]))
                .await;

            let (channel, pdu) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(
                channel,
                RrcChannel::UlCcch1,
                "RRCResumeRequest1 rides UL-CCCH1 (TS 38.331 §6.2.1)"
            );
            let request = decode_rrc_resume_request1(pdu.data())
                .expect("the emitted PDU must be a real UPER RRCResumeRequest1");
            assert_eq!(request.resume_identity, 0x12_3456_789A);
            assert_eq!(
                request.resume_cause,
                ResumeCauseValue::MoData,
                "an MO NAS message resumes with mo-Data"
            );

            // The resumeMAC-I is the one the network will recompute. Asserted against a
            // fresh derivation rather than against a literal, because a literal would
            // pass even if BOTH sides computed something else.
            // With the keys from before the resume, not the new ones (#922)
            let security = task
                .security_before_resume
                .as_ref()
                .and_then(|before| before.as_security.as_ref())
                .expect("AS security was installed");
            let expected = nextgsim_rrc::procedures::rrc_resume::compute_resume_mac_i(
                &security.k_rrc_int,
                security.integrity_algorithm.id(),
                security.c_rnti,
                task.inactive
                    .as_ref()
                    .expect("still suspended")
                    .source_phys_cell_id(),
                task.serving_cell_identity(),
            )
            .expect("derivation");
            assert_eq!(
                request.resume_mac_i, expected,
                "the resumeMAC-I must be derived from the stored context at run time"
            );
            assert_ne!(request.resume_mac_i, 0, "and it must not be a placeholder");
        });
    }

    /// RAN paging, a record naming the stored fullI-RNTI, in RRC_INACTIVE resumes
    /// with `mt-Access` (TS 38.331 §5.3.2.3), which is what RRC_INACTIVE exists
    /// for: answering a RAN page is a resume, not a fresh setup. Before #739 a page
    /// by the 5G-S-TMSI resumed the same way; that is CN paging now (below).
    #[test]
    fn a_ran_page_in_rrc_inactive_emits_a_resume_request_with_mt_access() {
        use nextgsim_rrc::procedures::rrc_resume::{decode_rrc_resume_request1, ResumeCauseValue};
        let config = test_config();
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(config.clone(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, suspending_release(Some(30), vec![1]))
                .await;
            while rls_rx.try_recv().is_ok() {}

            // The SFN is PINNED rather than raced (issue #171). This used to choose the
            // identity as late as possible, immediately before delivering the page, because
            // it had to match the *current* frame and the setup above could outlast one —
            // a 10 ms window entered at a random offset. Pinning removes the clock from the
            // decision, so the occasion check still passes for the reason production's does
            // and no longer depends on how fast the machine is.
            task.pin_sfn(PINNED_SFN);
            let s_tmsi = s_tmsi_paged_in_the_pinned_frame(&config);
            task.set_paging_identity(Some(s_tmsi));
            let i_rnti = own_i_rnti(&task);
            task.handle_downlink_rrc(1, RrcChannel::Pcch, pcch_paging_of(&[i_rnti]))
                .await;

            let (channel, pdu) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlCcch1);
            assert_eq!(
                decode_rrc_resume_request1(pdu.data())
                    .expect("real UPER")
                    .resume_cause,
                ResumeCauseValue::MtAccess
            );
            assert!(
                try_take_paging(&mut nas_rx).is_none(),
                "RAN paging is not forwarded to the NAS"
            );
        });
    }

    /// **#739**, the issue's case. CN paging, a record naming the 5G-S-TMSI, of a
    /// UE in RRC_INACTIVE (TS 38.331 §5.3.2.3): the ue-Identity is forwarded to
    /// the NAS and the UE goes to RRC_IDLE (§5.3.11). It sends no resume
    /// request, keeps no UE Inactive AS context, and sends the NAS no release
    /// indication after the paging one, which would abort the SERVICE REQUEST
    /// that answers it.
    ///
    /// REVERT-VERIFIED (specs/evidence-739): with the resume on CN paging
    /// restored (before #739), this fails at "no RRCResumeRequest1".
    #[test]
    fn a_cn_page_in_rrc_inactive_goes_to_rrc_idle_and_tells_the_nas_739() {
        let config = test_config();
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(config.clone(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, suspending_release(Some(30), vec![1]))
                .await;
            assert_eq!(
                task.state_machine.state(),
                RrcState::Inactive,
                "precondition"
            );
            while rls_rx.try_recv().is_ok() {}
            while nas_rx.try_recv().is_ok() {}

            task.pin_sfn(PINNED_SFN);
            let s_tmsi = s_tmsi_paged_in_the_pinned_frame(&config);
            task.set_paging_identity(Some(s_tmsi));
            // A foreign I-RNTI beside it changes nothing: it is not this UE's.
            let foreign = PagedUeIdentity::FullIRnti([0xFF, 0xFF, 0xFF, 0xFF, 0xFE]);
            assert_ne!(foreign, own_i_rnti(&task), "precondition: foreign");
            task.handle_downlink_rrc(
                1,
                RrcChannel::Pcch,
                pcch_paging_of(&[foreign, PagedUeIdentity::FiveGSTmsi(s_tmsi)]),
            )
            .await;

            let to_rls = rls_messages_739(&mut rls_rx);
            assert!(!to_rls.contains(&"ul-ccch1"), "no RRCResumeRequest1");
            assert!(
                to_rls.contains(&"release-drbs"),
                "the bearers kept for the resume are released (§5.3.11)"
            );
            assert_eq!(task.state_machine.state(), RrcState::Idle, "RRC_IDLE");
            assert!(
                task.inactive.is_none(),
                "the UE Inactive AS context is discarded"
            );
            assert!(task.inactive_as_security.is_none() && task.as_security.is_none());
            let to_nas = nas_messages_739(&mut nas_rx);
            assert_eq!(
                to_nas,
                vec!["paging"],
                "the paging indication, and nothing after it"
            );
        });
    }

    /// **#739**: a CN page that arrives while a resume is in progress (T319
    /// running) still goes to RRC_IDLE: the resume, and the NAS message it was
    /// carrying, are abandoned, and T319 can no longer expire into a failure
    /// report. A record naming both the I-RNTI and the 5G-S-TMSI is RAN paging,
    /// checked first (§5.3.2.3), so it resumes.
    #[test]
    fn a_cn_page_abandons_a_resume_in_progress_and_ran_paging_wins_739() {
        use nextgsim_rrc::procedures::rrc_resume::{encode_rrc_resume, fresh_rrc_resume_params};
        let config = test_config();
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(config.clone(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, suspending_release(Some(30), vec![1]))
                .await;
            task.pin_sfn(PINNED_SFN);
            let s_tmsi = s_tmsi_paged_in_the_pinned_frame(&config);
            task.set_paging_identity(Some(s_tmsi));

            // Both identities in one Paging: RAN paging, a resume.
            let i_rnti = own_i_rnti(&task);
            while rls_rx.try_recv().is_ok() {}
            while nas_rx.try_recv().is_ok() {}
            task.handle_downlink_rrc(
                1,
                RrcChannel::Pcch,
                pcch_paging_of(&[PagedUeIdentity::FiveGSTmsi(s_tmsi), i_rnti]),
            )
            .await;
            let (channel, _) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(
                channel,
                RrcChannel::UlCcch1,
                "the fullI-RNTI is checked first"
            );
            assert!(try_take_paging(&mut nas_rx).is_none());
            assert!(
                task.resume_proc.is_in_progress(),
                "precondition: T319 running"
            );

            // Then CN paging while that resume is in progress.
            task.handle_downlink_rrc(1, RrcChannel::Pcch, pcch_paging(&[s_tmsi]))
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Idle);
            assert!(
                !task.resume_proc.is_in_progress(),
                "the resume is abandoned"
            );
            assert!(task.initial_nas_pdu.is_none());
            assert_eq!(nas_messages_739(&mut nas_rx), vec!["paging"]);
            task.resume_proc.expire_t319_for_test();
            task.check_guard_timers().await;
            assert!(
                nas_messages_739(&mut nas_rx).is_empty(),
                "no T319 expiry, so no failure report to the NAS"
            );

            // The NAS's SERVICE REQUEST sets up a new connection; the gNB's late
            // RRCResume for the abandoned request is stale and changes nothing.
            let service_request = OctetString::from_slice(&[0x7E, 0x00, 0x4C, 0x21]);
            task.handle_uplink_nas_delivery(3, service_request.clone())
                .await;
            assert_eq!(task.initial_nas_pdu, Some(service_request.clone()));
            let resume = encode_rrc_resume(&fresh_rrc_resume_params(0, None).expect("params"))
                .expect("encode");
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&resume))
                .await;
            assert!(
                nas_messages_739(&mut nas_rx).is_empty(),
                "a stale RRCResume reports no failure to the NAS"
            );
            assert_eq!(
                task.initial_nas_pdu,
                Some(service_request),
                "nor takes the SERVICE REQUEST the new connection carries"
            );
            assert_ne!(task.state_machine.state(), RrcState::Connected);
        });
    }

    /// A UE whose resume for the NAS was rejected (T302 running, #738), with
    /// the PINNED SFN and the 5G-S-TMSI that is paged in it, ready to be paged.
    async fn barred_and_pageable_738_739(
        task: &mut RrcTask,
        config: &UeConfig,
        rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
        nas_rx: &mut mpsc::Receiver<TaskMessage<NasMessage>>,
    ) -> [u8; FIVE_G_S_TMSI_LEN] {
        resuming_for_the_nas_738(task, rls_rx, nas_rx).await;
        let reject = nextgsim_rrc::procedures::encode_rrc_reject(Some(5)).expect("encodes");
        task.handle_downlink_rrc(1, RrcChannel::DlCcch, OctetString::from_slice(&reject))
            .await;
        assert!(
            task.state_machine.state() == RrcState::Inactive && task.access_barred_by_t302(),
            "precondition: barred in RRC_INACTIVE"
        );
        assert_eq!(barring_reports_738(nas_rx), ["resume failed, barred"]);
        while rls_rx.try_recv().is_ok() {}
        task.pin_sfn(PINNED_SFN);
        let s_tmsi = s_tmsi_paged_in_the_pinned_frame(config);
        task.set_paging_identity(Some(s_tmsi));
        s_tmsi
    }

    /// **#738 with #739**: CN paging while T302 bars the NAS's resume. The UE
    /// goes to RRC_IDLE as on any CN paging (§5.3.11) and passes the page to the
    /// NAS. T302 keeps running there (§5.3.11 stops every timer but T302 and a
    /// few others), but the SERVICE REQUEST answering the page is access
    /// category 0 (TS 24.501 §4.5.2), which T302 does not bar (§5.3.14.2): its
    /// RRCSetupRequest goes. The NAS, in 5GMM-IDLE by then, is told of the
    /// alleviation at T302's expiry, and ignores it.
    ///
    /// REVERT-VERIFIED (specs/evidence-742): with a setup from RRC_IDLE gated
    /// on T302 whatever its access category (#744), no RRCSetupRequest goes;
    /// with T302 stopped on CN paging, this fails at "T302 keeps running".
    #[test]
    fn a_cn_page_while_t302_runs_goes_to_rrc_idle_and_sets_up_738_739() {
        let config = test_config();
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(config.clone(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            let s_tmsi =
                barred_and_pageable_738_739(&mut task, &config, &mut rls_rx, &mut nas_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::Pcch, pcch_paging(&[s_tmsi]))
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Idle, "RRC_IDLE");
            assert!(task.inactive.is_none());
            assert!(!rls_messages_739(&mut rls_rx).contains(&"ul-ccch1"));
            assert_eq!(nas_messages_739(&mut nas_rx), vec!["paging"]);
            assert!(task.access_barred_by_t302(), "T302 keeps running");

            let service_request = OctetString::from_slice(&[0x7E, 0x00, 0x4C, 0x21]);
            task.deliver_uplink_nas(3, service_request.clone(), Some(AccessCategory::MT_ACCESS))
                .await;
            let (channel, _) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(
                channel,
                RrcChannel::UlCcch,
                "the paging's SERVICE REQUEST, access category 0, sets up, not barred"
            );
            assert_eq!(task.initial_nas_pdu, Some(service_request));
            assert!(
                barring_reports_738(&mut nas_rx).is_empty(),
                "nothing barred"
            );

            task.on_t302_expiry().await;
            assert_eq!(barring_reports_738(&mut nas_rx), ["alleviated"]);
        });
    }

    /// **#738 with #739**: RAN paging while T302 bars the NAS's resume. The
    /// resume RAN paging triggers is mt-Access, access category 0 (§5.3.13.2),
    /// which T302 does not bar (§5.3.14.2), so its RRCResumeRequest1 goes. Only
    /// resumes the NAS asks for are gated on T302, which stays running. The NAS
    /// is told nothing of the page; it sees the resume when it completes.
    ///
    /// REVERT-VERIFIED (specs/evidence-742): with the RAN-paging resume gated
    /// on T302, no RRCResumeRequest1 goes.
    #[test]
    fn a_ran_page_while_t302_runs_resumes_with_mt_access_738_739() {
        use nextgsim_rrc::procedures::rrc_resume::{decode_rrc_resume_request1, ResumeCauseValue};
        let config = test_config();
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(config.clone(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            barred_and_pageable_738_739(&mut task, &config, &mut rls_rx, &mut nas_rx).await;
            let i_rnti = own_i_rnti(&task);
            task.handle_downlink_rrc(1, RrcChannel::Pcch, pcch_paging_of(&[i_rnti]))
                .await;
            let (channel, pdu) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlCcch1, "not barred: the resume goes");
            assert_eq!(
                decode_rrc_resume_request1(pdu.data())
                    .expect("real UPER")
                    .resume_cause,
                ResumeCauseValue::MtAccess
            );
            assert!(task.resume_proc.is_in_progress());
            assert!(task.access_barred_by_t302(), "T302 keeps running");
            assert!(
                nas_messages_739(&mut nas_rx).is_empty(),
                "RAN paging is not passed to the NAS"
            );
        });
    }

    /// A UE camped in RRC_IDLE, the NAS's report channel drained (#744).
    async fn camped_in_rrc_idle_744(
        task: &mut RrcTask,
        nas_rx: &mut mpsc::Receiver<TaskMessage<NasMessage>>,
    ) {
        task.handle_signal_changed(1, -60).await;
        task.perform_cycle().await;
        assert_eq!(task.state_machine.state(), RrcState::Idle, "precondition");
        while nas_rx.try_recv().is_ok() {}
    }

    /// **#744**, TS 38.331 §5.3.3.2, §5.3.14.2: while T302 runs, an RRC setup
    /// the NAS asks for from RRC_IDLE is barred unless its access category is
    /// '0' or '2'. Nothing goes on the air, the NAS message is not kept, and
    /// the NAS is told access barring is applicable (once per attempt); an
    /// attempt with no category counts as mobile originated signalling. A
    /// paging response or an emergency attempt sets up. T302's expiry tells
    /// the NAS the barring is alleviated (§5.3.14.4), once, and the next setup
    /// goes.
    ///
    /// Before, T302 barred only resumes from RRC_INACTIVE (#738).
    ///
    /// REVERT-VERIFIED (specs/evidence-744): see the spec note's table.
    #[test]
    fn a_setup_from_rrc_idle_is_barred_while_t302_runs_744() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_in_rrc_idle_744(&mut task, &mut nas_rx).await;
            while rls_rx.try_recv().is_ok() {}
            task.start_t302(5);
            let sr = OctetString::from_slice(&[0x7E, 0x00, 0x4C, 0x01]);
            task.deliver_uplink_nas(1, sr.clone(), Some(AccessCategory::MO_DATA))
                .await;
            task.deliver_uplink_nas(2, sr.clone(), Some(AccessCategory::MO_SIGNALLING))
                .await;
            task.handle_uplink_nas_delivery(3, sr.clone()).await;
            assert!(rls_rx.try_recv().is_err(), "barred: nothing on the air");
            assert!(
                task.initial_nas_pdu.is_none(),
                "the barred message is not kept"
            );
            assert!(!task.t300_running());
            assert_eq!(
                barring_reports_738(&mut nas_rx),
                ["barred", "barred", "barred"],
                "each barred attempt is reported"
            );

            for category in [AccessCategory::MT_ACCESS, AccessCategory::EMERGENCY] {
                task.deliver_uplink_nas(4, sr.clone(), Some(category)).await;
                let (channel, _) = next_uplink_rrc(&mut rls_rx);
                assert_eq!(channel, RrcChannel::UlCcch, "{category} sets up");
                task.stop_t300();
                task.initial_nas_pdu = None;
            }
            assert!(barring_reports_738(&mut nas_rx).is_empty());

            task.on_t302_expiry().await;
            task.on_t302_expiry().await;
            assert_eq!(barring_reports_738(&mut nas_rx), ["alleviated"], "once");
            task.deliver_uplink_nas(5, sr, Some(AccessCategory::MO_DATA))
                .await;
            let (channel, _) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlCcch, "alleviated: the setup goes");
        });
    }

    /// Gives the UE a SIB1 of cell `cell_id` in which nobody of access category 3
    /// and 7 to 8 passes, except access identity 1.
    fn bar_by_sib1(task: &mut RrcTask, cell_id: i32) {
        use nextgsim_rrc::procedures::access_barring::{
            UacBarringInfo, UacBarringInfoSet, UacCategoryBarring,
        };
        let sib1 = sib1_with_barring(
            broadcast_guard_timers(),
            0x10,
            Some(UacBarringInfo {
                info_sets: vec![UacBarringInfoSet {
                    factor_percent: 0,
                    time_s: 512,
                    checked_identities: vec![2, 11, 12, 13, 14, 15],
                }],
                common: [3, 7, 8]
                    .map(|access_category| UacCategoryBarring {
                        access_category,
                        info_set_index: 1,
                    })
                    .to_vec(),
                per_plmn: vec![],
            }),
        );
        let message = decode_rrc(&sib1).expect("a BCCH-DL-SCH message");
        task.handle_broadcast_sib1_message(cell_id, &message);
    }

    /// What RRC told the NAS of access barring: the categories, and whether they
    /// are barred or alleviated.
    fn barring_messages(
        nas_rx: &mut mpsc::Receiver<TaskMessage<NasMessage>>,
    ) -> Vec<(&'static str, AccessCategories)> {
        let mut out = Vec::new();
        while let Ok(msg) = nas_rx.try_recv() {
            match msg {
                TaskMessage::Message(NasMessage::AccessBarred { barred, .. }) => {
                    out.push(("barred", barred));
                }
                TaskMessage::Message(NasMessage::RrcResumeFailure { barred, .. }) => {
                    out.push(("resume barred", barred));
                }
                TaskMessage::Message(NasMessage::AccessBarringAlleviated { categories }) => {
                    out.push(("alleviated", categories));
                }
                _ => {}
            }
        }
        out
    }

    /// **#936**, TS 38.331 §5.3.14.2, §5.3.14.5: SIB1 bars access categories 3
    /// and 7. Their setups do not go, the NAS is told of the one category, and
    /// T390 runs for each. Categories 0 and 2 set up. At the end of T390 the NAS
    /// is told, and with a SIB1 that no longer bars, the setup goes.
    #[test]
    fn the_barring_in_sib1_bars_a_setup_until_t390_expires_936() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_in_rrc_idle_744(&mut task, &mut nas_rx).await;
            bar_by_sib1(&mut task, 1);
            while rls_rx.try_recv().is_ok() {}
            let nas = OctetString::from_slice(&[0x7E, 0x00, 0x4C, 0x01]);
            let data = AccessCategories::only(AccessCategory::MO_DATA);
            let signalling = AccessCategories::only(AccessCategory::MO_SIGNALLING);
            task.deliver_uplink_nas(1, nas.clone(), Some(AccessCategory::MO_DATA))
                .await;
            task.deliver_uplink_nas(2, nas.clone(), Some(AccessCategory::MO_SIGNALLING))
                .await;
            assert!(rls_rx.try_recv().is_err(), "barred: nothing on the air");
            assert!(task.initial_nas_pdu.is_none() && !task.t300_running());
            assert_eq!(
                barring_messages(&mut nas_rx),
                [("barred", data), ("barred", signalling)]
            );
            for category in [AccessCategory::MT_ACCESS, AccessCategory::EMERGENCY] {
                task.deliver_uplink_nas(3, nas.clone(), Some(category))
                    .await;
                let (channel, _) = next_uplink_rrc(&mut rls_rx);
                assert_eq!(channel, RrcChannel::UlCcch, "{category} sets up");
                task.stop_t300();
                task.initial_nas_pdu = None;
            }

            let sib1 = decode_rrc(&sib1_with_nci(0x10)).expect("a SIB1 without barring");
            task.handle_broadcast_sib1_message(1, &sib1);
            task.deliver_uplink_nas(4, nas.clone(), Some(AccessCategory::MO_DATA))
                .await;
            assert_eq!(
                barring_messages(&mut nas_rx),
                [("barred", data)],
                "T390 runs, whatever SIB1 says now"
            );
            task.access_control.expire_t390();
            task.on_t390_expiry().await;
            assert_eq!(
                barring_messages(&mut nas_rx),
                [("alleviated", data.union(signalling))]
            );
            task.deliver_uplink_nas(5, nas, Some(AccessCategory::MO_DATA))
                .await;
            let (channel, _) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlCcch, "alleviated: the setup goes");
        });
    }

    /// **#936**, TS 38.331 §5.3.14.5: the attempt of a UE with access identity 1,
    /// whose bit in SIB1 is zero, is allowed; one with identity 2 is not.
    #[test]
    fn the_access_identities_of_the_nas_count_in_the_check_936() {
        for (identity, allowed) in [(1, true), (2, false)] {
            let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(test_config(), 32);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                camped_in_rrc_idle_744(&mut task, &mut nas_rx).await;
                bar_by_sib1(&mut task, 1);
                while rls_rx.try_recv().is_ok() {}
                task.access_identities = [identity].into_iter().collect();
                let nas = OctetString::from_slice(&[0x7E, 0x00, 0x4C, 0x01]);
                task.deliver_uplink_nas(1, nas, Some(AccessCategory::MO_DATA))
                    .await;
                assert_eq!(task.t300_running(), allowed, "identity {identity}");
                assert_eq!(barring_messages(&mut nas_rx).is_empty(), allowed);
            });
        }
    }

    /// **#936**, TS 38.331 §5.3.14.4: T302 and T390 of a category end one after
    /// the other. The category is alleviated when neither bars it any more.
    #[test]
    fn a_category_is_alleviated_when_neither_t302_nor_t390_bars_it_936() {
        let data = AccessCategories::only(AccessCategory::MO_DATA);
        let nas = OctetString::from_slice(&[0x7E, 0x00, 0x4C, 0x01]);
        for t390_first in [true, false] {
            let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(test_config(), 32);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                camped_in_rrc_idle_744(&mut task, &mut nas_rx).await;
                bar_by_sib1(&mut task, 1);
                while rls_rx.try_recv().is_ok() {}
                task.deliver_uplink_nas(1, nas.clone(), Some(AccessCategory::MO_DATA))
                    .await;
                task.start_t302(30);
                task.deliver_uplink_nas(2, nas.clone(), Some(AccessCategory::MO_DATA))
                    .await;
                let t302 = AccessCategories::BARRED_BY_T302;
                assert_eq!(
                    barring_messages(&mut nas_rx),
                    [("barred", data), ("barred", t302)]
                );
                if t390_first {
                    task.access_control.expire_t390();
                    task.on_t390_expiry().await;
                    assert!(barring_messages(&mut nas_rx).is_empty(), "T302 still bars");
                    task.on_t302_expiry().await;
                    assert_eq!(barring_messages(&mut nas_rx), [("alleviated", t302)]);
                } else {
                    task.on_t302_expiry().await;
                    assert_eq!(
                        barring_messages(&mut nas_rx),
                        [("alleviated", t302.minus(data))],
                        "T390 still bars category 7"
                    );
                    task.stop_t390().await;
                    assert_eq!(barring_messages(&mut nas_rx), [("alleviated", data)]);
                }
            });
        }
    }

    /// **#936**, TS 38.331 §5.3.3.6, §5.3.3.4: T390 stops when the UE selects
    /// another cell or gets a connection, and the NAS is told. In the same cell
    /// and state it goes on.
    #[test]
    fn t390_stops_when_the_ue_leaves_the_cell_or_the_state_936() {
        let data = AccessCategories::only(AccessCategory::MO_DATA);
        let nas = OctetString::from_slice(&[0x7E, 0x00, 0x4C, 0x01]);
        for new_cell in [true, false] {
            let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(test_config(), 32);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                camped_in_rrc_idle_744(&mut task, &mut nas_rx).await;
                bar_by_sib1(&mut task, 1);
                while rls_rx.try_recv().is_ok() {}
                task.deliver_uplink_nas(1, nas.clone(), Some(AccessCategory::MO_DATA))
                    .await;
                task.stop_t390_after_a_move().await;
                assert_eq!(barring_messages(&mut nas_rx), [("barred", data)]);
                if new_cell {
                    task.serving_cell_id = Some(2);
                } else {
                    task.state_machine.on_rrc_setup().expect("from RRC_IDLE");
                }
                task.stop_t390_after_a_move().await;
                assert_eq!(barring_messages(&mut nas_rx), [("alleviated", data)]);
            });
        }
    }

    /// **#936**, TS 38.331 §5.3.13.2, §5.3.13.8: SIB1 bars the resume for uplink
    /// data and the RNA update (category 8) of an RRC_INACTIVE UE. The NAS hears
    /// of its own category only. The RNA update is owed, and goes at the end of
    /// its T390, if the check then lets it.
    #[test]
    fn the_barring_in_sib1_bars_resumes_and_rna_updates_936() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            suspended_745(&mut task, &mut rls_rx, &mut nas_rx).await;
            bar_by_sib1(&mut task, 1);
            while rls_rx.try_recv().is_ok() {}
            task.check_rnau(t380_expired_745()).await;
            assert!(task.pending_rna_update, "barred: owed");
            assert!(
                barring_messages(&mut nas_rx).is_empty(),
                "not the NAS's attempt"
            );
            task.access_control.expire_t390();
            task.on_t390_expiry().await;
            assert!(task.pending_rna_update, "barred again");
            assert!(rls_rx.try_recv().is_err(), "nothing on the air");

            task.handle_resume_request_from_nas().await;
            let data = AccessCategories::only(AccessCategory::MO_DATA);
            assert_eq!(barring_messages(&mut nas_rx), [("resume barred", data)]);
            assert_eq!(task.state_machine.state(), RrcState::Inactive);

            let sib1 = decode_rrc(&sib1_with_nci(0x10)).expect("a SIB1 without barring");
            task.handle_broadcast_sib1_message(1, &sib1);
            task.access_control.expire_t390();
            task.on_t390_expiry().await;
            assert_eq!(barring_messages(&mut nas_rx), [("alleviated", data)]);
            assert!(
                task.pending_rna_update && rls_rx.try_recv().is_err(),
                "the NAS asks for the resume, which reports the RNA too (§5.3.13.8)"
            );
            task.handle_resume_request_from_nas().await;
            assert!(task.resume_proc.is_in_progress() && !task.pending_rna_update);
        });
    }

    /// **#743, #744**: with T302 not running nothing changes. A setup from
    /// RRC_IDLE and a resume from RRC_INACTIVE go for every access category,
    /// '0', '2', '3' and '7', and for none given, and the NAS hears of no
    /// barring. A setup that fails otherwise than by an RRCReject (T300 expiry)
    /// is still an establishment failure, not a barring.
    #[test]
    fn without_t302_every_access_category_goes_743_744() {
        let categories = [
            Some(AccessCategory::MT_ACCESS),
            Some(AccessCategory::EMERGENCY),
            Some(AccessCategory::MO_SIGNALLING),
            Some(AccessCategory::MO_DATA),
            None,
        ];
        let nas = OctetString::from_slice(&[0x7E, 0x00, 0x4C, 0x01]);
        for category in categories {
            let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(test_config(), 32);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                camped_in_rrc_idle_744(&mut task, &mut nas_rx).await;
                while rls_rx.try_recv().is_ok() {}
                task.deliver_uplink_nas(1, nas.clone(), category).await;
                let (channel, _) = next_uplink_rrc(&mut rls_rx);
                assert_eq!(channel, RrcChannel::UlCcch, "{category:?}: the setup goes");
                assert!(barring_reports_738(&mut nas_rx).is_empty(), "{category:?}");

                task.on_t300_expiry().await;
                assert_eq!(
                    barring_reports_738(&mut nas_rx),
                    ["establishment failed"],
                    "{category:?}: T300 expiry is a failed setup, not a barring"
                );
            });

            let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(test_config(), 32);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                camped_connected_and_keyed(&mut task, &mut rls_rx).await;
                task.handle_downlink_rrc(
                    1,
                    RrcChannel::DlDcch,
                    suspending_release(Some(30), vec![1]),
                )
                .await;
                while rls_rx.try_recv().is_ok() {}
                while nas_rx.try_recv().is_ok() {}
                task.deliver_uplink_nas(1, nas.clone(), category).await;
                let (channel, _) = next_uplink_rrc(&mut rls_rx);
                assert_eq!(
                    channel,
                    RrcChannel::UlCcch1,
                    "{category:?}: the resume goes"
                );
                assert!(barring_reports_738(&mut nas_rx).is_empty(), "{category:?}");
            });
        }

        // The resume for uplink user data (mo-data) too.
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, suspending_release(Some(30), vec![1]))
                .await;
            while rls_rx.try_recv().is_ok() {}
            while nas_rx.try_recv().is_ok() {}
            task.handle_resume_request_from_nas().await;
            let (channel, _) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlCcch1);
            assert!(barring_reports_738(&mut nas_rx).is_empty());
        });
    }

    /// **#744**, TS 38.331 §5.3.15.2: an RRCReject of a setup starts T302 with
    /// its waitTime and tells the NAS access barring is applicable, not that
    /// the establishment failed; the next setup for mobile originated data is
    /// barred until T302 expires.
    #[test]
    fn a_rejected_setup_bars_the_next_one_until_t302_expires_744() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camp_and_request(&mut task, &mut rls_rx).await;
            while nas_rx.try_recv().is_ok() {}
            let reject = nextgsim_rrc::procedures::encode_rrc_reject(Some(4)).expect("encodes");
            task.handle_downlink_rrc(1, RrcChannel::DlCcch, OctetString::from_slice(&reject))
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Idle);
            assert!(task.access_barred_by_t302(), "T302 runs");
            assert_eq!(barring_reports_738(&mut nas_rx), ["barred"]);

            let sr = OctetString::from_slice(&[0x7E, 0x00, 0x4C, 0x01]);
            task.deliver_uplink_nas(2, sr, Some(AccessCategory::MO_DATA))
                .await;
            assert!(rls_rx.try_recv().is_err(), "barred: nothing on the air");
            assert_eq!(barring_reports_738(&mut nas_rx), ["barred"]);
            task.on_t302_expiry().await;
            assert_eq!(barring_reports_738(&mut nas_rx), ["alleviated"]);
        });
    }

    /// **#743**, TS 38.331 §5.3.13.2, §5.3.14.2: in RRC_INACTIVE while T302
    /// runs, a resume for an emergency NAS message, access category '2', goes;
    /// one for mobile originated data stays barred (#738).
    #[test]
    fn an_emergency_resume_goes_while_t302_runs_743() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            resuming_for_the_nas_738(&mut task, &mut rls_rx, &mut nas_rx).await;
            let reject = nextgsim_rrc::procedures::encode_rrc_reject(Some(5)).expect("encodes");
            task.handle_downlink_rrc(1, RrcChannel::DlCcch, OctetString::from_slice(&reject))
                .await;
            assert_eq!(barring_reports_738(&mut nas_rx), ["resume failed, barred"]);
            while rls_rx.try_recv().is_ok() {}

            let nas = OctetString::from_slice(&[0x7E, 0x00, 0x4C, 0x31]);
            task.deliver_uplink_nas(2, nas.clone(), Some(AccessCategory::MO_DATA))
                .await;
            assert!(rls_rx.try_recv().is_err(), "mobile originated data: barred");
            assert_eq!(barring_reports_738(&mut nas_rx), ["resume failed, barred"]);

            task.deliver_uplink_nas(3, nas.clone(), Some(AccessCategory::EMERGENCY))
                .await;
            let (channel, _) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlCcch1, "emergency: the resume goes");
            assert_eq!(task.initial_nas_pdu, Some(nas), "carrying the NAS message");
            assert!(barring_reports_738(&mut nas_rx).is_empty());
        });
    }

    /// A UE suspended in an RNA holding its serving cell, `t380` 5 minutes, so
    /// only the timer triggers an RNA update; uplink and NAS drained (#745).
    async fn suspended_745(
        task: &mut RrcTask,
        rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
        nas_rx: &mut mpsc::Receiver<TaskMessage<NasMessage>>,
    ) {
        camped_connected_and_keyed(task, rls_rx).await;
        let serving = task.serving_cell_identity();
        task.handle_downlink_rrc(
            1,
            RrcChannel::DlDcch,
            suspending_release(Some(5), vec![serving]),
        )
        .await;
        assert_eq!(task.state_machine.state(), RrcState::Inactive);
        while rls_rx.try_recv().is_ok() {}
        while nas_rx.try_recv().is_ok() {}
    }

    /// The resume cause of the next uplink RRCResumeRequest1 (#745).
    fn next_resume_cause_745(
        rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
    ) -> nextgsim_rrc::procedures::rrc_resume::ResumeCauseValue {
        let (channel, pdu) = next_uplink_rrc(rls_rx);
        assert_eq!(channel, RrcChannel::UlCcch1, "a resume");
        nextgsim_rrc::procedures::rrc_resume::decode_rrc_resume_request1(pdu.data())
            .expect("real UPER")
            .resume_cause
    }

    fn t380_expired_745() -> std::time::Instant {
        std::time::Instant::now() + std::time::Duration::from_secs(5 * 60)
    }

    /// **#745**, TS 38.331 §5.3.13.2: an RNA update selects access category
    /// '8', which T302 bars. The barred update sets pendingRNA-Update and goes
    /// nowhere; at T302's expiry the barring is alleviated and the pending
    /// update is performed with rna-Update (§5.3.13.8). The NAS asked for
    /// neither and hears of neither.
    ///
    /// Before, an RNA update ignored T302 and went on the air.
    #[test]
    fn a_barred_rna_update_is_performed_at_the_alleviation_745() {
        use nextgsim_rrc::procedures::rrc_resume::ResumeCauseValue;
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            suspended_745(&mut task, &mut rls_rx, &mut nas_rx).await;
            task.start_t302(30);

            task.check_rnau(t380_expired_745()).await;
            assert!(rls_rx.try_recv().is_err(), "barred: nothing on the air");
            assert!(task.pending_rna_update, "pendingRNA-Update set");
            assert!(!task.resume_proc.is_in_progress());

            task.on_t302_expiry().await;
            assert_eq!(
                next_resume_cause_745(&mut rls_rx),
                ResumeCauseValue::RnaUpdate,
                "alleviated: the pending RNA update goes"
            );
            assert!(!task.pending_rna_update, "cleared when the resume starts");
            assert!(
                barring_reports_738(&mut nas_rx).is_empty(),
                "the NAS hears nothing"
            );
        });
    }

    /// **#745**, TS 38.331 §5.3.15.2: an RRCReject of an RNA-update resume
    /// sets pendingRNA-Update, and the update goes again at T302's expiry. A
    /// rejected RAN-paging resume (mt-Access) owes no RNA update.
    #[test]
    fn a_rejected_rna_update_goes_again_at_the_alleviation_745() {
        use nextgsim_rrc::procedures::rrc_resume::ResumeCauseValue;
        let reject = nextgsim_rrc::procedures::encode_rrc_reject(Some(5)).expect("encodes");
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            suspended_745(&mut task, &mut rls_rx, &mut nas_rx).await;
            task.check_rnau(t380_expired_745()).await;
            assert_eq!(
                next_resume_cause_745(&mut rls_rx),
                ResumeCauseValue::RnaUpdate
            );
            task.handle_downlink_rrc(1, RrcChannel::DlCcch, OctetString::from_slice(&reject))
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Inactive);
            assert!(task.access_barred_by_t302(), "T302 runs");
            assert!(
                task.pending_rna_update,
                "pendingRNA-Update set by the reject"
            );
            assert!(rls_rx.try_recv().is_err());

            task.on_t302_expiry().await;
            assert_eq!(
                next_resume_cause_745(&mut rls_rx),
                ResumeCauseValue::RnaUpdate,
                "alleviated: the RNA update goes again"
            );
            assert!(barring_reports_738(&mut nas_rx).is_empty());
        });

        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            suspended_745(&mut task, &mut rls_rx, &mut nas_rx).await;
            task.initiate_resume(ResumeCause::MtAccess).await;
            let _ = next_uplink_rrc(&mut rls_rx);
            task.handle_downlink_rrc(1, RrcChannel::DlCcch, OctetString::from_slice(&reject))
                .await;
            assert!(
                !task.pending_rna_update,
                "a paging resume owes no RNA update"
            );
            task.on_t302_expiry().await;
            assert!(
                rls_rx.try_recv().is_err(),
                "nothing goes at the alleviation"
            );
        });
    }

    /// **#745**, TS 38.331 §5.3.13.8: "if upper layers do not request RRC the
    /// resumption". The NAS was told its resume was barred, so at the
    /// alleviation it asks again (nextgsim#742). The pending RNA update waits
    /// for that resume, which clears it when it starts (§5.3.13.2), rather
    /// than taking T319 from it.
    #[test]
    fn a_pending_rna_update_leaves_the_resume_to_the_nas_745() {
        use nextgsim_rrc::procedures::rrc_resume::ResumeCauseValue;
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            suspended_745(&mut task, &mut rls_rx, &mut nas_rx).await;
            task.start_t302(30);
            task.check_rnau(t380_expired_745()).await;
            task.handle_resume_request_from_nas().await;
            assert_eq!(barring_reports_738(&mut nas_rx), ["resume failed, barred"]);
            assert!(task.pending_rna_update);

            task.on_t302_expiry().await;
            assert_eq!(barring_reports_738(&mut nas_rx), ["alleviated"]);
            assert!(
                rls_rx.try_recv().is_err(),
                "the RNA update leaves it to the NAS"
            );
            assert!(task.pending_rna_update, "still owed until a resume starts");

            task.handle_resume_request_from_nas().await;
            assert_eq!(next_resume_cause_745(&mut rls_rx), ResumeCauseValue::MoData);
            assert!(!task.pending_rna_update, "the NAS's resume clears it");
        });
    }

    /// **#745**, TS 38.331 §5.3.11: going to RRC_IDLE clears pendingRNA-Update,
    /// whichever way: a resume that cannot be performed, CN paging, or a local
    /// release. Nothing then goes at the alleviation.
    #[test]
    fn going_to_rrc_idle_clears_a_pending_rna_update_745() {
        type Leave = for<'a> fn(
            &'a mut RrcTask,
        )
            -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + 'a>>;
        let cases: [(&str, Leave); 3] = [
            ("leave to RRC_IDLE", |t| {
                Box::pin(t.leave_rrc_inactive_to_idle())
            }),
            ("CN paging", |t| {
                Box::pin(t.leave_rrc_inactive_on_cn_paging())
            }),
            ("local release", |t| {
                Box::pin(t.handle_local_release_connection(false))
            }),
        ];
        for (what, leave) in cases {
            let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(test_config(), 32);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                suspended_745(&mut task, &mut rls_rx, &mut nas_rx).await;
                task.start_t302(30);
                task.check_rnau(t380_expired_745()).await;
                assert!(task.pending_rna_update, "{what}: precondition");
                leave(&mut task).await;
                assert_eq!(task.state_machine.state(), RrcState::Idle, "{what}");
                assert!(!task.pending_rna_update, "{what}: cleared");
                while rls_rx.try_recv().is_ok() {}
                task.on_t302_expiry().await;
                assert!(
                    rls_rx.try_recv().is_err(),
                    "{what}: nothing at the alleviation"
                );
            });
        }
    }

    /// #38, criterion 8: reselecting a cell outside the RAN Notification Area triggers
    /// an RNAU with `rna-Update`, through the production `perform_cycle` tick.
    #[test]
    fn leaving_the_notification_area_triggers_an_rnau() {
        use nextgsim_rrc::procedures::rrc_resume::{decode_rrc_resume_request1, ResumeCauseValue};
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            // An RNA that does NOT contain the serving cell's NCI, which is what a UE
            // that has already reselected away would find itself in. A no-t380 config,
            // so only the crossing can fire.
            task.handle_downlink_rrc(
                1,
                RrcChannel::DlDcch,
                suspending_release(None, vec![0xDEAD_BEEF]),
            )
            .await;
            assert_eq!(task.state_machine.state(), RrcState::Inactive);
            while rls_rx.try_recv().is_ok() {}

            task.perform_cycle().await;

            let (channel, pdu) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlCcch1);
            assert_eq!(
                decode_rrc_resume_request1(pdu.data())
                    .expect("real UPER")
                    .resume_cause,
                ResumeCauseValue::RnaUpdate,
                "an RNA crossing reports in with rna-Update (TS 38.304 §5.5)"
            );
        });
    }

    /// #38, criterion 7: `t380` expiry triggers a periodic RNAU.
    ///
    /// Driven by handing `check_rnau` a `now` past the deadline rather than by sleeping
    /// for 30 minutes — which is why the timer takes its time as a parameter.
    #[test]
    fn t380_expiry_triggers_a_periodic_rnau() {
        use nextgsim_rrc::procedures::rrc_resume::{decode_rrc_resume_request1, ResumeCauseValue};
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            let serving = task.serving_cell_identity();
            // The serving cell IS in the area, so a crossing cannot fire and only the
            // timer can. Without that, this test would pass on the crossing path.
            task.handle_downlink_rrc(
                1,
                RrcChannel::DlDcch,
                suspending_release(Some(5), vec![serving]),
            )
            .await;
            assert_eq!(task.state_machine.state(), RrcState::Inactive);
            while rls_rx.try_recv().is_ok() {}

            let now = std::time::Instant::now();
            task.check_rnau(now).await;
            assert!(
                rls_rx.try_recv().is_err(),
                "nothing before t380 expires, or the timer is not being consulted"
            );

            task.check_rnau(now + std::time::Duration::from_secs(5 * 60))
                .await;
            let (channel, pdu) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlCcch1);
            assert_eq!(
                decode_rrc_resume_request1(pdu.data())
                    .expect("real UPER")
                    .resume_cause,
                ResumeCauseValue::RnaUpdate,
                "a periodic RNAU reports in with rna-Update (TS 38.304 §5.5)"
            );
        });
    }

    /// A periodic RNAU restarts `t380`, so the *task* does not re-fire every tick.
    ///
    /// Distinct from `a_completed_rnau_restarts_t380`, which tests
    /// `InactiveContext::restart_t380` in isolation: a revert round removed the task's
    /// call to it and that test stayed green, because nothing covered the wiring.
    #[test]
    fn a_fired_rnau_does_not_fire_again_at_the_same_instant() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            let serving = task.serving_cell_identity();
            task.handle_downlink_rrc(
                1,
                RrcChannel::DlDcch,
                suspending_release(Some(5), vec![serving]),
            )
            .await;
            while rls_rx.try_recv().is_ok() {}

            let expired = std::time::Instant::now() + std::time::Duration::from_secs(5 * 60);
            task.check_rnau(expired).await;
            let _ = next_uplink_rrc(&mut rls_rx);

            // The resume is now in flight, which alone would stop a second one; so
            // reset the procedure to isolate the timer. Without the restart, `t380`
            // would still read as expired and a second RNAU would go out.
            task.resume_proc.reset();
            task.check_rnau(expired).await;
            assert!(
                rls_rx.try_recv().is_err(),
                "t380 must have been restarted when the RNAU fired, or the UE resumes \
                 on every tick for as long as it stays suspended"
            );

            // And it fires again a full period later — the positive control, without
            // which a restart that simply disabled the timer would pass.
            task.check_rnau(expired + std::time::Duration::from_secs(5 * 60))
                .await;
            let (channel, _) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlCcch1);
        });
    }

    /// A resumed UE discards its I-RNTI: it is single-use, and the network assigns a
    /// new one if it suspends the UE again (TS 38.331 §5.3.13.3).
    ///
    /// A revert round that kept the spent I-RNTI matched no test at all.
    #[test]
    fn a_resumed_ue_discards_its_spent_i_rnti() {
        use nextgsim_rrc::procedures::dcch_dispatch::{dispatch_ul_dcch, UlDcchMessage};
        use nextgsim_rrc::procedures::rrc_resume::{encode_rrc_resume, fresh_rrc_resume_params};
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, suspending_release(Some(30), vec![1]))
                .await;
            assert!(
                task.inactive.is_some(),
                "precondition: the UE holds a suspend configuration"
            );
            task.handle_uplink_nas_delivery(2, OctetString::from_slice(&[0x7E, 0x00, 0x4D]))
                .await;
            while rls_rx.try_recv().is_ok() {}

            // The network's real `RRCResume`, built by the same function the gNB uses.
            let resume = encode_rrc_resume(&fresh_rrc_resume_params(0, None).expect("params"))
                .expect("encode");
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&resume))
                .await;

            assert_eq!(task.state_machine.state(), RrcState::Connected);
            assert!(
                task.inactive.is_none(),
                "the I-RNTI is single-use; keeping it would have a later resume \
                 authenticate against a context that no longer exists"
            );
            assert_eq!(task.suspended_in_cell_identity, None);

            // The answer is a real UPER RRCResumeComplete carrying the NAS that
            // caused the resume. It used to be hand-built as
            // `[0x08, tid, 0x00, NAS…]`, which put the tid and the NAS at offsets
            // no decoder reads -- and whose leading byte is a conformant
            // RRCReconfigurationComplete at tid 0 (issue #151).
            let (channel, complete) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlDcch);
            match dispatch_ul_dcch(complete.data())
                .expect("the Complete must be a decodable UL-DCCH-Message")
            {
                UlDcchMessage::RrcResumeComplete(d) => {
                    assert_eq!(d.rrc_transaction_id, 0, "the tid the RRCResume carried");
                    assert_eq!(
                        d.dedicated_nas_message,
                        Some(vec![0x7E, 0x00, 0x4D]),
                        "the MO NAS that triggered the resume must ride the Complete"
                    );
                }
                other => panic!("expected RrcResumeComplete, got {other:?}"),
            }
        });
    }

    /// #671: an RRCResume from the gNB's own builder naming `sessions`.
    fn resume_naming_671(
        sessions: &[nextgsim_rrc::procedures::rrc_reconfiguration::HandoverBearerSession],
    ) -> OctetString {
        use nextgsim_rrc::procedures::rrc_resume::{
            encode_rrc_resume, rrc_resume_params_with_bearers,
        };
        OctetString::from_slice(
            &encode_rrc_resume(&rrc_resume_params_with_bearers(0, None, sessions).unwrap())
                .unwrap(),
        )
    }

    /// #671: one DRB of `psi` (QFI 1, default, integrity protected).
    fn one_drb_671(
        psi: u8,
        drb_id: u8,
    ) -> nextgsim_rrc::procedures::rrc_reconfiguration::HandoverBearerSession {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            DrbIntegrityProtection, DrbRlcMode, DrbSpec, HandoverBearerSession,
        };
        HandoverBearerSession {
            pdu_session_id: psi,
            specs: vec![DrbSpec {
                drb_id,
                lcid: drb_id + 3,
                qfis: vec![1],
                default_drb: true,
                sdap_header: true,
                integrity_protection: DrbIntegrityProtection::Enabled,
            }],
            rlc_mode: DrbRlcMode::Unacknowledged,
        }
    }

    /// #671: a UE connected with PSI 7's DRB 3, suspended, and asked to resume
    /// by an MO NAS message; the NAS and RLS queues drained.
    async fn suspended_with_a_drb_671(
        task: &mut RrcTask,
        nas_rx: &mut mpsc::Receiver<TaskMessage<NasMessage>>,
        rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
    ) {
        let (setup, _) = setup_and_mapping_update_701(&[0x2E, 0x07, 0x01, 0xCB]);
        camped_connected_and_keyed(task, rls_rx).await;
        task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&setup))
            .await;
        task.handle_downlink_rrc(1, RrcChannel::DlDcch, suspending_release(Some(30), vec![1]))
            .await;
        assert_eq!(
            task.drb_sessions.sessions(),
            1 << 7,
            "kept across the suspend"
        );
        task.handle_uplink_nas_delivery(2, OctetString::from_slice(&[0x7E, 0x00, 0x4D]))
            .await;
        while nas_rx.try_recv().is_ok() {}
        while rls_rx.try_recv().is_ok() {}
    }

    /// #671, TS 38.331 §5.3.13.4 / §5.3.5.11: a resume that does not name the
    /// DRB the UE kept across the suspend releases it, and the NAS is told before
    /// the resume itself. Before, the resume's radioBearerConfig was decoded and
    /// never applied, so the DRB and the NAS's session stayed up.
    #[test]
    fn a_resume_that_leaves_a_drb_out_releases_it_671() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            suspended_with_a_drb_671(&mut task, &mut nas_rx, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, resume_naming_671(&[]))
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Connected);
            assert_eq!(task.drb_sessions.sessions(), 0);
            let mut seen = Vec::new();
            while let Ok(msg) = nas_rx.try_recv() {
                match msg {
                    TaskMessage::Message(NasMessage::UserPlaneIndication { psi, established }) => {
                        seen.push(format!("{psi}:{established}"))
                    }
                    TaskMessage::Message(NasMessage::RrcConnectionResumed) => {
                        seen.push("resumed".to_string())
                    }
                    _ => {}
                }
            }
            assert_eq!(seen, vec!["7:false", "resumed"]);
            #[cfg(feature = "up-security")]
            assert!(task.keyed_drbs.is_empty(), "nothing left to re-key");
            #[cfg(feature = "sdap-dataplane")]
            assert_eq!(sdap_rule_changes_704(&mut rls_rx), vec![Err(None)]);
        });
    }

    /// #671, TS 38.331 §5.3.5.11: a `fullConfig` resume that names no radio
    /// bearer at all still releases the DRBs the UE kept.
    #[test]
    fn a_full_configuration_resume_without_bearers_releases_the_drbs_671() {
        use nextgsim_rrc::procedures::rrc_resume::decode_rrc_resume;
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            suspended_with_a_drb_671(&mut task, &mut nas_rx, &mut rls_rx).await;
            let mut resume = decode_rrc_resume(resume_naming_671(&[]).data()).unwrap();
            resume.radio_bearer_config = None;
            assert!(resume.full_config);
            task.handle_rrc_resume(1, &resume).await;
            assert_eq!(task.state_machine.state(), RrcState::Connected);
            assert_eq!(task.drb_sessions.sessions(), 0);
            assert_eq!(user_plane_indications_626(&mut nas_rx), vec![(7, false)]);
        });
    }

    /// #671: a resume that restates the kept DRB and adds one keeps PSI 7's user
    /// plane (no indication for it) and establishes PSI 8's, keyed and mapped.
    #[test]
    fn a_resume_that_restates_and_adds_a_drb_671() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            suspended_with_a_drb_671(&mut task, &mut nas_rx, &mut rls_rx).await;
            task.handle_downlink_rrc(
                1,
                RrcChannel::DlDcch,
                resume_naming_671(&[one_drb_671(7, 3), one_drb_671(8, 5)]),
            )
            .await;
            assert_eq!(task.state_machine.state(), RrcState::Connected);
            assert_eq!(task.drb_sessions.sessions(), (1 << 7) | (1 << 8));
            assert_eq!(user_plane_indications_626(&mut nas_rx), vec![(8, true)]);
            #[cfg(feature = "up-security")]
            assert_eq!(task.keyed_drbs, vec![(7, 3, true), (8, 5, true)]);
            #[cfg(feature = "sdap-dataplane")]
            assert_eq!(
                sdap_rule_changes_704(&mut rls_rx),
                vec![
                    Err(None),
                    Ok((7, 3, vec![1], true, vec![])),
                    Ok((8, 5, vec![1], true, vec![]))
                ]
            );
        });
    }

    /// An RRCSetup at tid 2, as a gNB that cannot re-establish or resume the UE
    /// answers (TS 38.331 §5.3.3.4, #669).
    fn fallback_setup_669() -> OctetString {
        use nextgsim_rrc::procedures::rrc_setup::{encode_rrc_setup, srb1_rrc_setup_params};
        OctetString::from_slice(
            &encode_rrc_setup(&srb1_rrc_setup_params(2).expect("setup params"))
                .expect("encode RRCSetup"),
        )
    }

    /// What the RRC task told the NAS about the connection, the #603 names plus
    /// "fallback" and "failure" (#669).
    fn connection_notifications_669(
        rx: &mut mpsc::Receiver<TaskMessage<NasMessage>>,
    ) -> Vec<&'static str> {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            match msg {
                TaskMessage::Message(NasMessage::RrcConnectionSetup) => out.push("setup"),
                TaskMessage::Message(NasMessage::RrcConnectionFallback) => out.push("fallback"),
                TaskMessage::Message(NasMessage::RrcConnectionRelease) => out.push("release"),
                TaskMessage::Message(NasMessage::RrcConnectionResumed) => out.push("resumed"),
                TaskMessage::Message(NasMessage::RrcEstablishmentFailure) => out.push("failure"),
                TaskMessage::Message(NasMessage::RadioLinkFailure) => out.push("rlf"),
                _ => {}
            }
        }
        out
    }

    /// The RRCSetupComplete the UE sent, decoded: its tid and its NAS message.
    fn sent_setup_complete_669(
        rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
    ) -> Option<(u8, Vec<u8>)> {
        use nextgsim_rrc::procedures::rrc_setup::decode_rrc_setup_complete;
        while let Some((channel, pdu)) = next_uplink_rrc_opt(rx) {
            if channel != RrcChannel::UlDcch {
                continue;
            }
            if let Ok(complete) = decode_rrc_setup_complete(pdu.data()) {
                return Some((complete.rrc_transaction_id, complete.dedicated_nas_message));
            }
        }
        None
    }

    /// A UE whose re-establishment request went out on cell 2 after a radio link
    /// failure on cell 1 (as `a_reestablishment_goes_to_the_cell_selected_after_the_failure`).
    async fn reestablishing_669(
        task: &mut RrcTask,
        nas_rx: &mut mpsc::Receiver<TaskMessage<NasMessage>>,
        rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
    ) {
        connected_with_broadcast_timers(task, rls_rx, 1, 1, 2000).await;
        task.handle_radio_link_failure(RlfCause::SignalLostToConnectedCell)
            .await;
        task.handle_signal_changed(1, i32::MIN).await;
        task.handle_signal_changed(2, -60).await;
        task.handle_downlink_rrc(
            2,
            RrcChannel::BcchDlSch,
            OctetString::from_slice(&sib1_with_nci(0x20)),
        )
        .await;
        task.force_cell_selection_now();
        task.perform_cycle().await;
        assert!(
            task.reestablishment_proc.t301_remaining().is_some(),
            "precondition: T301"
        );
        while nas_rx.try_recv().is_ok() {}
        while rls_rx.try_recv().is_ok() {}
    }

    /// **#669**, TS 38.331 §5.3.3.4: an RRCSetup answering a re-establishment is
    /// a fallback. The re-establishment ends, the AS security context goes, and
    /// the NAS gets a fallback indication, not a setup. The RRCSetupComplete
    /// waits for the NAS message the NAS answers with (TS 24.501 §5.3.1.2), then
    /// goes with it and the setup's tid, and only then is the NAS told the
    /// connection is set up.
    ///
    /// Before, the NAS was told `RrcConnectionSetup` and stayed CM-CONNECTED
    /// with the old connection's state, and the Complete went with no NAS
    /// message at all (none was pending).
    #[test]
    fn an_rrc_setup_answering_a_reestablishment_is_a_fallback_669() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            reestablishing_669(&mut task, &mut nas_rx, &mut rls_rx).await;
            task.handle_downlink_rrc(2, RrcChannel::DlCcch, fallback_setup_669())
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Connected);
            assert!(!task.reestablishment_proc.is_in_progress());
            assert!(
                task.reestablishment_proc.t301_remaining().is_none(),
                "T301 stopped"
            );
            assert!(
                task.as_security.is_none(),
                "the AS security context is discarded"
            );
            assert!(!task.srb1_suspended_for_reestablishment);
            assert_eq!(connection_notifications_669(&mut nas_rx), vec!["fallback"]);
            assert_eq!(
                sent_setup_complete_669(&mut rls_rx),
                None,
                "the Complete waits for the NAS message"
            );

            let nas = [0x7E, 0x00, 0x41, 0x01];
            task.handle_uplink_nas_delivery(9, OctetString::from_slice(&nas))
                .await;
            assert_eq!(
                sent_setup_complete_669(&mut rls_rx),
                Some((2, nas.to_vec()))
            );
            assert_eq!(connection_notifications_669(&mut nas_rx), vec!["setup"]);
            assert!(task.fallback_nas_deadline.is_none());

            // The next NAS message is an ordinary one on the connection.
            task.handle_uplink_nas_delivery(10, OctetString::from_slice(&nas))
                .await;
            assert_eq!(sent_setup_complete_669(&mut rls_rx), None);
        });
    }

    /// **#669**, TS 38.331 §5.3.3.4 via §5.3.13.7: an RRCSetup answering a resume
    /// from RRC_INACTIVE is a fallback too. The UE leaves RRC_INACTIVE for
    /// RRC_CONNECTED, discards its inactive context and its DRBs, and drops the
    /// NAS message the resume carried: the NAS resends its procedure's message
    /// on the fallback indication.
    ///
    /// Before, the setup was refused by the state machine (SetupComplete only
    /// from RRC_IDLE) after its configuration had been applied: the UE stayed in
    /// RRC_INACTIVE, half configured, until T319.
    #[test]
    fn an_rrc_setup_answering_a_resume_is_a_fallback_669() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            suspended_with_a_drb_671(&mut task, &mut nas_rx, &mut rls_rx).await;
            assert!(task.resume_proc.is_in_progress(), "precondition: resuming");
            assert!(
                task.initial_nas_pdu.is_some(),
                "precondition: the resume's NAS"
            );
            task.handle_downlink_rrc(1, RrcChannel::DlCcch, fallback_setup_669())
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Connected);
            assert!(!task.resume_proc.is_in_progress());
            assert!(task.inactive.is_none(), "the inactive context is discarded");
            assert!(task.as_security.is_none(), "and the AS security context");
            assert!(
                task.initial_nas_pdu.is_none(),
                "and the resume's NAS message"
            );
            assert_eq!(task.drb_sessions.sessions(), 0, "the DRBs are released");
            assert!(task.keyed_drbs.is_empty());
            assert_eq!(connection_notifications_669(&mut nas_rx), vec!["fallback"]);
            let nas = [0x7E, 0x00, 0x4C, 0x01];
            task.handle_uplink_nas_delivery(9, OctetString::from_slice(&nas))
                .await;
            assert_eq!(
                sent_setup_complete_669(&mut rls_rx),
                Some((2, nas.to_vec()))
            );
            assert_eq!(connection_notifications_669(&mut nas_rx), vec!["setup"]);
        });
    }

    /// **#669**, abuse: an RRCSetup that answers no request of this UE is not
    /// applied. In RRC_CONNECTED, and in RRC_INACTIVE with no resume in flight,
    /// the UE keeps its state, its tid and its context, sends nothing, and tells
    /// the NAS nothing.
    #[test]
    fn an_rrc_setup_answering_nothing_is_not_applied_669() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            while nas_rx.try_recv().is_ok() {}
            while rls_rx.try_recv().is_ok() {}
            task.handle_downlink_rrc(1, RrcChannel::DlCcch, fallback_setup_669())
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Connected);
            assert_eq!(
                task.rrc_setup_transaction_id,
                Some(0),
                "the tid is not taken"
            );
            assert!(task.as_security.is_some(), "the context is kept");
            assert!(next_uplink_rrc_opt(&mut rls_rx).is_none(), "nothing sent");
            assert!(connection_notifications_669(&mut nas_rx).is_empty());

            task.handle_downlink_rrc(1, RrcChannel::DlDcch, suspending_release(Some(30), vec![1]))
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Inactive);
            while nas_rx.try_recv().is_ok() {}
            while rls_rx.try_recv().is_ok() {}
            task.handle_downlink_rrc(1, RrcChannel::DlCcch, fallback_setup_669())
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Inactive);
            assert_eq!(
                task.rrc_setup_transaction_id,
                Some(0),
                "nor applied in RRC_INACTIVE"
            );
            assert!(task.inactive.is_some(), "the inactive context is kept");
            assert!(next_uplink_rrc_opt(&mut rls_rx).is_none(), "nothing sent");
            assert!(connection_notifications_669(&mut nas_rx).is_empty());
        });
    }

    /// **#669**, timeout: a NAS that never answers the fallback indication does
    /// not leave the UE in RRC_CONNECTED with no RRCSetupComplete. At the guard
    /// the connection is released locally and the NAS told the establishment
    /// failed; the next NAS message starts a new establishment, not a Complete.
    /// A second RRCSetup during the wait is not applied.
    #[test]
    fn a_fallback_the_nas_never_answers_is_released_locally_669() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            reestablishing_669(&mut task, &mut nas_rx, &mut rls_rx).await;
            task.handle_downlink_rrc(2, RrcChannel::DlCcch, fallback_setup_669())
                .await;
            assert_eq!(connection_notifications_669(&mut nas_rx), vec!["fallback"]);
            task.handle_downlink_rrc(2, RrcChannel::DlCcch, fallback_setup_669())
                .await;
            assert!(
                connection_notifications_669(&mut nas_rx).is_empty(),
                "not applied again"
            );

            task.check_guard_timers().await;
            assert_eq!(task.state_machine.state(), RrcState::Connected, "not yet");
            task.fallback_nas_deadline = Some(tokio::time::Instant::now());
            task.check_guard_timers().await;
            assert_eq!(task.state_machine.state(), RrcState::Idle);
            assert!(task.fallback_nas_deadline.is_none());
            assert_eq!(connection_notifications_669(&mut nas_rx), vec!["failure"]);
            while rls_rx.try_recv().is_ok() {}

            task.handle_uplink_nas_delivery(9, OctetString::from_slice(&[0x7E, 0x00, 0x41]))
                .await;
            assert_eq!(sent_setup_complete_669(&mut rls_rx), None);
        });
    }

    /// The connection notifications the RRC task sent the NAS (#603).
    fn connection_notifications_603(
        rx: &mut mpsc::Receiver<TaskMessage<NasMessage>>,
    ) -> Vec<&'static str> {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            match msg {
                TaskMessage::Message(NasMessage::RrcConnectionSetup) => out.push("setup"),
                TaskMessage::Message(NasMessage::RrcConnectionRelease) => out.push("release"),
                TaskMessage::Message(NasMessage::RrcConnectionSuspended) => out.push("suspended"),
                TaskMessage::Message(NasMessage::RrcConnectionResumed) => out.push("resumed"),
                _ => {}
            }
        }
        out
    }

    /// **#603** (review M1), TS 24.501 §5.3.1.4: the RRC task tells the NAS a
    /// suspend and a resume as such, not as a release and a new connection, so
    /// the NAS keeps the N1 connection's secure exchange across them. A release
    /// with no suspendConfig is still a release (the positive control).
    ///
    /// REVERT-VERIFIED: with the suspend sent as `RrcConnectionRelease`, this
    /// fails at "a suspend"; with the resume sent as `RrcConnectionSetup`, at "a
    /// resume".
    #[test]
    fn a_suspend_and_a_resume_reach_the_nas_as_such_603() {
        use nextgsim_rrc::procedures::rrc_resume::{encode_rrc_resume, fresh_rrc_resume_params};
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            let _ = connection_notifications_603(&mut nas_rx);
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, suspending_release(Some(30), vec![1]))
                .await;
            assert_eq!(
                connection_notifications_603(&mut nas_rx),
                vec!["suspended"],
                "a suspend"
            );

            task.handle_uplink_nas_delivery(2, OctetString::from_slice(&[0x7E, 0x00, 0x4D]))
                .await;
            while rls_rx.try_recv().is_ok() {}
            let resume = encode_rrc_resume(&fresh_rrc_resume_params(0, None).expect("params"))
                .expect("encode");
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&resume))
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Connected);
            assert_eq!(
                connection_notifications_603(&mut nas_rx),
                vec!["resumed"],
                "a resume"
            );
        });

        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            let _ = connection_notifications_603(&mut nas_rx);
            task.handle_rrc_release().await;
            assert_eq!(connection_notifications_603(&mut nas_rx), vec!["release"]);
        });
    }

    /// A UE given **no** `t380` fires no periodic RNAU, however long it waits.
    #[test]
    fn a_ue_with_no_t380_never_fires_a_periodic_rnau() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            let serving = task.serving_cell_identity();
            task.handle_downlink_rrc(
                1,
                RrcChannel::DlDcch,
                suspending_release(None, vec![serving]),
            )
            .await;
            while rls_rx.try_recv().is_ok() {}
            task.check_rnau(
                std::time::Instant::now() + std::time::Duration::from_secs(720 * 60 * 10),
            )
            .await;
            assert!(
                rls_rx.try_recv().is_err(),
                "an unconfigured t380 must never expire, or the UE resumes for no reason"
            );
        });
    }

    /// The typed release dispatch must not hijack other DL-DCCH messages.
    ///
    /// `decode_rrc_release` now runs before the nibble matcher, so if it accepted a
    /// reconfiguration the UE would silently go to RRC_IDLE on every DRB setup. Pinned
    /// because that failure would look like a network problem, not a dispatch bug.
    #[test]
    fn a_reconfiguration_is_not_dispatched_as_a_release() {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            build_drb_reconfiguration_params, encode_rrc_reconfiguration, DrbIntegrityProtection,
            DrbRlcMode,
        };
        // tid 2, deliberately: for a real UPER reconfiguration `bytes[1]` is IE
        // content, so an echo read from there cannot be the tid (issue #151).
        let reconfig = encode_rrc_reconfiguration(
            &build_drb_reconfiguration_params(
                2,
                1,
                1,
                4,
                &[9],
                true,
                DrbIntegrityProtection::Disabled,
                DrbRlcMode::Unacknowledged,
                None,
            )
            .expect("build"),
        )
        .expect("encode");
        assert!(
            matches!(
                dispatch_dl_dcch(&reconfig),
                Ok(DlDcchMessage::RrcReconfiguration(_))
            ),
            "an RRCReconfiguration must dispatch as one and NOT as an RRCRelease, or \
             the typed dispatch would release the UE on every DRB setup"
        );

        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            // Drain the establishment traffic so the next uplink message is the
            // answer to the reconfiguration.
            while rls_rx.try_recv().is_ok() {}
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&reconfig))
                .await;
            assert_eq!(
                task.state_machine.state(),
                RrcState::Connected,
                "a reconfiguration must leave the UE connected"
            );
            assert!(task.inactive.is_none());

            // And the acknowledgement echoes the tid the DECODED message carried.
            let (_, complete) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(
                complete.data(),
                &reconfiguration_complete_pdu(2)[..],
                "the RRCReconfigurationComplete must echo tid 2; reading the tid from \
                 bytes[1] would echo an IE content byte instead"
            );
        });
    }

    /// Issues #615 and #616: the DRB setup the gNB now sends is accepted. Every DRB
    /// carries its full `PDCP-Config`, and every RLC bearer its `rlc-Config` and
    /// `mac-LogicalChannelConfig`. The UE stays connected, acknowledges with the
    /// tid the message carried, and tells the NAS the session's user plane is up.
    /// Checked in both RLC modes, with two protected DRBs: the shape `establish_drb`
    /// sends under `sdap-dataplane` with `up-security`.
    ///
    /// What the UE does with these fields (#681) is checked by
    /// `a_drb_setup_configures_each_drbs_l2_entities_from_the_message_681`.
    #[test]
    fn a_drb_setup_carrying_its_layer_2_configuration_is_accepted_615_616() {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            build_multi_drb_reconfiguration_params, encode_rrc_reconfiguration,
            DrbIntegrityProtection, DrbRlcMode, DrbSpec,
        };

        for rlc_mode in [DrbRlcMode::Unacknowledged, DrbRlcMode::Acknowledged] {
            let spec = |drb_id, lcid, qfi, default_drb| DrbSpec {
                drb_id,
                lcid,
                qfis: vec![qfi],
                default_drb,
                sdap_header: true,
                integrity_protection: DrbIntegrityProtection::Enabled,
            };
            let reconfig = encode_rrc_reconfiguration(
                &build_multi_drb_reconfiguration_params(
                    1,
                    7,
                    &[spec(3, 6, 9, true), spec(17, 20, 1, false)],
                    rlc_mode,
                    None,
                )
                .expect("build"),
            )
            .expect("encode");

            let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(test_config(), 32);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                camped_connected_and_keyed(&mut task, &mut rls_rx).await;
                while rls_rx.try_recv().is_ok() {}
                while nas_rx.try_recv().is_ok() {}
                task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&reconfig))
                    .await;
                assert_eq!(
                    task.state_machine.state(),
                    RrcState::Connected,
                    "{rlc_mode:?}: the UE must stay connected"
                );
                let (_, complete) = next_uplink_rrc(&mut rls_rx);
                assert_eq!(
                    complete.data(),
                    &reconfiguration_complete_pdu(1)[..],
                    "{rlc_mode:?}: acknowledged, with the message's tid"
                );
                let indications: Vec<(u8, bool)> = std::iter::from_fn(|| nas_rx.try_recv().ok())
                    .filter_map(|m| match m {
                        TaskMessage::Message(NasMessage::UserPlaneIndication {
                            psi,
                            established,
                        }) => Some((psi, established)),
                        _ => None,
                    })
                    .collect();
                assert_eq!(
                    indications,
                    vec![(7, true)],
                    "{rlc_mode:?}: PSI 7's user plane is up"
                );
            });
        }
    }

    /// The DRB setup `establish_drb` sends under `sdap-dataplane`: two DRBs of
    /// PSI 7 in RLC `mode`, as (the message, its RadioBearerConfig and
    /// CellGroupConfig bytes).
    fn two_drb_setup_681(
        mode: nextgsim_rrc::procedures::rrc_reconfiguration::DrbRlcMode,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            build_multi_drb_reconfiguration_params, encode_rrc_reconfiguration,
            DrbIntegrityProtection, DrbSpec,
        };
        let spec = |drb_id, lcid, qfi, default_drb| DrbSpec {
            drb_id,
            lcid,
            qfis: vec![qfi],
            default_drb,
            sdap_header: true,
            integrity_protection: DrbIntegrityProtection::Enabled,
        };
        let params = build_multi_drb_reconfiguration_params(
            1,
            7,
            &[spec(3, 6, 9, true), spec(17, 20, 1, false)],
            mode,
            None,
        )
        .expect("build");
        let rbc = params
            .radio_bearer_config
            .clone()
            .expect("a RadioBearerConfig");
        let mcg = params.master_cell_group.clone().expect("a CellGroupConfig");
        (
            encode_rrc_reconfiguration(&params).expect("encode"),
            rbc,
            mcg,
        )
    }

    /// The `ConfigureDrbL2` messages on the RLS channel, by DRB, checked against
    /// what the gNB stated: RLC AM at 12 bits with the default parameters, the
    /// default PDCP configuration, and the logical channel of
    /// `drb_logical_channel_config`. Also checks that each DRB is configured
    /// before it is keyed, since the keys create the PDCP entity.
    fn assert_configured_as_stated_681(msgs: &[RlsMessage], what: &str) {
        use nextgsim_rrc::procedures::DrbRlcMode;
        let mut configured = Vec::new();
        for msg in msgs {
            match msg {
                RlsMessage::ConfigureDrbL2 {
                    drb_id,
                    pdcp,
                    rlc,
                    logical_channel,
                } => {
                    let rlc = rlc.expect("an rlc-Config");
                    assert_eq!(rlc.mode, DrbRlcMode::Acknowledged, "{what}: DRB {drb_id}");
                    assert_eq!(rlc.sn_size, Some(nextgsim_rlc::SnSize::Sn12));
                    assert_eq!(rlc.parameters, nextgsim_rlc::RlcAmConfig::default());
                    let other = nextgsim_pdcp::PdcpConfig {
                        sn_size: nextgsim_pdcp::PdcpSnSize::Sn18,
                        discard_timer_ms: None,
                        t_reordering_ms: None,
                        sn_gap_report: true,
                    };
                    assert_eq!(
                        pdcp.expect("a pdcp-Config").apply_to(other),
                        nextgsim_pdcp::PdcpConfig::default(),
                        "{what}: DRB {drb_id}"
                    );
                    assert_eq!(logical_channel.expect("a logical channel").priority, 13);
                    configured.push(*drb_id);
                }
                #[cfg(feature = "up-security")]
                RlsMessage::InstallDrbSecurity { drb_id, .. } => assert!(
                    configured.contains(drb_id),
                    "{what}: DRB {drb_id} keyed before it was configured"
                ),
                _ => {}
            }
        }
        assert_eq!(configured, vec![3, 17], "{what}");
    }

    /// #681: the UE configures each DRB's L2 entities from the DRB setup, not from
    /// its own `rlc_am_psis`, which here lists no session: the gNB's AM reaches
    /// the RLS task for both DRBs, with the PDCP and logical channel
    /// configuration.
    #[test]
    fn a_drb_setup_configures_each_drbs_l2_entities_from_the_message_681() {
        use nextgsim_rrc::procedures::rrc_reconfiguration::DrbRlcMode;
        let (reconfig, _, _) = two_drb_setup_681(DrbRlcMode::Acknowledged);
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        assert!(task_base.config.rlc_am_psis.is_empty());
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            while rls_rx.try_recv().is_ok() {}
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&reconfig))
                .await;
        });
        let msgs: Vec<RlsMessage> = std::iter::from_fn(|| rls_rx.try_recv().ok())
            .filter_map(|m| match m {
                TaskMessage::Message(m) => Some(m),
                _ => None,
            })
            .collect();
        assert_configured_as_stated_681(&msgs, "reconfiguration");
    }

    /// #681: the same on the path a handover command's and an RRCResume's
    /// `radioBearerConfig` take.
    #[test]
    fn a_handover_or_resume_bearer_configuration_configures_the_drbs_l2_entities_681() {
        use nextgsim_rrc::procedures::rrc_reconfiguration::DrbRlcMode;
        let (_, rbc, mcg) = two_drb_setup_681(DrbRlcMode::Acknowledged);
        let rbc: RadioBearerConfig = decode_rrc(&rbc).expect("a RadioBearerConfig");
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            while rls_rx.try_recv().is_ok() {}
            task.apply_radio_bearer_config(&rbc, Some(&mcg), false)
                .await;
        });
        let msgs: Vec<RlsMessage> = std::iter::from_fn(|| rls_rx.try_recv().ok())
            .filter_map(|m| match m {
                TaskMessage::Message(m) => Some(m),
                _ => None,
            })
            .collect();
        assert_configured_as_stated_681(&msgs, "radioBearerConfig");
    }

    /// The positive control for the crossing test: a UE **inside** its area does not
    /// RNAU. Without it, a `check_rnau` that fired unconditionally would pass above.
    #[test]
    fn staying_inside_the_notification_area_triggers_no_rnau() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            let serving = task.serving_cell_identity();
            task.handle_downlink_rrc(
                1,
                RrcChannel::DlDcch,
                suspending_release(None, vec![serving]),
            )
            .await;
            while rls_rx.try_recv().is_ok() {}

            task.perform_cycle().await;

            assert!(
                rls_rx.try_recv().is_err(),
                "a UE inside its RAN Notification Area must send nothing, or the area \
                 serves no purpose"
            );
            assert_eq!(task.state_machine.state(), RrcState::Inactive);
        });
    }

    // ========================================================================
    // User-plane security (issue #32)
    // ========================================================================

    /// #32, criterion 3 and 6 on the UE side: a reconfiguration carrying
    /// `PDCP-Config.drb.integrityProtection` makes the UE key its DRB from
    /// `K_UPenc`/`K_UPint`, and one without it does not.
    ///
    /// Reads what the task put on the RLS channel, not what it decided: the whole
    /// point of the signalling is that the UE acts on the gNB's IE.
    #[cfg(feature = "up-security")]
    #[test]
    fn a_reconfiguration_signalling_integrity_keys_the_ues_drb() {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            build_drb_reconfiguration_params, encode_rrc_reconfiguration, DrbIntegrityProtection,
            DrbRlcMode,
        };

        // The keys the UE derives are the ones the gNB derives, so a mismatch here
        // would be a mismatch on the wire.
        let ctx = AsSecurityContext::derive_from_kgnb(
            &[0x5A; 32],
            CipheringAlgorithm::Nea2,
            IntegrityAlgorithm::Nia2,
            0x1234,
        );

        for (signalled, expect_mac_i) in [
            (DrbIntegrityProtection::Enabled, true),
            (DrbIntegrityProtection::Disabled, false),
        ] {
            let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(test_config(), 32);
            let mut task = RrcTask::new(task_base);
            task.set_as_security_context(ctx.clone());
            // Cell 1 is the serving cell, so the DL-DCCH is not discarded as
            // arriving from a non-active cell. Needed because this drives the real
            // `handle_downlink_rrc` entry point (and therefore the typed dispatch)
            // rather than the reconfiguration handler directly.
            task.serving_cell_id = Some(1);

            // PSI 7 with DRB identity 3: deliberately DIFFERENT numbers. With the
            // two equal (as this simulator's one-DRB-per-session convention makes
            // them in production) a UE that read the DRB identity as the PSI would be
            // indistinguishable from one that read the SDAP config -- a revert round
            // proved exactly that when this test used 7 for both.
            let params = build_drb_reconfiguration_params(
                0,
                7,
                3,
                10,
                &[9],
                true,
                signalled,
                DrbRlcMode::Unacknowledged,
                None,
            )
            .expect("build the reconfiguration");
            let pdu = OctetString::from_slice(
                &encode_rrc_reconfiguration(&params).expect("encode the reconfiguration"),
            );

            run_async(async {
                task.handle_downlink_rrc(1, RrcChannel::DlDcch, pdu).await;
            });

            let mut installed = None;
            while let Ok(msg) = rls_rx.try_recv() {
                // `drb_id` is ignored here and asserted through `security.bearer` below,
                // which is derived from it (DRB identity minus one) -- so a wrong
                // `drb_id` would have to be accompanied by a matching wrong `bearer` to
                // pass, and the two come from the same value.
                if let TaskMessage::Message(RlsMessage::InstallDrbSecurity {
                    psi,
                    drb_id: _,
                    security,
                }) = msg
                {
                    installed = Some((psi, security));
                }
            }
            let (psi, security) = installed
                .unwrap_or_else(|| panic!("{signalled:?}: the UE must key its DRB either way"));
            assert_eq!(
                psi, 7,
                "the PSI comes from the DRB's SDAP config, which is what keys the                  UE's PDCP and RLC entities"
            );
            let security = security.expect("a binding, since ciphering is always keyed");
            assert_eq!(
                security.security.integrity_protected(),
                expect_mac_i,
                "{signalled:?}: the UE must follow the gNB's integrityProtection IE"
            );
            assert_eq!(
                security.bearer, 2,
                "BEARER is the DRB identity minus one -- 3 - 1, not the PSI's 7 - 1"
            );
            assert_eq!(
                security.tx_direction,
                nextgsim_pdcp::DIRECTION_UPLINK,
                "a UE transmits uplink; the wrong bit fails every MAC with no other symptom"
            );

            // And it must be keyed with K_UPenc/K_UPint, NOT the RRC pair. Asserted
            // through behaviour because `UpSecurity` keeps its keys private (which is
            // the point): the installed binding must produce the same octets as one
            // built from the UP keys, and different octets from the RRC pair.
            //
            // A revert round that passed `k_rrc_enc`/`k_rrc_int` here stayed green
            // against every other test, including the end-to-end one -- which installs
            // its bindings directly and so never exercises this choice at all.
            let reference = nextgsim_pdcp::UpSecurity::new(
                ctx.k_up_enc,
                ctx.k_up_int,
                ctx.ciphering_algorithm.id(),
                signalled_integrity_alg(&ctx, signalled),
            )
            .expect("legal ids");
            let wrong_keys = nextgsim_pdcp::UpSecurity::new(
                ctx.k_rrc_enc,
                ctx.k_rrc_int,
                ctx.ciphering_algorithm.id(),
                signalled_integrity_alg(&ctx, signalled),
            )
            .expect("legal ids");
            let header = [0x80u8, 0x01];
            let sample = b"user-plane-packet";
            assert_eq!(
                security
                    .security
                    .protect(1, 2, nextgsim_pdcp::DIRECTION_UPLINK, &header, sample),
                reference.protect(1, 2, nextgsim_pdcp::DIRECTION_UPLINK, &header, sample),
                "{signalled:?}: the DRB must be keyed with K_UPenc/K_UPint"
            );
            assert_ne!(
                security
                    .security
                    .protect(1, 2, nextgsim_pdcp::DIRECTION_UPLINK, &header, sample),
                wrong_keys.protect(1, 2, nextgsim_pdcp::DIRECTION_UPLINK, &header, sample),
                "{signalled:?}: and NOT with the RRC keys, which are a different pair"
            );
        }
    }

    /// The NIA identity a DRB signalled `signalled` should be keyed with.
    #[cfg(feature = "up-security")]
    fn signalled_integrity_alg(
        ctx: &AsSecurityContext,
        signalled: nextgsim_rrc::procedures::rrc_reconfiguration::DrbIntegrityProtection,
    ) -> Option<u8> {
        use nextgsim_rrc::procedures::rrc_reconfiguration::DrbIntegrityProtection;
        match signalled {
            DrbIntegrityProtection::Enabled => Some(ctx.integrity_algorithm.id()),
            DrbIntegrityProtection::Disabled => None,
        }
    }

    /// The UE and the gNB derive **identical** user-plane keys from one `KgNB`, and
    /// they differ from the RRC pair.
    ///
    /// Criterion 6 in its literal form: `K_UPenc`/`K_UPint` now exist on the UE at
    /// all, and they are not the RRC keys under another name — which is what a
    /// distinguisher passed wrong would produce.
    #[test]
    fn the_ue_derives_the_same_user_plane_keys_as_the_gnb() {
        use nextgsim_crypto::kdf::{derive_rrc_up_key, AlgorithmTypeDistinguisher};
        let kgnb = [0x5A; 32];
        let ctx = AsSecurityContext::derive_from_kgnb(
            &kgnb,
            CipheringAlgorithm::Nea2,
            IntegrityAlgorithm::Nia2,
            0x1234,
        );
        // The gNB's own calls, from `activate_as_security`.
        assert_eq!(
            ctx.k_up_enc,
            derive_rrc_up_key(&kgnb, AlgorithmTypeDistinguisher::UpEnc, 2),
            "K_UPenc must match the gNB's derivation, or nothing deciphers"
        );
        assert_eq!(
            ctx.k_up_int,
            derive_rrc_up_key(&kgnb, AlgorithmTypeDistinguisher::UpInt, 2),
            "K_UPint must match the gNB's derivation, or every MAC fails"
        );
        assert_ne!(
            ctx.k_up_enc, ctx.k_rrc_enc,
            "the UP and RRC ciphering keys use different distinguishers"
        );
        assert_ne!(ctx.k_up_int, ctx.k_rrc_int, "and so do the integrity keys");
        assert_ne!(
            ctx.k_up_enc, ctx.k_up_int,
            "and the UP pair is not one key used twice"
        );
    }

    /// On camping, the RRC task reports the radio's available PLMNs to NAS in
    /// ActiveCellChanged (issue #49, TS 23.122 §4.4.3) — the production caller
    /// of CellSelector::available_plmns — so NAS selects over the real radio
    /// rather than a hardcoded home-PLMN list.
    #[test]
    fn test_active_cell_changed_reports_available_plmns() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            task.handle_signal_changed(1, -60).await;
            task.perform_cycle().await; // camps on cell 1 → emits ActiveCellChanged

            let mut reported: Option<Vec<CellPlmn>> = None;
            while let Ok(msg) = nas_rx.try_recv() {
                if let TaskMessage::Message(NasMessage::ActiveCellChanged {
                    available_plmns, ..
                }) = msg
                {
                    reported = Some(available_plmns);
                }
            }
            let reported = reported.expect("ActiveCellChanged emitted on camp");
            assert!(
                !reported.is_empty(),
                "available PLMNs reported to NAS for selection (TS 23.122 §4.4.3)"
            );
        });
    }

    /// The RRC task reports the serving cell's PCI and level to NAS (issue #46),
    /// which is what an LPP E-CID positioning report is made of. Before this the NAS
    /// task had no measurements at all, so a `ProvideLocationInformation` could only
    /// have carried invented ones.
    #[test]
    fn test_serving_cell_measurement_is_reported_to_nas() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            // The report comes from the CONNECTED-state measurement cycle, which is
            // also when an LPP request can arrive (it travels over NAS).
            camp_and_request(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(
                1,
                RrcChannel::DlCcch,
                OctetString::from_slice(&GOLDEN_RRC_SETUP_SRB1_TID0),
            )
            .await;
            assert_eq!(task.state_machine.state(), RrcState::Connected);

            task.handle_signal_changed(1, -71).await;
            task.perform_cycle().await;

            let mut reported = None;
            while let Ok(msg) = nas_rx.try_recv() {
                if let TaskMessage::Message(NasMessage::ServingCellMeasurement {
                    phys_cell_id,
                    rsrp_dbm,
                }) = msg
                {
                    reported = Some((phys_cell_id, rsrp_dbm));
                }
            }
            assert_eq!(
                reported,
                Some((1, -71)),
                "the camped cell's id doubles as its PCI, and the level is the one RLS \
                 reported"
            );
        });
    }

    /// The report goes out on a CHANGE, not once per RRC cycle: an unchanged serving
    /// cell would otherwise put a message on the NAS channel every 2.5 s forever.
    #[test]
    fn test_serving_cell_measurement_is_not_repeated_unchanged() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            camp_and_request(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(
                1,
                RrcChannel::DlCcch,
                OctetString::from_slice(&GOLDEN_RRC_SETUP_SRB1_TID0),
            )
            .await;

            let count_reports = |rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<NasMessage>>| {
                let mut n = 0;
                while let Ok(msg) = rx.try_recv() {
                    if matches!(
                        msg,
                        TaskMessage::Message(NasMessage::ServingCellMeasurement { .. })
                    ) {
                        n += 1;
                    }
                }
                n
            };

            task.handle_signal_changed(1, -71).await;
            task.perform_cycle().await;
            assert_eq!(
                count_reports(&mut nas_rx),
                1,
                "the first measurement is sent"
            );

            // Two more cycles with the level unchanged.
            task.perform_cycle().await;
            task.perform_cycle().await;
            assert_eq!(
                count_reports(&mut nas_rx),
                0,
                "an unchanged measurement is not re-sent"
            );

            // A changed level IS sent, so the suppression is a comparison and not a
            // one-shot latch.
            task.handle_signal_changed(1, -80).await;
            task.perform_cycle().await;
            assert_eq!(count_reports(&mut nas_rx), 1, "a changed level is sent");
        });
    }

    /// The RRC task also reports the CAMPED cell's own PLMN (issue #49), which is
    /// what makes the registered PLMN knowable — it used to be recorded as the
    /// configured home PLMN unconditionally, which is why `PlmnSelector` could never
    /// tell an HPLMN from a VPLMN.
    #[test]
    fn test_active_cell_changed_reports_the_serving_cell_plmn() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            task.handle_signal_changed(1, -60).await;
            task.perform_cycle().await;

            let mut serving: Option<Option<CellPlmn>> = None;
            while let Ok(msg) = nas_rx.try_recv() {
                if let TaskMessage::Message(NasMessage::ActiveCellChanged {
                    serving_plmn, ..
                }) = msg
                {
                    serving = Some(serving_plmn);
                }
            }
            let serving = serving
                .expect("ActiveCellChanged emitted on camp")
                .expect("a camped cell has read SIB1, so its PLMN is known");
            // The camped cell broadcasts the configured PLMN in this fixture, so the
            // value is checkable rather than merely present.
            let expected = crate::rrc::cell_selection::Plmn::new(
                test_config().hplmn.mcc,
                test_config().hplmn.mnc,
                test_config().hplmn.long_mnc,
            );
            assert_eq!(
                serving, expected,
                "the reported serving PLMN must be the one the cell broadcast"
            );
        });
    }

    /// nextgsim#974: NAS learns the cell the UE is on, in RRC_IDLE too, once per change,
    /// and that it has none.
    #[test]
    fn nas_learns_the_serving_cell_when_it_changes() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        let mut reported = || {
            let mut cells = Vec::new();
            while let Ok(msg) = nas_rx.try_recv() {
                if let TaskMessage::Message(NasMessage::ServingCell { cell }) = msg {
                    cells.push(cell);
                }
            }
            cells
        };

        run_async(async {
            task.report_serving_cell().await;
            assert!(reported().is_empty(), "no cell yet");
            task.handle_signal_changed(1, -60).await;
            task.perform_cycle().await;
            task.perform_cycle().await;
            let expected = crate::nas::lcs::ServingCell {
                tai: task.get_current_tai().encode(),
                nci: task.cell_selector.get_cell(1).expect("cell 1").sib1.nci as u64,
            };
            assert_eq!(task.state_machine.state(), RrcState::Idle);
            assert_eq!(reported(), [Some(expected)], "once");
            task.serving_cell_id = None;
            task.report_serving_cell().await;
            assert_eq!(reported(), [None]);
        });
    }

    /// `SetSelectedPlmn` makes the NAS selection drive cell selection (issue #49):
    /// after it, the RRC selector searches for the chosen PLMN and no longer for the
    /// configured home one.
    #[test]
    fn test_set_selected_plmn_redirects_cell_selection() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        let home = crate::rrc::cell_selection::Plmn::new(
            test_config().hplmn.mcc,
            test_config().hplmn.mnc,
            test_config().hplmn.long_mnc,
        );
        assert_eq!(
            task.cell_selector.selected_plmn(),
            Some(home),
            "RrcTask::new pins the configured home PLMN"
        );

        // A different PLMN, as automatic selection would choose after a rejection.
        let chosen = crate::rrc::cell_selection::Plmn::new(262, 30, true);
        task.cell_selector.set_selected_plmn(Some(chosen));
        assert_eq!(
            task.cell_selector.selected_plmn(),
            Some(chosen),
            "cell selection must now search for the PLMN NAS chose"
        );
    }

    /// #1107: a NAS that waits for the result of its PLMN selection hears of the next cell
    /// selection, once: also of the same cell, and when no cell of that PLMN is suitable.
    #[test]
    fn the_selection_of_a_plmn_has_one_result_1107() {
        let config = test_config();
        let home = CellPlmn::new(config.hplmn.mcc, config.hplmn.mnc, config.hplmn.long_mnc);
        let (none, other) = (CellPlmn::new(310, 410, true), CellPlmn::new(262, 30, true));
        for (plmn, is_result_wanted, expected) in [
            (other, true, vec![CellCategory::AcceptableCell]),
            (other, false, vec![]),
            (home, true, vec![CellCategory::SuitableCell]),
        ] {
            let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) =
                UeTaskBase::new(test_config(), 64);
            let mut task = RrcTask::new(task_base);
            let mut reports = || {
                std::iter::from_fn(|| nas_rx.try_recv().ok())
                    .filter_map(|message| match message {
                        TaskMessage::Message(NasMessage::ActiveCellChanged {
                            cell_category,
                            ..
                        }) => Some(cell_category),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            };
            run_async(async {
                task.cell_selector.set_selected_plmn(Some(none));
                task.handle_signal_changed(1, -60).await;
                task.force_cell_selection_now();
                task.perform_cycle().await;
                assert_eq!(reports(), [CellCategory::AcceptableCell], "it camps");

                let (tx, rx) = mpsc::channel(4);
                let message = RrcMessage::SetSelectedPlmn {
                    plmn,
                    is_result_wanted,
                };
                tx.send(TaskMessage::Message(message)).await.unwrap();
                tx.send(TaskMessage::Shutdown).await.unwrap();
                task.run(rx).await;
                for _ in 0..3 {
                    task.force_cell_selection_now();
                    task.perform_cycle().await;
                }
                assert_eq!(reports(), expected, "{plmn}, wanted: {is_result_wanted}");
            });
        }
    }

    /// T300 establishment guard (issue #30, TS 38.331 §5.3.3.2 / §5.3.3.4):
    /// started when the RRCSetupRequest is sent, stopped when RRCSetup arrives.
    #[test]
    fn test_t300_started_on_setup_request_stopped_on_rrc_setup() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            assert!(
                !task.t300_running(),
                "T300 not running before establishment"
            );

            camp_and_request(&mut task, &mut rls_rx).await;
            assert!(
                task.t300_running(),
                "T300 started when the RRCSetupRequest is sent"
            );

            // RRCSetup arrives → Connected, T300 stopped.
            task.handle_downlink_rrc(
                1,
                RrcChannel::DlCcch,
                OctetString::from_slice(&GOLDEN_RRC_SETUP_SRB1_TID0),
            )
            .await;
            assert_eq!(task.state_machine.state(), RrcState::Connected);
            assert!(
                !task.t300_running(),
                "T300 stopped when RRCSetup is received"
            );
        });
    }

    /// T300 expiry (issue #30, TS 38.331 §5.3.3.2): abandons the establishment
    /// attempt — the guard clears, the pending initial NAS is dropped, the RRC
    /// stays in RRC_IDLE, and NAS is told of the establishment failure.
    #[test]
    fn test_t300_expiry_aborts_establishment_and_notifies_nas() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            camp_and_request(&mut task, &mut rls_rx).await;
            assert!(task.t300_running());
            assert!(
                task.initial_nas_pdu.is_some(),
                "initial NAS pending during establishment"
            );

            task.on_t300_expiry().await;

            assert!(!task.t300_running(), "T300 cleared on expiry");
            assert!(
                task.initial_nas_pdu.is_none(),
                "pending initial NAS dropped on expiry"
            );
            assert_eq!(
                task.state_machine.state(),
                RrcState::Idle,
                "RRC stays Idle (establishment never left Idle)"
            );

            let mut got_failure = false;
            while let Ok(msg) = nas_rx.try_recv() {
                if let TaskMessage::Message(NasMessage::RrcEstablishmentFailure) = msg {
                    got_failure = true;
                }
            }
            assert!(
                got_failure,
                "NAS informed of RrcEstablishmentFailure on T300 expiry"
            );
        });
    }

    /// T300 is also stopped when the establishment attempt ends by RRCReject or
    /// by an upper-layer abort (TS 38.331 §5.3.3.2), not only on RRCSetup — so
    /// no spurious expiry fires afterwards.
    #[test]
    fn test_t300_stopped_on_reject_and_local_release() {
        // RRCReject (DL-CCCH msg type 0x01) stops T300.
        {
            let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(test_config(), 32);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                camp_and_request(&mut task, &mut rls_rx).await;
                assert!(task.t300_running());
                task.handle_downlink_rrc(1, RrcChannel::DlCcch, OctetString::from_slice(&[0x01]))
                    .await;
                assert!(!task.t300_running(), "T300 stopped on RRCReject");
            });
        }
        // Upper-layer abort (LocalReleaseConnection) stops T300.
        {
            let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(test_config(), 32);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                camp_and_request(&mut task, &mut rls_rx).await;
                assert!(task.t300_running());
                task.handle_local_release_connection(false).await;
                assert!(
                    !task.t300_running(),
                    "T300 stopped on upper-layer establishment abort"
                );
            });
        }
    }

    /// nextgsim #275: after a local release the RLS layer reports its cells
    /// under new IDs (fresh STI). The UE camps on the rediscovered cell, so the
    /// next NAS message opens a new RRC connection on it (an RRCSetupRequest,
    /// hence a new Initial UE Message) instead of failing with "no serving cell".
    #[test]
    fn after_a_local_release_the_next_nas_message_opens_a_new_connection() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camp_and_request(&mut task, &mut rls_rx).await;
            task.handle_local_release_connection(false).await;
            assert_eq!(task.state_machine.state(), RrcState::Idle);
            while rls_rx.try_recv().is_ok() {}

            // The same gNB, rediscovered under a new cell ID.
            task.handle_signal_changed(0, -60).await;
            task.perform_cycle().await;
            assert_eq!(
                task.serving_cell_id,
                Some(0),
                "camped on the rediscovered cell"
            );

            let nas = vec![0x7E, 0x00, 0x41, 0x79, 0x00, 0x0D];
            task.handle_uplink_nas_delivery(2, OctetString::from_slice(&nas))
                .await;
            let (ch, _) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(ch, RrcChannel::UlCcch, "a fresh RRCSetupRequest");
        });
    }

    // ========================================================================
    // Conditional handover (issue #20, TS 38.331 §5.3.5.13)
    // ========================================================================

    use crate::rrc::TriggeringCell;
    use nextgsim_common::config::EutraNeighbourConfig;
    use nextgsim_rrc::procedures::conditional_handover::{
        encode_cho_config, A3Offset, ChoCandidateCell, ChoCondition, ChoConfig,
        ChoTargetCellConfig, EventA3Condition, Hysteresis, TimeToTrigger,
    };
    use nextgsim_rrc::procedures::scell_config::{encode_scell_config, ScellConfig};

    /// A container arming one A3 candidate on cell 2 with no time-to-trigger,
    /// wrapped in the DL-DCCH envelope the UE's reconfiguration handler expects.
    fn cho_reconfiguration_pdu(transaction_id: u8, target_pci: u16) -> OctetString {
        let config = ChoConfig {
            config_id: 3,
            candidate_cells: vec![ChoCandidateCell {
                candidate_index: 0,
                condition: ChoCondition::EventA3(EventA3Condition {
                    a3_offset: A3Offset::new(3.0).unwrap(),
                    hysteresis: Hysteresis::new(1.0).unwrap(),
                    time_to_trigger: TimeToTrigger::Ms0,
                    use_rsrp: true,
                }),
                target_cell: ChoTargetCellConfig {
                    phys_cell_id: target_pci,
                    ssb_frequency_arfcn: 620000,
                    ssb_subcarrier_spacing_khz: 30,
                    nr_cell_identity: None,
                    plmn_identity: None,
                    rrc_reconfiguration: None,
                },
                priority: 0,
            }],
            max_candidate_cells: None,
            report_cho_execution: false,
            predictive_ho_enabled: false,
            ai_model_id: None,
        };

        let mut pdu = vec![SIM_RECONFIGURATION_WITH_CHO, transaction_id];
        pdu.extend_from_slice(&encode_cho_config(&config).expect("encode CHO container"));
        OctetString::from_slice(&pdu)
    }

    /// Camps, connects (golden RRCSetup) and returns with the UE in Connected on
    /// cell 1 at -90 dBm.
    async fn connect_on_cell_one(
        task: &mut RrcTask,
        rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
    ) {
        camp_and_request(task, rls_rx).await;
        task.handle_downlink_rrc(
            1,
            RrcChannel::DlCcch,
            OctetString::from_slice(&GOLDEN_RRC_SETUP_SRB1_TID0),
        )
        .await;
        assert_eq!(task.state_machine.state(), RrcState::Connected);
        // Drain the RRCSetupComplete so a test can read the next uplink message
        // as the answer to what it sends.
        let _setup_complete = next_uplink_rrc(rls_rx);
        task.handle_signal_changed(1, -90).await;
    }

    // ========================================================================
    // Inter-RAT measurement source (issue #113, TS 38.331 §5.5.4.8/.9)
    // ========================================================================

    /// The whole point of #113: a B1 event that enters from the UE's *configured*
    /// inter-RAT neighbour list, with no test call to `update_eutra_measurement`
    /// and no test-installed measurement configuration either — the B1 `measId`
    /// comes from `setup_default_measurements` because the list is non-empty.
    #[test]
    fn a_b1_event_enters_from_the_configured_inter_rat_neighbours() {
        let mut config = test_config();
        config.eutra_b1_threshold_dbm = -100;
        config.eutra_neighbours = vec![
            EutraNeighbourConfig {
                earfcn: 1850,
                pci: 42,
                rsrp_dbm: -95, // -95 - 1 > -100: over the bar
                cell_individual_offset_db: 0,
                frequency_offset_db: 0,
            },
            EutraNeighbourConfig {
                earfcn: 1850,
                pci: 43,
                rsrp_dbm: -115, // well below it
                cell_individual_offset_db: 0,
                frequency_offset_db: 0,
            },
        ];
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(config, 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connect_on_cell_one(&mut task, &mut rls_rx).await;
            // Two cycles: the first starts the 640 ms time-to-trigger run.
            task.perform_cycle().await;
            task.measurement_manager
                .add_config(zero_ttt_b1_config(&task.task_base.config));
            task.perform_cycle().await;

            assert_eq!(
                task.measurement_manager
                    .triggered_cells(ZERO_TTT_B1_MEAS_ID),
                vec![TriggeringCell::Eutra(EutraCellKey::new(1850, 42))],
                "the stronger configured neighbour crossed b1-ThresholdEUTRA; \
                 the weaker one did not"
            );
        });
    }

    /// A `measId` copy of the default B1 configuration with the time-to-trigger
    /// removed, so a test does not have to sleep 640 ms. The *measurement source*
    /// is still the configuration, which is what #113 is about; only the
    /// trigger timing is shortened.
    const ZERO_TTT_B1_MEAS_ID: u8 = 20;

    fn zero_ttt_b1_config(config: &UeConfig) -> MeasConfig {
        MeasConfig {
            meas_id: ZERO_TTT_B1_MEAS_ID,
            meas_object_id: 2,
            report_config_id: 2,
            quantity: crate::rrc::measurement::MeasQuantity::SsRsrp,
            trigger_config: ReportTriggerConfig {
                trigger_type: ReportTriggerType::Event(MeasEventType::B1),
                threshold: Some(config.eutra_b1_threshold_dbm),
                threshold1: None,
                threshold2: None,
                a3_offset: None,
                a6_offset: None,
                hysteresis: 2,
                time_to_trigger: 0,
            },
            report_amount: 0,
            report_interval: 0,
            max_report_cells: 4,
        }
    }

    // ========================================================================
    // A signalled `measConfig` (issue #170). The gNB's A3 margin was previously
    // unreachable: `RRCReconfiguration.measConfig` was hardcoded `None`, so the
    // UE's reporting trigger ran off the local default below and the gNB decided
    // handovers on its own number.
    // ========================================================================

    /// The A3 `measConfig` a gNB signals, with a margin no default in this tree
    /// holds — so a UE that ignored the wire and kept its own default could not
    /// pass the assertions below.
    fn signalled_a3(offset_db: f64, hysteresis_db: f64) -> AsnMeasConfig {
        use nextgsim_rrc::procedures::meas_config::{build_a3_meas_config, A3MeasConfigParams};
        build_a3_meas_config(&A3MeasConfigParams {
            meas_id: 1,
            meas_object_id: 1,
            report_config_id: 1,
            ssb_frequency_arfcn: 632_628,
            ssb_subcarrier_spacing_khz: 30,
            a3_offset_db: offset_db,
            hysteresis_db,
            time_to_trigger_ms: 320,
            report_interval_ms: 1024,
            report_amount: Some(4),
            max_report_cells: 2,
        })
        .expect("a signallable margin")
    }

    /// A received `measConfig` REPLACES the UE's local default under `measId` 1,
    /// and the numbers it installs are the signalled ones in the signalled units.
    ///
    /// The precondition is asserted first, so this cannot pass by the default
    /// happening to equal the signalled value.
    #[test]
    fn a_signalled_meas_config_replaces_the_ue_local_a3_default() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        task.setup_default_measurements();

        assert_eq!(
            task.a3_margin(1),
            Some((6, 2)),
            "precondition: the UE's OWN default is 3 dB (6 half-dB) offset / 1 dB (2 half-dB) \
             hysteresis -- which is what the signalled configuration must replace"
        );
        let before = task.measurement_manager.config_count();

        let installed = task.apply_signalled_meas_config(&signalled_a3(11.0, 4.5));

        assert_eq!(installed, 1, "one A3 binding was signalled");
        assert_eq!(
            task.a3_margin(1),
            Some((22, 9)),
            "the gNB's 11 dB (22 half-dB) offset and 4.5 dB (9 half-dB) hysteresis must now be \
             what the UE evaluates"
        );
        assert_eq!(
            task.measurement_manager.config_count(),
            before,
            "measId 1 is MODIFIED, not added beside the default -- two A3 measIds \
             would have the looser of the two decide when the UE reported"
        );
        // The rest of the signalled configuration lands too, not just the margin.
        let config = task
            .measurement_manager
            .config(1)
            .expect("installed under measId 1");
        assert_eq!(config.trigger_config.time_to_trigger, 320);
        assert_eq!(config.report_interval, 1024);
        assert_eq!(config.report_amount, 4);
        assert_eq!(config.max_report_cells, 2);
    }

    /// `reportAmount: infinity` is `None` on the wire and 0 in the UE's runtime,
    /// which is what its own doc calls infinite. Without this the `unwrap_or(0)`
    /// could be `unwrap_or(8)` and nothing would notice until a UE stopped
    /// reporting after eight.
    #[test]
    fn an_infinite_report_amount_installs_as_zero() {
        use nextgsim_rrc::procedures::meas_config::{build_a3_meas_config, A3MeasConfigParams};

        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        let signalled = build_a3_meas_config(&A3MeasConfigParams {
            meas_id: 1,
            meas_object_id: 1,
            report_config_id: 1,
            ssb_frequency_arfcn: 632_628,
            ssb_subcarrier_spacing_khz: 30,
            a3_offset_db: 3.0,
            hysteresis_db: 1.0,
            time_to_trigger_ms: 640,
            report_interval_ms: 480,
            report_amount: None,
            max_report_cells: 4,
        })
        .expect("build");

        assert_eq!(task.apply_signalled_meas_config(&signalled), 1);
        assert_eq!(
            task.measurement_manager
                .config(1)
                .expect("installed")
                .report_amount,
            0,
            "infinity is 0 here"
        );
    }

    /// The whole path: a real `RRCReconfiguration` off the wire, through the real
    /// `handle_downlink_rrc` dispatch, installs the gNB's margin.
    ///
    /// The unit test above calls the installer directly; this one proves the
    /// installer is REACHED — the "correct but unreachable" failure mode. A revert
    /// of the `apply_signalled_meas_config` call in `handle_rrc_reconfiguration`
    /// fails here and nowhere else.
    #[test]
    fn a_reconfiguration_off_the_wire_installs_the_gnbs_margin() {
        use nextgsim_rrc::procedures::meas_config::A3MeasConfigParams;
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            encode_rrc_reconfiguration, RrcReconfigurationParams,
        };

        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            assert_eq!(
                task.a3_margin(1),
                Some((6, 2)),
                "precondition: the UE is on its own default after RRCSetup"
            );

            let pdu = encode_rrc_reconfiguration(&RrcReconfigurationParams {
                rrc_transaction_id: 0,
                radio_bearer_config: None,
                secondary_cell_group: None,
                master_cell_group: None,
                full_config: false,
                master_key_update: None,
                meas_config: Some(A3MeasConfigParams {
                    meas_id: 1,
                    meas_object_id: 1,
                    report_config_id: 1,
                    ssb_frequency_arfcn: 632_628,
                    ssb_subcarrier_spacing_khz: 30,
                    a3_offset_db: 13.0,
                    hysteresis_db: 6.0,
                    time_to_trigger_ms: 640,
                    report_interval_ms: 480,
                    report_amount: Some(8),
                    max_report_cells: 4,
                }),
                ntn_config: None,
                sl_config: None,
                sl_l2_relay_ue_config: None,
                sl_l2_remote_ue_config: None,
                dedicated_nas_message_list: Vec::new(),
            })
            .expect("encode");

            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&pdu))
                .await;

            assert_eq!(
                task.a3_margin(1),
                Some((26, 12)),
                "the margin the gNB put on the wire must be the one the UE evaluates"
            );
        });
    }

    /// **#605**, TS 24.501 §5.6.1.1 NOTE 1: RRC tells the NAS when a
    /// reconfiguration off the wire gives a PDU session its first DRB
    /// (TS 38.331 §5.3.5.6.5), and when one releases its last (§5.3.5.6.1);
    /// another reconfiguration of a DRB the session has says nothing. A release
    /// of the connection clears the map: the NAS learns that from the release.
    #[test]
    fn a_reconfiguration_tells_the_nas_a_sessions_user_plane_is_up_or_gone_605() {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            build_drb_reconfiguration_params, build_drb_release_reconfiguration_params,
            encode_rrc_reconfiguration, DrbIntegrityProtection, DrbRlcMode,
        };

        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        let indications = |nas_rx: &mut mpsc::Receiver<TaskMessage<NasMessage>>| {
            std::iter::from_fn(|| nas_rx.try_recv().ok())
                .filter_map(|m| match m {
                    TaskMessage::Message(NasMessage::UserPlaneIndication { psi, established }) => {
                        Some((psi, established))
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        // PSI 7 on DRB 3: different numbers, so a UE reading the DRB identity as
        // the PSI fails.
        let add = OctetString::from_slice(
            &encode_rrc_reconfiguration(
                &build_drb_reconfiguration_params(
                    0,
                    7,
                    3,
                    6,
                    &[9],
                    true,
                    DrbIntegrityProtection::Disabled,
                    DrbRlcMode::Unacknowledged,
                    None,
                )
                .expect("build"),
            )
            .expect("encode"),
        );
        let release = OctetString::from_slice(
            &encode_rrc_reconfiguration(
                &build_drb_release_reconfiguration_params(1, &[(3, 6)]).expect("build"),
            )
            .expect("encode"),
        );
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            let _ = indications(&mut nas_rx);

            task.handle_downlink_rrc(1, RrcChannel::DlDcch, add.clone())
                .await;
            assert_eq!(
                indications(&mut nas_rx),
                vec![(7, true)],
                "PSI 7's first DRB"
            );
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, add.clone())
                .await;
            assert_eq!(indications(&mut nas_rx), vec![], "a DRB PSI 7 has");
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, release)
                .await;
            assert_eq!(
                indications(&mut nas_rx),
                vec![(7, false)],
                "PSI 7's last DRB"
            );

            task.handle_downlink_rrc(1, RrcChannel::DlDcch, add).await;
            assert_eq!(indications(&mut nas_rx), vec![(7, true)]);
            task.handle_rrc_release().await;
            assert_eq!(task.drb_sessions.sessions(), 0, "the release took the DRBs");
            assert_eq!(
                indications(&mut nas_rx),
                vec![],
                "told as a release, not per PSI"
            );
        });
    }

    /// **#627**, TS 38.331 §5.3.5.3: the NAS PDUs of a DRB release's
    /// `dedicatedNAS-MessageList` reach the NAS in the order listed, after the
    /// release's user-plane indication, and the reconfiguration is acknowledged
    /// with its own tid. Before #627 the UE read no such list, so a PDU SESSION
    /// RELEASE COMMAND riding the release would have been dropped.
    #[test]
    fn a_drb_releases_nas_messages_reach_the_nas_after_the_release_627() {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            build_drb_reconfiguration_params, build_drb_release_reconfiguration_params,
            encode_rrc_reconfiguration, DrbIntegrityProtection, DrbRlcMode,
        };

        // Two distinct PDUs, so an implementation that reversed or dropped one fails.
        // 5GSM PDU SESSION RELEASE COMMAND for PSI 7, PTI 1, cause #36 (TS 24.501
        // §8.3.14), then a second with PTI 2.
        let nas_a = vec![0x2E, 0x07, 0x01, 0xD3, 0x24];
        let nas_b = vec![0x2E, 0x07, 0x02, 0xD3, 0x24];
        let add = encode_rrc_reconfiguration(
            &build_drb_reconfiguration_params(
                0,
                7,
                3,
                6,
                &[9],
                true,
                DrbIntegrityProtection::Disabled,
                DrbRlcMode::Unacknowledged,
                None,
            )
            .expect("build"),
        )
        .expect("encode");
        let mut release = build_drb_release_reconfiguration_params(2, &[(3, 6)]).expect("build");
        release.dedicated_nas_message_list = vec![nas_a.clone(), nas_b.clone()];
        let release = encode_rrc_reconfiguration(&release).expect("encode");

        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&add))
                .await;
            while rls_rx.try_recv().is_ok() {}
            while nas_rx.try_recv().is_ok() {}

            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&release))
                .await;

            #[derive(Debug, PartialEq)]
            enum Seen {
                UserPlane(u8, bool),
                Nas(Vec<u8>),
            }
            let seen: Vec<Seen> = std::iter::from_fn(|| nas_rx.try_recv().ok())
                .filter_map(|m| match m {
                    TaskMessage::Message(NasMessage::UserPlaneIndication { psi, established }) => {
                        Some(Seen::UserPlane(psi, established))
                    }
                    TaskMessage::Message(NasMessage::NasDelivery { pdu }) => {
                        Some(Seen::Nas(pdu.data().to_vec()))
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(
                seen,
                vec![
                    Seen::UserPlane(7, false),
                    Seen::Nas(nas_a.clone()),
                    Seen::Nas(nas_b.clone()),
                ],
                "the release first, then each NAS PDU in the order listed"
            );
            let (_, complete) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(
                complete.data(),
                &reconfiguration_complete_pdu(2)[..],
                "acknowledged, with the message's tid"
            );
            assert_eq!(task.state_machine.state(), RrcState::Connected);
        });
    }

    /// #701: a DRB setup (QFI 9, integrity protected) and the QoS flow mapping
    /// update a gNB sends for a modify that adds QFI 10 to it, carrying `nas`.
    fn setup_and_mapping_update_701(nas: &[u8]) -> (Vec<u8>, Vec<u8>) {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            build_drb_mapping_update_params, build_drb_reconfiguration_params,
            encode_rrc_reconfiguration, DrbIntegrityProtection, DrbMappingUpdate, DrbRlcMode,
            DrbSpec,
        };
        let setup = encode_rrc_reconfiguration(
            &build_drb_reconfiguration_params(
                0,
                7,
                3,
                6,
                &[9],
                true,
                DrbIntegrityProtection::Enabled,
                DrbRlcMode::Unacknowledged,
                None,
            )
            .expect("build"),
        )
        .expect("encode");
        let mut update = build_drb_mapping_update_params(
            1,
            7,
            &[DrbMappingUpdate {
                spec: DrbSpec {
                    drb_id: 3,
                    lcid: 6,
                    qfis: vec![9, 10],
                    default_drb: true,
                    sdap_header: true,
                    integrity_protection: DrbIntegrityProtection::Enabled,
                },
                released_qfis: vec![],
            }],
        )
        .expect("build");
        update.dedicated_nas_message_list = vec![nas.to_vec()];
        (setup, encode_rrc_reconfiguration(&update).expect("encode"))
    }

    /// #701, TS 38.331 §5.3.5.3 / §5.3.5.6.5: a QoS flow mapping update for a
    /// DRB the UE has passes its NAS PDU up and is acknowledged with its tid. The
    /// session's user plane is not indicated again: the DRB was already there.
    #[test]
    fn a_mapping_updates_nas_pdu_reaches_the_nas_701() {
        let nas = vec![0x2E, 0x07, 0x01, 0xCB];
        let (setup, update) = setup_and_mapping_update_701(&nas);
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&setup))
                .await;
            while rls_rx.try_recv().is_ok() {}
            while nas_rx.try_recv().is_ok() {}

            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&update))
                .await;
            let mut seen = Vec::new();
            while let Ok(TaskMessage::Message(m)) = nas_rx.try_recv() {
                match m {
                    NasMessage::UserPlaneIndication { psi, established } => {
                        panic!("no user-plane indication, got PSI {psi} {established}")
                    }
                    NasMessage::NasDelivery { pdu } => seen.push(pdu.data().to_vec()),
                    _ => {}
                }
            }
            assert_eq!(seen, vec![nas]);
            let (_, complete) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(complete.data(), &reconfiguration_complete_pdu(1)[..]);
            assert_eq!(task.drb_sessions.sessions(), 1 << 7, "PSI 7 keeps its DRB");
        });
    }

    /// #701: the SDAP half of a QoS flow mapping update. The DRB's whole mapping
    /// is restated, so the rule set the UE installs for it is the DRB's after the
    /// modify ([9, 10]), not only the flow it added.
    #[cfg(feature = "sdap-dataplane")]
    #[test]
    fn a_mapping_update_installs_the_drbs_whole_mapping_701() {
        let (setup, update) = setup_and_mapping_update_701(&[0x2E, 0x07, 0x01, 0xCB]);
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&setup))
                .await;
            while rls_rx.try_recv().is_ok() {}
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&update))
                .await;
            let mut installed = Vec::new();
            while let Ok(msg) = rls_rx.try_recv() {
                if let TaskMessage::Message(RlsMessage::InstallSdapMapping {
                    psi,
                    drb_id,
                    qfis,
                    default_drb,
                    ..
                }) = msg
                {
                    installed.push((psi, drb_id, qfis, default_drb));
                }
            }
            assert_eq!(installed, vec![(7, 3, vec![9, 10], true)]);
        });
    }

    /// #988: a DRB that a reconfiguration sets up is announced to the RLS task before its
    /// configuration, one that it only changes is not, and one that it releases loses its
    /// entities and is not keyed again.
    #[test]
    fn the_rls_task_learns_which_drbs_start_and_end_988() {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            build_drb_release_reconfiguration_params, encode_rrc_reconfiguration,
        };
        let (setup, update) = setup_and_mapping_update_701(&[0x2E, 0x07, 0x01, 0xCB]);
        let release = encode_rrc_reconfiguration(
            &build_drb_release_reconfiguration_params(2, &[(3, 6)]).expect("build"),
        )
        .expect("encode");
        let changes =
            |released: &[i32], established: &[(i32, i32)]| super::super::drb_sessions::DrbChanges {
                released: released.to_vec(),
                established: established.to_vec(),
            };
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            while rls_rx.try_recv().is_ok() {}
            for (pdu, expected) in [
                (&setup, Some(changes(&[], &[(3, 7)]))),
                (&update, None),
                (&release, Some(changes(&[3], &[]))),
                (&setup, Some(changes(&[], &[(3, 7)]))),
            ] {
                task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(pdu))
                    .await;
                let mut told = None;
                let mut held = false;
                while let Ok(TaskMessage::Message(msg)) = rls_rx.try_recv() {
                    match msg {
                        RlsMessage::HoldDrbs => held = true,
                        RlsMessage::ResumeDrbs => held = false,
                        #[cfg(feature = "up-security")]
                        RlsMessage::InstallDrbSecurity { .. } => {
                            assert_eq!(held, told.is_some(), "user data waits")
                        }
                        RlsMessage::ChangeDrbs(changes) => {
                            assert!(held);
                            assert!(told.replace(changes).is_none(), "once")
                        }
                        RlsMessage::ConfigureDrbL2 { .. } => assert_eq!(told, expected, "first"),
                        _ => {}
                    }
                }
                assert_eq!(told, expected);
                assert!(!held);
                #[cfg(feature = "up-security")]
                assert_eq!(
                    task.keyed_drbs.is_empty(),
                    task.drb_sessions.sessions() == 0
                );
            }
        });
    }

    /// What [`uplink_at_every_step_988`] changes the DRBs with.
    #[cfg(feature = "up-security")]
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Change988 {
        Handover,
        /// The target is not there, and T304 expires
        FailedHandover,
        Resume,
    }

    /// The messages the RRC task sent to the RLS task.
    #[cfg(feature = "up-security")]
    fn sent_to_rls_988(rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>) -> Vec<RlsMessage> {
        let mut out = Vec::new();
        while let Ok(TaskMessage::Message(msg)) = rx.try_recv() {
            out.push(msg);
        }
        out
    }

    /// #988, TS 38.331 §5.3.1.2: uplink packets come to the RLS task from the NAS task, so
    /// one can be handled between any two messages of a change. Gives the RLS task what
    /// the RRC task sends, with a packet at each place in turn, and reads what arrived at
    /// the cells with the keys of before and of after: each packet arrives once,
    /// protected, and each key begins at COUNT 0 and uses no COUNT twice.
    #[cfg(feature = "up-security")]
    async fn uplink_at_every_step_988(change: Change988) {
        use nextgsim_pdcp::{Pdcp, PdcpConfig, PdcpSecurity, UpSecurity, DIRECTION_DOWNLINK};
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            encode_handover_command_with_bearers, HandoverCommandParams, MasterKeyUpdateParams,
        };
        let uplink = |n: u8| RlsMessage::UplinkData {
            psi: 7,
            data: OctetString::from_slice(&[n; 40]),
        };
        let gnb_side = |keys: &AsSecurityContext| {
            let mut pdcp = Pdcp::new(PdcpConfig::default());
            pdcp.set_security(Some(PdcpSecurity {
                security: UpSecurity::new(
                    keys.k_up_enc,
                    keys.k_up_int,
                    keys.ciphering_algorithm.id(),
                    Some(keys.integrity_algorithm.id()),
                )
                .expect("legal"),
                bearer: 2,
                tx_direction: DIRECTION_DOWNLINK,
            }));
            pdcp
        };
        let (setup, _) = setup_and_mapping_update_701(&[0x2E, 0x07, 0x01, 0xCB]);
        let mut place = 0;
        loop {
            let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(test_config(), 64);
            let mut task = RrcTask::new(task_base);
            let mut radio = crate::rls::task::tests::RadioSide::new().await;
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&setup))
                .await;
            // The setup of the vector has none, and without it nothing is re-established
            task.srb2 = Some(Srb2::ESTABLISHED);
            let before = task.as_security.clone().expect("keyed");
            radio
                .give(RlsMessage::AssignCurrentCell { cell_id: 1 })
                .await;
            for msg in sent_to_rls_988(&mut rls_rx) {
                radio.give(msg).await;
            }
            radio.give(uplink(1)).await;

            if change == Change988::Resume {
                let release = suspending_release(Some(30), vec![1]);
                task.handle_downlink_rrc(1, RrcChannel::DlDcch, release)
                    .await;
                task.handle_uplink_nas_delivery(2, OctetString::from_slice(&[0x7E, 0x00, 0x4D]))
                    .await;
                for msg in sent_to_rls_988(&mut rls_rx) {
                    radio.give(msg).await;
                }
                let resume = resume_naming_671(&[one_drb_671(7, 3)]);
                task.handle_downlink_rrc(1, RrcChannel::DlDcch, resume)
                    .await;
                assert_eq!(task.state_machine.state(), RrcState::Connected);
            } else {
                let target = if change == Change988::Handover {
                    2
                } else {
                    407
                };
                task.handle_signal_changed(2, -70).await;
                let command = encode_handover_command_with_bearers(
                    &HandoverCommandParams {
                        rrc_transaction_id: 0,
                        target_phys_cell_id: target,
                        new_ue_identity: 1,
                        t304_ms: 500,
                        full_config: true,
                        master_key_update: Some(MasterKeyUpdateParams {
                            key_set_change_indicator: false,
                            next_hop_chaining_count: 0,
                            nas_container: None,
                        }),
                    },
                    &[one_drb_671(7, 3)],
                )
                .expect("the gNB's own encoder");
                task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&command))
                    .await;
                if change == Change988::FailedHandover {
                    task.handover_manager.expire_t304_for_test();
                    task.check_guard_timers().await;
                } else {
                    assert_eq!(task.serving_cell_id, Some(2), "precondition: completed");
                }
            }
            let after = task.as_security.clone().expect("keyed");
            assert_eq!(
                after.k_up_enc == before.k_up_enc,
                change == Change988::FailedHandover
            );
            let mut messages = sent_to_rls_988(&mut rls_rx);
            let places = messages.len();
            messages.insert(place, uplink(2));
            messages.push(uplink(3));
            for msg in messages {
                radio.give(msg).await;
            }

            let mut sides = vec![gnb_side(&before)];
            if change != Change988::FailedHandover {
                sides.push(gnb_side(&after));
            }
            let mut packets = Vec::new();
            for (drb_id, pdu) in radio.arrived().await {
                assert_eq!(drb_id, 3);
                // Not protected, or a COUNT again: neither side takes it
                let read: Vec<(usize, Vec<u8>)> = sides
                    .iter_mut()
                    .enumerate()
                    .flat_map(|(side, pdcp)| {
                        let sdus = pdcp.receive_pdu(&pdu, 0).unwrap_or_default();
                        sdus.into_iter().map(move |sdu| (side, sdu))
                    })
                    .collect();
                assert_eq!(read.len(), 1, "{change:?}, place {place}: {pdu:02x?}");
                packets.push((read[0].0, *read[0].1.last().expect("a payload")));
            }
            let sides_of: Vec<usize> = packets.iter().map(|(side, _)| *side).collect();
            assert!(
                sides_of.is_sorted(),
                "{change:?}, place {place}: {packets:?}"
            );
            assert_eq!(sides_of.last(), Some(&(sides.len() - 1)));
            let numbers: Vec<u8> = packets.iter().map(|(_, n)| *n).collect();
            assert_eq!(numbers, [1, 2, 3], "{change:?}, place {place}");
            if place == places {
                assert!(places > 3);
                return;
            }
            place += 1;
        }
    }

    /// #988: see [`uplink_at_every_step_988`].
    #[cfg(feature = "up-security")]
    #[test]
    fn uplink_during_a_handover_is_protected_and_uses_no_count_twice_988() {
        run_async(uplink_at_every_step_988(Change988::Handover));
    }

    /// #988: a handover that fails goes on with the source's keys and COUNTs, and nothing
    /// stays held.
    #[cfg(feature = "up-security")]
    #[test]
    fn uplink_during_a_failed_handover_goes_on_with_the_sources_keys_988() {
        run_async(uplink_at_every_step_988(Change988::FailedHandover));
    }

    /// #988: see [`uplink_at_every_step_988`].
    #[cfg(feature = "up-security")]
    #[test]
    fn uplink_during_a_resume_is_protected_and_uses_no_count_twice_988() {
        run_async(uplink_at_every_step_988(Change988::Resume));
    }

    /// #921, TS 38.331 §5.3.10.3 and §5.3.7.2: the maximum number of retransmissions
    /// starts a re-establishment, or without AS security ends the connection. A second
    /// indication changes nothing.
    #[test]
    fn the_maximum_number_of_retransmissions_is_a_radio_link_failure_921() {
        for secured in [true, false] {
            let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(test_config(), 32);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                camped_connected_and_keyed(&mut task, &mut rls_rx).await;
                give_srb2_and_a_drb(&mut task);
                if !secured {
                    task.as_security = None;
                }
                while nas_rx.try_recv().is_ok() {}
                let mut told = 0;
                for _ in 0..2 {
                    task.handle_radio_link_failure(RlfCause::MaxRetransmissions)
                        .await;
                    assert_eq!(task.reestablishment_proc.is_in_progress(), secured);
                    assert_ne!(task.state_machine.state(), RrcState::Connected);
                    while let Ok(msg) = nas_rx.try_recv() {
                        told += i32::from(matches!(
                            msg,
                            TaskMessage::Message(NasMessage::RadioLinkFailure)
                        ));
                    }
                }
                assert_eq!(
                    told,
                    i32::from(!secured),
                    "the NAS hears of a lost connection"
                );
            });
        }
    }

    /// #704: what the RRC task told the RLS task's SDAP rules, in order:
    /// `Ok((psi, drb, qfis, default, released))` for an install, `Err(drbs)` for a
    /// release (`None` = all).
    #[cfg(feature = "sdap-dataplane")]
    #[allow(clippy::type_complexity)]
    fn sdap_rule_changes_704(
        rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
    ) -> Vec<Result<(i32, i32, Vec<u8>, bool, Vec<u8>), Option<Vec<i32>>>> {
        let mut out = Vec::new();
        while let Ok(msg) = rls_rx.try_recv() {
            match msg {
                TaskMessage::Message(RlsMessage::InstallSdapMapping {
                    psi,
                    drb_id,
                    qfis,
                    default_drb,
                    released_qfis,
                }) => out.push(Ok((psi, drb_id, qfis, default_drb, released_qfis))),
                TaskMessage::Message(RlsMessage::ReleaseSdapRules { drb_ids }) => {
                    out.push(Err(drb_ids))
                }
                _ => {}
            }
        }
        out
    }

    /// #704, TS 37.324 §5.3.1 / TS 38.331 SDAP-Config: a modify that releases
    /// every QoS flow of the session's default DRB reaches the RLS task as that
    /// DRB with no mapped flow and the released QFI, so its rules (and the
    /// uplink binding derived from them) drop it. Before, only
    /// `mappedQoS-FlowsToAdd` was passed on, and an empty one changed nothing. A
    /// DRB release then forgets the DRB's rules (§5.3.5.6.4).
    #[cfg(feature = "sdap-dataplane")]
    #[test]
    fn a_release_of_the_default_drbs_flows_reaches_the_sdap_rules_704() {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            build_drb_mapping_update_params, build_drb_release_reconfiguration_params,
            encode_rrc_reconfiguration, DrbIntegrityProtection, DrbMappingUpdate, DrbSpec,
        };
        let (setup, _) = setup_and_mapping_update_701(&[0x2E, 0x07, 0x01, 0xCB]);
        let release_flows = encode_rrc_reconfiguration(
            &build_drb_mapping_update_params(
                1,
                7,
                &[DrbMappingUpdate {
                    spec: DrbSpec {
                        drb_id: 3,
                        lcid: 6,
                        qfis: vec![],
                        default_drb: true,
                        sdap_header: true,
                        integrity_protection: DrbIntegrityProtection::Enabled,
                    },
                    released_qfis: vec![9],
                }],
            )
            .expect("build"),
        )
        .expect("encode");
        let release_drb = encode_rrc_reconfiguration(
            &build_drb_release_reconfiguration_params(2, &[(3, 6)]).unwrap(),
        )
        .unwrap();
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&setup))
                .await;
            assert_eq!(
                sdap_rule_changes_704(&mut rls_rx),
                vec![Ok((7, 3, vec![9], true, vec![]))],
                "control: the setup maps QFI 9"
            );
            task.handle_downlink_rrc(
                1,
                RrcChannel::DlDcch,
                OctetString::from_slice(&release_flows),
            )
            .await;
            assert_eq!(
                sdap_rule_changes_704(&mut rls_rx),
                vec![Ok((7, 3, vec![], true, vec![9]))]
            );
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&release_drb))
                .await;
            assert_eq!(sdap_rule_changes_704(&mut rls_rx), vec![Err(Some(vec![3]))]);
        });
    }

    /// #701: a reconfiguration naming a DRB the UE has without a `pdcp-Config`
    /// (a QoS flow mapping update) leaves its PDCP entity and keys alone (Need M,
    /// TS 38.331 §6.3.2). Read as "no integrity protection", the absent IE used to
    /// re-key the DRB without it. The setup's keying is the control.
    #[cfg(feature = "up-security")]
    #[test]
    fn a_mapping_update_leaves_the_drbs_keys_alone_701() {
        let (setup, update) = setup_and_mapping_update_701(&[0x2E, 0x07, 0x01, 0xCB]);
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        let keyed = |rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>| {
            let mut keyed = Vec::new();
            while let Ok(msg) = rls_rx.try_recv() {
                if let TaskMessage::Message(RlsMessage::InstallDrbSecurity { drb_id, .. }) = msg {
                    keyed.push(drb_id);
                }
            }
            keyed
        };
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            while rls_rx.try_recv().is_ok() {}
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&setup))
                .await;
            assert_eq!(keyed(&mut rls_rx), vec![3], "control: the setup keys DRB 3");
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&update))
                .await;
            assert!(
                keyed(&mut rls_rx).is_empty(),
                "the update does not re-key it"
            );
            assert_eq!(
                task.keyed_drbs,
                vec![(7, 3, true)],
                "still integrity protected"
            );
        });
    }

    /// A reconfiguration with NO `measConfig` must leave the UE's configuration
    /// alone rather than clearing it. The negative control: without it the test
    /// above would pass for an implementation that wiped the configuration on
    /// every reconfiguration.
    #[test]
    fn a_reconfiguration_without_a_meas_config_changes_nothing() {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            encode_rrc_reconfiguration, RrcReconfigurationParams,
        };

        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            // Put a NON-default margin in place first, so "unchanged" is a claim
            // about preservation rather than about the default surviving.
            task.apply_signalled_meas_config(&signalled_a3(11.0, 4.5));
            assert_eq!(task.a3_margin(1), Some((22, 9)), "precondition");

            let pdu = encode_rrc_reconfiguration(&RrcReconfigurationParams {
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
                dedicated_nas_message_list: Vec::new(),
            })
            .expect("encode");
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&pdu))
                .await;

            assert_eq!(
                task.a3_margin(1),
                Some((22, 9)),
                "a reconfiguration carrying no measConfig must not disturb the one \
                 in force"
            );
        });
    }

    /// A non-empty neighbour list installs the default B1 `measId` on its own: a
    /// measurement source nothing evaluates would be inert.
    #[test]
    fn configured_inter_rat_neighbours_install_a_default_b1_meas_id() {
        for neighbours in [0usize, 1] {
            let mut config = test_config();
            config.eutra_neighbours = (0..neighbours)
                .map(|_| EutraNeighbourConfig {
                    earfcn: 1850,
                    pci: 42,
                    rsrp_dbm: -95,
                    cell_individual_offset_db: 0,
                    frequency_offset_db: 0,
                })
                .collect();
            let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
            let mut task = RrcTask::new(task_base);

            task.setup_default_measurements();

            // measId 1 is the default A3; measId 2 the default B1.
            assert_eq!(
                task.measurement_manager.config_count(),
                1 + neighbours,
                "{neighbours} configured neighbour(s) -> B1 measId present = {}",
                neighbours > 0
            );
        }
    }

    /// The per-carrier Ofn and per-cell Ocn from the configuration are part of the
    /// B1 inequality (B1-1 is Mn + Ofn + Ocn - Hys > Thresh). The same level with
    /// the offsets present crosses the bar and without them does not, so the test
    /// fails if the offsets never reach the measurement manager.
    #[test]
    fn the_configured_inter_rat_offsets_are_applied() {
        let cell = EutraCellKey::new(1850, 7);

        // Ofn 3 + Ocn 3: -104 + 6 - 1 = -99 > -100, so it enters.
        // Both zero:      -104 + 0 - 1 = -105, so it does not.
        for (ofn, ocn, expect_triggered) in [(3, 3, true), (0, 0, false)] {
            let mut config = test_config();
            config.eutra_b1_threshold_dbm = -100;
            config.eutra_neighbours = vec![EutraNeighbourConfig {
                earfcn: cell.earfcn,
                pci: cell.pci,
                rsrp_dbm: -104,
                cell_individual_offset_db: ocn,
                frequency_offset_db: ofn,
            }];
            let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(config, 32);
            let mut task = RrcTask::new(task_base);

            run_async(async {
                connect_on_cell_one(&mut task, &mut rls_rx).await;
                task.measurement_manager
                    .add_config(zero_ttt_b1_config(&task.task_base.config));
                task.perform_cycle().await;

                let stored = task
                    .measurement_manager
                    .eutra_measurements()
                    .get(&cell)
                    .expect("the configured neighbour is measured");
                assert_eq!(stored.rsrp, Some(-104));
                assert_eq!(
                    stored.cell_individual_offset, ocn,
                    "Ocn reached the measurement manager"
                );

                let triggered = task
                    .measurement_manager
                    .triggered_cells(ZERO_TTT_B1_MEAS_ID);
                if expect_triggered {
                    assert_eq!(
                        triggered,
                        vec![TriggeringCell::Eutra(cell)],
                        "Ofn {ofn} + Ocn {ocn} lifts -104 dBm over the -99 dBm bar"
                    );
                } else {
                    assert!(
                        triggered.is_empty(),
                        "with no offsets -104 dBm is below the bar"
                    );
                }
            });
        }
    }

    /// With no configured neighbours nothing is measured, so B1/B2 cannot enter —
    /// the pre-#113 behaviour, unchanged.
    #[test]
    fn no_configured_inter_rat_neighbours_means_no_inter_rat_measurements() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connect_on_cell_one(&mut task, &mut rls_rx).await;
            task.measurement_manager
                .add_config(zero_ttt_b1_config(&task.task_base.config));
            task.perform_cycle().await;

            assert!(task.measurement_manager.eutra_measurements().is_empty());
            assert!(task
                .measurement_manager
                .triggered_cells(ZERO_TTT_B1_MEAS_ID)
                .is_empty());
        });
    }

    /// The real UPER `RRCReconfigurationComplete` a test expects back, echoing
    /// `transaction_id` (TS 38.331 §5.3.5.3).
    ///
    /// Built with the shared encoder rather than as a byte literal, so a test
    /// asserts on the message and not on one hand-written spelling of it. The tid
    /// must be 0..3: the bespoke `[0x08, tid]` this replaced accepted any byte,
    /// which is how tests came to assert echoes of 4, 5, 7 and 9 (issue #151).
    fn reconfiguration_complete_pdu(transaction_id: u8) -> Vec<u8> {
        encode_rrc_reconfiguration_complete(&RrcReconfigurationCompleteParams {
            rrc_transaction_id: transaction_id,
        })
        .expect("RRCReconfigurationComplete encodes for a tid in 0..3")
    }

    /// An RRCReconfiguration adding one secondary cell, in the DL-DCCH envelope
    /// the UE's reconfiguration handler expects.
    fn scell_reconfiguration_pdu(transaction_id: u8, config: &ScellConfig) -> OctetString {
        let mut pdu = vec![SIM_RECONFIGURATION_WITH_SCELL, transaction_id];
        pdu.extend_from_slice(&encode_scell_config(config).expect("encode SCell container"));
        OctetString::from_slice(&pdu)
    }

    /// An A6 measurement configuration: `a6-Offset` 3 dB, hysteresis 1 dB, no
    /// time-to-trigger. A neighbour must beat the SCell by 4 dB to enter.
    fn a6_meas_config() -> MeasConfig {
        MeasConfig {
            meas_id: 6,
            meas_object_id: 1,
            report_config_id: 1,
            quantity: crate::rrc::measurement::MeasQuantity::SsRsrp,
            trigger_config: ReportTriggerConfig {
                trigger_type: ReportTriggerType::Event(MeasEventType::A6),
                threshold: None,
                threshold1: None,
                threshold2: None,
                a3_offset: None,
                a6_offset: Some(6),
                hysteresis: 2, // 1 dB
                time_to_trigger: 0,
            },
            report_amount: 0,
            report_interval: 0,
            max_report_cells: 4,
        }
    }

    /// The whole point of #112: A6 measures against the SCell (TS 38.331
    /// §5.5.4.7), and until an RRCReconfiguration names one the event cannot
    /// enter however strong a neighbour is. The SCell here is configured over the
    /// wire, not by calling `set_scell`.
    #[test]
    fn an_scell_from_a_reconfiguration_makes_event_a6_enter() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connect_on_cell_one(&mut task, &mut rls_rx).await;
            task.measurement_manager.add_config(a6_meas_config());

            // Cell 2 will be the SCell at -95 dBm; cell 3 beats it by 5 dB.
            task.handle_signal_changed(2, -95).await;
            task.handle_signal_changed(3, -90).await;
            task.perform_cycle().await;
            assert!(
                task.measurement_manager.triggered_cells(6).is_empty(),
                "with no SCell configured, A6 has no reference and cannot enter"
            );

            task.handle_downlink_rrc(
                1,
                RrcChannel::DlDcch,
                scell_reconfiguration_pdu(3, &ScellConfig::add_one(1, 2)),
            )
            .await;
            assert_eq!(
                task.configured_scells(),
                vec![2],
                "the reconfiguration configured cell 2 as the SCell"
            );
            let (channel, pdu) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlDcch);
            assert_eq!(
                pdu.data(),
                &reconfiguration_complete_pdu(3)[..],
                "RRCReconfigurationComplete echoes the transaction id"
            );

            task.perform_cycle().await;
            assert_eq!(
                task.measurement_manager.triggered_cells(6),
                vec![TriggeringCell::Nr(3)],
                "cell 3 at -90 dBm beats the -91 dBm A6 bar over the SCell"
            );
        });
    }

    /// §5.3.5.5.9: `sCellToReleaseList` removes it again, and A6 stops being
    /// evaluable — the neighbour has not moved.
    #[test]
    fn releasing_the_scell_stops_event_a6_being_evaluable() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connect_on_cell_one(&mut task, &mut rls_rx).await;
            task.measurement_manager.add_config(a6_meas_config());
            task.handle_signal_changed(2, -95).await;
            task.handle_signal_changed(3, -90).await;
            task.handle_downlink_rrc(
                1,
                RrcChannel::DlDcch,
                scell_reconfiguration_pdu(1, &ScellConfig::add_one(1, 2)),
            )
            .await;
            let _complete = next_uplink_rrc(&mut rls_rx);
            task.perform_cycle().await;
            assert_eq!(
                task.measurement_manager.triggered_cells(6),
                vec![TriggeringCell::Nr(3)]
            );

            task.handle_downlink_rrc(
                1,
                RrcChannel::DlDcch,
                scell_reconfiguration_pdu(2, &ScellConfig::release_one(1)),
            )
            .await;
            let _complete = next_uplink_rrc(&mut rls_rx);

            assert!(task.configured_scells().is_empty());
            assert_eq!(task.measurement_manager.scell_id(), None);
            task.perform_cycle().await;
            assert!(
                task.measurement_manager.triggered_cells(6).is_empty(),
                "no SCell, no A6 -- cell 3 is still at -90 dBm"
            );
        });
    }

    /// §5.3.11: going to RRC_IDLE releases the RRC configuration, secondary
    /// cells included.
    #[test]
    fn going_to_rrc_idle_releases_the_scell() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connect_on_cell_one(&mut task, &mut rls_rx).await;
            task.handle_signal_changed(2, -95).await;
            task.handle_downlink_rrc(
                1,
                RrcChannel::DlDcch,
                scell_reconfiguration_pdu(1, &ScellConfig::add_one(1, 2)),
            )
            .await;
            let _complete = next_uplink_rrc(&mut rls_rx);
            assert_eq!(task.configured_scells(), vec![2]);

            task.handle_rrc_release().await;

            assert_eq!(task.state_machine.state(), RrcState::Idle);
            assert!(task.configured_scells().is_empty());
            assert_eq!(task.measurement_manager.scell_id(), None);
        });
    }

    /// A release naming an unconfigured index is reported, not silently applied
    /// to whatever SCell happens to be there.
    #[test]
    fn releasing_an_unconfigured_scell_index_leaves_the_configured_one_alone() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connect_on_cell_one(&mut task, &mut rls_rx).await;
            task.handle_signal_changed(2, -95).await;
            task.handle_downlink_rrc(
                1,
                RrcChannel::DlDcch,
                scell_reconfiguration_pdu(1, &ScellConfig::add_one(1, 2)),
            )
            .await;
            let _complete = next_uplink_rrc(&mut rls_rx);

            task.handle_downlink_rrc(
                1,
                RrcChannel::DlDcch,
                scell_reconfiguration_pdu(2, &ScellConfig::release_one(9)),
            )
            .await;
            let _complete = next_uplink_rrc(&mut rls_rx);

            assert_eq!(
                task.configured_scells(),
                vec![2],
                "sCellIndex 9 was never configured, so index 1 survives"
            );
        });
    }

    /// A cell is not its own SCell: a configuration naming the serving cell
    /// records it but must not make A6 measure the PCell against itself, which
    /// would let any neighbour above the PCell trigger a handover event that
    /// §5.5.4.7 says is about the secondary cell.
    #[test]
    fn the_serving_cell_is_not_accepted_as_its_own_scell_reference() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connect_on_cell_one(&mut task, &mut rls_rx).await;
            task.measurement_manager.add_config(a6_meas_config());
            task.handle_signal_changed(3, -50).await; // far stronger than the PCell

            task.handle_downlink_rrc(
                1,
                RrcChannel::DlDcch,
                scell_reconfiguration_pdu(1, &ScellConfig::add_one(1, 1)),
            )
            .await;
            let _complete = next_uplink_rrc(&mut rls_rx);

            assert_eq!(task.measurement_manager.scell_id(), None);
            task.perform_cycle().await;
            assert!(
                task.measurement_manager.triggered_cells(6).is_empty(),
                "the serving cell is not an A6 reference, whatever cell 3 does"
            );
        });
    }

    /// A malformed container must not be applied and must not take the existing
    /// configuration down with it; the reconfiguration is still acknowledged.
    #[test]
    fn a_malformed_scell_container_changes_nothing() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connect_on_cell_one(&mut task, &mut rls_rx).await;
            task.handle_signal_changed(2, -95).await;
            task.handle_downlink_rrc(
                1,
                RrcChannel::DlDcch,
                scell_reconfiguration_pdu(1, &ScellConfig::add_one(1, 2)),
            )
            .await;
            let _complete = next_uplink_rrc(&mut rls_rx);
            assert_eq!(task.configured_scells(), vec![2]);

            let pdu = OctetString::from_slice(&[SIM_RECONFIGURATION_WITH_SCELL, 3, 0xFF]);
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, pdu).await;

            assert_eq!(
                task.configured_scells(),
                vec![2],
                "a container that does not decode leaves the SCell configured"
            );
            let (_, complete) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(complete.data(), &reconfiguration_complete_pdu(3)[..]);
        });
    }

    /// The container is decoded and acknowledged either way, but the candidates
    /// are only stored when the runtime switch is on — with it off, mobility is
    /// unchanged.
    #[test]
    fn a_cho_container_arms_the_store_only_when_the_switch_is_on() {
        for enabled in [false, true] {
            let mut config = test_config();
            config.conditional_handover = enabled;
            let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(config, 32);
            let mut task = RrcTask::new(task_base);

            run_async(async {
                connect_on_cell_one(&mut task, &mut rls_rx).await;
                task.handle_downlink_rrc(1, RrcChannel::DlDcch, cho_reconfiguration_pdu(3, 2))
                    .await;

                assert_eq!(
                    task.cho_candidate_count(),
                    usize::from(enabled),
                    "candidates stored only with conditional_handover = {enabled}"
                );

                // The reconfiguration itself is accepted in both cases.
                let (channel, pdu) = next_uplink_rrc(&mut rls_rx);
                assert_eq!(channel, RrcChannel::UlDcch);
                assert_eq!(
                    pdu.data(),
                    &reconfiguration_complete_pdu(3)[..],
                    "RRCReconfigurationComplete echoes the transaction id"
                );
            });
        }
    }

    /// The end of the path: a candidate that arrived over the wire executes a
    /// handover once its own cell beats the serving cell, with no handover
    /// command from the network.
    #[test]
    fn a_stored_candidate_hands_the_ue_over_without_a_network_command() {
        let mut config = test_config();
        config.conditional_handover = true;
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(config, 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connect_on_cell_one(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, cho_reconfiguration_pdu(2, 2))
                .await;
            let _complete = next_uplink_rrc(&mut rls_rx);
            assert_eq!(task.cho_candidate_count(), 1);

            // Cell 2 is visible but no better than the serving cell: nothing fires.
            task.handle_signal_changed(2, -91).await;
            task.perform_cycle().await;
            assert_eq!(
                task.serving_cell_id,
                Some(1),
                "a candidate below the A3 bar must not trigger"
            );
            assert_eq!(task.cho_candidate_count(), 1, "and stays stored");

            // Cell 2 pulls ahead by more than a3-Offset + hysteresis.
            task.handle_signal_changed(2, -80).await;
            task.perform_cycle().await;

            assert_eq!(
                task.serving_cell_id,
                Some(2),
                "the UE executed the conditional handover itself"
            );
            assert!(
                task.handover_manager.last_handover_duration().is_some(),
                "the handover ran through the handover manager"
            );
            assert_eq!(
                task.cho_candidate_count(),
                0,
                "§5.3.5.3: applying the reconfigurationWithSync releases the candidates"
            );

            // An RRCReconfigurationComplete for the executed candidate, carrying
            // the transaction id of the message that armed it.
            let mut saw_complete = false;
            while let Ok(msg) = rls_rx.try_recv() {
                if let TaskMessage::Message(RlsMessage::RrcPduDelivery { pdu, .. }) = msg {
                    if pdu.data() == &reconfiguration_complete_pdu(2)[..] {
                        saw_complete = true;
                    }
                }
            }
            assert!(
                saw_complete,
                "the handover is completed towards the network"
            );
        });
    }

    /// §5.3.11: going to RRC_IDLE removes every entry in VarConditionalReconfig.
    #[test]
    fn releasing_the_connection_drops_the_stored_candidates() {
        let mut config = test_config();
        config.conditional_handover = true;
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(config, 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connect_on_cell_one(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, cho_reconfiguration_pdu(1, 2))
                .await;
            assert_eq!(task.cho_candidate_count(), 1);

            task.handle_rrc_release().await;
            assert_eq!(task.cho_candidate_count(), 0);
        });
    }

    /// A container the UE cannot decode is reported, not stored, and the
    /// reconfiguration is still acknowledged.
    #[test]
    fn a_malformed_cho_container_stores_nothing() {
        let mut config = test_config();
        config.conditional_handover = true;
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(config, 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connect_on_cell_one(&mut task, &mut rls_rx).await;
            // Header claims two candidates and carries none.
            let pdu = OctetString::from_slice(&[SIM_RECONFIGURATION_WITH_CHO, 3, 3, 2, 0]);
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, pdu).await;

            assert_eq!(task.cho_candidate_count(), 0);
            let (_, complete) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(complete.data(), &reconfiguration_complete_pdu(3)[..]);
        });
    }

    /// C2 gate: feeding the C1 golden RRCSetup bytes transitions the UE to
    /// Connected, records SRB1 (srb-Identity 1, LCID 1) BEFORE any DL-DCCH
    /// handling, and emits an RRCSetupComplete with tid 0.
    #[test]
    fn test_rrc_setup_golden_srb1_decoded_connected_tid0_echo() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            let nas = camp_and_request(&mut task, &mut rls_rx).await;

            task.handle_downlink_rrc(
                1,
                RrcChannel::DlCcch,
                OctetString::from_slice(&GOLDEN_RRC_SETUP_SRB1_TID0),
            )
            .await;

            assert_eq!(task.state_machine.state(), RrcState::Connected);

            // SRB1 recorded — and recorded BEFORE any SRB1-labelled DL-DCCH
            // (e.g. SecurityModeCommand) could be handled.
            let srb1 = task
                .srb1_config
                .as_ref()
                .expect("SRB1 must be recorded from the golden RRCSetup");
            assert_eq!(srb1.rrc_transaction_id, 0);
            let srbs = srb1
                .radio_bearer_config
                .srb_to_add_mod_list
                .as_ref()
                .expect("srb-ToAddModList present");
            assert_eq!(srbs.0.len(), 1);
            assert_eq!(srbs.0[0].srb_identity.0, 1, "SRB-Identity must be 1");
            let cgc = srb1
                .cell_group_config
                .as_ref()
                .expect("masterCellGroup must decode as CellGroupConfig");
            let bearer = &cgc
                .rlc_bearer_to_add_mod_list
                .as_ref()
                .expect("rlc-BearerToAddModList present")
                .0[0];
            assert_eq!(bearer.logical_channel_identity.0, 1, "SRB1 LCID must be 1");

            // RRCSetupComplete emitted on UL-DCCH, tid echo pinned to 0
            // (Wave-6 C4-interim; unpinned after C5), NAS intact.
            let (ch, complete) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(ch, RrcChannel::UlDcch);
            let decoded =
                decode_rrc_setup_complete(complete.data()).expect("ASN.1 RRCSetupComplete");
            assert_eq!(
                decoded.rrc_transaction_id, 0,
                "tid echo pinned to 0 until C5"
            );
            assert_eq!(decoded.dedicated_nas_message, nas);
        });
    }

    /// #1079: `selectedPLMN-Identity` is the index of the cell's network in SIB1.
    #[test]
    fn the_setup_complete_names_the_network_of_sib1_1079() {
        for (network_index, expected) in [(None, 1), (Some(1), 1), (Some(3), 3)] {
            let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(test_config(), 32);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                camp_and_request(&mut task, &mut rls_rx).await;
                let sib1 = task.cell_selector.get_cell(1).expect("cell 1").sib1.clone();
                let sib1 = Sib1Info {
                    network_index,
                    ..sib1
                };
                task.cell_selector.update_sib1(1, sib1);
                let setup = OctetString::from_slice(&LEGACY_PLACEHOLDER_RRC_SETUP);
                task.handle_downlink_rrc(1, RrcChannel::DlCcch, setup).await;
                let (_, complete) = next_uplink_rrc(&mut rls_rx);
                let complete = decode_rrc_setup_complete(complete.data()).expect("complete");
                assert_eq!(complete.selected_plmn_identity, expected);
            });
        }
    }

    /// C2 tolerance gate: the pre-Wave-6 placeholder RRCSetup (no SRB1) must
    /// produce IDENTICAL external behavior — Connected + RRCSetupComplete —
    /// with a warning and no SRB1 recorded.
    #[test]
    fn test_rrc_setup_legacy_placeholder_tolerated() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            let nas = camp_and_request(&mut task, &mut rls_rx).await;

            task.handle_downlink_rrc(
                1,
                RrcChannel::DlCcch,
                OctetString::from_slice(&LEGACY_PLACEHOLDER_RRC_SETUP),
            )
            .await;

            // Identical external behavior: Connected + SetupComplete...
            assert_eq!(task.state_machine.state(), RrcState::Connected);
            let (ch, complete) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(ch, RrcChannel::UlDcch);
            let decoded =
                decode_rrc_setup_complete(complete.data()).expect("ASN.1 RRCSetupComplete");
            assert_eq!(decoded.rrc_transaction_id, 0);
            assert_eq!(decoded.dedicated_nas_message, nas);

            // ...but no SRB1 recorded (warn logged on the tolerance path).
            assert!(
                task.srb1_config.is_none(),
                "placeholder RRCSetup establishes no SRB1"
            );
        });
    }

    // ========================================================================
    // Wave-6 I5: UE AS-security activation. The SMC is built with the gNB's
    // OWN encoder (nextgsim-rrc `encode_security_mode_command`, called by
    // nextgsim-gnb `activate_as_security`) and the derived keys are checked
    // against the gNB's OWN `derive_rrc_up_key` — a genuine strict-peer oracle
    // over the shared libs, and the SecurityModeComplete is decoded by the
    // gNB's OWN typed UL-DCCH dispatcher (`dispatch_ul_dcch`, C5).
    // ========================================================================

    use nextgsim_crypto::kdf::{derive_rrc_up_key, AlgorithmTypeDistinguisher};
    use nextgsim_rrc::procedures::dcch_dispatch::{dispatch_ul_dcch, UlDcchMessage};
    use nextgsim_rrc::procedures::security_mode::{
        decode_security_mode_complete, encode_security_mode_command, CipheringAlgorithmType,
        IntegrityAlgorithmType, SecurityAlgorithms, SecurityModeCommandParams,
    };

    const TEST_KGNB: [u8; 32] = [0x11u8; 32];

    fn gnb_smc_bytes(tid: u8) -> Vec<u8> {
        // The exact algorithms nextgsim-gnb selects at Initial Context Setup
        // for the matched sim: NEA0 ciphering, NIA2 integrity.
        encode_security_mode_command(&SecurityModeCommandParams {
            rrc_transaction_id: tid,
            security_algorithms: SecurityAlgorithms {
                ciphering_algorithm: CipheringAlgorithmType::Nea0,
                integrity_algorithm: Some(IntegrityAlgorithmType::Nia2),
            },
        })
        .expect("gNB encodes SecurityModeCommand")
    }

    /// The MAC-I the **gNB** appends to a SecurityModeCommand (issue #31).
    ///
    /// Computed here the way the gNB computes it — through the shared
    /// `nextgsim-pdcp` layer, with the keys derived from the same KgNB — so these
    /// tests fail if the gNB's protect and the UE's verify ever disagree. That is
    /// the whole point of hoisting the layer.
    fn gnb_smc_mac_i(pdu: &[u8]) -> [u8; MAC_I_LEN] {
        use nextgsim_pdcp::srb_security::SrbSecurity;
        let k_rrc_int = derive_rrc_up_key(&TEST_KGNB, AlgorithmTypeDistinguisher::RrcInt, 2);
        let k_rrc_enc = derive_rrc_up_key(&TEST_KGNB, AlgorithmTypeDistinguisher::RrcEnc, 0);
        // Integrity only: the SMC is not ciphered (TS 38.331 §5.3.4.2).
        SrbSecurity::new(k_rrc_enc, k_rrc_int, 0, 2)
            .expect("legal ids")
            .compute_mac_i(SMC_PDCP_COUNT, SRB1_BEARER, DIRECTION_DOWNLINK, pdu)
    }

    /// Hands the UE a SecurityModeCommand exactly as the gNB would: the UPER PDU
    /// followed by its MAC-I.
    async fn deliver_gnb_smc(task: &mut RrcTask, tid: u8) {
        let pdu = gnb_smc_bytes(tid);
        let mac = gnb_smc_mac_i(&pdu);
        let smc = decode_security_mode_command(&pdu).expect("decode SMC");
        task.handle_as_security_mode_command(smc, &pdu, mac).await;
    }

    #[test]
    fn test_as_smc_derives_keys_and_completes_strict_peer() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            // NAS plane handed us KgNB (TS 33.501 §6.9.4.1).
            task.set_pending_kgnb(TEST_KGNB);

            deliver_gnb_smc(&mut task, 0).await;

            // AS security context installed; keys byte-identical to the gNB's
            // own derive_rrc_up_key(KgNB, ...) (TS 33.501 Annex A.8).
            let ctx = task.as_security().expect("AS security must be active");
            assert_eq!(
                ctx.k_rrc_int,
                derive_rrc_up_key(&TEST_KGNB, AlgorithmTypeDistinguisher::RrcInt, 2)
            );
            assert_eq!(
                ctx.k_rrc_enc,
                derive_rrc_up_key(&TEST_KGNB, AlgorithmTypeDistinguisher::RrcEnc, 0)
            );

            // SecurityModeComplete emitted on UL-DCCH, decodable by the gNB's
            // OWN typed UL-DCCH dispatcher (C5) with the echoed tid.
            let (ch, complete) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(ch, RrcChannel::UlDcch);
            match dispatch_ul_dcch(complete.data()).expect("gNB typed dispatch") {
                UlDcchMessage::SecurityModeComplete(d) => assert_eq!(d.rrc_transaction_id, 0),
                other => panic!("expected SecurityModeComplete, got {other:?}"),
            }
            assert_eq!(
                decode_security_mode_complete(complete.data())
                    .unwrap()
                    .rrc_transaction_id,
                0
            );
        });
    }

    #[test]
    fn test_as_smc_echoes_tid() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            task.set_pending_kgnb(TEST_KGNB);
            deliver_gnb_smc(&mut task, 3).await;
            let (_ch, complete) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(
                decode_security_mode_complete(complete.data())
                    .unwrap()
                    .rrc_transaction_id,
                3,
                "SecurityModeComplete must echo the SMC transaction id (TS 38.331 §5.3.4.3)"
            );
        });
    }

    /// #31, criterion 1: AS security activation is controlled by CONFIG, not by a
    /// compile-time constant.
    ///
    /// It used to be `pub const I5_UE_AS_SECURITY: bool = false;`, so **no shipping
    /// build could activate AS security at all**, whatever the operator set. This
    /// asserts the predicate follows the config in both directions — a revert round
    /// that pinned it back to `false` must fail here.
    #[test]
    fn as_security_activation_follows_the_config_not_a_constant() {
        use crate::rrc::security::as_security_enabled;

        let off = test_config();
        assert!(
            !as_security_enabled(&off),
            "an operator that turned it off, to read RRC in a capture, must get it"
        );

        let on = nextgsim_common::config::UeConfig {
            as_security_enabled: true,
            ..test_config()
        };
        assert!(
            as_security_enabled(&on),
            "an operator that turned it ON must get it: a hard-coded false made the \
             configuration unactionable"
        );
    }

    /// #31, criterion 3: a SecurityModeCommand whose MAC-I does not verify is
    /// **refused**, the previous configuration is kept, and the UE answers
    /// `SecurityModeFailure` (TS 38.331 §5.3.4.2, §5.3.4.4).
    ///
    /// Before this the command was accepted unverified: anything that could put
    /// bytes on SRB1 could activate AS security with keys of its choosing, and the
    /// UE logged "AS security activated" for it.
    #[test]
    fn a_security_mode_command_with_a_forged_mac_is_refused_with_a_failure() {
        use nextgsim_rrc::procedures::security_mode::decode_security_mode_failure;

        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            task.set_pending_kgnb(TEST_KGNB);

            let pdu = gnb_smc_bytes(2);
            let mut mac = gnb_smc_mac_i(&pdu);
            mac[0] ^= 0xFF; // forged
            let smc = decode_security_mode_command(&pdu).expect("decode SMC");
            task.handle_as_security_mode_command(smc, &pdu, mac).await;

            assert!(
                task.as_security().is_none(),
                "a command that failed integrity must NOT activate AS security"
            );
            let (ch, failure) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(ch, RrcChannel::UlDcch);
            assert_eq!(
                decode_security_mode_failure(failure.data()).expect("a SecurityModeFailure"),
                2,
                "the failure must echo the refused command's transaction id, or the \
                 gNB cannot tell which command failed"
            );
        });
    }

    /// The positive control for the test above: the SAME command with its real
    /// MAC-I activates and answers Complete. Without it, "refused" could mean the
    /// handler refuses everything.
    #[test]
    fn a_security_mode_command_with_a_valid_mac_activates_and_completes() {
        use nextgsim_rrc::procedures::security_mode::decode_security_mode_failure;

        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            task.set_pending_kgnb(TEST_KGNB);
            deliver_gnb_smc(&mut task, 2).await;

            assert!(
                task.as_security().is_some(),
                "the valid command must activate"
            );
            let (_ch, reply) = next_uplink_rrc(&mut rls_rx);
            assert!(
                decode_security_mode_failure(reply.data()).is_err(),
                "and the reply must be a Complete, not a Failure"
            );
            assert_eq!(
                decode_security_mode_complete(reply.data())
                    .expect("SecurityModeComplete")
                    .rrc_transaction_id,
                2
            );
        });
    }

    // ---- #285: SRB1 PDCP protection after AS security activation ----

    fn as_security_on_config() -> nextgsim_common::config::UeConfig {
        nextgsim_common::config::UeConfig {
            as_security_enabled: true,
            ..test_config()
        }
    }

    /// The gNB's SRB1 security for TEST_KGNB with the algorithms of
    /// `gnb_smc_bytes` (NEA0, NIA2), built through the shared layer the gNB uses.
    fn gnb_srb_security() -> nextgsim_pdcp::srb_security::SrbSecurity {
        let k_rrc_int = derive_rrc_up_key(&TEST_KGNB, AlgorithmTypeDistinguisher::RrcInt, 2);
        let k_rrc_enc = derive_rrc_up_key(&TEST_KGNB, AlgorithmTypeDistinguisher::RrcEnc, 0);
        nextgsim_pdcp::srb_security::SrbSecurity::new(k_rrc_enc, k_rrc_int, 0, 2).unwrap()
    }

    /// #285, TS 38.331 §5.3.4.3: the SecurityModeComplete is integrity protected
    /// at UL COUNT 0 and NOT ciphered -- its body is the plain UPER message and
    /// the trailing MAC-I verifies with the gNB's key.
    #[test]
    fn the_security_mode_complete_is_integrity_protected_at_ul_count_0() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(as_security_on_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            task.set_pending_kgnb(TEST_KGNB);
            deliver_gnb_smc(&mut task, 1).await;
            let (ch, pdu) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(ch, RrcChannel::UlDcch);
            let bytes = pdu.data();
            let body = gnb_srb_security()
                .verify_integrity_only(0, SRB1_BEARER, DIRECTION_UPLINK, bytes)
                .expect("MAC-I at UL COUNT 0");
            assert_eq!(
                decode_security_mode_complete(body)
                    .unwrap()
                    .rrc_transaction_id,
                1,
                "the body is the unciphered SecurityModeComplete"
            );
            assert_eq!(
                task.srb1_pdcp,
                Some(Srb1Pdcp {
                    tx_count: 1,
                    rx_count: 1
                })
            );
        });
    }

    /// #926, TS 38.331 §5.3.7.2: a DL-DCCH PDU of the serving cell that fails its
    /// integrity check starts a re-establishment, and the UE sends the request on
    /// the cell it selects. One of another cell does not.
    #[test]
    fn an_srb1_integrity_failure_starts_a_reestablishment_926() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(as_security_on_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            connected_with_broadcast_timers(&mut task, &mut rls_rx, 1, 1, 2000).await;
            task.reestablish_srb1_pdcp();
            while rls_rx.try_recv().is_ok() {}
            let mut forged = task
                .as_security()
                .unwrap()
                .protect_srb(0, SRB1_BEARER, DIRECTION_DOWNLINK, &[0x28, 0x00])
                .unwrap();
            *forged.last_mut().unwrap() ^= 0x01;
            let forged = OctetString::from_slice(&forged);

            task.handle_downlink_rrc(2, RrcChannel::DlDcch, forged.clone())
                .await;
            assert!(!task.reestablishment_proc.is_in_progress(), "not serving");
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, forged)
                .await;
            assert!(task.reestablishment_proc.is_in_progress());
            assert_eq!(
                task.reestablishment_proc.trigger(),
                Some(ReestablishmentTrigger::IntegrityCheckFailure)
            );
            task.force_cell_selection_now();
            task.perform_cycle().await;
            let (channel, pdu) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlCcch);
            let request =
                nextgsim_rrc::procedures::rrc_reestablishment::decode_rrc_reestablishment_request(
                    pdu.data(),
                )
                .expect("an RRCReestablishmentRequest");
            assert_eq!(
                request.reestablishment_cause,
                ReestablishmentCauseValue::OtherFailure
            );
        });
    }

    /// #926, TS 38.331 §5.3.13.5: when the answer to a resume fails its integrity
    /// check, the resume has failed and the UE goes to RRC_IDLE.
    #[test]
    fn an_integrity_failure_during_a_resume_goes_to_idle_926() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(as_security_on_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            suspended_922(&mut task, &mut rls_rx).await;
            task.initiate_resume(ResumeCause::MoData).await;
            // A gNB that kept the old keys
            let old = AsSecurityContext::derive_from_kgnb(
                &[0x5A; 32],
                CipheringAlgorithm::Nea2,
                IntegrityAlgorithm::Nia2,
                AS_SECURITY_C_RNTI,
            );
            let pdu = old
                .protect_srb(0, SRB1_BEARER, DIRECTION_DOWNLINK, &[0x10, 0x00])
                .unwrap();
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&pdu))
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Idle);
            assert!(!task.resume_proc.is_in_progress());
            assert_no_connection_context_934(&task);
        });
    }

    /// Camped, connected with AS security, and suspended with NCC 0.
    async fn suspended_922(
        task: &mut RrcTask,
        rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
    ) {
        camped_connected_and_keyed(task, rls_rx).await;
        task.handle_downlink_rrc(1, RrcChannel::DlDcch, suspending_release(Some(30), vec![1]))
            .await;
        assert_eq!(task.state_machine.state(), RrcState::Inactive);
        while rls_rx.try_recv().is_ok() {}
    }

    /// The keys of a resume from `kgnb` in the cell the UE is on.
    fn resumed_keys_922(task: &RrcTask, kgnb: &[u8; 32]) -> AsSecurityContext {
        let pci = phys_cell_id_from_nci(task.serving_cell_identity());
        AsSecurityContext::derive_from_kgnb(
            &nextgsim_crypto::kdf::derive_kgnb_star(kgnb, pci, task.task_base.config.dl_arfcn),
            CipheringAlgorithm::Nea2,
            IntegrityAlgorithm::Nia2,
            AS_SECURITY_C_RNTI,
        )
    }

    /// #922, TS 38.331 §5.3.13.3: the resumeMAC-I is over the old K_RRCint, and
    /// all that follows runs on new keys. An RRCReject brings the old ones back
    /// (§5.3.15.2), so the next attempt derives the same new keys again.
    #[test]
    fn a_resume_takes_new_keys_and_a_reject_drops_them_922() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(as_security_on_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            suspended_922(&mut task, &mut rls_rx).await;
            let old = task.as_security().unwrap().clone();
            let new = resumed_keys_922(&task, &old.kgnb);
            assert_ne!(old.k_rrc_int, new.k_rrc_int);
            let cell = task.serving_cell_identity();
            let expected_mac =
                crate::rrc::security::compute_resume_mac_i(&old, phys_cell_id_from_nci(cell), cell)
                    .unwrap();
            for attempt in 0..2 {
                task.initiate_resume(ResumeCause::MoData).await;
                let (_, pdu) = next_uplink_rrc(&mut rls_rx);
                let request =
                    nextgsim_rrc::procedures::rrc_resume::decode_rrc_resume_request1(pdu.data())
                        .unwrap();
                assert_eq!(request.resume_mac_i, expected_mac, "attempt {attempt}");
                let now = task.as_security().unwrap();
                assert_eq!(now.k_rrc_int, new.k_rrc_int);
                assert_eq!(now.k_up_enc, new.k_up_enc);
                assert_eq!(task.srb1_pdcp, Some(Srb1Pdcp::RE_ESTABLISHED));

                let reject = nextgsim_rrc::procedures::encode_rrc_reject(Some(1)).unwrap();
                task.handle_downlink_rrc(1, RrcChannel::DlCcch, OctetString::from_slice(&reject))
                    .await;
                assert_eq!(task.as_security().unwrap().kgnb, old.kgnb);
                assert_eq!(task.state_machine.state(), RrcState::Inactive);
                task.on_t302_expiry().await;
            }
        });
    }

    /// #935, TS 38.331 §5.3.8.3: a release with suspendConfig that answers a
    /// resume keeps the UE in RRC_INACTIVE with the new configuration, on the keys
    /// of that resume. One without it is a normal release, and NAS is told.
    #[test]
    fn a_release_that_answers_a_resume_suspends_again_or_releases_935() {
        for suspends in [true, false] {
            let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(as_security_on_config(), 32);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                suspended_922(&mut task, &mut rls_rx).await;
                let new = resumed_keys_922(&task, &[0x5A; 32]);
                task.initiate_resume(ResumeCause::RnaUpdate).await;
                while nas_rx.try_recv().is_ok() {}
                let release = if suspends {
                    suspending_release(Some(60), vec![1])
                } else {
                    use nextgsim_rrc::procedures::rrc_release::{
                        encode_rrc_release, RrcReleaseParams,
                    };
                    OctetString::from_slice(
                        &encode_rrc_release(&RrcReleaseParams {
                            rrc_transaction_id: 0,
                            cell_reselection_priorities: None,
                            redirected_carrier_info: None,
                            suspend_config: None,
                            deprioritisation_req: None,
                            wait_time: None,
                        })
                        .unwrap(),
                    )
                };
                let pdu = new
                    .protect_srb(0, SRB1_BEARER, DIRECTION_DOWNLINK, release.data())
                    .unwrap();
                task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&pdu))
                    .await;
                assert!(!task.resume_proc.is_in_progress());
                let mut told = Vec::new();
                while let Ok(TaskMessage::Message(m)) = nas_rx.try_recv() {
                    match m {
                        NasMessage::RrcConnectionSuspended => told.push("suspended"),
                        NasMessage::RrcConnectionRelease => told.push("released"),
                        _ => {}
                    }
                }
                if suspends {
                    assert_eq!(task.state_machine.state(), RrcState::Inactive);
                    assert_eq!(
                        task.inactive.as_ref().unwrap().t380_minutes(),
                        Some(60),
                        "the new configuration"
                    );
                    assert_eq!(task.as_security().unwrap().kgnb, new.kgnb);
                    assert_eq!(told, ["suspended"]);
                } else {
                    assert_eq!(task.state_machine.state(), RrcState::Idle);
                    assert_no_connection_context_934(&task);
                    assert_eq!(told, ["released"]);
                }
            });
        }
    }

    fn assert_no_connection_context_934(task: &RrcTask) {
        assert!(task.as_security.is_none() && task.inactive_as_security.is_none());
        assert!(task.security_before_resume.is_none());
        assert!(task.nh_chain.is_none() && task.as_ncc == 0);
        assert!(task.srb1_pdcp.is_none() && !task.srb1_suspended_for_reestablishment);
        assert!(task.inactive.is_none() && task.keyed_drbs.is_empty());
        assert!(task.srb2.is_none() && task.held_uplink_nas.is_empty());
    }

    /// #934, TS 38.331 §5.3.11: every way to RRC_IDLE discards the keys. A radio
    /// link failure on the next connection, before its SecurityModeCommand, then
    /// goes to RRC_IDLE and re-establishes nothing (§5.3.7.1).
    #[test]
    fn every_way_to_idle_discards_the_as_security_context_934() {
        for way in ["release", "radio link failure", "local", "t319", "resume"] {
            let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(as_security_on_config(), 64);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                if matches!(way, "t319" | "resume") {
                    suspended_922(&mut task, &mut rls_rx).await;
                } else {
                    camped_connected_and_keyed(&mut task, &mut rls_rx).await;
                    give_srb2_and_a_drb(&mut task);
                }
                task.nh_chain = Some(NhChain {
                    kamf: Some(TEST_KAMF),
                    nh: [1; 32],
                    ncc: 0,
                });
                task.keyed_drbs = vec![(1, 1, true)];
                match way {
                    "release" => task.handle_rrc_release().await,
                    "radio link failure" => {
                        task.handle_radio_link_failure(RlfCause::RadioLinkQualityLost)
                            .await;
                        assert!(task.reestablishment_proc.is_in_progress());
                        task.reestablishment_proc
                            .on_timer_expired(&mut task.state_machine);
                        task.enter_idle_after_radio_link_failure().await;
                    }
                    "local" => task.handle_local_release_connection(false).await,
                    "t319" => {
                        task.initiate_resume(ResumeCause::MoData).await;
                        task.resume_proc.expire_t319_for_test();
                        task.check_guard_timers().await;
                    }
                    _ => task.leave_rrc_inactive_to_idle().await,
                }
                assert_eq!(task.state_machine.state(), RrcState::Idle, "{way}");
                assert_no_connection_context_934(&task);
            });
        }

        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(as_security_on_config(), 64);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_rrc_release().await;
            while rls_rx.try_recv().is_ok() {}
            camped_and_connected_without_keys(&mut task, &mut rls_rx).await;
            task.handle_radio_link_failure(RlfCause::RadioLinkQualityLost)
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Idle);
            assert!(!task.reestablishment_proc.is_in_progress());
        });
    }

    /// #285: after activation every UL-DCCH PDU is protected at the next UL COUNT
    /// and every DL-DCCH PDU is verified at the COUNT that its SN gives.
    /// Before #285 the UE had no SRB1 PDCP site at all: it sent plaintext
    /// the gNB discarded and never deciphered what the gNB protected.
    #[test]
    fn after_activation_srb1_is_protected_both_ways() {
        use nextgsim_rrc::procedures::information_transfer::{
            encode_dl_information_transfer, DlInformationTransferParams,
        };
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(as_security_on_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            task.set_pending_kgnb(TEST_KGNB);
            task.serving_cell_id = Some(1);
            deliver_gnb_smc(&mut task, 0).await;
            let _ = next_uplink_rrc(&mut rls_rx); // the Complete
            let gnb = gnb_srb_security();

            // Uplink: protected at UL COUNT 1, then 2.
            for count in 1..=2u32 {
                let plain = OctetString::from_slice(&[0x10 + count as u8, 0xAA, 0xBB]);
                task.send_uplink_rrc(RrcChannel::UlDcch, plain.clone())
                    .await;
                let (_ch, sent) = next_uplink_rrc(&mut rls_rx);
                assert_ne!(sent.data(), plain.data());
                let opened = gnb
                    .unprotect(count, SRB1_BEARER, DIRECTION_UPLINK, sent.data())
                    .expect("the gNB verifies it at the matching COUNT");
                assert_eq!(opened, plain.data());
            }

            // Downlink: a DLInformationTransfer the gNB protected at DL COUNT 1.
            let nas = vec![0x7E, 0x00, 0x5A];
            let dl = encode_dl_information_transfer(&DlInformationTransferParams {
                rrc_transaction_id: 0,
                dedicated_nas_message: Some(nas.clone()),
            })
            .expect("encode");
            // COUNT 1 and 2 were lost; the SN says that this one is COUNT 3 (#925).
            // A replay of it is discarded and changes nothing.
            let genuine = gnb.protect(3, SRB1_BEARER, DIRECTION_DOWNLINK, &dl);
            for _ in 0..2 {
                task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&genuine))
                    .await;
                assert_eq!(task.srb1_pdcp.unwrap().rx_count, 4);
            }
            assert!(!task.reestablishment_proc.is_in_progress());
            let mut got = Vec::new();
            while let Ok(m) = nas_rx.try_recv() {
                if let TaskMessage::Message(NasMessage::NasDelivery { pdu }) = m {
                    got.push(pdu.data().to_vec());
                }
            }
            assert_eq!(got, [nas], "the deciphered NAS reaches NAS once");
        });
    }

    /// #938, TS 38.331 §5.3.6.3: the UE answers a protected CounterCheck, with the DRBs
    /// whose COUNTs differ, and ignores one without AS security.
    #[test]
    fn a_counter_check_is_answered_with_the_counts_that_differ_938() {
        use nextgsim_rrc::procedures::counter_check::{
            decode_counter_check_response, encode_counter_check,
        };
        let count = |drb_id, uplink, downlink| CountInfo {
            drb_id,
            uplink,
            downlink,
        };
        let check = CounterCheckData {
            rrc_transaction_id: 2,
            drbs: vec![count(1, 1000, 1000).msb(), count(2, 0, 0).msb()],
        };
        let plain = encode_counter_check(&check).expect("encode");
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(as_security_on_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            task.serving_cell_id = Some(1);
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&plain))
                .await;
            assert!(rls_rx.try_recv().is_err(), "no AS security");

            task.set_pending_kgnb(TEST_KGNB);
            deliver_gnb_smc(&mut task, 0).await;
            let _ = next_uplink_rrc(&mut rls_rx); // the Complete
            let gnb = gnb_srb_security();
            let protected = gnb.protect(1, SRB1_BEARER, DIRECTION_DOWNLINK, &plain);
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&protected))
                .await;
            let asked = std::iter::from_fn(|| rls_rx.try_recv().ok()).find_map(|msg| match msg {
                TaskMessage::Message(RlsMessage::ReadDrbCounts { check, established }) => {
                    Some((check, established))
                }
                _ => None,
            });
            assert_eq!(asked, Some((check.clone(), vec![])), "RLS has the COUNTs");

            for (ul_count, own, listed) in [
                (1, count(1, 1001, 1000), vec![]),
                (2, count(1, 1001, 5), vec![count(1, 1001, 5)]),
            ] {
                task.answer_counter_check(&check, &[1, 2], &[own]).await;
                let (channel, sent) = next_uplink_rrc(&mut rls_rx);
                assert_eq!(channel, RrcChannel::UlDcch);
                let opened = gnb
                    .unprotect(ul_count, SRB1_BEARER, DIRECTION_UPLINK, sent.data())
                    .expect("protected");
                let answer = decode_counter_check_response(&opened).expect("a response");
                assert_eq!((answer.rrc_transaction_id, answer.drbs), (2, listed));
            }

            task.srb1_pdcp = None;
            task.answer_counter_check(&check, &[1, 2], &[]).await;
            assert!(rls_rx.try_recv().is_err(), "the connection has ended");
        });
    }

    /// #285: a re-establishment restarts both SRB1 COUNTs at 0 (§5.3.7.4), and a
    /// new RRCSetup drops protection until its own SecurityModeCommand.
    #[test]
    fn srb1_counts_restart_where_pdcp_is_reestablished() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(as_security_on_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            task.set_pending_kgnb(TEST_KGNB);
            deliver_gnb_smc(&mut task, 0).await;
            let _ = next_uplink_rrc(&mut rls_rx);
            task.send_uplink_rrc(RrcChannel::UlDcch, OctetString::from_slice(&[1, 2]))
                .await;
            assert_eq!(task.srb1_pdcp.unwrap().tx_count, 2);
            task.reestablish_srb1_pdcp();
            assert_eq!(task.srb1_pdcp, Some(Srb1Pdcp::RE_ESTABLISHED));
        });
    }

    /// #348 real-binary run: a re-establishment that fails (T301, T311) leaves the
    /// UE in RRC_IDLE, and the SRB1 suspension goes with the connection. Kept, it
    /// discarded every DL-DCCH PDU of the UE's next connection (its
    /// SecurityModeCommand first), so the UE never recovered.
    #[test]
    fn a_failed_re_establishment_does_not_leave_srb1_suspended() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(as_security_on_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            task.set_pending_kgnb(TEST_KGNB);
            deliver_gnb_smc(&mut task, 0).await;
            let _ = next_uplink_rrc(&mut rls_rx);
            task.suspend_srb1_for_reestablishment();
            assert!(task.srb1_suspended_for_reestablishment);
            task.enter_idle_after_radio_link_failure().await;
            assert!(
                !task.srb1_suspended_for_reestablishment,
                "the next connection's SRB1 is not suspended"
            );
        });
    }

    /// #348 delta review: an RRCSetup (the fallback to a request, or a new
    /// connection) and an RRC release also end the SRB1 suspension.
    #[test]
    fn an_rrc_setup_or_release_ends_the_srb1_suspension() {
        for via_setup in [true, false] {
            let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(as_security_on_config(), 32);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                task.set_pending_kgnb(TEST_KGNB);
                deliver_gnb_smc(&mut task, 0).await;
                let _ = next_uplink_rrc(&mut rls_rx);
                task.suspend_srb1_for_reestablishment();
                assert!(task.srb1_suspended_for_reestablishment);
                if via_setup {
                    task.handle_rrc_setup(1, None).await;
                } else {
                    task.handle_rrc_release().await;
                }
                assert!(
                    !task.srb1_suspended_for_reestablishment,
                    "via_setup={via_setup}"
                );
            });
        }
    }

    /// NIA0 is refused: its MAC is all zeros, so "the MAC verified" would prove
    /// nothing, and TS 33.501 §5.11.1 does not permit NIA0 for SRBs outside
    /// unauthenticated emergency service.
    #[test]
    fn a_security_mode_command_selecting_nia0_is_refused() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            task.set_pending_kgnb(TEST_KGNB);
            let pdu = encode_security_mode_command(&SecurityModeCommandParams {
                rrc_transaction_id: 0,
                security_algorithms: SecurityAlgorithms {
                    ciphering_algorithm: CipheringAlgorithmType::Nea0,
                    integrity_algorithm: Some(IntegrityAlgorithmType::Nia0),
                },
            })
            .expect("encodes");
            let smc = decode_security_mode_command(&pdu).expect("decode");
            // An all-zero MAC, which is what NIA0 produces -- so this would verify
            // if NIA0 were accepted.
            task.handle_as_security_mode_command(smc, &pdu, [0u8; MAC_I_LEN])
                .await;

            assert!(
                task.as_security().is_none(),
                "NIA0 must not activate AS security: an all-zero MAC verifies for \
                 anyone"
            );
            assert!(
                rls_rx.try_recv().is_ok(),
                "and the refusal must be answered, not silent"
            );
        });
    }

    /// #1080, TS 33.501 §6.7.3.6: with NIA0 in the NAS the UE accepts it for the AS, and
    /// the MAC-I is of zeros (Annex D.1).
    #[test]
    fn nia0_is_accepted_when_the_nas_has_it_1080() {
        for (nas_has_nia0, mac, accepted) in [
            (true, [0; MAC_I_LEN], true),
            (true, [0, 0, 0, 1], false),
            (false, [0; MAC_I_LEN], false),
        ] {
            let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) =
                UeTaskBase::new(as_security_on_config(), 32);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                task.set_pending_kgnb(TEST_KGNB);
                task.set_nia0_allowed(nas_has_nia0);
                let pdu = encode_security_mode_command(&SecurityModeCommandParams {
                    rrc_transaction_id: 0,
                    security_algorithms: SecurityAlgorithms {
                        ciphering_algorithm: CipheringAlgorithmType::Nea0,
                        integrity_algorithm: Some(IntegrityAlgorithmType::Nia0),
                    },
                })
                .expect("encodes");
                let smc = decode_security_mode_command(&pdu).expect("decode");
                task.store_inactive_as_context(&smc);
                assert_eq!(task.inactive_as_security.is_some(), nas_has_nia0);
                task.handle_as_security_mode_command(smc, &pdu, mac).await;
                assert_eq!(
                    task.as_security().is_some(),
                    accepted,
                    "{nas_has_nia0} {mac:?}"
                );
            });
        }
    }

    /// NEA3 is accepted now (criterion 6). It used to abort activation here.
    #[test]
    fn a_security_mode_command_selecting_nea3_activates() {
        use crate::rrc::security::DIRECTION_UPLINK;
        use nextgsim_pdcp::srb_security::SrbSecurity;

        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            task.set_pending_kgnb(TEST_KGNB);
            let pdu = encode_security_mode_command(&SecurityModeCommandParams {
                rrc_transaction_id: 1,
                security_algorithms: SecurityAlgorithms {
                    ciphering_algorithm: CipheringAlgorithmType::Nea3,
                    integrity_algorithm: Some(IntegrityAlgorithmType::Nia2),
                },
            })
            .expect("encodes");
            // The gNB's MAC for a NEA3 command: integrity is still NIA2 and the SMC
            // is unciphered, so the ciphering choice does not enter the MAC.
            let k_int = derive_rrc_up_key(&TEST_KGNB, AlgorithmTypeDistinguisher::RrcInt, 2);
            let k_enc = derive_rrc_up_key(&TEST_KGNB, AlgorithmTypeDistinguisher::RrcEnc, 3);
            let mac = SrbSecurity::new(k_enc, k_int, 0, 2)
                .expect("ids")
                .compute_mac_i(SMC_PDCP_COUNT, SRB1_BEARER, DIRECTION_DOWNLINK, &pdu);
            let smc = decode_security_mode_command(&pdu).expect("decode");
            task.handle_as_security_mode_command(smc, &pdu, mac).await;

            let ctx = task
                .as_security()
                .expect("NEA3 must activate, not abort (issue #31 criterion 6)");
            assert_eq!(ctx.ciphering_algorithm, CipheringAlgorithm::Nea3);
            // And the activated context can actually protect a PDU with NEA3.
            let protected = ctx
                .protect_srb(1, SRB1_BEARER, DIRECTION_UPLINK, &[0x20, 0x08])
                .expect("NEA3 must protect");
            assert_eq!(
                ctx.unprotect_srb(1, SRB1_BEARER, DIRECTION_UPLINK, &protected)
                    .expect("and verify"),
                vec![0x20, 0x08]
            );
            let _ = next_uplink_rrc(&mut rls_rx);
        });
    }

    #[test]
    fn test_as_smc_without_kgnb_fails_closed() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            // No KgNB installed → must NOT activate and must send nothing.
            deliver_gnb_smc(&mut task, 1).await;

            assert!(task.as_security().is_none(), "no KgNB → no activation");
            assert!(
                rls_rx.try_recv().is_err(),
                "fail-closed: no SecurityModeComplete without KgNB"
            );
        });
    }

    #[test]
    fn test_as_security_key_message_stores_kgnb() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        assert!(task.pending_kgnb.is_none());
        task.set_pending_kgnb(TEST_KGNB);
        assert_eq!(task.pending_kgnb, Some(TEST_KGNB));
    }

    // ========================================================================
    // Broadcast system information (#21, TS 38.331 §5.2.1)
    // ========================================================================

    /// The gNB's own encoders build the fixtures, so the test exercises the pair
    /// the two sides actually use rather than a hand-rolled PDU.
    fn broadcast_si(nci: u64, tac: u32, mcc: u16, mnc: u16, long_mnc: bool) -> (Vec<u8>, Vec<u8>) {
        use nextgsim_rrc::procedures::system_information::{
            encode_mib, encode_sib1, CellBarredStatus, CellSelectionInfo, DmrsTypeAPosition,
            IntraFreqReselection, MibParams, PdcchConfigSib1Params, PlmnIdentityInfo, Sib1Params,
            SubCarrierSpacingCommon,
        };

        let mib = encode_mib(&MibParams {
            system_frame_number: 0,
            sub_carrier_spacing_common: SubCarrierSpacingCommon::Scs30Or120,
            ssb_subcarrier_offset: 0,
            dmrs_type_a_position: DmrsTypeAPosition::Pos2,
            pdcch_config_sib1: PdcchConfigSib1Params {
                coreset_zero: 0,
                search_space_zero: 0,
            },
            cell_barred: CellBarredStatus::NotBarred,
            intra_freq_reselection: IntraFreqReselection::Allowed,
        })
        .expect("MIB");

        let mnc_digits = if long_mnc {
            vec![
                ((mnc / 100) % 10) as u8,
                ((mnc / 10) % 10) as u8,
                (mnc % 10) as u8,
            ]
        } else {
            vec![((mnc / 10) % 10) as u8, (mnc % 10) as u8]
        };
        let sib1 = encode_sib1(&Sib1Params {
            cell_selection_info: Some(CellSelectionInfo {
                q_rx_lev_min: -70,
                q_rx_lev_min_offset: None,
                q_rx_lev_min_sul: None,
                q_qual_min: None,
                q_qual_min_offset: None,
            }),
            plmn_identity_info_list: vec![PlmnIdentityInfo {
                plmn_identity_list: vec![SibPlmnIdentity {
                    mcc: Some([
                        ((mcc / 100) % 10) as u8,
                        ((mcc / 10) % 10) as u8,
                        (mcc % 10) as u8,
                    ]),
                    mnc: mnc_digits,
                }],
                tracking_area_code: Some(tac),
                cell_identity: nci,
            }],
            ims_emergency_support: false,
            ecall_over_ims_support: false,
            ue_timers_and_constants: None,
            intra_freq_reselection_redcap: false,
            edrx_idle_hyper_sfn: None,
            snpn_nid: None,
            uac_barring: None,
        })
        .expect("SIB1");

        (mib, sib1)
    }

    /// A broadcast SIB1 replaces the UE's assumptions with what the cell actually
    /// advertises: PLMN, TAC and NCI all come off the air.
    #[test]
    fn a_broadcast_sib1_supplies_the_cells_real_identity() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        let (mib, sib1) = broadcast_si(0xABCD, 42, 262, 2, false);

        run_async(async {
            // The cell is discovered from its RLS heartbeat first, which is also
            // what installs the fabricated system info the broadcast must replace.
            task.handle_signal_changed(7, -60).await;
            task.handle_downlink_rrc(7, RrcChannel::BcchBch, OctetString::from_slice(&mib))
                .await;
            task.handle_downlink_rrc(7, RrcChannel::BcchDlSch, OctetString::from_slice(&sib1))
                .await;
        });

        let cell = task
            .cell_selector
            .get_cell(7)
            .expect("the cell must be known from its broadcast");
        assert!(cell.mib.has_mib && !cell.mib.is_barred);
        assert!(cell.sib1.has_sib1);
        assert_eq!(cell.sib1.nci, 0xABCD, "the NCI the cell broadcast");
        assert_eq!(cell.sib1.tac, 42, "the TAC the cell broadcast");
        assert_eq!(
            cell.sib1.plmn,
            CellPlmn::new(262, 2, false),
            "a PLMN this UE did NOT configure -- it came off the air -- with the \
             broadcast's TWO-digit MNC preserved (262-02 is not 262-002)"
        );
        assert_eq!(
            cell.sib1.q_rx_lev_min, -70,
            "q-RxLevMin from the broadcast cellSelectionInfo"
        );
    }

    /// **#602**: a cell's system information is logged at INFO the first time it
    /// is seen, when it changes, and when the cell is heard again after its loss.
    /// Its repeats every 80-160 ms go to TRACE, as do the broadcast PDUs. The INFO
    /// lines carry what the per-broadcast ones did: PLMN, TAC, NCI and barring.
    ///
    /// REVERT-VERIFIED: with every broadcast logged as changed, this fails at
    /// "once"; without forgetting a lost cell, or without the reset on a local
    /// release, at "heard again"; with BCCH PDUs at DEBUG, at "broadcast PDUs";
    /// with every channel at TRACE, at "procedure-channel PDUs".
    ///
    /// The INFO decisions are read from `si_change_lines`, which the logging
    /// sites fill in test builds, and the PDU level from `downlink_rrc_level`;
    /// a tracing capture could lose lines in parallel runs (#787).
    #[test]
    fn broadcast_system_information_is_logged_on_first_sight_and_change_602() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        let (mib, sib1) = broadcast_si(0xABCD, 42, 262, 2, false);
        let (_, sib1_tac_43) = broadcast_si(0xABCD, 43, 262, 2, false);

        run_async(async {
            task.handle_signal_changed(7, -60).await;
            for _ in 0..10 {
                task.handle_downlink_rrc(7, RrcChannel::BcchBch, OctetString::from_slice(&mib))
                    .await;
                task.handle_downlink_rrc(7, RrcChannel::BcchDlSch, OctetString::from_slice(&sib1))
                    .await;
            }
            task.handle_downlink_rrc(
                7,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&sib1_tac_43),
            )
            .await;
            task.handle_signal_changed(7, crate::rrc::cell_selection::CELL_LOST_THRESHOLD_DBM - 1)
                .await;
            task.handle_signal_changed(7, -60).await;
            task.handle_downlink_rrc(
                7,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&sib1_tac_43),
            )
            .await;
            // A local release reassigns the cell ids: a cell under a reused
            // id is new.
            task.handle_local_release_connection(false).await;
            task.handle_signal_changed(7, -60).await;
            task.handle_downlink_rrc(
                7,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&sib1_tac_43),
            )
            .await;
            // A procedure channel's PDU, even one that does not decode.
            task.handle_downlink_rrc(7, RrcChannel::DlCcch, OctetString::from_slice(&[0x00]))
                .await;
        });

        // What was logged at INFO because it was first seen or changed; every
        // other SIB1 and MIB went to TRACE (`log_broadcast!`).
        let logged = &task.si_change_lines;
        let count = |needle: &str| logged.iter().filter(|l| l.contains(needle)).count();
        assert_eq!(
            count("SIB1 from cell 7: plmn=262-2, tac=Some(42), nci=0xabcd"),
            1,
            "the first SIB1 at INFO, once, its 9 repeats at TRACE: {logged:#?}"
        );
        assert_eq!(
            count("MIB from cell 7: barred=false, intraFreqReselection=allowed"),
            1,
            "the cell's barring at INFO, once: {logged:#?}"
        );
        assert_eq!(
            count("SIB1 from cell 7: plmn=262-2, tac=Some(43), nci=0xabcd"),
            3,
            "the new TAC at INFO, again when the cell is heard again after its loss, and \
             again after a local release reassigned the cell ids: {logged:#?}"
        );
        assert_eq!(
            count("SIB1 from cell 7:"),
            4,
            "no other SIB1 at INFO: {logged:#?}"
        );

        assert_eq!(
            downlink_rrc_level(RrcChannel::BcchBch),
            tracing::Level::TRACE,
            "broadcast PDUs are TRACE"
        );
        assert_eq!(
            downlink_rrc_level(RrcChannel::BcchDlSch),
            tracing::Level::TRACE,
            "broadcast PDUs are TRACE"
        );
        for channel in [RrcChannel::DlCcch, RrcChannel::DlDcch, RrcChannel::Pcch] {
            assert_eq!(
                downlink_rrc_level(channel),
                tracing::Level::DEBUG,
                "procedure-channel PDUs stay DEBUG: {channel:?}"
            );
        }
    }

    /// **#602**: losing the cell the UE camps on (`ActiveCellLost`, not
    /// `CellLost`) also forgets its broadcast, so its SIB1 is logged at INFO
    /// again when the cell is heard again.
    ///
    /// REVERT-VERIFIED: without the forget on `ActiveCellLost`, this fails at
    /// "heard again" (the test above only loses a cell the UE does not camp
    /// on).
    #[test]
    fn losing_the_camped_cell_forgets_its_broadcast_602() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        let (_, sib1) = broadcast_si(0xABCD, 42, 262, 2, false);
        let line = "SIB1 from cell 7: plmn=262-2, tac=Some(42), nci=0xabcd";

        run_async(async {
            task.handle_signal_changed(7, -60).await;
            task.perform_cycle().await;
            task.handle_downlink_rrc(7, RrcChannel::BcchDlSch, OctetString::from_slice(&sib1))
                .await;
            assert_eq!(
                task.cell_selector.current_cell().map(|c| c.cell_id),
                Some(7),
                "precondition: the UE camps on cell 7, so its loss is ActiveCellLost"
            );
            task.handle_signal_changed(7, crate::rrc::cell_selection::CELL_LOST_THRESHOLD_DBM - 1)
                .await;
            assert!(
                task.cell_selector.current_cell().is_none(),
                "precondition: the camped cell was lost"
            );
            task.handle_signal_changed(7, -60).await;
            task.handle_downlink_rrc(7, RrcChannel::BcchDlSch, OctetString::from_slice(&sib1))
                .await;
        });

        let logged = &task.si_change_lines;
        assert_eq!(
            logged.iter().filter(|l| l.contains(line)).count(),
            2,
            "the SIB1 at INFO on first sight, and again when the camped cell is heard \
             again after its loss: {logged:#?}"
        );
    }

    /// The broadcast MIB decides whether the cell is barred. The fabricated one
    /// always says "not barred", so only a real broadcast can produce a barred
    /// cell — which is why this asserts on `Barred` rather than on `has_mib`.
    #[test]
    fn a_broadcast_mib_can_bar_a_cell_the_fallback_called_usable() {
        use nextgsim_rrc::procedures::system_information::{
            encode_mib, CellBarredStatus, DmrsTypeAPosition, IntraFreqReselection, MibParams,
            PdcchConfigSib1Params, SubCarrierSpacingCommon,
        };

        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        let barred = encode_mib(&MibParams {
            system_frame_number: 0,
            sub_carrier_spacing_common: SubCarrierSpacingCommon::Scs30Or120,
            ssb_subcarrier_offset: 0,
            dmrs_type_a_position: DmrsTypeAPosition::Pos2,
            pdcch_config_sib1: PdcchConfigSib1Params {
                coreset_zero: 0,
                search_space_zero: 0,
            },
            cell_barred: CellBarredStatus::Barred,
            intra_freq_reselection: IntraFreqReselection::NotAllowed,
        })
        .expect("MIB");

        run_async(async {
            task.handle_signal_changed(11, -60).await;
            assert!(
                !task.cell_selector.get_cell(11).unwrap().mib.is_barred,
                "precondition: the fabricated MIB says the cell is usable"
            );
            task.handle_downlink_rrc(11, RrcChannel::BcchBch, OctetString::from_slice(&barred))
                .await;
        });

        let mib = &task.cell_selector.get_cell(11).unwrap().mib;
        assert!(mib.is_barred, "the broadcast MIB bars the cell");
        assert!(
            !mib.is_intra_freq_reselect_allowed,
            "and forbids intra-frequency reselection"
        );
    }

    /// A SIB1 whose PLMN identity omits the MCC cannot be resolved from a single
    /// entry (TS 38.331 lets it mean "same as the previous entry"), so it must not
    /// be stored as PLMN 000 — a UE would then treat the cell as a network that
    /// does not exist.
    #[test]
    fn a_broadcast_plmn_without_an_mcc_is_not_stored() {
        use nextgsim_rrc::procedures::system_information::{
            encode_sib1, PlmnIdentityInfo, Sib1Params,
        };

        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        let sib1 = encode_sib1(&Sib1Params {
            cell_selection_info: None,
            plmn_identity_info_list: vec![PlmnIdentityInfo {
                plmn_identity_list: vec![SibPlmnIdentity {
                    mcc: None,
                    mnc: vec![0, 1],
                }],
                tracking_area_code: Some(1),
                cell_identity: 0x99,
            }],
            ims_emergency_support: false,
            ecall_over_ims_support: false,
            ue_timers_and_constants: None,
            intra_freq_reselection_redcap: false,
            edrx_idle_hyper_sfn: None,
            snpn_nid: None,
            uac_barring: None,
        })
        .expect("SIB1");

        run_async(async {
            task.handle_signal_changed(12, -60).await;
            task.handle_downlink_rrc(12, RrcChannel::BcchDlSch, OctetString::from_slice(&sib1))
                .await;
        });

        assert!(
            !task.cells_with_broadcast_si.contains(&12),
            "an unusable PLMN must not count as system information"
        );
        assert_ne!(
            task.cell_selector.get_cell(12).unwrap().sib1.nci,
            0x99,
            "and its cell identity must not be stored either"
        );
    }

    /// Once a cell has broadcast its system information, the simulated fallback
    /// must not overwrite it with the UE's own assumptions.
    #[test]
    fn the_simulated_fallback_does_not_overwrite_a_broadcast() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        let (_, sib1) = broadcast_si(0x1234, 9, 262, 2, false);

        run_async(async {
            task.handle_signal_changed(3, -60).await;
            task.handle_downlink_rrc(3, RrcChannel::BcchDlSch, OctetString::from_slice(&sib1))
                .await;
        });
        task.provide_simulated_system_info(3);

        let cell = task.cell_selector.get_cell(3).expect("known cell");
        assert_eq!(
            cell.sib1.nci, 0x1234,
            "still the broadcast NCI, not the cell id"
        );
        assert_eq!(
            cell.sib1.tac, 9,
            "still the broadcast TAC, not the default 1"
        );
    }

    /// With `require_broadcast_sib1` set, a cell that broadcasts nothing never
    /// gets fabricated system information, so it cannot be selected.
    #[test]
    fn requiring_a_broadcast_sib1_suppresses_the_simulated_fallback() {
        let config = UeConfig {
            require_broadcast_sib1: true,
            ..test_config()
        };
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);

        run_async(async { task.handle_signal_changed(5, -60).await });

        let cell = task
            .cell_selector
            .get_cell(5)
            .expect("the cell is still detected from its heartbeat");
        assert!(
            !cell.sib1.has_sib1,
            "no broadcast, no fabricated SIB1, so the cell is not selectable"
        );
    }

    /// #972: with AS security on, a cell is not used before its SIB1 is there, and it
    /// is used with the broadcast identity. A cell that sends none is logged once.
    #[test]
    fn with_as_security_a_cell_is_used_only_after_its_sib1() {
        let config = UeConfig {
            as_security_enabled: true,
            ..test_config()
        };
        let hplmn = config.hplmn;
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        let (mib, sib1) = broadcast_si(0x1234, 9, hplmn.mcc, hplmn.mnc, hplmn.long_mnc);

        run_async(async {
            let heard = tokio::time::Instant::now();
            task.handle_signal_changed(3, -60).await;
            task.handle_signal_changed(4, -60).await;
            // The MIB alone is not enough.
            task.handle_downlink_rrc(3, RrcChannel::BcchBch, OctetString::from_slice(&mib))
                .await;
            task.force_cell_selection_now();
            task.perform_cycle().await;
            assert_eq!(task.serving_cell_id, None);
            assert!(nas_rx.try_recv().is_err(), "the NAS is not told of a cell");

            task.handle_downlink_rrc(3, RrcChannel::BcchDlSch, OctetString::from_slice(&sib1))
                .await;
            task.force_cell_selection_now();
            task.perform_cycle().await;
            assert_eq!(task.serving_cell_id, Some(3));
            assert_eq!(task.serving_cell_identity(), 0x1234);
            assert!(matches!(
                nas_rx.try_recv(),
                Ok(TaskMessage::Message(NasMessage::ActiveCellChanged { .. }))
            ));

            // Cell 4 has still sent nothing.
            assert_eq!(task.cells_without_sib1(heard), [0; 0]);
            let late = tokio::time::Instant::now() + SIB1_WAIT_LOGGED_AFTER;
            assert_eq!(task.cells_without_sib1(late), [4]);
            assert_eq!(task.cells_without_sib1(late), [0; 0], "logged once");
            task.handle_signal_changed(4, i32::MIN).await;
            task.handle_signal_changed(4, -60).await;
            assert!(
                task.cells_waiting_for_sib1.contains_key(&4),
                "heard again, it waits again"
            );
            task.handle_signal_changed(4, i32::MIN).await;
            assert!(task.cells_waiting_for_sib1.is_empty());
        });
    }

    /// Default configuration keeps the pre-#21 behaviour: the fallback fabricates
    /// system information so heartbeat-only discovery still selects a cell.
    #[test]
    fn by_default_the_simulated_fallback_still_applies() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);

        run_async(async { task.handle_signal_changed(5, -60).await });

        let cell = task.cell_selector.get_cell(5).expect("detected cell");
        assert!(cell.sib1.has_sib1);
        assert_eq!(cell.sib1.nci, 5, "the fabricated NCI is the cell id");
    }

    #[test]
    fn an_undecodable_broadcast_is_dropped_without_marking_the_cell() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            task.handle_signal_changed(4, -60).await;
            task.handle_downlink_rrc(
                4,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&[0xFF, 0xFF, 0xFF]),
            )
            .await;
        });

        assert!(
            !task.cells_with_broadcast_si.contains(&4),
            "garbage must not count as a broadcast"
        );
    }

    // ========================================================================
    // Paging (#35): PCCH monitoring in RRC_IDLE (TS 38.331 §5.3.2.3)
    // ========================================================================

    use nextgsim_rrc::procedures::paging::{encode_paging, PagingRecordParams};

    /// This UE's own 5G-S-TMSI, as the NAS plane derives it from the 5G-GUTI.
    const OWN_S_TMSI: [u8; 6] = [0x55, 0x6A, 0xDE, 0xAD, 0xBE, 0xEF];

    /// A 5G-S-TMSI whose paging occasion is the CURRENT radio frame.
    ///
    /// Issue #99 made the UE drop a matching record that arrives outside its own
    /// paging occasion (TS 38.304 §7.1), so an identity-matching test needs an
    /// identity that is actually being paged now -- otherwise it asserts the
    /// occasion check by accident and fails on 127 frames out of 128.
    ///
    /// Chosen by searching identities rather than by controlling the clock: `UE_ID`
    /// determines the frame, so this is deterministic against whatever the clock
    /// reads.
    /// An identity paged in frame `sfn`, with `sfn` chosen by the caller.
    ///
    /// `sfn` is a parameter rather than read from the clock (issue #171). With the default
    /// spreading (N = T) `paging_occasion` maps each identity to exactly ONE frame per
    /// cycle, so an identity chosen for frame X stops matching at X+1 — a 10 ms window. A
    /// fixture that read the clock itself forced every caller to finish inside that window,
    /// from a random offset into it, and a caller that did not looked exactly like the AS
    /// dropping a page it should have reported.
    fn s_tmsi_paged_in_frame(config: &UeConfig, sfn: u16) -> [u8; 6] {
        let cycle = PagingCycleConfig::with_default_spreading(config.paging_default_cycle_frames)
            .expect("the configured paging cycle must be valid");
        for candidate in 0u32..=0xFFFF {
            let s_tmsi = [
                0x55,
                0x6A,
                0xDE,
                0xAD,
                (candidate >> 8) as u8,
                (candidate & 0xFF) as u8,
            ];
            let occasion = paging_occasion(ue_id_from_s_tmsi(&s_tmsi), &cycle);
            if occasion.is_paging_frame(sfn) {
                return s_tmsi;
            }
        }
        panic!("no identity pages in frame {sfn}, which cannot happen for N = T");
    }

    /// The frame these tests pin. Any legal SFN works; a fixed one keeps them reproducible.
    const PINNED_SFN: u16 = 137;

    /// An identity paged in [`PINNED_SFN`], for a task that has pinned the same frame.
    fn s_tmsi_paged_in_the_pinned_frame(config: &UeConfig) -> [u8; 6] {
        s_tmsi_paged_in_frame(config, PINNED_SFN)
    }

    /// Another subscriber's 5G-S-TMSI: same AMF (identical first two octets),
    /// different 5G-TMSI — so a comparison that only checks the AMF part, or
    /// one that ignores the identity altogether, cannot pass by accident.
    const OTHER_S_TMSI: [u8; 6] = [0x55, 0x6A, 0x00, 0x00, 0x00, 0x01];

    const PAGING_CELL: i32 = 1;

    /// A cell in radio range that this UE is NOT camped on (issue #514).
    const NEIGHBOUR_CELL: i32 = 2;

    /// Camps an idle UE on `cell` through the real detection + selection path
    /// (TS 38.304 §5.2), the precondition for monitoring that cell's paging
    /// channel at all (§5.2.5, issue #514).
    fn camp_on(task: &mut RrcTask, cell: i32) {
        run_async(async {
            task.handle_signal_changed(cell, -60).await;
            task.perform_cycle().await;
        });
        assert_eq!(
            task.serving_cell_id,
            Some(cell),
            "precondition: the UE camps on cell {cell}"
        );
        assert_eq!(task.state_machine.state(), RrcState::Idle);
    }

    fn pcch_paging(identities: &[[u8; 6]]) -> OctetString {
        let records: Vec<PagingRecordParams> = identities
            .iter()
            .map(|s_tmsi| PagingRecordParams::five_g_s_tmsi(*s_tmsi))
            .collect();
        OctetString::from_slice(&encode_paging(&records).expect("encode PCCH Paging"))
    }

    /// The NAS indications RRC sent, in order, by name (#739).
    fn nas_messages_739(rx: &mut mpsc::Receiver<TaskMessage<NasMessage>>) -> Vec<&'static str> {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            if let TaskMessage::Message(msg) = msg {
                out.push(match msg {
                    NasMessage::Paging { .. } => "paging",
                    NasMessage::RrcConnectionRelease => "release",
                    NasMessage::RrcEstablishmentFailure => "establishment-failure",
                    NasMessage::RrcConnectionResumed => "resumed",
                    _ => "other",
                });
            }
        }
        out
    }

    /// What RRC sent RLS, in order, by name (#739).
    fn rls_messages_739(rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>) -> Vec<&'static str> {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            out.push(match msg {
                TaskMessage::Message(RlsMessage::RrcPduDelivery {
                    channel: RrcChannel::UlCcch1,
                    ..
                }) => "ul-ccch1",
                TaskMessage::Message(RlsMessage::RrcPduDelivery { .. }) => "ul-other",
                TaskMessage::Message(RlsMessage::ReleaseDrbs) => "release-drbs",
                _ => "other",
            });
        }
        out
    }

    /// A PCCH Paging whose records name `identities`, 5G-S-TMSIs or fullI-RNTIs
    /// (#739).
    fn pcch_paging_of(identities: &[PagedUeIdentity]) -> OctetString {
        let records: Vec<PagingRecordParams> = identities
            .iter()
            .map(|ue_identity| PagingRecordParams {
                ue_identity: *ue_identity,
                non_3gpp_access: false,
            })
            .collect();
        OctetString::from_slice(&encode_paging(&records).expect("encode PCCH Paging"))
    }

    /// **#739**: the fullI-RNTI's five octets are its 40 bits, most significant
    /// first, as `I-RNTI-Value` carries them; the top 24 bits of the `u64` are
    /// not part of it.
    #[test]
    fn the_full_i_rnti_is_paged_as_its_40_bits_739() {
        assert_eq!(
            i_rnti_octets(0xAB01_2345_6789),
            [0x01, 0x23, 0x45, 0x67, 0x89]
        );
        assert_eq!(i_rnti_octets(1), [0, 0, 0, 0, 1]);
    }

    /// The fullI-RNTI the stored suspendConfig assigned, as a paging identity.
    fn own_i_rnti(task: &RrcTask) -> PagedUeIdentity {
        PagedUeIdentity::FullIRnti(i_rnti_octets(
            task.inactive.as_ref().expect("suspended").full_i_rnti(),
        ))
    }

    /// Pops the next paging indication the RRC layer handed to NAS.
    fn try_take_paging(
        nas_rx: &mut mpsc::Receiver<TaskMessage<NasMessage>>,
    ) -> Option<Vec<[u8; FIVE_G_S_TMSI_LEN]>> {
        while let Ok(msg) = nas_rx.try_recv() {
            if let TaskMessage::Message(NasMessage::Paging { paging_s_tmsi }) = msg {
                return Some(paging_s_tmsi);
            }
        }
        None
    }

    #[test]
    fn a_paging_record_matching_the_ues_own_5g_s_tmsi_reaches_nas() {
        let config = test_config();
        let own = s_tmsi_paged_in_the_pinned_frame(&config);
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        camp_on(&mut task, PAGING_CELL);
        task.pin_sfn(PINNED_SFN);
        task.set_paging_identity(Some(own));

        run_async(async {
            task.handle_downlink_rrc(PAGING_CELL, RrcChannel::Pcch, pcch_paging(&[own]))
                .await;
        });

        assert_eq!(
            try_take_paging(&mut nas_rx),
            Some(vec![own]),
            "the matched 5G-S-TMSI must be reported to NAS"
        );
    }

    /// PCCH is a broadcast channel, so a UE reads paging for other subscribers
    /// constantly. Answering one would start a service request the network
    /// never asked this UE for.
    #[test]
    fn a_paging_record_for_another_subscriber_is_not_reported() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        camp_on(&mut task, PAGING_CELL);
        task.set_paging_identity(Some(OWN_S_TMSI));

        run_async(async {
            task.handle_downlink_rrc(PAGING_CELL, RrcChannel::Pcch, pcch_paging(&[OTHER_S_TMSI]))
                .await;
        });

        assert!(
            try_take_paging(&mut nas_rx).is_none(),
            "a non-matching paging record must not reach NAS"
        );
    }

    /// **#171**: a record for the UE's own identity delivered OUTSIDE its paging occasion is
    /// not reported.
    ///
    /// This behaviour was correct and completely untested end to end, which is why the frame
    /// race read as a product defect: when the clock advanced past the identity's frame the
    /// record was dropped — correctly — and the test that expected it reported a failure.
    ///
    /// Now it is asserted deliberately, from both sides of the boundary in one test, so
    /// neither half can pass by the whole path being broken.
    #[test]
    fn a_record_delivered_outside_the_ues_paging_occasion_is_not_reported() {
        let config = test_config();
        let own = s_tmsi_paged_in_the_pinned_frame(&config);

        // A frame the identity's occasion does not cover. Found by search rather than
        // assumed to be PINNED_SFN + 1: `is_own_paging_occasion_at` allows a tolerance
        // window, so the next frame may still be inside it.
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) =
            UeTaskBase::new(config.clone(), 16);
        let mut probe = RrcTask::new(task_base);
        camp_on(&mut probe, PAGING_CELL);
        probe.set_paging_identity(Some(own));
        let outside = (0u16..1024)
            .find(|sfn| !probe.is_own_paging_occasion_at(u64::from(*sfn)))
            .expect("some frame must be outside a single identity's occasion");

        // NEGATIVE: outside the occasion, the record is dropped.
        probe.pin_sfn(outside);
        run_async(async {
            probe
                .handle_downlink_rrc(PAGING_CELL, RrcChannel::Pcch, pcch_paging(&[own]))
                .await;
        });
        assert!(
            try_take_paging(&mut nas_rx).is_none(),
            "a UE must not act on a page delivered outside its own occasion (TS 38.304 §7.1); \
             SFN {outside} is not in the occasion of an identity paged in {PINNED_SFN}"
        );

        // POSITIVE CONTROL: the same identity and the same record, in the right frame. Without
        // it the assertion above would pass for a UE that reports nothing at all.
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        camp_on(&mut task, PAGING_CELL);
        task.pin_sfn(PINNED_SFN);
        task.set_paging_identity(Some(own));
        run_async(async {
            task.handle_downlink_rrc(PAGING_CELL, RrcChannel::Pcch, pcch_paging(&[own]))
                .await;
        });
        assert_eq!(
            try_take_paging(&mut nas_rx),
            Some(vec![own]),
            "and inside the occasion the very same record IS reported"
        );
    }

    /// Only the matching record of a multi-UE paging message is reported: the
    /// AS filters, so NAS never sees another subscriber's identity.
    #[test]
    fn only_the_matching_record_of_a_multi_ue_paging_message_is_reported() {
        let config = test_config();
        let own = s_tmsi_paged_in_the_pinned_frame(&config);
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        camp_on(&mut task, PAGING_CELL);
        task.pin_sfn(PINNED_SFN);
        task.set_paging_identity(Some(own));

        run_async(async {
            task.handle_downlink_rrc(
                PAGING_CELL,
                RrcChannel::Pcch,
                pcch_paging(&[OTHER_S_TMSI, own, OTHER_S_TMSI]),
            )
            .await;
        });

        assert_eq!(try_take_paging(&mut nas_rx), Some(vec![own]));
    }

    /// A UE with no 5G-S-TMSI has no occasion to be inside, and must not be
    /// gated: the identity check in `handle_pcch_message` has already returned by
    /// then, so gating here would only be able to mask that.
    #[test]
    fn a_ue_without_a_paging_identity_is_not_gated_by_the_occasion_check() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let task = RrcTask::new(task_base);
        // No `set_paging_identity`.
        for sfn in [0u16, 1, 17, 511, 1023] {
            assert!(
                task.is_own_paging_occasion_at(u64::from(sfn)),
                "an identity-less UE must not be gated at SFN {sfn}"
            );
        }
    }

    /// CRITERION 5 (issue #99), at the unit level: the occasion decision itself.
    ///
    /// The end-to-end version lives in `tests/src/paging_mt_service_request.rs`;
    /// this pins the predicate, including that it is not simply always true.
    #[test]
    fn the_occasion_check_admits_the_ues_own_frame_and_rejects_a_foreign_one() {
        let config = test_config();
        let own = s_tmsi_paged_in_the_pinned_frame(&config);
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config.clone(), 16);
        let mut task = RrcTask::new(task_base);
        camp_on(&mut task, PAGING_CELL);
        task.pin_sfn(PINNED_SFN);
        task.set_paging_identity(Some(own));

        assert!(
            task.is_own_paging_occasion(),
            "an identity chosen for the pinned frame must be in its occasion"
        );

        // An identity whose paging frame is several frames away must not be.
        let cycle = PagingCycleConfig::with_default_spreading(config.paging_default_cycle_frames)
            .expect("valid cycle");
        let now = PINNED_SFN;
        let foreign = (0u32..=0xFFFF)
            .map(|candidate| {
                [
                    0x55,
                    0x6A,
                    0xDE,
                    0xAD,
                    (candidate >> 8) as u8,
                    (candidate & 0xFF) as u8,
                ]
            })
            .find(|s_tmsi| {
                let occasion = paging_occasion(ue_id_from_s_tmsi(s_tmsi), &cycle);
                // Clear the whole acceptance window, not just one frame.
                let window = (occasion.t() / 8).max(4) + 1;
                !(0..=window).any(|back| occasion.is_paging_frame(now.wrapping_sub(back)))
            })
            .expect("some identity pages in another frame");
        task.set_paging_identity(Some(foreign));
        assert!(
            !task.is_own_paging_occasion(),
            "an identity paged in another frame must be outside this occasion"
        );
    }

    /// Whether the UE tells its NAS of a page at `frame`, with `prepare` before.
    fn hears_3632(frame: u64, prepare: impl FnOnce(&mut RrcTask)) -> bool {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        camp_on(&mut task, PAGING_CELL);
        // The hashed ID of the 5G-TMSI is 1203, the paging frame 0x34 of each 128.
        let own = [0x00, 0x41, 0x12, 0x34, 0x12, 0x34];
        task.set_paging_identity(Some(own));
        task.cells_with_extended_drx.insert(PAGING_CELL);
        prepare(&mut task);
        task.pin_frame(frame);
        run_async(async {
            task.handle_downlink_rrc(PAGING_CELL, RrcChannel::Pcch, pcch_paging(&[own]))
                .await;
        });
        try_take_paging(&mut nas_rx) == Some(vec![own])
    }

    /// MICO mode (TS 24.501 §5.3.6), and awake again.
    #[test]
    fn a_ue_that_sleeps_does_not_hear_a_page_3632() {
        assert!(hears_3632(0x34, |_| {}));
        assert!(!hears_3632(0x34, |task| {
            task.set_paging_monitoring(PagingMonitoring::Off);
        }));
        assert!(hears_3632(0x34, |task| {
            task.set_paging_monitoring(PagingMonitoring::Off);
            task.set_paging_monitoring(PagingMonitoring::Normal);
        }));
    }

    /// TS 38.304 §7.4: with a cycle of 4 hyperframes the Paging Time Window begins at frame 512
    /// of the fourth, here for 2.56 s.
    #[test]
    fn a_ue_in_extended_drx_hears_a_page_in_its_window_3632() {
        const WINDOW: u64 = 3 * 1024 + 512;
        let extended = PagingMonitoring::Extended(ExtendedDrx::new(4, Some(1)));
        for (frame, hears) in [
            (0x34, false),
            (WINDOW + 0x34 - 128, false),
            (WINDOW + 0x34, true),
            (WINDOW + 0x34 + 128, true),
            (WINDOW + 0x34 + 256, false),
            (WINDOW + 0x34 + 4096, true),
        ] {
            let set = |task: &mut RrcTask| task.set_paging_monitoring(extended);
            assert_eq!(hears_3632(frame, set), hears, "{frame}");
            // In a cell that does not allow it the UE listens as usual.
            assert!(hears_3632(frame, |task| {
                task.set_paging_monitoring(extended);
                task.cells_with_extended_drx.clear();
            }));
        }
        // A cycle of 10.24 s: 5G-S-TMSI mod 1024 is 0x234.
        let one = PagingMonitoring::Extended(ExtendedDrx::new(2, None));
        for (frame, hears) in [(0x34, false), (0x234, true), (1024 + 0x234, true)] {
            let set = |task: &mut RrcTask| task.set_paging_monitoring(one);
            assert_eq!(hears_3632(frame, set), hears, "{frame}");
        }
    }

    #[test]
    fn extended_drx_does_not_count_in_rrc_inactive_3632() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        camp_on(&mut task, PAGING_CELL);
        task.set_paging_identity(Some(OWN_S_TMSI));
        task.cells_with_extended_drx.insert(PAGING_CELL);
        task.set_paging_monitoring(PagingMonitoring::Extended(ExtendedDrx::new(2, None)));
        let t = |task: &RrcTask| task.paging_frames().expect("an identity").occasion().t();
        assert_eq!(t(&task), 1024);
        task.state_machine.on_rrc_setup().expect("connected");
        task.state_machine.on_rrc_suspend().expect("inactive");
        assert_eq!(task.state_machine.state(), RrcState::Inactive);
        assert_eq!(t(&task), 128);
    }

    /// TS 38.304 §7.1: PCCH is monitored in RRC_IDLE and RRC_INACTIVE only.
    #[test]
    fn a_connected_ue_ignores_its_own_paging_record() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        camp_on(&mut task, PAGING_CELL);
        task.set_paging_identity(Some(OWN_S_TMSI));
        task.state_machine
            .transition(crate::rrc::state::RrcStateTransition::SetupComplete)
            .expect("Idle -> Connected");

        run_async(async {
            task.handle_downlink_rrc(PAGING_CELL, RrcChannel::Pcch, pcch_paging(&[OWN_S_TMSI]))
                .await;
        });

        assert!(
            try_take_paging(&mut nas_rx).is_none(),
            "a connected UE is reached on its own SRB, not by paging"
        );
    }

    /// Before a 5G-GUTI is assigned the UE has no paging identity, so no record
    /// can be for it — including one carrying all-zero octets.
    #[test]
    fn a_ue_without_a_paging_identity_reports_nothing() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        camp_on(&mut task, PAGING_CELL);

        run_async(async {
            task.handle_downlink_rrc(
                PAGING_CELL,
                RrcChannel::Pcch,
                pcch_paging(&[[0u8; 6], OWN_S_TMSI]),
            )
            .await;
        });

        assert!(
            try_take_paging(&mut nas_rx).is_none(),
            "no identity installed → no match"
        );
    }

    /// A deleted paging identity (deregistration) stops paging responses.
    #[test]
    fn a_cleared_paging_identity_stops_matching() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        camp_on(&mut task, PAGING_CELL);
        task.set_paging_identity(Some(OWN_S_TMSI));
        task.set_paging_identity(None);

        run_async(async {
            task.handle_downlink_rrc(PAGING_CELL, RrcChannel::Pcch, pcch_paging(&[OWN_S_TMSI]))
                .await;
        });

        assert!(try_take_paging(&mut nas_rx).is_none());
    }

    #[test]
    fn an_undecodable_pcch_pdu_is_dropped_without_reporting() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RrcTask::new(task_base);
        camp_on(&mut task, PAGING_CELL);
        task.set_paging_identity(Some(OWN_S_TMSI));

        run_async(async {
            task.handle_downlink_rrc(
                PAGING_CELL,
                RrcChannel::Pcch,
                OctetString::from_slice(&[0xFF, 0xFF, 0xFF]),
            )
            .await;
        });

        assert!(try_take_paging(&mut nas_rx).is_none());
    }

    /// **#514**, TS 38.304 §5.2.5: a UE camped normally monitors the paging
    /// channel of the cell it camps on, not of every cell it hears. PCCH is an
    /// RLS broadcast, so the neighbour's page reaches this UE; acting on it
    /// would make page-all and targeted paging (TS 23.502 §4.2.3.3) measure
    /// the same.
    ///
    /// Both cells are in range and both carry the identical, matching record
    /// in the UE's own occasion, so the camped cell is the only difference
    /// between the two outcomes.
    #[test]
    fn a_page_is_acted_on_only_from_the_camped_cell_not_from_a_neighbour() {
        let config = test_config();
        let own = s_tmsi_paged_in_the_pinned_frame(&config);
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        camp_on(&mut task, PAGING_CELL);
        run_async(async {
            // The neighbour is detected (weaker), so the UE stays camped on PAGING_CELL.
            task.handle_signal_changed(NEIGHBOUR_CELL, -80).await;
        });
        assert_eq!(task.serving_cell_id, Some(PAGING_CELL), "still camped");
        task.pin_sfn(PINNED_SFN);
        task.set_paging_identity(Some(own));

        // The neighbour's page: heard, not acted on.
        run_async(async {
            task.handle_downlink_rrc(NEIGHBOUR_CELL, RrcChannel::Pcch, pcch_paging(&[own]))
                .await;
        });
        assert!(
            try_take_paging(&mut nas_rx).is_none(),
            "a page from cell {NEIGHBOUR_CELL} must not reach NAS while the UE camps on \
             cell {PAGING_CELL} (TS 38.304 §5.2.5)"
        );

        // POSITIVE CONTROL: the same bytes from the camped cell are acted on.
        run_async(async {
            task.handle_downlink_rrc(PAGING_CELL, RrcChannel::Pcch, pcch_paging(&[own]))
                .await;
        });
        assert_eq!(
            try_take_paging(&mut nas_rx),
            Some(vec![own]),
            "the camped cell's page must reach NAS"
        );
    }

    /// #514, the mirror image: camped on the OTHER cell, the roles swap, so the
    /// filter follows the camped cell rather than favouring a particular id.
    #[test]
    fn the_paging_filter_follows_the_camped_cell() {
        let config = test_config();
        let own = s_tmsi_paged_in_the_pinned_frame(&config);
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        camp_on(&mut task, NEIGHBOUR_CELL);
        task.pin_sfn(PINNED_SFN);
        task.set_paging_identity(Some(own));

        run_async(async {
            task.handle_downlink_rrc(PAGING_CELL, RrcChannel::Pcch, pcch_paging(&[own]))
                .await;
        });
        assert!(
            try_take_paging(&mut nas_rx).is_none(),
            "camped on cell {NEIGHBOUR_CELL}, a page from cell {PAGING_CELL} is ignored"
        );

        run_async(async {
            task.handle_downlink_rrc(NEIGHBOUR_CELL, RrcChannel::Pcch, pcch_paging(&[own]))
                .await;
        });
        assert_eq!(try_take_paging(&mut nas_rx), Some(vec![own]));
    }

    /// #514: with no camped cell (TS 38.304 "any cell selection") there is no
    /// paging channel to monitor, so a page is not acted on until the UE camps.
    #[test]
    fn a_ue_with_no_camped_cell_acts_on_no_page_until_it_camps() {
        let config = test_config();
        let own = s_tmsi_paged_in_the_pinned_frame(&config);
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        task.pin_sfn(PINNED_SFN);
        task.set_paging_identity(Some(own));
        assert!(task.serving_cell_id.is_none(), "precondition: not camped");

        run_async(async {
            task.handle_downlink_rrc(PAGING_CELL, RrcChannel::Pcch, pcch_paging(&[own]))
                .await;
        });
        assert!(
            try_take_paging(&mut nas_rx).is_none(),
            "an uncamped UE monitors no paging channel"
        );

        camp_on(&mut task, PAGING_CELL);
        run_async(async {
            task.handle_downlink_rrc(PAGING_CELL, RrcChannel::Pcch, pcch_paging(&[own]))
                .await;
        });
        assert_eq!(
            try_take_paging(&mut nas_rx),
            Some(vec![own]),
            "once camped, the same page is acted on"
        );
    }

    /// #521, TS 38.304 §5.2.8: a UE camped on an acceptable cell (its selected
    /// PLMN is not broadcast: Camped on Any Cell) monitors no paging channel, so a
    /// matching in-occasion page from that very cell does not reach NAS. Once NAS
    /// selects the cell's PLMN the same camp is suitable (camped normally,
    /// §5.2.5), and the same page does.
    #[test]
    fn a_ue_camped_on_an_acceptable_cell_acts_on_no_page_until_camped_normally() {
        use crate::rrc::cell_selection::{CellCategory, Plmn};
        let config = test_config();
        let own = s_tmsi_paged_in_the_pinned_frame(&config);
        let home = Plmn::new(config.hplmn.mcc, config.hplmn.mnc, config.hplmn.long_mnc);
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        // A PLMN no cell here broadcasts: the only selectable cell is acceptable.
        task.cell_selector
            .set_selected_plmn(Some(Plmn::new(262, 30, true)));
        camp_on(&mut task, PAGING_CELL);
        assert_eq!(
            task.cell_selector.current_cell().map(|c| c.category),
            Some(CellCategory::AcceptableCell),
            "precondition: camped on any cell"
        );
        task.pin_sfn(PINNED_SFN);
        task.set_paging_identity(Some(own));

        run_async(async {
            task.handle_downlink_rrc(PAGING_CELL, RrcChannel::Pcch, pcch_paging(&[own]))
                .await;
        });
        assert!(
            try_take_paging(&mut nas_rx).is_none(),
            "camped on an acceptable cell, the page is not acted on"
        );

        // NAS selects the PLMN the cell broadcasts: the same camp becomes suitable.
        task.cell_selector.set_selected_plmn(Some(home));
        task.force_cell_selection_now();
        run_async(async { task.perform_cycle().await });
        assert_eq!(task.serving_cell_id, Some(PAGING_CELL));
        assert_eq!(
            task.cell_selector.current_cell().map(|c| c.category),
            Some(CellCategory::SuitableCell),
            "the same cell, now camped normally"
        );
        run_async(async {
            task.handle_downlink_rrc(PAGING_CELL, RrcChannel::Pcch, pcch_paging(&[own]))
                .await;
        });
        assert_eq!(
            try_take_paging(&mut nas_rx),
            Some(vec![own]),
            "camped normally, the same page reaches NAS"
        );
    }

    /// #567, TS 38.304 §4.5: a UE whose selected PLMN no cell broadcasts, camped
    /// on a cell of a PLMN of its equivalent-PLMN list, is camped normally on a
    /// suitable cell, so a matching in-occasion page from that cell reaches NAS.
    #[test]
    fn a_ue_camped_on_an_equivalent_plmn_cell_acts_on_its_page() {
        use crate::rrc::cell_selection::{CellCategory, Plmn};
        let config = test_config();
        let own = s_tmsi_paged_in_the_pinned_frame(&config);
        let home = Plmn::new(config.hplmn.mcc, config.hplmn.mnc, config.hplmn.long_mnc);
        let selected = Plmn::new(262, 30, true);
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let mut task = RrcTask::new(task_base);
        // Registered on a PLMN no cell here broadcasts; the cells' PLMN is one of
        // its equivalents.
        task.cell_selector.set_selected_plmn(Some(selected));
        task.cell_selector
            .set_registered_plmns(Some(selected), vec![home]);
        camp_on(&mut task, PAGING_CELL);
        assert_eq!(
            task.cell_selector.current_cell().map(|c| c.category),
            Some(CellCategory::SuitableCell),
            "an equivalent-PLMN cell is suitable: camped normally"
        );
        task.pin_sfn(PINNED_SFN);
        task.set_paging_identity(Some(own));

        run_async(async {
            task.handle_downlink_rrc(PAGING_CELL, RrcChannel::Pcch, pcch_paging(&[own]))
                .await;
        });
        assert_eq!(
            try_take_paging(&mut nas_rx),
            Some(vec![own]),
            "camped normally on an equivalent-PLMN cell, the page reaches NAS"
        );
    }

    /// Connects on [`PAGING_CELL`] and hands over to [`NEIGHBOUR_CELL`] through the
    /// real command path, leaving `serving_cell_id` on the target while the cell
    /// selector still camps on the source (the divergence of the #518 review).
    async fn handed_over_to_the_neighbour(
        task: &mut RrcTask,
        rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
    ) {
        camped_connected_and_keyed(task, rls_rx).await;
        task.handle_signal_changed(NEIGHBOUR_CELL, -70).await;
        let pdu = handover_command_pdu(NEIGHBOUR_CELL as u16, 500);
        task.handle_handover_command(PAGING_CELL, parse_handover_command(&pdu).expect("parse"))
            .await;
        assert_eq!(
            task.serving_cell_id,
            Some(NEIGHBOUR_CELL),
            "precondition: the handover to cell {NEIGHBOUR_CELL} completed"
        );
        assert_eq!(task.state_machine.state(), RrcState::Connected);
    }

    /// **#518 review, MAJOR 1**: handover A -> B, RRCRelease, B fades, then a page from
    /// A, the only cell left, must reach NAS.
    ///
    /// The handover moved `serving_cell_id` to B but left the cell selector camped on
    /// A. B's loss then arrived as a plain `CellLost`, `serving_cell_id` stayed on a
    /// cell the UE could no longer hear, and selection kept reporting "no change"
    /// because its own camp (A) was unchanged. The #514 guard then dropped every page
    /// from A: a lost MT call. TS 38.304 §5.2.6 has the UE select a cell on the
    /// release, and §5.2.5 has it monitor the paging channel of THAT cell.
    #[test]
    fn a_page_from_the_remaining_cell_reaches_nas_after_handover_release_and_target_loss() {
        let config = test_config();
        let own = s_tmsi_paged_in_the_pinned_frame(&config);
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(config, 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            handed_over_to_the_neighbour(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(NEIGHBOUR_CELL, RrcChannel::DlDcch, plain_release())
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Idle, "precondition");

            // B fades below the lost threshold, and the next idle cycle runs.
            task.handle_signal_changed(NEIGHBOUR_CELL, -125).await;
            task.force_cell_selection_now();
            task.perform_cycle().await;
        });
        assert_eq!(
            task.serving_cell_id,
            Some(PAGING_CELL),
            "the UE must camp on the cell it can still hear, not keep the lost target"
        );
        assert_eq!(
            task.cell_selector.current_cell().map(|c| c.cell_id),
            task.serving_cell_id,
            "and the selector's camp and the serving cell must agree"
        );

        while nas_rx.try_recv().is_ok() {}
        task.pin_sfn(PINNED_SFN);
        task.set_paging_identity(Some(own));
        run_async(async {
            task.handle_downlink_rrc(PAGING_CELL, RrcChannel::Pcch, pcch_paging(&[own]))
                .await;
        });
        assert_eq!(
            try_take_paging(&mut nas_rx),
            Some(vec![own]),
            "the page from cell {PAGING_CELL}, the cell the UE camps on, must reach NAS"
        );
    }

    /// #1119: NAS gets the TAI of the cell that a handover led to, at once or with its SIB1.
    #[test]
    fn nas_gets_the_cell_after_a_handover_1119() {
        for is_sib1_late in [false, true] {
            let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(test_config(), 32);
            let mut task = RrcTask::new(task_base);
            let mut cells = move || {
                let mut told = Vec::new();
                while let Ok(message) = nas_rx.try_recv() {
                    if let TaskMessage::Message(NasMessage::ActiveCellChanged {
                        previous_tai,
                        serving_tai,
                        ..
                    }) = message
                    {
                        told.push((previous_tai.tac, serving_tai.tac));
                    }
                }
                told
            };
            let sib1 = OctetString::from_slice(&sib1_in_area(
                broadcast_guard_timers(),
                NEIGHBOUR_CELL as u64,
                None,
                9,
            ));
            run_async(async {
                if !is_sib1_late {
                    task.handle_signal_changed(NEIGHBOUR_CELL, -70).await;
                    task.handle_broadcast_bcch_dl_sch(NEIGHBOUR_CELL, &sib1)
                        .await;
                }
                handed_over_to_the_neighbour(&mut task, &mut rls_rx).await;
                let told = cells();
                if is_sib1_late {
                    assert!(told.iter().all(|(_, tac)| *tac != 9), "{told:?}");
                    for _ in 0..2 {
                        task.handle_broadcast_bcch_dl_sch(NEIGHBOUR_CELL, &sib1)
                            .await;
                    }
                    assert_eq!(cells(), [(0, 9)]);
                } else {
                    assert_eq!(told.last().map(|(_, tac)| *tac), Some(9), "{told:?}");
                }
            });
        }
    }

    /// #518 review, MAJOR 1, the release itself: TS 38.304 §5.2.6 has the UE select a
    /// cell at the RRCRelease, so the first idle cycle after a release that followed a
    /// handover puts the serving cell and the selector's camp back in step. Here the
    /// source is the stronger cell and nothing is lost, so only the selection on the
    /// release can move the UE onto it.
    #[test]
    fn a_release_after_a_handover_reselects_and_monitors_the_cell_it_camps_on() {
        let config = test_config();
        let own = s_tmsi_paged_in_the_pinned_frame(&config);
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(config, 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            handed_over_to_the_neighbour(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(NEIGHBOUR_CELL, RrcChannel::DlDcch, plain_release())
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Idle, "precondition");
            task.force_cell_selection_now();
            task.perform_cycle().await;
        });
        // Cell selection, not reselection: the stronger cell (-60 dBm vs -70 dBm).
        assert_eq!(task.serving_cell_id, Some(PAGING_CELL));
        assert_eq!(
            task.cell_selector.current_cell().map(|c| c.cell_id),
            task.serving_cell_id,
            "the selector's camp and the serving cell must agree after the release"
        );

        while nas_rx.try_recv().is_ok() {}
        task.pin_sfn(PINNED_SFN);
        task.set_paging_identity(Some(own));
        run_async(async {
            task.handle_downlink_rrc(PAGING_CELL, RrcChannel::Pcch, pcch_paging(&[own]))
                .await;
        });
        assert_eq!(
            try_take_paging(&mut nas_rx),
            Some(vec![own]),
            "the page from the camped cell must reach NAS"
        );
    }

    /// #518 review: only the loss of the SERVING cell takes the serving cell away. After
    /// a handover the selector still camps on the source; the source fading reported
    /// `ActiveCellLost` and cleared `serving_cell_id` while the UE was connected on the
    /// target, so every DL-DCCH from the target would then have been dropped.
    #[test]
    fn losing_the_handover_source_leaves_the_target_serving() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            handed_over_to_the_neighbour(&mut task, &mut rls_rx).await;
            task.handle_signal_changed(PAGING_CELL, -125).await;
        });
        assert_eq!(
            task.serving_cell_id,
            Some(NEIGHBOUR_CELL),
            "the source fading must not take away the target the UE is connected on"
        );
        assert_eq!(task.state_machine.state(), RrcState::Connected);

        // POSITIVE CONTROL: losing the target itself, the serving cell, is seen,
        // although the selector never camped on the target: its measurement is gone,
        // which is what radio link monitoring reads. The serving cell stays, because
        // in RRC_CONNECTED its loss is a radio link failure (see the test below).
        run_async(async {
            task.handle_signal_changed(NEIGHBOUR_CELL, -125).await;
        });
        assert_eq!(task.serving_cell_id, Some(NEIGHBOUR_CELL));
        assert_eq!(
            task.measurement_manager.rsrp(NEIGHBOUR_CELL),
            None,
            "losing the serving cell must remove its measurement"
        );
    }

    /// #518 review round 2, the same gap without a handover: the selector camps on the
    /// serving cell, so its loss arrives as `ActiveCellLost`. That arm also cleared
    /// `serving_cell_id` in RRC_CONNECTED, and T310 never started either.
    #[test]
    fn a_connected_ue_that_loses_its_only_cell_runs_t310() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_signal_changed(PAGING_CELL, -125).await;
            assert_eq!(task.state_machine.state(), RrcState::Connected);
            for _ in 0..10 {
                task.perform_cycle().await;
                if task.rlf_detector.t310_is_running() {
                    break;
                }
            }
            assert!(
                task.rlf_detector.t310_is_running(),
                "losing the serving cell in RRC_CONNECTED must start T310 (§5.3.10.3)"
            );
        });
    }

    /// **#518 review round 2**: a CONNECTED UE that loses its handover target must
    /// declare radio link failure. The target's loss arrives as `CellLost` (the
    /// selector still camps on the source). Clearing `serving_cell_id` there made
    /// `evaluate_radio_link_quality` return early, so T310 never started and the UE
    /// stayed CONNECTED to nothing, ignoring every page. TS 38.331 §5.3.10.3: no
    /// sample of the serving cell is out-of-sync, N310 of them start T310, and its
    /// expiry is RLF, which re-establishes on a keyed UE (§5.3.7.2).
    #[test]
    fn a_connected_ue_that_loses_its_handover_target_runs_t310_to_rlf() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            handed_over_to_the_neighbour(&mut task, &mut rls_rx).await;
            give_srb2_and_a_drb(&mut task);
            task.handle_signal_changed(NEIGHBOUR_CELL, -125).await;
            assert_eq!(task.state_machine.state(), RrcState::Connected);
            assert!(!task.rlf_detector.t310_is_running(), "precondition");

            // N310 out-of-sync indications from the production cycle, without the test
            // touching the detector's counters.
            for _ in 0..10 {
                task.perform_cycle().await;
                if task.rlf_detector.t310_is_running() {
                    break;
                }
            }
            assert!(
                task.rlf_detector.t310_is_running(),
                "the lost serving cell gives no sample, which is out-of-sync, so T310 must \
                 start (TS 38.331 §5.3.10.3)"
            );

            task.rlf_detector.expire_t310_for_test();
            task.check_guard_timers().await;
            assert!(
                task.reestablishment_proc.is_in_progress(),
                "T310 expiry is a radio link failure, and a keyed UE re-establishes \
                 (§5.3.7.2) instead of staying CONNECTED to nothing"
            );
        });
    }

    /// **#518 review, MINOR 2**, #514 in RRC_INACTIVE: a suspended UE answers a RAN
    /// page with a resume (TS 38.331 §5.3.13.2), so a neighbour's page acted on would
    /// send an `RRCResumeRequest1` towards a cell the UE does not camp on. It must send
    /// nothing; the camped cell's identical page must resume with `mt-Access`. The page
    /// names the fullI-RNTI: since #739 a 5G-S-TMSI page is CN paging, answered from
    /// RRC_IDLE.
    #[test]
    fn a_neighbours_page_to_an_inactive_ue_sends_no_resume_request() {
        use nextgsim_rrc::procedures::rrc_resume::{decode_rrc_resume_request1, ResumeCauseValue};
        let config = test_config();
        let own = s_tmsi_paged_in_the_pinned_frame(&config);
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(config, 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            // The neighbour is in range (weaker), so its PCCH reaches this UE.
            task.handle_signal_changed(NEIGHBOUR_CELL, -80).await;
            task.handle_downlink_rrc(
                PAGING_CELL,
                RrcChannel::DlDcch,
                suspending_release(Some(30), vec![PAGING_CELL as u64]),
            )
            .await;
            assert_eq!(
                task.state_machine.state(),
                RrcState::Inactive,
                "precondition"
            );
            // The §5.2.6 selection on the release keeps the UE on the stronger cell.
            task.force_cell_selection_now();
            task.perform_cycle().await;
            assert_eq!(
                task.serving_cell_id,
                Some(PAGING_CELL),
                "precondition: camped"
            );
            while rls_rx.try_recv().is_ok() {}
            while nas_rx.try_recv().is_ok() {}

            task.pin_sfn(PINNED_SFN);
            task.set_paging_identity(Some(own));
            let i_rnti = own_i_rnti(&task);
            task.handle_downlink_rrc(NEIGHBOUR_CELL, RrcChannel::Pcch, pcch_paging_of(&[i_rnti]))
                .await;
            assert!(
                next_uplink_rrc_opt(&mut rls_rx).is_none(),
                "a page from cell {NEIGHBOUR_CELL} must not make a UE camped on cell \
                 {PAGING_CELL} resume (TS 38.304 §5.2.5)"
            );
            assert!(try_take_paging(&mut nas_rx).is_none(), "nor reach NAS");
            assert_eq!(task.state_machine.state(), RrcState::Inactive);

            // POSITIVE CONTROL: the camped cell's identical page resumes.
            task.handle_downlink_rrc(PAGING_CELL, RrcChannel::Pcch, pcch_paging_of(&[i_rnti]))
                .await;
            let (channel, pdu) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlCcch1);
            assert_eq!(
                decode_rrc_resume_request1(pdu.data())
                    .expect("real UPER")
                    .resume_cause,
                ResumeCauseValue::MtAccess
            );
        });
    }

    // ========================================================================
    // Idle-mode cell reselection from broadcast parameters (issue #50)
    // ========================================================================

    /// Encodes a `SystemInformation` carrying SIB2 (and optionally SIB3
    /// neighbour offsets), the way the gNB broadcasts it.
    fn broadcast_reselection_si(
        q_hyst_db: i32,
        t_reselection_s: u8,
        neighbours: &[(u16, i32)],
    ) -> Vec<u8> {
        use nextgsim_rrc::procedures::system_information::{
            encode_system_information, IntraFreqNeighbour, Sib2Params, Sib3Params,
            SystemInformationParams,
        };
        encode_system_information(&SystemInformationParams {
            sib2: Some(Sib2Params {
                q_hyst_db,
                t_reselection_s,
                cell_reselection_priority: 6,
                q_rx_lev_min: -70,
                s_intra_search_p: 31,
                thresh_serving_low_p: 4,
            }),
            sib3: if neighbours.is_empty() {
                None
            } else {
                Some(Sib3Params {
                    intra_freq_neighbours: neighbours
                        .iter()
                        .map(|&(phys_cell_id, q_offset_db)| IntraFreqNeighbour {
                            phys_cell_id,
                            q_offset_db,
                        })
                        .collect(),
                })
            },
            sib4: None,
            sib19: None,
            ..Default::default()
        })
        .expect("the reselection SI must encode")
    }

    /// #1066: the timing advance follows the UE, stays as long as SIB19 is valid, and
    /// ends when the cell sends its system information without SIB19.
    #[tokio::test]
    async fn the_timing_follows_the_ue_and_ends_with_sib19_1066() {
        use nextgsim_common::geo::GeoLocation;
        use nextgsim_rrc::procedures::ntn_timing::EphemerisStateVector;
        use nextgsim_rrc::procedures::system_information::{
            encode_system_information, Sib19Params, SystemInformationParams,
        };

        let at = |lon| GeoLocation::new(0.0, lon, Some(0.0));
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let ue = task_base.whereabouts.clone();
        let mut task = RrcTask::new(task_base);
        let sib19 = |epoch_sfn| {
            let satellite = GeoLocation::new(0.0, 0.0, Some(600_000.0)).to_ecef();
            encode_system_information(&SystemInformationParams {
                sib19: Some(Sib19Params {
                    ntn_config: NtnServingCellConfig {
                        epoch_sfn,
                        epoch_subframe: 0,
                        ul_sync_validity_index: 1, // 10 s
                        cell_specific_k_offset: 19,
                        ta_common: 0,
                        ta_common_drift: None,
                        ephemeris: EphemerisStateVector::from_ecef(satellite, [0.0; 3]).unwrap(),
                    },
                    t_service: None,
                    distance_thresh: None,
                }),
                ..Default::default()
            })
            .expect("SIB19")
        };
        async fn hear(task: &mut RrcTask, si: &[u8]) {
            task.handle_downlink_rrc(1, RrcChannel::BcchDlSch, OctetString::from_slice(si))
                .await;
        }
        let mut news = || {
            let mut seen = Vec::new();
            while let Ok(TaskMessage::Message(msg)) = rls_rx.try_recv() {
                match msg {
                    RlsMessage::ApplyNtnPrecompensation { ta_us, .. } => {
                        seen.push(Some(ta_us.round() as i64));
                    }
                    RlsMessage::ClearNtnPrecompensation => seen.push(None),
                    _ => {}
                }
            }
            seen
        };

        hear(&mut task, &sib19(1)).await;
        assert_eq!(news(), [], "the UE does not know where it is");
        ue.move_to(at(0.0)).unwrap();
        task.derive_ntn_precompensation().await;
        assert_eq!(news(), [Some(4003)], "2 x 600 km");
        hear(&mut task, &sib19(9)).await;
        assert_eq!(news(), [], "the same, only with another epochTime");
        ue.move_to(at(90.0)).unwrap();
        task.derive_ntn_precompensation().await;
        assert_eq!(news(), [Some(63069)], "a quarter of the globe away");
        assert!(ue.describe().contains("timing_advance_us: 63069"));

        let in_s = |s| tokio::time::Instant::now() + std::time::Duration::from_secs(s);
        task.expire_ntn_precompensation(in_s(8)).await;
        assert_eq!(news(), [], "valid for 10 s");
        task.expire_ntn_precompensation(in_s(10)).await;
        assert_eq!(news(), [None]);
        assert!(!ue.describe().contains("timing_advance_us"));

        hear(&mut task, &sib19(20)).await;
        assert_eq!(news(), [Some(63069)]);
        hear(&mut task, &broadcast_reselection_si(10, 3, &[])).await;
        assert_eq!(news(), [None], "the cell is on the ground");
        hear(&mut task, &broadcast_reselection_si(10, 3, &[])).await;
        assert_eq!(news(), []);

        hear(&mut task, &sib19(30)).await;
        assert_eq!(news(), [Some(63069)]);
        task.serving_cell_id = Some(2);
        task.expire_ntn_precompensation(in_s(0)).await;
        assert_eq!(news(), [None], "the UE is on another cell");

        // The task does it when it hears that the UE has moved.
        task.serving_cell_id = Some(1);
        hear(&mut task, &sib19(40)).await;
        assert_eq!(news(), [Some(63069)]);
        ue.move_to(at(0.0)).unwrap();
        let (tx, rx) = mpsc::channel(4);
        let run = tokio::spawn(async move { task.run(rx).await });
        let moved = TaskMessage::Message(RrcMessage::LocationChanged);
        tx.send(moved).await.unwrap();
        tx.send(TaskMessage::Shutdown).await.unwrap();
        run.await.unwrap();
        assert!(news().contains(&Some(4003)));
    }

    /// #50, criterion 2 and criterion 3: a camped idle UE takes `Q_hyst` and
    /// `Treselection` from BROADCAST SIB2 rather than from the compile-time
    /// constants, and this runs on the production `RrcTask` path — not a
    /// test-only construction of the reselection logic.
    #[test]
    fn a_camped_ue_takes_q_hyst_and_t_reselection_from_broadcast_sib2() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        // Values that are NOT the constants, so the assertion cannot pass on the
        // defaults: DEFAULT_Q_HYST_DB is 4 and the default t_reselection is 1000 ms.
        let si = broadcast_reselection_si(10, 3, &[]);

        run_async(async {
            task.handle_signal_changed(1, -60).await;
            task.perform_cycle().await;
            assert_eq!(
                task.serving_cell_id,
                Some(1),
                "must camp before broadcasting"
            );
            task.handle_downlink_rrc(1, RrcChannel::BcchDlSch, OctetString::from_slice(&si))
                .await;
        });

        let params = task.cell_selector.reselection_params();
        assert!(
            params.from_broadcast,
            "the parameters must be marked as coming from the network"
        );
        assert_eq!(
            params.q_hyst, 10,
            "q-Hyst must come from SIB2, not DEFAULT_Q_HYST_DB"
        );
        assert_eq!(
            params.t_reselection, 3000,
            "t-ReselectionNR is in SECONDS on the wire and milliseconds here"
        );
        assert_eq!(params.serving_priority, Some(6));
    }

    /// The R-criterion itself: a neighbour better ranked than the serving cell by
    /// more than the BROADCAST `Q_hyst`, held for longer than the BROADCAST
    /// `Treselection`, causes a reselection — and one held for less does not.
    ///
    /// `t_reselection_s: 0` makes the time-to-trigger elapse immediately, so the
    /// test asserts the criterion rather than sleeping. A separate assertion
    /// covers the not-yet-elapsed case with a non-zero timer.
    #[test]
    fn a_camped_ue_reselects_a_neighbour_that_beats_r_s_for_t_reselection() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        // q-Hyst 6 dB, Treselection 0 s.
        let si = broadcast_reselection_si(6, 0, &[]);

        run_async(async {
            task.handle_signal_changed(1, -80).await;
            task.perform_cycle().await;
            assert_eq!(task.serving_cell_id, Some(1));
            task.handle_downlink_rrc(1, RrcChannel::BcchDlSch, OctetString::from_slice(&si))
                .await;

            // R_s = -80 + 6 = -74. A neighbour at -76 does NOT beat it.
            task.handle_signal_changed(2, -76).await;
            task.force_cell_selection_now();
            task.perform_cycle().await;
            assert_eq!(
                task.serving_cell_id,
                Some(1),
                "a neighbour inside the broadcast hysteresis must not win: \
                 R_n = -76 is not > R_s = -80 + 6"
            );

            // A neighbour at -70 does: R_n = -70 > R_s = -74.
            task.handle_signal_changed(2, -70).await;
            task.force_cell_selection_now();
            task.perform_cycle().await;
            assert_eq!(
                task.serving_cell_id,
                Some(2),
                "R_n = -70 beats R_s = -74 and Treselection is 0 s, so the UE \
                 must reselect"
            );
        });
    }

    /// `Treselection` is honoured: the same margin that reselected above does
    /// nothing while the candidate has not been better for long enough.
    #[test]
    fn a_better_neighbour_does_not_win_before_t_reselection_elapses() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        // Same 6 dB hysteresis, but a 7 s timer that cannot elapse during the test.
        let si = broadcast_reselection_si(6, 7, &[]);

        run_async(async {
            task.handle_signal_changed(1, -80).await;
            task.perform_cycle().await;
            task.handle_downlink_rrc(1, RrcChannel::BcchDlSch, OctetString::from_slice(&si))
                .await;

            task.handle_signal_changed(2, -70).await;
            // Twice, because the first evaluation only ARMS the candidate.
            task.force_cell_selection_now();
            task.perform_cycle().await;
            task.force_cell_selection_now();
            task.perform_cycle().await;
            assert_eq!(
                task.serving_cell_id,
                Some(1),
                "the neighbour is better ranked but has not held it for the \
                 broadcast Treselection of 7 s"
            );
        });
    }

    /// The `Qoffset` term of `R_n`, which did not exist before: the SAME signal
    /// levels that reselect with no offset must NOT reselect once SIB3 gives the
    /// neighbour a positive `q-OffsetCell`.
    ///
    /// This is the assertion the old `best_dbm > current_dbm + q_hyst`
    /// comparison could not make, because it had no per-cell term at all.
    #[test]
    fn a_broadcast_q_offset_cell_makes_a_neighbour_less_attractive() {
        // The neighbour's PCI is derived from the NCI its SIB1 broadcast, the
        // same way the gNB derives it (the #37 convention). Its PLMN must be the
        // UE's own configured one (the default config's 0-00), or the cell is
        // out-of-PLMN and cell selection never considers it suitable -- which
        // would make this test pass for the wrong reason.
        let hplmn = test_config().hplmn;
        let (mib2, sib1_cell2) = broadcast_si(0x2000, 42, hplmn.mcc, hplmn.mnc, hplmn.long_mnc);
        let neighbour_pci = phys_cell_id_from_nci(0x2000);

        // Control: no SIB3 offset, so R_n = -70 > R_s = -80 + 6 and it reselects.
        let (task_base, _a, _n, _r, _l) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            task.handle_signal_changed(1, -80).await;
            task.perform_cycle().await;
            let si = broadcast_reselection_si(6, 0, &[]);
            task.handle_downlink_rrc(1, RrcChannel::BcchDlSch, OctetString::from_slice(&si))
                .await;
            task.handle_signal_changed(2, -70).await;
            task.handle_downlink_rrc(2, RrcChannel::BcchBch, OctetString::from_slice(&mib2))
                .await;
            task.handle_downlink_rrc(
                2,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&sib1_cell2),
            )
            .await;
            task.force_cell_selection_now();
            task.perform_cycle().await;
        });
        assert_eq!(
            task.serving_cell_id,
            Some(2),
            "control: with no q-OffsetCell the neighbour wins"
        );

        // Now the same levels, with the neighbour given a +8 dB q-OffsetCell:
        // R_n = -70 - 8 = -78, which no longer beats R_s = -74.
        let (task_base, _a, _n, _r, _l) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            task.handle_signal_changed(1, -80).await;
            task.perform_cycle().await;
            let si = broadcast_reselection_si(6, 0, &[(neighbour_pci, 8)]);
            task.handle_downlink_rrc(1, RrcChannel::BcchDlSch, OctetString::from_slice(&si))
                .await;
            task.handle_signal_changed(2, -70).await;
            task.handle_downlink_rrc(2, RrcChannel::BcchBch, OctetString::from_slice(&mib2))
                .await;
            task.handle_downlink_rrc(
                2,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&sib1_cell2),
            )
            .await;
            task.force_cell_selection_now();
            task.perform_cycle().await;
        });
        assert_eq!(
            task.cell_selector.q_offset_of(2),
            8,
            "the broadcast offset must be keyed to this cell by its derived PCI"
        );
        assert_eq!(
            task.serving_cell_id,
            Some(1),
            "R_n = -70 - 8 = -78 does not beat R_s = -80 + 6 = -74, so the \
             broadcast q-OffsetCell must keep the UE on cell 1"
        );
    }

    /// A re-broadcast SIB3 REPLACES the stored offsets rather than merging into
    /// them, so an offset the network withdrew stops being applied.
    ///
    /// Found by a revert round: making `apply_sib3` merge instead of replace left
    /// every test green, because none of them re-broadcast a SIB3 with an entry
    /// removed. A merge would keep applying a `Qoffset` the cell no longer
    /// advertises, which is a stale-state defect no round trip can see.
    #[test]
    fn a_withdrawn_q_offset_cell_stops_being_applied() {
        let hplmn = test_config().hplmn;
        let (mib2, sib1_cell2) = broadcast_si(0x2000, 42, hplmn.mcc, hplmn.mnc, hplmn.long_mnc);
        let neighbour_pci = phys_cell_id_from_nci(0x2000);

        let (task_base, _a, _n, _r, _l) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            task.handle_signal_changed(1, -80).await;
            task.perform_cycle().await;
            // The neighbour must be DISCOVERED before its broadcast can be
            // recorded against it: `q_offset_of` keys on the PCI derived from the
            // cell's SIB1, and a cell the UE has never heard has no entry to
            // derive from.
            task.handle_signal_changed(2, -70).await;
            task.handle_downlink_rrc(2, RrcChannel::BcchBch, OctetString::from_slice(&mib2))
                .await;
            task.handle_downlink_rrc(
                2,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&sib1_cell2),
            )
            .await;

            // First broadcast names the neighbour with a +8 dB offset.
            let with_offset = broadcast_reselection_si(6, 0, &[(neighbour_pci, 8)]);
            task.handle_downlink_rrc(
                1,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&with_offset),
            )
            .await;
            assert_eq!(
                task.cell_selector.q_offset_of(2),
                8,
                "positive control: the offset must be applied before its \
                 withdrawal can be asserted"
            );

            // A later broadcast names a DIFFERENT neighbour, withdrawing the
            // first one's offset.
            let other_pci = neighbour_pci.wrapping_add(1) % 1008;
            let withdrawn = broadcast_reselection_si(6, 0, &[(other_pci, 12)]);
            task.handle_downlink_rrc(
                1,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&withdrawn),
            )
            .await;
        });

        assert_eq!(
            task.cell_selector.q_offset_of(2),
            0,
            "the withdrawn q-OffsetCell must no longer be applied: SIB3 carries \
             the cell's COMPLETE neighbour list, so merging would keep an offset \
             the network stopped advertising"
        );
    }

    /// A neighbour's `SystemInformation` must not set this UE's reselection
    /// parameters: a SIB2 describes the reselection behaviour of the cell that
    /// broadcast it. Otherwise whichever cell broadcast most recently would own
    /// the camped UE's hysteresis.
    #[test]
    fn a_non_serving_cells_system_information_is_ignored() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            task.handle_signal_changed(1, -60).await;
            task.perform_cycle().await;
            assert_eq!(task.serving_cell_id, Some(1));

            // The serving cell's own SI is applied...
            let serving_si = broadcast_reselection_si(10, 3, &[]);
            task.handle_downlink_rrc(
                1,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&serving_si),
            )
            .await;
            assert_eq!(task.cell_selector.reselection_params().q_hyst, 10);

            // ...and a neighbour's is not.
            let neighbour_si = broadcast_reselection_si(24, 7, &[]);
            task.handle_downlink_rrc(
                2,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&neighbour_si),
            )
            .await;
            assert_eq!(
                task.cell_selector.reselection_params().q_hyst,
                10,
                "a neighbour's SIB2 must not overwrite the serving cell's"
            );
        });
    }

    /// A dedicated `cellReselectionPriorities` in RRCRelease is applied, and an
    /// EMPTY one deletes the dedicated state rather than being treated as absent
    /// (TS 38.304 §5.2.4.1).
    #[test]
    fn a_dedicated_reselection_priority_list_is_applied_and_an_empty_one_clears_it() {
        use nextgsim_rrc::procedures::rrc_release::FreqPriorityNrParams;

        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        // Absent: nothing stored, nothing dedicated.
        task.apply_dedicated_reselection_priorities(None);
        let (priorities, dedicated) = task.cell_selector.carrier_priorities();
        assert!(priorities.is_empty() && !dedicated);

        // Present with entries: stored and marked dedicated.
        task.apply_dedicated_reselection_priorities(Some(CellReselectionPrioritiesParams {
            freq_priority_list_nr: vec![FreqPriorityNrParams {
                carrier_freq: 632628,
                priority: 5,
            }],
            t320: None,
        }));
        let (priorities, dedicated) = task.cell_selector.carrier_priorities();
        assert_eq!(priorities.get(&632628), Some(&5));
        assert!(
            dedicated,
            "an assigned list is dedicated, overriding broadcast"
        );

        // Present and EMPTY: deletes the dedicated state. Distinct from absent,
        // which is why the first case above is asserted separately.
        task.apply_dedicated_reselection_priorities(Some(CellReselectionPrioritiesParams {
            freq_priority_list_nr: Vec::new(),
            t320: None,
        }));
        let (priorities, dedicated) = task.cell_selector.carrier_priorities();
        assert!(
            priorities.is_empty() && !dedicated,
            "an empty dedicated list must delete the stored priorities and fall \
             back to broadcast, not store an empty override"
        );
    }

    // ========================================================================
    // MeasurementReport is real UPER now (issue #107, criterion 4)
    // ========================================================================

    fn measurement_report_fixture() -> crate::rrc::measurement::MeasurementReport {
        use crate::rrc::measurement::{CellMeasResult, MeasurementReport};
        MeasurementReport {
            meas_id: 3,
            serving_cell: CellMeasResult {
                pci: 1,
                nci: None,
                rsrp: Some(-90),
                rsrq: None,
                sinr: None,
            },
            neighbor_cells: vec![CellMeasResult {
                pci: 2,
                nci: None,
                rsrp: Some(-80),
                rsrq: None,
                sinr: None,
            }],
            eutra_neighbor_cells: Vec::new(),
            triggered_cells: Vec::new(),
            timestamp: Instant::now(),
        }
    }

    /// The UE emits a real UPER `MeasurementReport`, and the **gNB's own parser**
    /// reads back the levels it put in.
    ///
    /// This is the criterion that matters: the two ends had to flip together, and a
    /// test that only round-tripped through this crate would pass with the gNB still
    /// expecting the hand-rolled bytes. `nextgsim-gnb` is not a dependency of
    /// `nextgsim-ue`, so the shared surface asserted here is the codec both call —
    /// `decode_measurement_report` is exactly what the gNB's
    /// `parse_measurement_report` calls, and its own test asserts the dBm result.
    #[test]
    fn the_ue_emits_a_uper_measurement_report_the_shared_codec_decodes() {
        use nextgsim_rrc::procedures::measurement_report::{
            decode_measurement_report, rsrp_range_to_dbm,
        };

        let report = measurement_report_fixture();
        let bytes = build_uper_measurement_report(&report).expect("the report must encode");

        // Not the legacy format: that started with 0x0B and was 9 bytes here.
        assert_ne!(
            bytes.first(),
            Some(&0x0Bu8),
            "the hand-rolled leading byte must be gone"
        );

        let decoded = decode_measurement_report(&bytes).expect("the gNB's codec must decode it");
        assert_eq!(decoded.meas_id.0, 3);

        let serving = decoded
            .serv_freq_results
            .first()
            .expect("a serving result must be present");
        assert_eq!(serving.serv_cell_index, 0);
        assert_eq!(serving.meas_result_serving_cell.phys_cell_id, Some(1));
        let serving_rsrp = serving
            .meas_result_serving_cell
            .cell_results
            .ssb_results
            .as_ref()
            .and_then(|r| r.rsrp)
            .expect("the serving RSRP must be carried");
        assert_eq!(
            rsrp_range_to_dbm(serving_rsrp).round() as i32,
            -90,
            "the level must survive dBm -> RSRP-Range -> dBm"
        );

        let neigh = decoded
            .neigh_freq_results
            .first()
            .expect("the neighbour frequency entry must be present");
        assert_eq!(neigh.meas_result_list.len(), 1);
        assert_eq!(neigh.meas_result_list[0].phys_cell_id, Some(2));
        assert_eq!(
            rsrp_range_to_dbm(
                neigh.meas_result_list[0]
                    .cell_results
                    .ssb_results
                    .as_ref()
                    .and_then(|r| r.rsrp)
                    .expect("neighbour RSRP")
            )
            .round() as i32,
            -80
        );
        assert!(
            decoded.eutra_neigh_results.is_empty(),
            "an intra-NR report must not also carry E-UTRA results: \
             measResultNeighCells is a CHOICE"
        );
    }

    /// The **wiring**: `send_measurement_report` puts the UPER bytes on UL-DCCH.
    ///
    /// The test above exercises `build_uper_measurement_report` directly, so it
    /// passes even if the sender never calls it — a revert round proved exactly
    /// that by replacing the sender's call with legacy bytes and staying green.
    /// This is the recorded pattern where the helper is tested and the wiring is
    /// not, and the better the helper's test the more convincing the illusion.
    #[test]
    fn send_measurement_report_puts_the_uper_bytes_on_ul_dcch() {
        use nextgsim_rrc::procedures::measurement_report::decode_measurement_report;

        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        let report = measurement_report_fixture();

        run_async(async {
            task.send_measurement_report(&report).await;
        });

        let (channel, pdu) = next_uplink_rrc(&mut rls_rx);
        assert_eq!(
            channel,
            RrcChannel::UlDcch,
            "a MeasurementReport rides UL-DCCH"
        );
        let decoded = decode_measurement_report(pdu.data())
            .expect("what the sender actually emitted must be a UPER MeasurementReport");
        assert_eq!(decoded.meas_id.0, report.meas_id);
        assert_ne!(
            pdu.data().first(),
            Some(&0x0Bu8),
            "and not the legacy hand-rolled format"
        );
    }

    /// A cell the UE detected but could not measure reports **no** ssb-Results.
    ///
    /// `RSRP-Range` 0 is a real measurement meaning "below -156 dBm", so
    /// substituting it for "unknown" would report an implausibly weak level as a
    /// measurement. The old byte format substituted **-120 dBm**, a plausible level
    /// the UE had never measured, which is worse still.
    #[test]
    fn an_unmeasured_cell_reports_no_results_rather_than_range_zero() {
        use nextgsim_rrc::procedures::measurement_report::decode_measurement_report;

        let mut report = measurement_report_fixture();
        report.serving_cell.rsrp = None;
        report.neighbor_cells[0].rsrp = None;

        let bytes = build_uper_measurement_report(&report).expect("encodes");
        let decoded = decode_measurement_report(&bytes).expect("decodes");

        assert!(
            decoded.serv_freq_results[0]
                .meas_result_serving_cell
                .cell_results
                .ssb_results
                .is_none(),
            "an unmeasured serving cell must carry no ssb-Results, not range 0"
        );
        assert!(
            decoded.neigh_freq_results[0].meas_result_list[0]
                .cell_results
                .ssb_results
                .is_none(),
            "and neither must an unmeasured neighbour"
        );
    }

    /// An inter-RAT (B1/B2) report **is now encodable**, which is issue #117's
    /// ceiling lifted as observed from the UE.
    ///
    /// `measResultNeighCells` is a CHOICE whose `measResultListEUTRA` alternative
    /// sits past the extension marker, and upstream `asn1-codecs` 0.7.2's
    /// `encode_choice_idx_common` returned `EncodeNotSupported` for exactly that —
    /// so a B1/B2 report was not sent at all, it vanished into the encode-failure
    /// log in `send_measurement_report`. The forked codec under `vendor/`
    /// implements X.691 §23.6/§23.8, and this asserts the UE-side consequence.
    ///
    /// The predecessor test asserted the refusal and instructed that it be
    /// REPLACED by the success assertion rather than deleted, because the inter-RAT
    /// arm is the thing it is about. This is that replacement, and the E-UTRA
    /// content is asserted to survive the trip rather than merely to encode —
    /// "it returned Ok" would also be true of an encoder that dropped the arm.
    #[test]
    fn an_inter_rat_report_encodes_and_carries_its_eutra_results() {
        use crate::rrc::measurement::{EutraCellKey, EutraMeasResult};
        use nextgsim_rrc::procedures::measurement_report::decode_measurement_report;

        let mut report = measurement_report_fixture();
        report.eutra_neighbor_cells = vec![EutraMeasResult {
            cell: EutraCellKey {
                earfcn: 1850,
                pci: 42,
            },
            rsrp: Some(-100),
            cell_individual_offset: 0,
        }];

        let bytes = build_uper_measurement_report(&report)
            .expect("#117: the extended CHOICE arm now encodes");
        let decoded =
            decode_measurement_report(&bytes).expect("and the gNB side can decode those bytes");

        assert_eq!(
            decoded.eutra_neigh_results.len(),
            1,
            "the E-UTRA arm must survive the encode, not be silently dropped"
        );
        assert_eq!(
            decoded.eutra_neigh_results[0].eutra_phys_cell_id, 42,
            "and it must be the cell that was measured"
        );

        // The positive control from the predecessor test, kept: the SAME report
        // without E-UTRA results still encodes, so the assertion above is about the
        // extension arm and not about reports in general.
        report.eutra_neighbor_cells.clear();
        assert!(
            build_uper_measurement_report(&report).is_ok(),
            "an intra-NR report must still encode"
        );
    }

    // ========================================================================
    // Typed DL-DCCH / DL-CCCH dispatch (issue #151). The property under test is
    // that a conformant message reaches ITS OWN handler and no other -- what the
    // `bytes[0] & 0x0F` matcher could not do, because the low nibble is a
    // function of the message index AND the transaction identifier.
    // ========================================================================

    /// The live interop defect: a conformant `DLInformationTransfer` (leading byte
    /// 0x28) was routed by its low nibble 0x8 into the RRCResume arm, so downlink
    /// NAS was handed to `ResumeProcedure::on_resume_received` and dropped. It must
    /// now reach the NAS task, and the resume procedure must NOT be entered.
    #[test]
    fn a_conformant_dl_information_transfer_reaches_nas_and_not_the_resume_handler() {
        use nextgsim_rrc::procedures::information_transfer::{
            encode_dl_information_transfer, DlInformationTransferParams,
        };

        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connect_on_cell_one(&mut task, &mut rls_rx).await;
            while nas_rx.try_recv().is_ok() {}

            let nas = vec![0x7E, 0x00, 0x42, 0x11, 0x22];
            let pdu = encode_dl_information_transfer(&DlInformationTransferParams {
                rrc_transaction_id: 2,
                dedicated_nas_message: Some(nas.clone()),
            })
            .expect("encode DLInformationTransfer");
            assert_eq!(
                pdu[0], 0x2C,
                "DL-DCCH c1 index 5 at tid 2 -> 0x2C, whose low nibble 0xC matched NO \
                 arm of the old dispatcher at all"
            );

            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&pdu))
                .await;

            let mut delivered = None;
            while let Ok(msg) = nas_rx.try_recv() {
                if let TaskMessage::Message(NasMessage::NasDelivery { pdu }) = msg {
                    delivered = Some(pdu);
                }
            }
            assert_eq!(
                delivered.expect("the NAS must reach the NAS task").data(),
                &nas[..],
                "and byte for byte"
            );
            assert_eq!(
                task.state_machine.state(),
                RrcState::Connected,
                "the UE must still be CONNECTED: entering the resume handler would \
                 have driven the state machine"
            );
            assert!(
                !task.resume_proc.is_in_progress(),
                "the resume procedure must NOT be entered by a NAS transport"
            );
        });
    }

    // ========================================================================
    // Guard timers (issue #158). T319, T301 and T311 were armed and never checked,
    // so a resume or re-establishment the network ignored left the UE stuck in the
    // procedure. Each test has a NEGATIVE control, because "the UE fell back" is
    // also what a UE that always falls back would do.
    // ========================================================================

    /// T319 (TS 38.331 §5.3.13.5): a resume the network never answers must drop the UE
    /// to RRC_IDLE, spend the suspend configuration, and tell NAS.
    #[test]
    fn an_unanswered_resume_expires_t319_and_falls_back_to_idle() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, suspending_release(Some(30), vec![1]))
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Inactive);
            task.handle_uplink_nas_delivery(2, OctetString::from_slice(&[0x7E, 0x00, 0x4D]))
                .await;
            assert!(
                task.resume_proc.is_in_progress(),
                "precondition: a resume is in flight"
            );
            while nas_rx.try_recv().is_ok() {}

            // Before the deadline: nothing fires. This is the negative control, and it
            // runs FIRST so a poll that fired unconditionally could not pass.
            task.check_guard_timers().await;
            assert!(
                task.resume_proc.is_in_progress(),
                "T319 must not fire before its deadline"
            );

            task.resume_proc.expire_t319_for_test();
            task.check_guard_timers().await;

            assert_eq!(
                task.state_machine.state(),
                RrcState::Idle,
                "T319 expiry drops the UE to RRC_IDLE (§5.3.13.5)"
            );
            assert!(
                task.inactive.is_none(),
                "and spends the suspend configuration, or a later resume presents an \
                 I-RNTI the network has released"
            );
            let mut told_nas = false;
            while let Ok(msg) = nas_rx.try_recv() {
                if let TaskMessage::Message(NasMessage::RrcEstablishmentFailure) = msg {
                    told_nas = true;
                }
            }
            assert!(told_nas, "and NAS is told the establishment failed");
        });
    }

    /// Camp on cell 1 and connect through the real RRCSetup path, with no AS
    /// security: an RLF then goes straight to RRC_IDLE (TS 38.331 §5.3.7.2).
    async fn camped_and_connected_without_keys(
        task: &mut RrcTask,
        rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
    ) {
        camp_and_request(task, rls_rx).await;
        task.handle_downlink_rrc(
            1,
            RrcChannel::DlCcch,
            OctetString::from_slice(&GOLDEN_RRC_SETUP_SRB1_TID0),
        )
        .await;
        assert_eq!(task.state_machine.state(), RrcState::Connected);
    }

    /// The cell the UE camped on, as told to NAS and RLS by a cycle.
    fn camp_reported(
        nas_rx: &mut mpsc::Receiver<TaskMessage<NasMessage>>,
        rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
    ) -> (bool, Option<i32>) {
        let mut nas_told = false;
        while let Ok(msg) = nas_rx.try_recv() {
            if let TaskMessage::Message(NasMessage::ActiveCellChanged { .. }) = msg {
                nas_told = true;
            }
        }
        let mut assigned = None;
        while let Ok(msg) = rls_rx.try_recv() {
            if let TaskMessage::Message(RlsMessage::AssignCurrentCell { cell_id }) = msg {
                assigned = Some(cell_id);
            }
        }
        (nas_told, assigned)
    }

    /// Issue #264: after an RLF on a cell that is still there (T310, quality),
    /// the UE in RRC_IDLE selects a cell again. It used to keep believing it was
    /// camped, so re-selecting the same cell counted as "no change", and no
    /// serving cell was ever assigned again.
    #[test]
    fn after_a_radio_link_failure_the_ue_reselects_the_cell_it_lost() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_and_connected_without_keys(&mut task, &mut rls_rx).await;
            task.handle_radio_link_failure(RlfCause::RadioLinkQualityLost)
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Idle);
            let _ = camp_reported(&mut nas_rx, &mut rls_rx);

            task.perform_cycle().await;
            let (nas_told, assigned) = camp_reported(&mut nas_rx, &mut rls_rx);
            assert_eq!(assigned, Some(1), "RLS is given the serving cell again");
            assert!(nas_told, "NAS hears of the camp and can restore service");
            assert_eq!(task.serving_cell_id, Some(1));
        });
    }

    /// What `RlsTask::on_cell_lost` sends for the serving cell, in that order.
    /// Gives the NR cell identity of the cell.
    async fn lose_cell_1_1095(task: &mut RrcTask) -> u64 {
        let nci = task.serving_cell_identity();
        task.handle_radio_link_failure(RlfCause::SignalLostToConnectedCell)
            .await;
        task.handle_signal_changed(1, i32::MIN).await;
        nci
    }

    /// The same cell is heard again, as cell 2 of RLS, and broadcasts its SIB1.
    async fn hear_cell_2_1095(task: &mut RrcTask, nci: u64) {
        task.handle_signal_changed(2, -60).await;
        let sib1 = OctetString::from_slice(&sib1_with_nci(nci));
        task.handle_downlink_rrc(2, RrcChannel::BcchDlSch, sib1)
            .await;
        task.force_cell_selection_now();
        task.perform_cycle().await;
    }

    fn told_of_a_lost_connection_1095(
        nas_rx: &mut mpsc::Receiver<TaskMessage<NasMessage>>,
    ) -> bool {
        let mut told = false;
        while let Ok(msg) = nas_rx.try_recv() {
            told |= matches!(
                msg,
                TaskMessage::Message(
                    NasMessage::RadioLinkFailure
                        | NasMessage::RrcConnectionRelease
                        | NasMessage::RrcEstablishmentFailure
                )
            );
        }
        told
    }

    /// #1095: a UE in RRC_INACTIVE that loses its cell has no radio link failure
    /// (TS 38.331 §5.3.10.3 is for RRC_CONNECTED). It stays suspended while there is no
    /// cell, selects one again, and resumes there with its I-RNTI.
    #[test]
    fn an_inactive_ue_that_loses_its_cell_resumes_on_the_next_one_1095() {
        use nextgsim_rrc::procedures::rrc_resume::decode_rrc_resume_request1;
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            suspended_745(&mut task, &mut rls_rx, &mut nas_rx).await;
            give_srb2_and_a_drb(&mut task);
            let nci = lose_cell_1_1095(&mut task).await;
            for _ in 0..3 {
                task.force_cell_selection_now();
                task.perform_cycle().await;
                task.check_guard_timers().await;
            }
            assert_eq!(task.state_machine.state(), RrcState::Inactive);
            assert!(task.inactive.is_some() && task.as_security.is_some());
            assert!(!task.reestablishment_proc.is_in_progress());
            assert_eq!(task.serving_cell_id, None);
            assert!(!told_of_a_lost_connection_1095(&mut nas_rx));
            assert!(rls_rx.try_recv().is_err(), "nothing for the RLS task");

            hear_cell_2_1095(&mut task, nci).await;
            assert_eq!(
                camp_reported(&mut nas_rx, &mut rls_rx),
                (true, Some(2)),
                "NAS and RLS have the new cell"
            );
            assert_eq!(task.state_machine.state(), RrcState::Inactive);

            task.handle_resume_request_from_nas().await;
            let (channel, pdu) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlCcch1);
            let request = decode_rrc_resume_request1(pdu.data()).expect("a resume request");
            assert_eq!(request.resume_identity, 0x12_3456_789A);
        });
    }

    /// #1095: what has to be sent while there is no cell waits for one, and goes there
    /// once. The NAS comes before an RNA update.
    #[test]
    fn a_resume_without_a_cell_waits_for_one_1095() {
        use nextgsim_rrc::procedures::rrc_resume::ResumeCauseValue;
        for nas in [true, false] {
            let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(test_config(), 32);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                suspended_745(&mut task, &mut rls_rx, &mut nas_rx).await;
                let nci = lose_cell_1_1095(&mut task).await;
                let message = OctetString::from_slice(&[0x7E, 0x00, 0x4C]);
                if nas {
                    task.handle_uplink_nas_delivery(3, message.clone()).await;
                }
                task.check_rnau(t380_expired_745()).await;
                assert_eq!(task.state_machine.state(), RrcState::Inactive);
                assert!(!task.resume_proc.is_in_progress(), "T319 does not run");
                assert!(rls_rx.try_recv().is_err(), "nothing on the air");
                assert!(!told_of_a_lost_connection_1095(&mut nas_rx));

                hear_cell_2_1095(&mut task, nci).await;
                let cause = if nas {
                    ResumeCauseValue::MoData
                } else {
                    ResumeCauseValue::RnaUpdate
                };
                assert_eq!(next_resume_cause_745(&mut rls_rx), cause);
                assert_eq!(task.initial_nas_pdu, nas.then_some(message));
                assert!(task.resume_proc.is_in_progress());
                assert_eq!(task.resume_awaiting_cell, None);
            });
        }
    }

    /// #1095: the resume that waited is an access attempt on the new cell.
    #[test]
    fn a_resume_that_waited_for_a_cell_can_be_barred_there_1095() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            suspended_745(&mut task, &mut rls_rx, &mut nas_rx).await;
            let nci = lose_cell_1_1095(&mut task).await;
            task.handle_resume_request_from_nas().await;
            task.start_t302(30);
            hear_cell_2_1095(&mut task, nci).await;
            assert!(barring_reports_738(&mut nas_rx).contains(&"resume failed, barred"));
            assert!(!task.resume_proc.is_in_progress());
            assert_eq!(task.state_machine.state(), RrcState::Inactive);
        });
    }

    /// #1095: a cell lost while the resume is not answered leaves it to T319, whose
    /// expiry takes the UE to RRC_IDLE (TS 38.331 §5.3.13.5).
    #[test]
    fn a_cell_lost_during_a_resume_leaves_it_to_t319_1095() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            suspended_745(&mut task, &mut rls_rx, &mut nas_rx).await;
            give_srb2_and_a_drb(&mut task);
            task.handle_resume_request_from_nas().await;
            lose_cell_1_1095(&mut task).await;
            assert!(task.resume_proc.is_in_progress());
            assert!(!task.reestablishment_proc.is_in_progress());
            assert!(!told_of_a_lost_connection_1095(&mut nas_rx));

            task.resume_proc.expire_t319_for_test();
            task.check_guard_timers().await;
            assert_eq!(task.state_machine.state(), RrcState::Idle);
            assert!(told_of_a_lost_connection_1095(&mut nas_rx));
        });
    }

    /// Issue #264: the serving cell vanished (RLS: RLF + the cell lost) and the
    /// same gNB reappears as a new cell. The UE camps on the new one.
    #[test]
    fn after_losing_its_cell_the_ue_camps_on_the_cell_that_appears() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_and_connected_without_keys(&mut task, &mut rls_rx).await;
            // What `RlsTask::on_cell_lost` sends, in that order.
            task.handle_radio_link_failure(RlfCause::SignalLostToConnectedCell)
                .await;
            task.handle_signal_changed(1, i32::MIN).await;
            assert!(
                task.cell_selector.get_cell(1).is_none(),
                "the lost cell is gone"
            );
            let _ = camp_reported(&mut nas_rx, &mut rls_rx);

            task.handle_signal_changed(2, -60).await;
            task.perform_cycle().await;
            let (nas_told, assigned) = camp_reported(&mut nas_rx, &mut rls_rx);
            assert_eq!(assigned, Some(2));
            assert!(nas_told);
            assert_eq!(task.serving_cell_id, Some(2));
        });
    }

    /// T301 (TS 38.331 §5.3.7.6): a re-establishment whose `RRCReestablishment` never
    /// arrives must drop the UE to RRC_IDLE and tell NAS.
    #[test]
    fn an_unanswered_reestablishment_expires_its_guard_and_falls_back_to_idle() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            give_srb2_and_a_drb(&mut task);
            task.handle_radio_link_failure(RlfCause::SignalLostToConnectedCell)
                .await;
            assert!(
                task.reestablishment_proc.is_in_progress(),
                "precondition: a re-establishment is in flight"
            );
            while nas_rx.try_recv().is_ok() {}

            // Negative control first.
            task.check_guard_timers().await;
            assert!(
                task.reestablishment_proc.is_in_progress(),
                "no guard may fire before its deadline"
            );

            task.reestablishment_proc.expire_guard_timers_for_test();
            task.check_guard_timers().await;

            assert_eq!(
                task.state_machine.state(),
                RrcState::Idle,
                "T301/T311 expiry drops the UE to RRC_IDLE (§5.3.7.6)"
            );
            // §5.3.7.6 goes to RRC_IDLE "with release cause 'RRC connection
            // failure'": NAS must learn the connection is gone (it used to get an
            // establishment failure, which left it CM-CONNECTED, issue #264), and
            // the camp is cleared so cell selection runs again.
            let mut told_nas = false;
            while let Ok(msg) = nas_rx.try_recv() {
                if let TaskMessage::Message(NasMessage::RadioLinkFailure) = msg {
                    told_nas = true;
                }
            }
            assert!(told_nas, "and NAS is told the connection failed");
            assert!(task.cell_selector.current_cell().is_none(), "camp cleared");
            assert!(task.serving_cell_id.is_none());
        });
    }

    /// The WIRING, not the helper: the run loop must poll the guards on its own.
    ///
    /// Added because a revert round proved the gap -- deleting the `select!` arm left
    /// every other guard-timer test green, since they all call `check_guard_timers`
    /// directly. This one never calls it: it arms a resume, back-dates T319, hands the
    /// task to `run`, and waits for the expiry to reach NAS by itself.
    #[test]
    fn the_run_loop_polls_the_guard_timers_without_being_asked() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, suspending_release(Some(30), vec![1]))
                .await;
            task.handle_uplink_nas_delivery(2, OctetString::from_slice(&[0x7E, 0x00, 0x4D]))
                .await;
            assert!(task.resume_proc.is_in_progress(), "precondition");
            task.resume_proc.expire_t319_for_test();
            while nas_rx.try_recv().is_ok() {}

            // Hand it to the real run loop and wait. Several poll periods
            // (GUARD_TIMER_POLL_MS = 100), so a slow machine does not make this flake,
            // and real time rather than `tokio::time::advance` because the deadlines
            // are `std::time::Instant`s the virtual clock cannot move.
            let (tx, rx) = mpsc::channel::<TaskMessage<RrcMessage>>(4);
            let runner = tokio::spawn(async move {
                task.run(rx).await;
            });
            tokio::time::sleep(std::time::Duration::from_millis(GUARD_TIMER_POLL_MS * 5)).await;
            let _ = tx.send(TaskMessage::Shutdown).await;
            runner.await.expect("the RRC task exits cleanly");

            let mut told_nas = false;
            while let Ok(msg) = nas_rx.try_recv() {
                if let TaskMessage::Message(NasMessage::RrcEstablishmentFailure) = msg {
                    told_nas = true;
                }
            }
            assert!(
                told_nas,
                "the run loop must act on an expired guard with no prompting; without \
                 the poll arm the timer is armed and never checked, which is the whole \
                 defect"
            );
        });
    }

    /// The other negative control: an idle UE with nothing armed must not be dropped by
    /// the poll. Without it, a `check_guard_timers` that fired unconditionally would
    /// still satisfy both tests above.
    #[test]
    fn the_guard_timer_poll_does_nothing_when_no_procedure_is_running() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            while nas_rx.try_recv().is_ok() {}
            let before = task.state_machine.state();

            for _ in 0..5 {
                task.check_guard_timers().await;
            }

            assert_eq!(
                task.state_machine.state(),
                before,
                "polling with nothing armed must not move the state machine"
            );
            assert!(nas_rx.try_recv().is_err(), "and must tell NAS nothing");
        });
    }

    // ========================================================================
    // T304, the handover synchronisation guard (issue #167, TS 38.331 §5.3.5.8.3)
    // ========================================================================

    /// A PCI no cell in these fixtures broadcasts, so the UE cannot acquire the target.
    ///
    /// `provide_simulated_system_info` sets each cell's `nci` to its own `cell_id`, and
    /// `phys_cell_id_of` derives the PCI from that, so cells 1 and 2 carry PCIs 1 and 2.
    const UNACQUIRABLE_PCI: u16 = 407;

    /// A real `RRCReconfiguration` with `reconfigurationWithSync`, built by the gNB's own
    /// encoder so `t304_ms` travels the way it does in production.
    fn handover_command_pdu(target_pci: u16, t304_ms: u16) -> Vec<u8> {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            encode_handover_command, HandoverCommandParams,
        };
        encode_handover_command(&HandoverCommandParams {
            rrc_transaction_id: 0,
            target_phys_cell_id: target_pci,
            new_ue_identity: 1,
            t304_ms,
            full_config: true,
            master_key_update: None,
        })
        .expect("the gNB's own encoder")
    }

    /// #626: a handover command to the cell with PCI `target_pci` that states
    /// one DRB, DRB 5 of PSI 8 (QFI 1, default, integrity protected), with
    /// `fullConfig`.
    fn bearer_handover_command_626(target_pci: u16) -> Vec<u8> {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            encode_handover_command_with_bearers, DrbIntegrityProtection, DrbRlcMode, DrbSpec,
            HandoverBearerSession, HandoverCommandParams,
        };
        encode_handover_command_with_bearers(
            &HandoverCommandParams {
                rrc_transaction_id: 0,
                target_phys_cell_id: target_pci,
                new_ue_identity: 1,
                t304_ms: 500,
                full_config: true,
                master_key_update: None,
            },
            &[HandoverBearerSession {
                pdu_session_id: 8,
                specs: vec![DrbSpec {
                    drb_id: 5,
                    lcid: 8,
                    qfis: vec![1],
                    default_drb: true,
                    sdap_header: true,
                    integrity_protection: DrbIntegrityProtection::Enabled,
                }],
                rlc_mode: DrbRlcMode::Unacknowledged,
            }],
        )
        .expect("the gNB's own encoder")
    }

    /// #626: the user-plane indications the NAS got, as `(psi, established)`.
    fn user_plane_indications_626(
        nas_rx: &mut mpsc::Receiver<TaskMessage<NasMessage>>,
    ) -> Vec<(u8, bool)> {
        let mut out = Vec::new();
        while let Ok(msg) = nas_rx.try_recv() {
            if let TaskMessage::Message(NasMessage::UserPlaneIndication { psi, established }) = msg
            {
                out.push((psi, established));
            }
        }
        out
    }

    /// #626, TS 38.331 §5.3.5.11 / §5.3.5.6: a handover command whose
    /// `radioBearerConfig` adds a DRB, with `fullConfig` releasing the one the UE
    /// had, takes the UE to the target's layout when the handover completes:
    /// PSI 7's DRB 3 goes, PSI 8's DRB 5 comes, and the NAS is told both. The
    /// handover path used to return before any DRB handling.
    #[test]
    fn a_handover_command_adds_and_releases_drbs_626() {
        let (setup, _) = setup_and_mapping_update_701(&[0x2E, 0x07, 0x01, 0xCB]);
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&setup))
                .await;
            assert_eq!(
                task.drb_sessions.sessions(),
                1 << 7,
                "precondition: PSI 7's DRB"
            );
            task.handle_signal_changed(2, -70).await;
            while nas_rx.try_recv().is_ok() {}
            while rls_rx.try_recv().is_ok() {}

            let command = bearer_handover_command_626(2);
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&command))
                .await;

            assert_eq!(task.serving_cell_id, Some(2), "precondition: completed");
            assert_eq!(task.drb_sessions.sessions(), 1 << 8, "the target's layout");
            assert_eq!(
                user_plane_indications_626(&mut nas_rx),
                vec![(7, false), (8, true)]
            );
            #[cfg(feature = "up-security")]
            assert_eq!(
                task.keyed_drbs,
                vec![(8, 5, true)],
                "DRB 3 was released; DRB 5 is keyed with the target's keys"
            );
            #[cfg(feature = "sdap-dataplane")]
            assert_eq!(
                sdap_rule_changes_704(&mut rls_rx),
                vec![Err(None), Ok((8, 5, vec![1], true, vec![]))],
                "the SDAP rules start again from the command's"
            );
        });
    }

    /// #626, timeout: the command's radio bearers are applied when the handover
    /// completes, so while T304 runs nothing changes, and a T304 expiry leaves
    /// the source's DRBs and tells the NAS nothing.
    #[test]
    fn a_handover_that_times_out_keeps_the_sources_drbs_626() {
        let (setup, _) = setup_and_mapping_update_701(&[0x2E, 0x07, 0x01, 0xCB]);
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&setup))
                .await;
            task.srb2 = Some(Srb2::ESTABLISHED);
            while nas_rx.try_recv().is_ok() {}

            let command = bearer_handover_command_626(UNACQUIRABLE_PCI);
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&command))
                .await;
            assert_eq!(task.handover_manager.state(), HandoverState::Synchronizing);
            assert!(
                task.handover_manager.bearer_reconfiguration().is_some(),
                "precondition: the command's bearers are held"
            );
            assert_eq!(task.drb_sessions.sessions(), 1 << 7, "nothing applied yet");

            task.handover_manager.expire_t304_for_test();
            task.check_guard_timers().await;
            assert_eq!(task.drb_sessions.sessions(), 1 << 7, "the source's DRB");
            assert!(
                user_plane_indications_626(&mut nas_rx).is_empty(),
                "no user-plane change reached the NAS"
            );
        });
    }

    /// #725: a handover command to the cell with PCI 2, built by the gNB's own
    /// encoder, with `fullConfig` as given and, when `restate` is set, the DRB
    /// `setup_and_mapping_update_701`'s setup gave the UE (PSI 7, DRB 3, LCID 6,
    /// QFI 9, default, integrity protected) in its `radioBearerConfig`.
    fn handover_command_725(full_config: bool, restate: bool) -> Vec<u8> {
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            encode_handover_command_with_bearers, DrbIntegrityProtection, DrbRlcMode, DrbSpec,
            HandoverBearerSession, HandoverCommandParams,
        };
        let sessions = [HandoverBearerSession {
            pdu_session_id: 7,
            specs: vec![DrbSpec {
                drb_id: 3,
                lcid: 6,
                qfis: vec![9],
                default_drb: true,
                sdap_header: true,
                integrity_protection: DrbIntegrityProtection::Enabled,
            }],
            rlc_mode: DrbRlcMode::Unacknowledged,
        }];
        encode_handover_command_with_bearers(
            &HandoverCommandParams {
                rrc_transaction_id: 0,
                target_phys_cell_id: 2,
                new_ue_identity: 1,
                t304_ms: 500,
                full_config,
                master_key_update: None,
            },
            if restate { &sessions } else { &[] },
        )
        .expect("the gNB's own encoder")
    }

    /// #725, TS 38.331 §5.3.5.11: a `fullConfig` handover command that states
    /// no radio bearer releases the UE's DRBs, as written, and the NAS learns
    /// the session lost its user plane. The UE used to keep them (#626 known
    /// limit 1), which is what let the intra-gNB and DAPS commands omit them.
    #[test]
    fn a_full_configuration_handover_command_without_bearers_releases_the_drbs_725() {
        let (setup, _) = setup_and_mapping_update_701(&[0x2E, 0x07, 0x01, 0xCB]);
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&setup))
                .await;
            task.handle_signal_changed(2, -70).await;
            while nas_rx.try_recv().is_ok() {}
            while rls_rx.try_recv().is_ok() {}
            let pdu = handover_command_725(true, false);
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&pdu))
                .await;
            assert_eq!(task.serving_cell_id, Some(2), "precondition: completed");
            assert_eq!(task.drb_sessions.sessions(), 0, "§5.3.5.11 released DRB 3");
            assert_eq!(user_plane_indications_626(&mut nas_rx), vec![(7, false)]);
            #[cfg(feature = "up-security")]
            assert!(task.keyed_drbs.is_empty(), "nothing left to key");
            #[cfg(feature = "sdap-dataplane")]
            assert_eq!(
                sdap_rule_changes_704(&mut rls_rx),
                vec![Err(None)],
                "every SDAP entity released, none set up"
            );
        });
    }

    /// #725: a `fullConfig` handover command that restates the UE's DRB, as
    /// the intra-gNB and DAPS commands now do, leaves the UE's user plane as it
    /// was: the DRB is released and set up again (§5.3.5.11, §5.3.5.6.5), so
    /// the NAS hears of no change, and the DRB is keyed and mapped again.
    #[test]
    fn a_handover_command_restating_the_drbs_keeps_the_user_plane_725() {
        let (setup, _) = setup_and_mapping_update_701(&[0x2E, 0x07, 0x01, 0xCB]);
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&setup))
                .await;
            task.handle_signal_changed(2, -70).await;
            while nas_rx.try_recv().is_ok() {}
            while rls_rx.try_recv().is_ok() {}
            let pdu = handover_command_725(true, true);
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&pdu))
                .await;
            assert_eq!(task.serving_cell_id, Some(2), "precondition: completed");
            assert_eq!(task.drb_sessions.sessions(), 1 << 7, "DRB 3 is there");
            assert!(
                user_plane_indications_626(&mut nas_rx).is_empty(),
                "the session's user plane never went away"
            );
            #[cfg(feature = "up-security")]
            assert_eq!(task.keyed_drbs, vec![(7, 3, true)], "keyed again");
            #[cfg(feature = "sdap-dataplane")]
            assert_eq!(
                sdap_rule_changes_704(&mut rls_rx),
                vec![Err(None), Ok((7, 3, vec![9], true, vec![]))],
                "the SDAP rules start again from the command's"
            );
        });
    }

    /// #725: a handover command that is a delta (no `fullConfig`) and states no
    /// radio bearer changes no DRB: there is nothing to release.
    #[test]
    fn a_delta_handover_command_without_bearers_keeps_the_drbs_725() {
        let (setup, _) = setup_and_mapping_update_701(&[0x2E, 0x07, 0x01, 0xCB]);
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&setup))
                .await;
            task.handle_signal_changed(2, -70).await;
            while nas_rx.try_recv().is_ok() {}
            let pdu = handover_command_725(false, false);
            assert!(parse_handover_command(&pdu)
                .expect("parse")
                .bearer_reconfiguration
                .is_none());
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&pdu))
                .await;
            assert_eq!(task.serving_cell_id, Some(2), "precondition: completed");
            assert_eq!(task.drb_sessions.sessions(), 1 << 7);
            assert!(user_plane_indications_626(&mut nas_rx).is_empty());
        });
    }

    /// The T304 the network signalled must be the one the UE runs.
    ///
    /// `parse_handover_command` decoded `t304_ms` and dropped it, so the UE ran on
    /// `HandoverManager`'s hardcoded 100 ms while the gNB signalled 1000. 500 ms is the
    /// fixture value precisely because it is NEITHER — a fixture of 1000 would pass against
    /// a hardcoded gNB default and one of 100 against the old bug.
    #[test]
    fn the_signalled_t304_reaches_the_handover_timer() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            assert_eq!(
                task.handover_manager.t304_duration(),
                Duration::from_millis(100),
                "precondition: the manager starts on its own hardcoded default"
            );

            let pdu = handover_command_pdu(UNACQUIRABLE_PCI, 500);
            task.handle_handover_command(1, parse_handover_command(&pdu).expect("parse"))
                .await;

            assert_eq!(
                task.handover_manager.t304_duration(),
                Duration::from_millis(500),
                "the UE must run the T304 the reconfigurationWithSync carried, not its own \
                 default: the two ends disagreeing on this timer is a handover that fails \
                 at whichever end is stricter"
            );
        });
    }

    /// A target the UE has not acquired yet leaves the handover SYNCHRONISING, with T304
    /// running, instead of failing on the spot.
    ///
    /// This is the behaviour change. The old code decided "unreachable" from a single
    /// sample and went straight to re-establishment — and its two branches tested the same
    /// condition, because `has_signal_to_cell` is `cells.contains_key` and the PCI was
    /// resolved out of `cells`.
    #[test]
    fn an_unacquired_target_keeps_the_handover_synchronising_instead_of_failing_it() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            while nas_rx.try_recv().is_ok() {}

            let pdu = handover_command_pdu(UNACQUIRABLE_PCI, 500);
            task.handle_handover_command(1, parse_handover_command(&pdu).expect("parse"))
                .await;

            assert_eq!(
                task.handover_manager.state(),
                HandoverState::Synchronizing,
                "the UE must keep trying for as long as the network allowed; the old code \
                 failed here"
            );
            assert!(
                task.handover_manager.is_in_progress(),
                "and the handover is still in progress, which is what T304 guards"
            );
            assert_eq!(
                task.serving_cell_id,
                Some(1),
                "it has not moved off the source cell"
            );
            assert!(
                nas_rx.try_recv().is_err(),
                "and NAS must NOT have been told the radio link failed: nothing has failed \
                 yet, which is the difference between a guard and a verdict"
            );
        });
    }

    /// A target that becomes audible after the command completes the handover on a later
    /// cycle.
    ///
    /// The positive half of the retry: without it, "stays in Synchronizing" would be
    /// indistinguishable from a handover that can never finish.
    #[test]
    fn a_target_acquired_after_the_command_completes_the_handover_on_a_later_cycle() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;

            // PCI 2 is cell 2's, and cell 2 has not been detected yet.
            let pdu = handover_command_pdu(2, 500);
            task.handle_handover_command(1, parse_handover_command(&pdu).expect("parse"))
                .await;
            assert_eq!(
                task.handover_manager.state(),
                HandoverState::Synchronizing,
                "precondition: the target is not acquired at command time"
            );
            assert_eq!(task.serving_cell_id, Some(1));

            // Now the UE hears it.
            task.handle_signal_changed(2, -70).await;
            task.perform_cycle().await;

            assert_eq!(
                task.serving_cell_id,
                Some(2),
                "the retry must complete the handover once the target is acquired; a UE \
                 that only ever tried once would sit here until T304"
            );
            assert!(
                task.handover_manager.last_handover_duration().is_some(),
                "and it completed through the handover manager rather than by some other \
                 route changing the serving cell"
            );
        });
    }

    /// #355 review: a completed handover gives RLS the C-RNTI the target allocated
    /// (`newUE-Identity`), after the new serving cell, so the uplink that completes
    /// the handover presents it and the target binds the arrival to its admission.
    #[test]
    fn a_completed_handover_gives_rls_the_target_c_rnti() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_signal_changed(2, -70).await;
            while rls_rx.try_recv().is_ok() {}
            let pdu = handover_command_pdu(2, 500);
            task.handle_handover_command(1, parse_handover_command(&pdu).expect("parse"))
                .await;
            assert_eq!(task.serving_cell_id, Some(2), "precondition: completed");
            let mut order = Vec::new();
            while let Ok(msg) = rls_rx.try_recv() {
                match msg {
                    TaskMessage::Message(RlsMessage::AssignCurrentCell { cell_id }) => {
                        order.push(format!("cell {cell_id}"));
                    }
                    TaskMessage::Message(RlsMessage::SetCRnti { c_rnti }) => {
                        order.push(format!("c-rnti {c_rnti}"));
                    }
                    TaskMessage::Message(RlsMessage::RrcPduDelivery { .. }) => {
                        order.push("rrc".into());
                    }
                    _ => {}
                }
            }
            assert_eq!(order, vec!["cell 2", "c-rnti 1", "rrc"]);
        });
    }

    /// T304 expiry reverts to the source PCell and initiates re-establishment
    /// (§5.3.5.8.3).
    ///
    /// The cause matters as much as the outcome: `HandoverFailureCause::T304Expired` was
    /// unreachable before this, so a handover that ran out of time had no way to say so.
    #[test]
    fn t304_expiry_reverts_to_the_source_pcell_and_re_establishes() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            give_srb2_and_a_drb(&mut task);
            let source_pci = task
                .cell_selector
                .get_cell(1)
                .map(|c| phys_cell_id_from_nci(c.sib1.nci as u64))
                .unwrap();
            let pdu = handover_command_pdu(UNACQUIRABLE_PCI, 500);
            task.handle_handover_command(1, parse_handover_command(&pdu).expect("parse"))
                .await;
            assert_eq!(task.handover_manager.state(), HandoverState::Synchronizing);
            while nas_rx.try_recv().is_ok() {}

            // Back-dated rather than slept out: a real 500 ms wait would be slow AND could
            // not say which timer fired.
            task.handover_manager.expire_t304_for_test();
            task.check_guard_timers().await;

            assert_eq!(
                task.handover_manager.state(),
                HandoverState::Failed,
                "T304 expiry ends the handover"
            );
            assert!(
                !task.handover_manager.is_in_progress(),
                "and releases the in-progress interlock"
            );
            // §5.3.5.8.3 then initiates re-establishment (#399): from the SOURCE
            // PCell, whose PCI the request will carry, for a handover failure.
            assert!(task.reestablishment_proc.is_in_progress());
            assert_eq!(
                task.reestablishment_proc.trigger(),
                Some(ReestablishmentTrigger::HandoverFailure)
            );
            assert_eq!(
                task.reestablishment_proc.ue_identity().1,
                source_pci,
                "§5.3.5.8.3: the UE reverts to the configuration used in the source PCell"
            );
            assert!(
                !nas_rx
                    .try_recv()
                    .is_ok_and(|m| matches!(m, TaskMessage::Message(NasMessage::RadioLinkFailure))),
                "NAS is not told: the connection may still be recovered"
            );
        });
    }

    /// The control: without AS security there is nothing to re-establish under
    /// (§5.3.7.2), so a T304 expiry goes to RRC_IDLE and NAS hears of it.
    #[test]
    fn t304_expiry_without_as_security_goes_idle_and_tells_nas() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_and_connected_without_keys(&mut task, &mut rls_rx).await;
            let pdu = handover_command_pdu(UNACQUIRABLE_PCI, 500);
            task.handle_handover_command(1, parse_handover_command(&pdu).expect("parse"))
                .await;
            while nas_rx.try_recv().is_ok() {}
            task.handover_manager.expire_t304_for_test();
            task.check_guard_timers().await;
            assert_eq!(task.state_machine.state(), RrcState::Idle);
            let mut told_nas = false;
            while let Ok(msg) = nas_rx.try_recv() {
                told_nas |= matches!(msg, TaskMessage::Message(NasMessage::RadioLinkFailure));
            }
            assert!(told_nas);
        });
    }

    /// #399, TS 38.331 §5.3.5.8.3 / TS 33.501 §6.11: a handover with a
    /// masterKeyUpdate that times out reverts to the SOURCE KgNB, NCC and NH
    /// chain, so the RRCReestablishmentRequest that follows carries a shortMAC-I
    /// the source gNB verifies. Both a horizontal key update (same NCC) and a
    /// vertical one (a new NCC, from the NH chain) are reverted.
    #[test]
    fn a_timed_out_keyed_handover_re_establishes_with_the_source_keys() {
        use nextgsim_rrc::procedures::rrc_reestablishment::decode_rrc_reestablishment_request;
        for vertical in [false, true] {
            let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(test_config(), 32);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                camped_connected_and_keyed(&mut task, &mut rls_rx).await;
                give_srb2_and_a_drb(&mut task);
                task.set_kamf(TEST_KAMF);
                // The NH chain the AS SecurityModeCommand starts (NCC 0)
                task.nh_chain = Some(NhChain {
                    kamf: Some(TEST_KAMF),
                    nh: [0x5A; 32],
                    ncc: 0,
                });
                let source = task.as_security.clone().expect("keyed");
                let (source_ncc, source_chain) = (task.as_ncc, task.nh_chain.map(|c| c.nh));
                let source_pci = task
                    .cell_selector
                    .get_cell(1)
                    .map(|c| phys_cell_id_from_nci(c.sib1.nci as u64))
                    .unwrap();
                let ncc = if vertical { source_ncc + 1 } else { source_ncc };
                task.handle_handover_command(1, keyed_handover_command(ncc))
                    .await;
                let target = task.as_security.clone().expect("keyed");
                assert_ne!(target.kgnb, source.kgnb, "vertical={vertical}: re-keyed");
                assert_eq!(task.as_ncc, ncc);

                task.handover_manager.expire_t304_for_test();
                task.check_guard_timers().await;
                let now = task.as_security.clone().expect("keyed");
                assert_eq!(now.kgnb, source.kgnb, "vertical={vertical}: source KgNB");
                assert_eq!(now.k_rrc_int, source.k_rrc_int);
                assert_eq!(task.as_ncc, source_ncc, "vertical={vertical}: source NCC");
                assert_eq!(task.nh_chain.map(|c| c.nh), source_chain);

                // The re-establishment's request, to the cell cell selection
                // picks: the source is lost, a neighbour (cell 2) is heard
                while rls_rx.try_recv().is_ok() {}
                task.handle_signal_changed(1, i32::MIN).await;
                task.handle_signal_changed(2, -60).await;
                task.handle_downlink_rrc(
                    2,
                    RrcChannel::BcchDlSch,
                    OctetString::from_slice(&sib1_with_nci(0x20)),
                )
                .await;
                task.force_cell_selection_now();
                task.perform_cycle().await;
                let (channel, bytes) = next_uplink_rrc(&mut rls_rx);
                assert_eq!(channel, RrcChannel::UlCcch);
                let req = decode_rrc_reestablishment_request(bytes.data()).expect("a request");
                assert_eq!(req.ue_identity.phys_cell_id, source_pci);
                assert_eq!(
                    req.ue_identity.short_mac_i,
                    compute_short_mac_i(&source, source_pci, 0x20).unwrap(),
                    "vertical={vertical}: the source gNB verifies it"
                );
                assert_ne!(
                    req.ue_identity.short_mac_i,
                    compute_short_mac_i(&target, source_pci, 0x20).unwrap()
                );
            });
        }
    }

    /// #415 review, TS 38.331 §5.3.10.3: a radio link failure reported while
    /// T304 runs (the source fading during the synchronisation) is not
    /// declared; T304 decides. Its expiry then re-establishes with the SOURCE
    /// keys, so the RRCReestablishmentRequest's shortMAC-I is the one the
    /// source gNB verifies. Before, the failure re-established at once from
    /// the target's KgNB*.
    #[test]
    fn a_radio_link_failure_during_t304_does_not_re_establish_with_the_target_keys() {
        use nextgsim_rrc::procedures::rrc_reestablishment::decode_rrc_reestablishment_request;
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            give_srb2_and_a_drb(&mut task);
            let source = task.as_security.clone().expect("keyed");
            let source_pci = task
                .cell_selector
                .get_cell(1)
                .map(|c| phys_cell_id_from_nci(c.sib1.nci as u64))
                .unwrap();
            task.handle_handover_command(1, keyed_handover_command(0))
                .await;
            let target = task.as_security.clone().expect("keyed");
            assert!(task.handover_manager.is_in_progress());

            task.handle_radio_link_failure(RlfCause::SignalLostToConnectedCell)
                .await;
            assert!(
                !task.reestablishment_proc.is_in_progress(),
                "no re-establishment while T304 runs"
            );
            assert!(
                task.handover_manager.is_in_progress(),
                "the handover goes on"
            );
            while nas_rx.try_recv().is_ok() {}

            task.handover_manager.expire_t304_for_test();
            task.check_guard_timers().await;
            while rls_rx.try_recv().is_ok() {}
            task.handle_signal_changed(1, i32::MIN).await;
            task.handle_signal_changed(2, -60).await;
            task.handle_downlink_rrc(
                2,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&sib1_with_nci(0x20)),
            )
            .await;
            task.force_cell_selection_now();
            task.perform_cycle().await;
            let (_, bytes) = next_uplink_rrc(&mut rls_rx);
            let req = decode_rrc_reestablishment_request(bytes.data()).expect("a request");
            assert_eq!(
                req.ue_identity.short_mac_i,
                compute_short_mac_i(&source, source_pci, 0x20).unwrap(),
                "source-keyed"
            );
            assert_ne!(
                req.ue_identity.short_mac_i,
                compute_short_mac_i(&target, source_pci, 0x20).unwrap()
            );
        });
    }

    /// #415 review: a second handover command while the first synchronises
    /// keeps the SOURCE snapshot, so T304 reverts to the source PCell's keys,
    /// not the first target's; a release drops the snapshot.
    #[test]
    fn a_second_handover_command_keeps_the_source_snapshot() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            give_srb2_and_a_drb(&mut task);
            let source = task.as_security.clone().expect("keyed").kgnb;
            task.handle_handover_command(1, keyed_handover_command(0))
                .await;
            task.handle_handover_command(1, keyed_handover_command(0))
                .await;
            task.handover_manager.expire_t304_for_test();
            task.check_guard_timers().await;
            assert_eq!(task.as_security.as_ref().unwrap().kgnb, source);

            task.handle_handover_command(1, keyed_handover_command(0))
                .await;
            assert!(task.handover_source.is_some());
            task.handle_rrc_release().await;
            assert!(
                task.handover_source.is_none(),
                "released with the connection"
            );
        });
    }

    /// #399: a handover that completes keeps the target's keys; the source
    /// snapshot goes with the handover.
    #[test]
    fn a_completed_handover_drops_the_source_snapshot() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_signal_changed(2, -60).await;
            let pdu = handover_command_pdu(2, 1000);
            task.handle_handover_command(1, parse_handover_command(&pdu).expect("parse"))
                .await;
            assert_eq!(task.serving_cell_id, Some(2), "the handover completed");
            assert!(task.handover_source.is_none());
        });
    }

    /// Conditional handover is suppressed while a handover is synchronising. T304
    /// then ends the handover and §5.3.5.8.3 initiates re-establishment (#399),
    /// not a conditional handover: without attemptCondReconfig the candidates go
    /// (§5.3.7.3), here with the connection, as no AS security was activated
    /// (§5.3.7.2: RRC_IDLE).
    ///
    /// This is the consequence with no guard at all before #167, and it only became
    /// REACHABLE once a handover could stay in progress across cycles: an armed candidate
    /// that a stuck handover silently ignores is a UE that stops handing itself over with
    /// nothing in the log to say why.
    #[test]
    fn conditional_handover_is_suppressed_while_syncing_and_a_t304_failure_releases_it() {
        let mut config = test_config();
        config.conditional_handover = true;
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(config, 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connect_on_cell_one(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, cho_reconfiguration_pdu(2, 2))
                .await;
            let _complete = next_uplink_rrc(&mut rls_rx);
            assert_eq!(
                task.cho_candidate_count(),
                1,
                "precondition: a candidate is armed"
            );

            // A network-ordered handover to a target the UE cannot acquire holds the
            // handover open.
            let pdu = handover_command_pdu(UNACQUIRABLE_PCI, 500);
            task.handle_handover_command(1, parse_handover_command(&pdu).expect("parse"))
                .await;
            assert_eq!(task.handover_manager.state(), HandoverState::Synchronizing);

            // Cell 2 pulls far ahead: the candidate's condition is now true. It must NOT
            // execute — §5.3.5.13.5 selects among the SOURCE cell's candidates, and the UE
            // is between cells.
            task.handle_signal_changed(2, -60).await;
            task.perform_cycle().await;
            assert_eq!(
                task.cho_candidate_count(),
                1,
                "a triggered candidate must not execute while a handover is in progress"
            );

            // T304 ends the handover, and the interlock with it.
            task.handover_manager.expire_t304_for_test();
            task.check_guard_timers().await;
            assert_eq!(task.handover_manager.state(), HandoverState::Failed);

            assert!(
                !task.handover_manager.is_in_progress(),
                "the interlock ended"
            );
            assert_eq!(task.state_machine.state(), RrcState::Idle);
            assert_eq!(
                task.cho_candidate_count(),
                0,
                "the candidates went with the connection"
            );
        });
    }

    /// The WIRING, not the helper: the run loop must retry the synchronisation on its own.
    ///
    /// Same reasoning as `the_run_loop_polls_the_guard_timers_without_being_asked` — every
    /// test above drives `perform_cycle` directly, so deleting the retry call from the
    /// `RrcState::Connected` arm would leave them all green. This one never calls it.
    #[test]
    fn the_run_loop_retries_a_handover_that_could_not_sync() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            let pdu = handover_command_pdu(2, 10_000);
            task.handle_handover_command(1, parse_handover_command(&pdu).expect("parse"))
                .await;
            assert_eq!(
                task.handover_manager.state(),
                HandoverState::Synchronizing,
                "precondition: cell 2 is not acquired yet"
            );
            // Acquired BEFORE the run loop takes over, so the only thing left to do is the
            // retry itself. T304 is 10 s so the guard poll cannot end the handover first
            // and make a missing retry look like a pass.
            task.handle_signal_changed(2, -70).await;
            assert_eq!(
                task.serving_cell_id,
                Some(1),
                "and acquiring the cell does not by itself complete the handover"
            );

            let (tx, rx) = mpsc::channel::<TaskMessage<RrcMessage>>(4);
            let runner = tokio::spawn(async move {
                task.run(rx).await;
                task
            });
            // `interval`'s first tick fires immediately, so one cycle is enough; the sleep
            // is for the spawn to be scheduled.
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            let _ = tx.send(TaskMessage::Shutdown).await;
            let task = runner.await.expect("the RRC task exits cleanly");

            assert_eq!(
                task.serving_cell_id,
                Some(2),
                "the run loop must retry the synchronisation with no prompting; without the \
                 call in the Connected arm the handover stays open until T304"
            );
        });
    }

    // ========================================================================
    // T310 and radio-link monitoring (issue #168, TS 38.331 §5.3.10.3)
    // ========================================================================

    /// A broadcast SIB1 for cell 1 imposing `ue-TimersAndConstants` (TS 38.331 §7.1.1).
    ///
    /// Built with the gNB's own encoder, so this exercises the pair both sides use rather
    /// than a hand-rolled PDU — the same reason `broadcast_si` does.
    fn sib1_with_timers(n310: u8, n311: u8, t310_ms: u16) -> Vec<u8> {
        use nextgsim_rrc::procedures::system_information::UeTimersAndConstantsParams;
        sib1_with_all_timers(UeTimersAndConstantsParams {
            t300_ms: 1000,
            t301_ms: 1000,
            t310_ms,
            n310,
            t311_ms: 1000,
            n311,
            t319_ms: 1000,
        })
    }

    /// A broadcast SIB1 for cell 1 imposing the whole `ue-TimersAndConstants` IE.
    ///
    /// The four guards #176 wired (T300, T301, T311, T319) each need a value of their own,
    /// which `sib1_with_timers` cannot express -- it pins the other six members at the
    /// 1000 ms default precisely so a T310 test cannot be perturbed by them.
    fn sib1_with_all_timers(
        timers: nextgsim_rrc::procedures::system_information::UeTimersAndConstantsParams,
    ) -> Vec<u8> {
        sib1_for_cell(timers, 1)
    }

    /// A SIB1 for a cell with NR Cell Identity `nci` and the broadcast guard timers.
    fn sib1_with_nci(nci: u64) -> Vec<u8> {
        sib1_for_cell(broadcast_guard_timers(), nci)
    }

    fn sib1_for_cell(
        timers: nextgsim_rrc::procedures::system_information::UeTimersAndConstantsParams,
        nci: u64,
    ) -> Vec<u8> {
        sib1_with_barring(timers, nci, None)
    }

    fn sib1_with_barring(
        timers: nextgsim_rrc::procedures::system_information::UeTimersAndConstantsParams,
        nci: u64,
        uac_barring: Option<nextgsim_rrc::procedures::access_barring::UacBarringInfo>,
    ) -> Vec<u8> {
        sib1_in_area(timers, nci, uac_barring, 1)
    }

    fn sib1_in_area(
        timers: nextgsim_rrc::procedures::system_information::UeTimersAndConstantsParams,
        nci: u64,
        uac_barring: Option<nextgsim_rrc::procedures::access_barring::UacBarringInfo>,
        tac: u32,
    ) -> Vec<u8> {
        use nextgsim_rrc::procedures::system_information::{
            encode_sib1, CellSelectionInfo, PlmnIdentityInfo, Sib1Params,
        };
        let hplmn = test_config().hplmn;
        encode_sib1(&Sib1Params {
            cell_selection_info: Some(CellSelectionInfo {
                q_rx_lev_min: -70,
                q_rx_lev_min_offset: None,
                q_rx_lev_min_sul: None,
                q_qual_min: None,
                q_qual_min_offset: None,
            }),
            plmn_identity_info_list: vec![PlmnIdentityInfo {
                plmn_identity_list: vec![SibPlmnIdentity {
                    mcc: Some([
                        ((hplmn.mcc / 100) % 10) as u8,
                        ((hplmn.mcc / 10) % 10) as u8,
                        (hplmn.mcc % 10) as u8,
                    ]),
                    mnc: vec![((hplmn.mnc / 10) % 10) as u8, (hplmn.mnc % 10) as u8],
                }],
                tracking_area_code: Some(tac),
                cell_identity: nci,
            }],
            ims_emergency_support: false,
            ecall_over_ims_support: false,
            ue_timers_and_constants: Some(timers),
            intra_freq_reselection_redcap: false,
            edrx_idle_hyper_sfn: None,
            snpn_nid: None,
            uac_barring,
        })
        .expect("the gNB's own SIB1 encoder")
    }

    /// Connects on cell 1, keys the UE, and lets that cell impose its
    /// `ue-TimersAndConstants`.
    ///
    /// Keyed via `camped_connected_and_keyed` rather than merely connected, because
    /// TS 38.331 §5.3.7.2 only initiates re-establishment once AS security is active and
    /// SRB2 and a DRB are set up — another UE would go to RRC_IDLE instead, and the expiry
    /// test would be asserting the wrong outcome.
    async fn connected_with_broadcast_timers(
        task: &mut RrcTask,
        rls_rx: &mut mpsc::Receiver<TaskMessage<RlsMessage>>,
        n310: u8,
        n311: u8,
        t310_ms: u16,
    ) {
        camped_connected_and_keyed(task, rls_rx).await;
        give_srb2_and_a_drb(task);
        task.handle_downlink_rrc(
            1,
            RrcChannel::BcchDlSch,
            OctetString::from_slice(&sib1_with_timers(n310, n311, t310_ms)),
        )
        .await;
    }

    /// The cell's broadcast `ue-TimersAndConstants` must configure the RLF detector.
    ///
    /// The UE read NONE of this IE before #168: the gNB has always broadcast `t310`, `n310`
    /// and `n311`, and the UE ran on its own constants. The two agreed only because both
    /// sides happened to pick the same numbers, so nothing was visibly wrong and nothing
    /// would have become visible until an operator changed the gNB's configuration.
    ///
    /// 500 ms is the fixture value because it is not the 1000 ms default either side uses.
    #[test]
    fn the_broadcast_ue_timers_and_constants_configure_the_rlf_detector() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connect_on_cell_one(&mut task, &mut rls_rx).await;
            assert_eq!(
                task.rlf_detector.t310_duration_ms(),
                1000,
                "precondition: the detector starts on the §7.1.1 default"
            );

            task.handle_downlink_rrc(
                1,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&sib1_with_timers(3, 2, 500)),
            )
            .await;

            assert_eq!(
                task.rlf_detector.t310_duration_ms(),
                500,
                "the serving cell decides T310 (TS 38.331 §7.1.1); the UE used to ignore \
                 the broadcast entirely"
            );
        });
    }

    // ========================================================================
    // T300, T301, T311 and T319 from the broadcast (issue #176, TS 38.331 §7.1.1)
    // ========================================================================

    /// The four guard timers #168 left on hardcoded constants, each with a value that is
    /// **not** the 1000 ms both ends default to and not equal to any other value in play.
    ///
    /// Coinciding fixture values are what made this defect invisible for as long as it
    /// lasted: both sides picked 1000 ms, so the UE ignoring the broadcast entirely looked
    /// exactly like the UE honouring it. A fixture that repeats 1000 reproduces the
    /// blindness rather than testing it.
    ///
    /// Each value is a member of that timer's own enumerated set, which differ
    /// (`build_ue_timers_and_constants`): T300/T301/T319 take
    /// {100,200,300,400,600,1000,1500,2000} ms while T311's floor is 1000 and its set is
    /// {1000,3000,5000,10000,15000,20000,30000}. `t319_ms` is deliberately BELOW the
    /// default where the other three are above it, so a timer armed from a fixed larger
    /// number fails too.
    fn broadcast_guard_timers(
    ) -> nextgsim_rrc::procedures::system_information::UeTimersAndConstantsParams {
        nextgsim_rrc::procedures::system_information::UeTimersAndConstantsParams {
            t300_ms: 1500,
            t301_ms: 2000,
            t310_ms: 500,
            n310: 3,
            t311_ms: 5000,
            n311: 2,
            t319_ms: 600,
        }
    }

    /// T300 comes from the serving cell's broadcast (TS 38.331 §7.1.1, §5.3.3.2).
    ///
    /// Two assertions, because the first alone is satisfied by a value nobody arms from —
    /// which is the whole defect class #176 belongs to. The second reads the armed
    /// DEADLINE, so a `start_t300` still using `T300_DEFAULT_MS` fails even though the
    /// field holds 1500.
    #[test]
    fn the_broadcast_t300_guards_the_rrc_setup_request() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            // Camp WITHOUT requesting, so the broadcast lands before T300 is armed: T300
            // is armed by the RRCSetupRequest, and a SIB1 read afterwards could not
            // affect it.
            task.handle_signal_changed(1, -60).await;
            task.perform_cycle().await;
            assert_eq!(
                task.t300_duration_ms(),
                T300_DEFAULT_MS,
                "precondition: the task starts on the pre-SIB1 default"
            );

            task.handle_downlink_rrc(
                1,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&sib1_with_all_timers(broadcast_guard_timers())),
            )
            .await;
            assert_eq!(
                task.t300_duration_ms(),
                1500,
                "the cell decides T300; before #176 the UE read its own constant"
            );

            task.handle_uplink_nas_delivery(
                1,
                OctetString::from_slice(&[0x7E, 0x00, 0x41, 0x79, 0x00, 0x0D]),
            )
            .await;
            let (ch, _) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(ch, RrcChannel::UlCcch, "precondition: the request went out");

            // Bounded on BOTH sides, and the upper bound is what makes it discriminating:
            // the deadline is `arm_instant + duration`, so `remaining` can only ever be at
            // most the duration in force and a slow host moves it DOWN, never up. A
            // one-sided `> default` would pass for a guard armed from the 1000 ms constant
            // as soon as a fraction of a millisecond had elapsed.
            let remaining = task.t300_remaining().expect("T300 is armed");
            assert!(
                remaining > Duration::from_millis(T300_DEFAULT_MS)
                    && remaining <= Duration::from_millis(1500),
                "the guard must be armed from the BROADCAST 1500 ms: {} ms left, which is \
                 not inside (default {} ms, 1500 ms]",
                remaining.as_millis(),
                T300_DEFAULT_MS
            );
        });
    }

    /// T301 comes from the serving cell's broadcast (TS 38.331 §7.1.1, §5.3.7.6).
    ///
    /// T301 is armed by `on_cell_found`, one step further into re-establishment than T311,
    /// so this drives the RLF and then the cell-found transition.
    #[test]
    fn the_broadcast_t301_guards_the_reestablishment_response() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            give_srb2_and_a_drb(&mut task);
            assert_eq!(
                task.reestablishment_proc.t301_duration_ms(),
                T301_DEFAULT_MS,
                "precondition: the procedure starts on the pre-SIB1 default"
            );

            task.handle_downlink_rrc(
                1,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&sib1_with_all_timers(broadcast_guard_timers())),
            )
            .await;
            assert_eq!(
                task.reestablishment_proc.t301_duration_ms(),
                2000,
                "the cell decides T301; before #176 the procedure read its own constant"
            );

            // The RLF path runs cell selection and reaches `on_cell_found`, which is where
            // T301 is armed.
            task.handle_radio_link_failure(RlfCause::SignalLostToConnectedCell)
                .await;
            // Cell selection under T311 finds the cell again (#264).
            task.force_cell_selection_now();
            task.perform_cycle().await;
            let remaining = task
                .reestablishment_proc
                .t301_remaining()
                .expect("T301 is armed once a cell has been found");
            assert!(
                remaining > Duration::from_millis(T301_DEFAULT_MS)
                    && remaining <= Duration::from_millis(2000),
                "`on_cell_found` must arm from the BROADCAST 2000 ms: {} ms left, which is \
                 not inside (default {} ms, 2000 ms]",
                remaining.as_millis(),
                T301_DEFAULT_MS
            );
        });
    }

    /// T311 comes from the serving cell's broadcast (TS 38.331 §7.1.1, §5.3.7.6).
    ///
    /// T311 is armed by `initiate` and cleared by `on_cell_found`, so it is observed on a
    /// procedure driven through `initiate` alone rather than through the RLF path, which
    /// finds a cell in the same call and replaces T311 with T301.
    #[test]
    fn the_broadcast_t311_guards_the_reestablishment_cell_search() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            assert_eq!(
                task.reestablishment_proc.t311_duration_ms(),
                T311_DEFAULT_MS,
                "precondition: the procedure starts on the pre-SIB1 default"
            );

            task.handle_downlink_rrc(
                1,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&sib1_with_all_timers(broadcast_guard_timers())),
            )
            .await;
            assert_eq!(
                task.reestablishment_proc.t311_duration_ms(),
                5000,
                "the cell decides T311; before #176 the procedure read its own constant"
            );

            task.reestablishment_proc
                .initiate(
                    ReestablishmentTrigger::RadioLinkFailure,
                    0x1234,
                    1,
                    0xABCD,
                    &mut task.state_machine,
                )
                .expect("a keyed, connected UE may re-establish");
            let remaining = task
                .reestablishment_proc
                .t311_remaining()
                .expect("T311 is armed by `initiate`");
            assert!(
                remaining > Duration::from_millis(T311_DEFAULT_MS)
                    && remaining <= Duration::from_millis(5000),
                "`initiate` must arm from the BROADCAST 5000 ms: {} ms left, which is not \
                 inside (default {} ms, 5000 ms]",
                remaining.as_millis(),
                T311_DEFAULT_MS
            );
        });
    }

    /// T319 comes from the serving cell's broadcast (TS 38.331 §7.1.1, §5.3.13.5).
    ///
    /// The one fixture value BELOW the 1000 ms default (600 ms), so the deadline assertion
    /// runs in the opposite direction from the other three: a procedure still arming from
    /// its constant leaves MORE time than the cell allowed, which is the failure that
    /// matters here — the UE would keep waiting after the network had given up.
    #[test]
    fn the_broadcast_t319_guards_the_resume_request() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            assert_eq!(
                task.resume_proc.t319_duration_ms(),
                T319_DEFAULT_MS,
                "precondition: the procedure starts on the pre-SIB1 default"
            );

            task.handle_downlink_rrc(
                1,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&sib1_with_all_timers(broadcast_guard_timers())),
            )
            .await;
            assert_eq!(
                task.resume_proc.t319_duration_ms(),
                600,
                "the cell decides T319; before #176 the procedure read its own constant"
            );

            task.handle_downlink_rrc(1, RrcChannel::DlDcch, suspending_release(Some(30), vec![1]))
                .await;
            assert_eq!(task.state_machine.state(), RrcState::Inactive);
            task.handle_uplink_nas_delivery(2, OctetString::from_slice(&[0x7E, 0x00, 0x4D]))
                .await;
            assert!(
                task.resume_proc.is_in_progress(),
                "precondition: a resume is in flight"
            );

            let remaining = task
                .resume_proc
                .t319_remaining()
                .expect("T319 is armed by `initiate`");
            // The UPPER bound is the whole assertion here, and getting it wrong is what a
            // revert round caught: `remaining < T319_DEFAULT_MS` passes for a guard armed
            // from the 1000 ms constant as soon as a fraction of a millisecond has elapsed,
            // so the round came back green and the arming site read as covered. Bounding at
            // the broadcast value cannot flake, because `remaining` only ever decreases.
            assert!(
                remaining <= Duration::from_millis(600),
                "`initiate` must arm from the BROADCAST 600 ms: {} ms left, which is more \
                 than the cell allowed, so the {} ms constant is still being read",
                remaining.as_millis(),
                T319_DEFAULT_MS
            );
        });
    }

    /// A guard armed from the broadcast is expired by the test helper that derives its
    /// backdate from the value IN FORCE.
    ///
    /// This is the criterion behind `expire_guard_timers_for_test`, and it is the one that
    /// can hide: with the broadcast T311 at 5000 ms, a helper subtracting `2 x
    /// T311_DEFAULT_MS` (2000 ms) leaves the deadline **3 s in the future**, so
    /// `check_guard_timers` finds nothing expired and the test reports success for a timer
    /// that never fired.
    ///
    /// T311 is the only one of the four where this bites, and the reason is arithmetic: a
    /// `2 x 1000 ms` backdate clears any deadline up to 2000 ms out, and T301/T319 both
    /// enumerate 2000 ms as their MAXIMUM (`build_ue_timers_and_constants`). T311 goes to
    /// 30000. So the other two helpers are correct by construction rather than by test.
    #[test]
    fn a_broadcast_t311_is_expired_by_the_helper_that_reads_the_value_in_force() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            camped_connected_and_keyed(&mut task, &mut rls_rx).await;
            task.handle_downlink_rrc(
                1,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&sib1_with_all_timers(broadcast_guard_timers())),
            )
            .await;

            // `initiate` alone, so T311 is the armed guard: the RLF path finds a cell in
            // the same call and replaces T311 with T301.
            task.reestablishment_proc
                .initiate(
                    ReestablishmentTrigger::RadioLinkFailure,
                    0x1234,
                    1,
                    0xABCD,
                    &mut task.state_machine,
                )
                .expect("a keyed, connected UE may re-establish");
            while nas_rx.try_recv().is_ok() {}

            // Negative control first: nothing may fire before the deadline.
            task.check_guard_timers().await;
            assert!(
                task.reestablishment_proc.is_in_progress(),
                "T311 must not fire before its deadline"
            );

            task.reestablishment_proc.expire_guard_timers_for_test();
            task.check_guard_timers().await;

            assert!(
                !task.reestablishment_proc.is_in_progress(),
                "a 5000 ms T311 must be reachable by the helper: backdating by \
                 2 x {T311_DEFAULT_MS} ms leaves the deadline 3 s out and the expiry never \
                 runs"
            );
            assert_eq!(
                task.state_machine.state(),
                RrcState::Idle,
                "and the expiry drops the UE to RRC_IDLE (§5.3.7.6)"
            );
        });
    }

    /// N310 consecutive out-of-sync indications start T310 — and fewer than N310 do not.
    ///
    /// Driven entirely from the MEASUREMENT side: the test sets the serving cell's level and
    /// runs the production cycle, and never calls `RlfDetector` itself. That is the seam that
    /// did not exist — the detector was a complete N310/N311/T310 state machine with nothing
    /// advancing its counters.
    ///
    /// N310 is 3 here, from the broadcast, precisely so the FILTER is under test. With the
    /// default of 1 a single sample would start T310 and the test could not tell filtering
    /// from a bare threshold comparison.
    #[test]
    fn n310_out_of_syncs_start_t310_and_fewer_do_not() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connected_with_broadcast_timers(&mut task, &mut rls_rx, 3, 1, 2000).await;

            // Below Qout (-115 dBm) but above CELL_LOST_THRESHOLD_DBM (-120), so the cell is
            // still there to be measured — a level below the lost threshold would remove the
            // cell and take the ActiveCellLost path instead.
            task.handle_signal_changed(1, -118).await;

            task.perform_cycle().await;
            assert!(
                !task.rlf_detector.t310_is_running(),
                "one out-of-sync must not start T310 when N310 is 3"
            );
            task.perform_cycle().await;
            assert!(
                !task.rlf_detector.t310_is_running(),
                "nor must two: N310 is the point of the counter"
            );
            task.perform_cycle().await;
            assert!(
                task.rlf_detector.t310_is_running(),
                "the third consecutive out-of-sync starts T310 (§5.3.10.3); before #168 \
                 nothing produced an indication at all"
            );
        });
    }

    /// N311 consecutive in-sync indications cancel T310 before it expires.
    ///
    /// The recovery case, and the one that proves the filter is in the loop rather than a
    /// threshold crossing tearing the connection down on sight. T310 is 2000 ms — the longest
    /// value TS 38.331 enumerates — so the cancellation cannot be confused with an expiry.
    #[test]
    fn n311_in_syncs_cancel_t310_before_it_expires() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connected_with_broadcast_timers(&mut task, &mut rls_rx, 1, 2, 2000).await;

            task.handle_signal_changed(1, -118).await;
            task.perform_cycle().await;
            assert!(
                task.rlf_detector.t310_is_running(),
                "precondition: N310 is 1, so one out-of-sync starts T310"
            );
            while nas_rx.try_recv().is_ok() {}

            // The link recovers above Qin (-110 dBm).
            task.handle_signal_changed(1, -100).await;
            task.perform_cycle().await;
            assert!(
                task.rlf_detector.t310_is_running(),
                "one in-sync must not cancel T310 when N311 is 2"
            );
            task.perform_cycle().await;
            assert!(
                !task.rlf_detector.t310_is_running(),
                "the second consecutive in-sync cancels T310 (§5.3.10.3)"
            );

            task.check_guard_timers().await;
            // Filtered for the failure specifically rather than asserting the channel is
            // empty: `perform_measurements` legitimately sends `ServingCellMeasurement` on
            // this same channel every cycle, so "nothing arrived" would be asserting about
            // routine reporting instead of about the guard.
            let mut declared_failure = false;
            while let Ok(msg) = nas_rx.try_recv() {
                if let TaskMessage::Message(NasMessage::RadioLinkFailure) = msg {
                    declared_failure = true;
                }
            }
            assert!(
                !declared_failure,
                "a cancelled T310 must never declare a failure: a UE that recovered has \
                 nothing to tell NAS"
            );
            assert!(
                !task.reestablishment_proc.is_in_progress(),
                "and it must not have started re-establishing either"
            );
        });
    }

    /// A level between Qout and Qin produces neither indication.
    ///
    /// The dead band is why there are two thresholds. With one, a level drifting across it
    /// would emit alternating in-sync and out-of-sync indications that reset each other's
    /// counters, and N310 would never be reached however bad the link got.
    ///
    /// Carries its own control: the same UE at Qout DOES start T310, so this cannot pass by
    /// the evaluation never running.
    #[test]
    fn a_level_inside_the_dead_band_produces_neither_indication() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connected_with_broadcast_timers(&mut task, &mut rls_rx, 3, 1, 2000).await;

            // The assertion has to distinguish "no indication" from "in-sync", and
            // `t310_is_running()` cannot: both leave it stopped. A revert that collapsed the
            // two thresholds into one passed a version of this test that only checked that.
            //
            // What separates them is the COUNTER: an in-sync resets `out_of_sync_count`. So
            // the dead-band sample is placed in the MIDDLE of a run of N310 out-of-syncs. If
            // it produces an in-sync the run is broken and T310 never starts; if it produces
            // nothing, the run continues and the third out-of-sync starts T310.
            task.handle_signal_changed(1, -118).await; // out-of-sync 1
            task.perform_cycle().await;

            task.handle_signal_changed(1, -112).await; // dead band: must be a no-op
            task.perform_cycle().await;
            assert!(
                !task.rlf_detector.t310_is_running(),
                "a dead-band sample must not start T310 either"
            );

            task.handle_signal_changed(1, -118).await; // out-of-sync 2
            task.perform_cycle().await;
            assert!(
                !task.rlf_detector.t310_is_running(),
                "still one short of N310"
            );

            task.handle_signal_changed(1, -118).await; // out-of-sync 3
            task.perform_cycle().await;
            assert!(
                task.rlf_detector.t310_is_running(),
                "the dead-band sample must not have reset the out-of-sync run: with one \
                 threshold instead of two it would have counted as an in-sync and N310 \
                 would never be reached"
            );
        });
    }

    /// T310 expiry declares a radio link failure and reaches re-establishment.
    ///
    /// The cause matters as much as the outcome: `RlfCause` had no variant for a degraded
    /// radio link, only for the RLS transport going away, so this failure could not have been
    /// reported honestly even if the timer had run.
    #[test]
    fn t310_expiry_declares_a_radio_link_failure_and_reaches_reestablishment() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connected_with_broadcast_timers(&mut task, &mut rls_rx, 1, 1, 2000).await;

            task.handle_signal_changed(1, -118).await;
            task.perform_cycle().await;
            assert!(task.rlf_detector.t310_is_running(), "precondition");
            // Drain the RRCSetupComplete so the next uplink message is the answer to the
            // expiry rather than a leftover from the connection.
            while rls_rx.try_recv().is_ok() {}
            while nas_rx.try_recv().is_ok() {}

            // Back-dated rather than slept out: a real 2 s wait would be slow AND could not
            // say which timer fired.
            task.rlf_detector.expire_t310_for_test();
            task.check_guard_timers().await;

            assert!(
                task.reestablishment_proc.is_in_progress(),
                "§5.3.10.3 declares RLF and §5.3.7.2 re-establishes on a keyed UE; before \
                 #168 this failure could not happen at all"
            );
            // §5.3.7.3: the request goes out once cell selection (under T311) has found a
            // suitable cell -- here the same cell, recovered (#264).
            assert!(
                next_uplink_rrc_opt(&mut rls_rx).is_none(),
                "no request before a cell is selected"
            );
            task.handle_signal_changed(1, -60).await;
            task.force_cell_selection_now();
            task.perform_cycle().await;
            // And it reached the WIRE: an RRCReestablishmentRequest on UL-CCCH. Asserted
            // because the procedure state alone would be satisfied by an initiate() whose
            // request never left.
            let (channel, _bytes) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(
                channel,
                RrcChannel::UlCcch,
                "the re-establishment request goes on UL-CCCH (TS 38.331 §6.2.2)"
            );
            assert!(
                !task.rlf_detector.t310_is_running(),
                "and the detector is reset, or the next poll declares the same failure again"
            );
        });
    }

    /// #399, TS 38.331 §5.3.7.3: a UE not configured with attemptCondReconfig
    /// removes the stored conditional reconfigurations when it selects a cell
    /// to re-establish on; they were the source cell's, and §5.3.5.8.3 now
    /// sends a T304 failure here too.
    #[test]
    fn a_reestablishment_removes_the_stored_conditional_reconfigurations() {
        let mut config = test_config();
        config.conditional_handover = true;
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(config, 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            connected_with_broadcast_timers(&mut task, &mut rls_rx, 1, 1, 2000).await;
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, cho_reconfiguration_pdu(2, 2))
                .await;
            assert_eq!(task.cho_candidate_count(), 1, "precondition: armed");
            task.handle_radio_link_failure(RlfCause::SignalLostToConnectedCell)
                .await;
            task.handle_signal_changed(1, i32::MIN).await;
            assert_eq!(task.cho_candidate_count(), 1, "kept while T311 searches");
            while rls_rx.try_recv().is_ok() {}
            task.handle_signal_changed(2, -60).await;
            task.handle_downlink_rrc(
                2,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&sib1_with_nci(0x20)),
            )
            .await;
            task.force_cell_selection_now();
            task.perform_cycle().await;
            let (channel, _) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlCcch, "the RRCReestablishmentRequest");
            assert_eq!(task.cho_candidate_count(), 0);
        });
    }

    /// #264, TS 38.331 §5.3.7.3/§5.3.7.4: after a radio link failure the
    /// RRCReestablishmentRequest goes to the cell selected during T311 -- a
    /// DIFFERENT cell here -- with the SOURCE cell's PCI and C-RNTI, and a
    /// shortMAC-I over the SELECTED cell's identity. Before, it went at once to the
    /// cell that had just failed, which the UE usually cannot reach.
    #[test]
    fn a_reestablishment_goes_to_the_cell_selected_after_the_failure() {
        use nextgsim_rrc::procedures::rrc_reestablishment::decode_rrc_reestablishment_request;
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            connected_with_broadcast_timers(&mut task, &mut rls_rx, 1, 1, 2000).await;
            while rls_rx.try_recv().is_ok() {}
            let source_pci = task
                .cell_selector
                .get_cell(1)
                .map(|c| phys_cell_id_from_nci(c.sib1.nci as u64))
                .unwrap();

            // The serving cell is lost: RLS reports the RLF first, then the cell as gone
            // (the order `on_cell_lost` uses). A neighbour (cell 2, own SIB1) is heard.
            task.handle_radio_link_failure(RlfCause::SignalLostToConnectedCell)
                .await;
            task.handle_signal_changed(1, i32::MIN).await;
            assert!(task.reestablishment_proc.is_in_progress());
            assert!(
                next_uplink_rrc_opt(&mut rls_rx).is_none(),
                "nothing sent yet"
            );
            assert!(
                !nas_rx
                    .try_recv()
                    .is_ok_and(|m| matches!(m, TaskMessage::Message(NasMessage::RadioLinkFailure))),
                "NAS is not told: the connection may still be recovered"
            );
            task.handle_signal_changed(2, -60).await;
            task.handle_downlink_rrc(
                2,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&sib1_with_nci(0x20)),
            )
            .await;
            task.force_cell_selection_now();
            task.perform_cycle().await;

            let (channel, bytes) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlCcch);
            let req = decode_rrc_reestablishment_request(bytes.data()).expect("a request");
            assert_eq!(req.ue_identity.phys_cell_id, source_pci, "the SOURCE PCI");
            let security = task.as_security.clone().unwrap();
            let expected = compute_short_mac_i(&security, source_pci, 0x20).unwrap();
            assert_eq!(
                req.ue_identity.short_mac_i, expected,
                "the shortMAC-I covers the SELECTED cell's identity"
            );
            assert_eq!(task.serving_cell_id, Some(2));
            assert!(
                task.reestablishment_proc.t301_remaining().is_some(),
                "T301 armed"
            );
        });
    }

    /// #1109, TS 38.331 §5.3.7.3: the UE does not re-establish on a cell that is only an
    /// acceptable one. It does when the cell gets suitable while T311 runs; when T311 expires
    /// first, it camps on the cell and tells NAS.
    #[test]
    fn a_reestablishment_needs_a_suitable_cell_1109() {
        for gets_suitable in [true, false] {
            let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(test_config(), 64);
            let mut task = RrcTask::new(task_base);
            run_async(async {
                connected_with_broadcast_timers(&mut task, &mut rls_rx, 1, 1, 2000).await;
                while rls_rx.try_recv().is_ok() {}
                while nas_rx.try_recv().is_ok() {}
                let home = task.cell_selector.get_cell(1).map(|cell| cell.sib1.plmn);
                let another = Some(CellPlmn::new(310, 410, true));
                task.cell_selector.set_selected_plmn(another);
                task.handle_radio_link_failure(RlfCause::RadioLinkQualityLost)
                    .await;
                for _ in 0..2 {
                    task.force_cell_selection_now();
                    task.perform_cycle().await;
                    assert!(next_uplink_rrc_opt(&mut rls_rx).is_none(), "no request");
                    assert_eq!(task.serving_cell_id, None);
                    assert!(task.reestablishment_proc.is_in_progress());
                }
                while let Ok(TaskMessage::Message(message)) = nas_rx.try_recv() {
                    let is_told = matches!(
                        message,
                        NasMessage::RadioLinkFailure | NasMessage::ActiveCellChanged { .. }
                    );
                    assert!(!is_told, "NAS is not told yet");
                }

                if gets_suitable {
                    task.cell_selector.set_selected_plmn(home);
                } else {
                    task.reestablishment_proc.expire_guard_timers_for_test();
                    task.check_guard_timers().await;
                    assert_eq!(task.state_machine.state(), RrcState::Idle);
                }
                task.force_cell_selection_now();
                task.perform_cycle().await;
                assert_eq!(task.serving_cell_id, Some(1));
                let request = next_uplink_rrc_opt(&mut rls_rx);
                assert_eq!(request.is_some(), gets_suitable);
                let reported = std::iter::from_fn(|| nas_rx.try_recv().ok())
                    .filter_map(|message| match message {
                        TaskMessage::Message(NasMessage::ActiveCellChanged {
                            cell_category,
                            ..
                        }) => Some(cell_category),
                        _ => None,
                    })
                    .next();
                let camped = (!gets_suitable).then_some(CellCategory::AcceptableCell);
                assert_eq!(reported, camped);
            });
        }
    }

    /// #1109: the same for a cell that was selected before its SIB1 came, and whose SIB1 has
    /// another PLMN.
    #[test]
    fn a_reestablishment_needs_a_sib1_of_a_suitable_cell_1109() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            connected_with_broadcast_timers(&mut task, &mut rls_rx, 1, 1, 2000).await;
            while rls_rx.try_recv().is_ok() {}
            task.handle_radio_link_failure(RlfCause::SignalLostToConnectedCell)
                .await;
            task.handle_signal_changed(1, i32::MIN).await;
            task.handle_signal_changed(2, -60).await;
            task.force_cell_selection_now();
            task.perform_cycle().await;
            assert_eq!(task.serving_cell_id, Some(2));
            // Its SIB1 shows that the UE searches for another PLMN.
            let another = Some(CellPlmn::new(310, 410, true));
            task.cell_selector.set_selected_plmn(another);
            let sib1 = OctetString::from_slice(&sib1_with_nci(0x20));
            task.handle_downlink_rrc(2, RrcChannel::BcchDlSch, sib1)
                .await;
            assert!(next_uplink_rrc_opt(&mut rls_rx).is_none(), "no request");
            assert_eq!(task.serving_cell_id, None);
            assert!(task.reestablishment_proc.is_in_progress());
        });
    }

    /// #1081: a cell that becomes suitable while a re-establishment searches for one is
    /// reported to NAS by the first cell selection after the connection.
    #[test]
    fn a_cell_suitable_since_a_reestablishment_is_reported_after_it_1081() {
        use nextgsim_rrc::procedures::rrc_reestablishment::RrcReestablishmentData;
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 64);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            connected_with_broadcast_timers(&mut task, &mut rls_rx, 1, 1, 2000).await;
            // The UE camped on the cell as an acceptable one before it connected.
            task.last_camp_category = Some(CellCategory::AcceptableCell);
            let mut reports = || {
                std::iter::from_fn(|| nas_rx.try_recv().ok())
                    .filter_map(|msg| match msg {
                        TaskMessage::Message(NasMessage::ActiveCellChanged {
                            cell_category,
                            ..
                        }) => Some(cell_category),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            };
            reports();

            let cause = RlfCause::RadioLinkQualityLost;
            task.handle_radio_link_failure(cause).await;
            task.force_cell_selection_now();
            task.perform_cycle().await;
            assert_eq!(task.serving_cell_id, Some(1));
            assert!(task.reestablishment_proc.t301_remaining().is_some());
            assert_eq!(reports(), [], "NAS is not involved in a re-establishment");

            let answer = RrcReestablishmentData {
                rrc_transaction_id: 0,
                next_hop_chaining_count: 0,
            };
            task.handle_rrc_reestablishment(1, &answer).await;
            assert_eq!(task.state_machine.state(), RrcState::Connected);
            assert_eq!(reports(), [CellCategory::SuitableCell], "#1119");
            task.handle_rrc_release().await;
            for expected in [vec![CellCategory::SuitableCell], vec![]] {
                task.force_cell_selection_now();
                task.perform_cycle().await;
                assert_eq!(reports(), expected);
            }
        });
    }

    /// #1119: NAS gets the TAI of the cell that a re-establishment led to, after it.
    #[test]
    fn nas_gets_the_cell_after_a_reestablishment_1119() {
        use nextgsim_rrc::procedures::rrc_reestablishment::RrcReestablishmentData;
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 64);
        let mut task = RrcTask::new(task_base);
        let mut areas = move || {
            std::iter::from_fn(|| nas_rx.try_recv().ok())
                .filter_map(|message| match message {
                    TaskMessage::Message(NasMessage::ActiveCellChanged { serving_tai, .. }) => {
                        Some(serving_tai.tac)
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        run_async(async {
            connected_with_broadcast_timers(&mut task, &mut rls_rx, 1, 1, 2000).await;
            areas();
            task.handle_radio_link_failure(RlfCause::SignalLostToConnectedCell)
                .await;
            task.handle_signal_changed(1, i32::MIN).await;
            task.handle_signal_changed(2, -60).await;
            let sib1 = sib1_in_area(broadcast_guard_timers(), 0x20, None, 9);
            task.handle_broadcast_bcch_dl_sch(2, &OctetString::from_slice(&sib1))
                .await;
            task.force_cell_selection_now();
            task.perform_cycle().await;
            assert!(task.reestablishment_proc.t301_remaining().is_some());
            assert!(areas().is_empty(), "the connection is not back yet");

            let answer = RrcReestablishmentData {
                rrc_transaction_id: 0,
                next_hop_chaining_count: 0,
            };
            task.handle_rrc_reestablishment(2, &answer).await;
            assert_eq!(task.state_machine.state(), RrcState::Connected);
            assert_eq!(areas(), [9]);
        });
    }

    /// #349 review, TS 38.331 §5.3.7.3: the UE first ensures "having valid and up
    /// to date essential system information" of the selected cell. A cell selected
    /// during T311 before its SIB1 has been read gets no RRCReestablishmentRequest
    /// yet, because its shortMAC-I would cover cell identity 0. The request goes
    /// when the SIB1 arrives, over that cell's identity.
    #[test]
    fn a_reestablishment_waits_for_the_selected_cells_sib1() {
        use nextgsim_rrc::procedures::rrc_reestablishment::decode_rrc_reestablishment_request;
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            connected_with_broadcast_timers(&mut task, &mut rls_rx, 1, 1, 2000).await;
            while rls_rx.try_recv().is_ok() {}
            let source_pci = task
                .cell_selector
                .get_cell(1)
                .map(|c| phys_cell_id_from_nci(c.sib1.nci as u64))
                .unwrap();
            task.handle_radio_link_failure(RlfCause::SignalLostToConnectedCell)
                .await;
            task.handle_signal_changed(1, i32::MIN).await;

            // Cell 2 is heard and selected, but its SIB1 has not come yet.
            task.handle_signal_changed(2, -60).await;
            task.force_cell_selection_now();
            task.perform_cycle().await;
            assert!(
                next_uplink_rrc_opt(&mut rls_rx).is_none(),
                "no request before the selected cell's SIB1"
            );
            assert!(
                task.reestablishment_proc.is_in_progress(),
                "T311 still runs"
            );

            task.handle_downlink_rrc(
                2,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&sib1_with_nci(0x20)),
            )
            .await;
            let (channel, bytes) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlCcch);
            let req = decode_rrc_reestablishment_request(bytes.data()).expect("a request");
            let security = task.as_security.clone().unwrap();
            assert_eq!(
                req.ue_identity.short_mac_i,
                compute_short_mac_i(&security, source_pci, 0x20).unwrap(),
                "the shortMAC-I covers the identity the SIB1 broadcast"
            );
        });
    }

    /// #348 real-binary run: the broadcast T311 is 1 s, less than the cell
    /// selection interval. A cell whose SIB1 arrives during T311 is selected at
    /// once, not at the next throttled cycle, so the request goes before T311
    /// expires.
    #[test]
    fn a_sib1_arriving_during_t311_selects_the_cell_at_once() {
        use nextgsim_rrc::procedures::rrc_reestablishment::decode_rrc_reestablishment_request;
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);
        run_async(async {
            connected_with_broadcast_timers(&mut task, &mut rls_rx, 1, 1, 2000).await;
            while rls_rx.try_recv().is_ok() {}
            task.handle_radio_link_failure(RlfCause::SignalLostToConnectedCell)
                .await;
            task.handle_signal_changed(1, i32::MIN).await;
            // A cycle with no cell: the selection throttle is now armed.
            task.perform_cycle().await;
            assert!(next_uplink_rrc_opt(&mut rls_rx).is_none());

            task.handle_signal_changed(2, -60).await;
            task.handle_downlink_rrc(
                2,
                RrcChannel::BcchDlSch,
                OctetString::from_slice(&sib1_with_nci(0x20)),
            )
            .await;
            let (channel, bytes) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlCcch, "no wait for the next cycle");
            decode_rrc_reestablishment_request(bytes.data()).expect("a request");
            assert_eq!(task.serving_cell_id, Some(2));
        });
    }

    /// A completed handover resets the N310 counter.
    ///
    /// The counters describe the cell the UE has LEFT. Carrying them across would let a run
    /// of out-of-syncs on the source start T310 on a target the UE has not measured yet — the
    /// UE would declare the new link bad on the old link's evidence.
    ///
    /// N310 is 3 and the source accumulates 2, so the first indication on the target is the
    /// one that would have been the third. Without the reset it starts T310; with it, it does
    /// not.
    #[test]
    fn a_completed_handover_resets_the_out_of_sync_counter() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connected_with_broadcast_timers(&mut task, &mut rls_rx, 3, 1, 2000).await;

            // Two out-of-syncs on the source: one short of N310.
            task.handle_signal_changed(1, -118).await;
            task.perform_cycle().await;
            task.perform_cycle().await;
            assert!(
                !task.rlf_detector.t310_is_running(),
                "precondition: two of three, so T310 has not started"
            );

            // Hand over to cell 2, which is healthy.
            task.handle_signal_changed(2, -70).await;
            let pdu = handover_command_pdu(2, 500);
            task.handle_handover_command(1, parse_handover_command(&pdu).expect("parse"))
                .await;
            assert_eq!(
                task.serving_cell_id,
                Some(2),
                "precondition: the handover completed"
            );

            // One out-of-sync on the TARGET. It is the third indication overall, and the
            // first for this cell.
            task.handle_signal_changed(2, -118).await;
            task.perform_cycle().await;
            assert!(
                !task.rlf_detector.t310_is_running(),
                "the target's first out-of-sync must not inherit the source's count: T310 \
                 would be started on evidence about a cell the UE has left"
            );
        });
    }

    /// The WIRING: the run loop must produce the sync indications on its own.
    ///
    /// Every test above drives `perform_cycle` directly, so deleting the
    /// `evaluate_radio_link_quality` call from the `RrcState::Connected` arm would leave them
    /// all green — the same shape as `the_run_loop_polls_the_guard_timers_without_being_asked`.
    /// This one never calls it.
    #[test]
    fn the_run_loop_produces_the_sync_indications_without_being_asked() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connected_with_broadcast_timers(&mut task, &mut rls_rx, 1, 1, 2000).await;
            task.handle_signal_changed(1, -118).await;
            assert!(
                !task.rlf_detector.t310_is_running(),
                "precondition: nothing has evaluated the link yet"
            );

            let (tx, rx) = mpsc::channel::<TaskMessage<RrcMessage>>(4);
            let runner = tokio::spawn(async move {
                task.run(rx).await;
                task
            });
            // `interval`'s first tick fires immediately, so one cycle is enough; the sleep is
            // for the spawn to be scheduled. T310 is 2000 ms, well beyond this window, so the
            // guard poll cannot reach an expiry and make a missing evaluation look like a pass.
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            let _ = tx.send(TaskMessage::Shutdown).await;
            let task = runner.await.expect("the RRC task exits cleanly");

            assert!(
                task.rlf_detector.t310_is_running(),
                "the run loop must evaluate the radio link with no prompting; without the \
                 call in the Connected arm the detector never sees an indication"
            );
        });
    }

    /// The uplink mirror of the same defect: a connected UE's NAS must leave as a
    /// real `ULInformationTransfer`. The bespoke `[0x08, 0x00, NAS…]` framing it
    /// used to emit decodes as a well-formed `RRCReconfigurationComplete` at tid 0,
    /// so a peer that dispatches on the decoded message swallows the NAS silently.
    #[test]
    fn a_connected_ue_sends_its_uplink_nas_as_a_real_ul_information_transfer() {
        use nextgsim_rrc::procedures::dcch_dispatch::{dispatch_ul_dcch, UlDcchMessage};

        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connect_on_cell_one(&mut task, &mut rls_rx).await;
            while rls_rx.try_recv().is_ok() {}

            let nas = vec![0x7E, 0x00, 0x4C, 0x09, 0x08];
            task.handle_uplink_nas_delivery(1, OctetString::from_slice(&nas))
                .await;

            let (channel, pdu) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlDcch);
            assert_ne!(
                pdu.data()[0],
                0x08,
                "0x08 is the bespoke framing's leading byte AND a conformant \
                 RRCReconfigurationComplete at tid 0 -- the collision itself"
            );
            match dispatch_ul_dcch(pdu.data()).expect("must be a decodable UL-DCCH-Message") {
                UlDcchMessage::UlInformationTransfer(transfer) => {
                    assert_eq!(
                        transfer.dedicated_nas_message,
                        Some(nas),
                        "and it must carry the NAS byte for byte"
                    );
                }
                other => panic!("expected UlInformationTransfer, got {other:?}"),
            }
        });
    }

    /// A conformant `UECapabilityEnquiry` -- real UPER, no `0x06` envelope byte --
    /// reaches the capability handler and is answered with a decodable
    /// `UECapabilityInformation` echoing the tid.
    #[test]
    fn a_conformant_ue_capability_enquiry_is_answered_without_an_envelope_byte() {
        use nextgsim_rrc::procedures::ue_capability::{
            decode_ue_capability_information, encode_ue_capability_enquiry,
            UeCapabilityEnquiryParams,
        };

        let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) = UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            connect_on_cell_one(&mut task, &mut rls_rx).await;

            let enquiry = encode_ue_capability_enquiry(&UeCapabilityEnquiryParams {
                rrc_transaction_id: 3,
                rat_types: vec![RatType::Nr],
            })
            .expect("encode UECapabilityEnquiry");
            task.handle_downlink_rrc(1, RrcChannel::DlDcch, OctetString::from_slice(&enquiry))
                .await;

            let (channel, response) = next_uplink_rrc(&mut rls_rx);
            assert_eq!(channel, RrcChannel::UlDcch);
            let information = decode_ue_capability_information(response.data())
                .expect("the answer must be a bare UECapabilityInformation, no envelope");
            assert_eq!(
                information.rrc_transaction_id, 3,
                "the echoed tid must be the one the enquiry carried"
            );
            assert!(
                !information.containers.is_empty(),
                "and it must carry a capability container"
            );
        });
    }

    /// The DL-CCCH half: an `RRCSetup` at a NON-ZERO transaction identifier is
    /// dispatched and its tid is echoed in the `RRCSetupComplete`. The old nibble
    /// dispatcher dropped tid 1 and tid 3 outright (leading bytes 0x28 and 0x38),
    /// which is why gNB->UE tids were pinned to 0.
    #[test]
    fn an_rrc_setup_at_a_non_zero_tid_is_dispatched_and_echoed() {
        use nextgsim_rrc::procedures::rrc_setup::{
            decode_rrc_setup_complete, encode_rrc_setup, srb1_rrc_setup_params,
        };

        for tid in 0u8..=3 {
            let (task_base, _app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
                UeTaskBase::new(test_config(), 32);
            let mut task = RrcTask::new(task_base);

            run_async(async {
                camp_and_request(&mut task, &mut rls_rx).await;
                let setup = encode_rrc_setup(&srb1_rrc_setup_params(tid).expect("setup params"))
                    .expect("encode RRCSetup");
                task.handle_downlink_rrc(1, RrcChannel::DlCcch, OctetString::from_slice(&setup))
                    .await;

                assert_eq!(
                    task.state_machine.state(),
                    RrcState::Connected,
                    "tid {tid}: the RRCSetup must be dispatched, whatever its tid"
                );
                let (_, complete) = next_uplink_rrc(&mut rls_rx);
                let decoded = decode_rrc_setup_complete(complete.data())
                    .expect("the Complete must be a decodable UL-DCCH message");
                assert_eq!(
                    decoded.rrc_transaction_id, tid,
                    "tid {tid} must be echoed: the gNB verifies this FAIL-CLOSED, so a \
                     pinned 0 would have its Complete discarded"
                );
            });
        }
    }

    /// A conformant `RRCReject` leads with 0x00 -- the nibble the old dispatcher
    /// read as `RRCSetup`, so a rejected UE was told it was set up. It must now
    /// end the establishment attempt. The NAS is told access barring applies
    /// (TS 38.331 §5.3.15.2, #744) and, with no waitTime and so no T302, that it
    /// is alleviated at once.
    #[test]
    fn a_conformant_rrc_reject_ends_the_establishment_attempt() {
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, mut rls_rx) =
            UeTaskBase::new(test_config(), 32);
        let mut task = RrcTask::new(task_base);

        run_async(async {
            camp_and_request(&mut task, &mut rls_rx).await;
            assert!(task.t300_running());
            while nas_rx.try_recv().is_ok() {}

            // A real RRCReject with no waitTime (see the codec test in
            // nextgsim-rrc dcch_dispatch for the bit-by-bit derivation).
            task.handle_downlink_rrc(1, RrcChannel::DlCcch, OctetString::from_slice(&[0x00]))
                .await;

            assert_eq!(
                task.state_machine.state(),
                RrcState::Idle,
                "a reject must NOT connect the UE -- that is what the misroute did"
            );
            assert!(!task.t300_running(), "and it stops the T300 guard");
            assert_eq!(
                barring_reports_738(&mut nas_rx),
                ["barred", "alleviated"],
                "and NAS is told the access was barred, the barring alleviated"
            );
        });
    }
}
