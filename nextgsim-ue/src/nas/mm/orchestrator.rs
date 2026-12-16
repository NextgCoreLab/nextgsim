//! 5GMM Procedure Orchestrator (3GPP TS 24.501 Section 5)
//!
//! This module owns the UE-side mobility-management procedure state:
//!
//! - Registration procedure (initial, mobility, periodic) with timers
//!   T3510 (procedure guard), T3511 (retry), T3502 (attempt-counter
//!   exhaustion), T3346 (congestion backoff) and T3512 (periodic update).
//! - Authentication procedure including the abnormal cases of
//!   TS 24.501 Section 5.4.1.3.6: MAC failure (cause #20), non-5G
//!   authentication (cause #21 separation-bit check via cause #26) and
//!   synch failure (cause #21 with a real Milenage f1*/f5* AUTS).
//! - Security mode control (TS 24.501 Section 5.4.2 / TS 33.501 Section
//!   6.7.2): NAS-MAC verification *before* key activation, bidding-down
//!   check of the replayed UE security capabilities, KAMF derivation from
//!   the network-signalled ABBA and the UE's SUPI.
//! - NAS message protection/unprotection (TS 24.501 Section 4.4): outer
//!   security header handling, downlink MAC verification, deciphering,
//!   uplink integrity protection and ciphering.
//!
//! The orchestrator is sans-IO: callers feed it downlink PDUs, trigger
//! procedures and drive `tick()` once a second; it returns [`MmOutput`]
//! values describing NAS PDUs to transmit and procedure outcomes.

use std::collections::HashMap;

use tracing::{debug, info, warn};

use nextgsim_common::config::{OpType, UeConfig};
use nextgsim_crypto::kdf::{
    derive_kamf, derive_kamf_prime, derive_kausf, derive_kgnb, derive_kseaf, derive_res_star,
    KAMF_PRIME_DIRECTION_IDLE_MOBILITY,
};
use nextgsim_crypto::milenage::{compute_opc, Milenage};
use nextgsim_nas::enums::{MmMessageType, SecurityHeaderType};
use nextgsim_nas::ies::ie1::{
    FollowOnRequest, Ie5gsRegistrationType, IeServiceType, PayloadContainerType, RegistrationType,
    ServiceType,
};
use nextgsim_nas::messages::mm::ue_policy::{
    self as ue_policy, ManageUePolicyCommand, ManageUePolicyCommandReject, ManageUePolicyComplete,
    PlmnId, UePolicyClassmark, UePolicyError, UePolicyPart, UePolicyPartType, UePolicyResult,
    UePolicySectionManagementResult, UePolicySectionManagementSubresult, UeStateIndication,
    UpsiSublist, UrspRule, CAUSE_PROTOCOL_ERROR_UNSPECIFIED, PCF_PTI_MAX, PCF_PTI_MIN,
    UPDP_MSG_MANAGE_UE_POLICY_COMMAND,
};
use nextgsim_nas::messages::mm::{
    AuthenticationFailure, AuthenticationRequest, AuthenticationResponse, AuthenticationResult,
    DeregistrationRequestUeOriginating, DeregistrationRequestUeTerminated, DlNasTransport,
    FiveGMmStatus, IdentityRequest, Ie5gsMobileIdentity, MmCause, MobileIdentityType,
    RegistrationAccept, RegistrationComplete, RegistrationReject, RegistrationRequest,
    SecurityModeCommand, SecurityModeComplete, SecurityModeReject, ServiceAccept, ServiceReject,
    ServiceRequest,
};
use nextgsim_nas::security::{
    compute_nas_mac, nas_cipher, verify_nas_mac, CipheringAlgorithm, IntegrityAlgorithm, NasCount,
    NasDirection, NasKeySetIdentifier, NasSecurityContext, SecurityContextState,
    SecurityContextType, NAS_BEARER,
};

use crate::timer::{
    GprsTimer2, GprsTimer3, NasTimerManager, TimerExpiryEvent, TIMER_T3247, TIMER_T3346,
    TIMER_T3502, TIMER_T3510, TIMER_T3511, TIMER_T3512, TIMER_T3516, TIMER_T3517, TIMER_T3519,
    TIMER_T3520, TIMER_T3521, TIMER_T3525,
};

use super::config_update::ConfigUpdateResult;
use super::deregistration::{DeregistrationCause, DeregistrationProcedure};
use super::persistence::{SecurityContextSnapshot, UeStateSnapshot};
use super::state::{CmState, MmStateMachine, MmSubState, UpdateStatus};
use super::uuaa::{UuaaProcedure, UuaaReaction, UuaaState};
use crate::nas::lpp::{LppEndpoint, LppUplink, ServingCellMeasurements};
use crate::nas::slpp::{SlRttMeasurement, SlppEndpoint, SlppUplink};
use crate::nas::sm::PduSessionStatusMessage;
use crate::uav::{UavAuthorizationState, UavContext, UavIdentity};

/// Maximum registration attempts before falling back to T3502
/// (TS 24.501 Section 5.5.1.2.7)
pub const MAX_REGISTRATION_ATTEMPTS: u32 = 5;

/// Maximum consecutive authentication failures before the UE treats the
/// network as failed authentication (TS 24.501 Section 5.4.1.3.7)
pub const MAX_AUTH_FAILURES: u32 = 3;

/// Maximum deregistration retransmissions on T3521 expiry
/// (TS 24.501 Section 5.5.2.2.6)
pub const MAX_DEREGISTRATION_ATTEMPTS: u32 = 5;

/// SQN acceptance window delta (TS 33.102 Annex C.2.1)
pub const SQN_DELTA: u64 = 1 << 28;

/// Default IMEISV used when the configuration does not provide one
/// (same default as UERANSIM)
const DEFAULT_IMEISV: &str = "4370816125816151";

/// Access type distinguisher for 3GPP access, the `P1` of the KgNB derivation
/// (TS 33.501 Annex A.9, table A.9-1). `0x02` is non-3GPP access and yields
/// K_N3IWF/K_TNGF instead, so this is not a free choice: a UE resuming over NR
/// that derived with `0x02` would hold a different KgNB from the AMF's.
const ACCESS_TYPE_3GPP: u8 = 0x01;

/// Sim-private message type for the UAV tracking report.
///
/// NOT 3GPP-conformant (Wave 4, T4.3 — honest reframe). Verified against
/// TS 24.501 v18 §8.2.10 / §9.11.3.40: **there is no UE-originated UAV
/// position/tracking NAS message** — real-time UAV tracking / Remote-ID is an
/// **application-layer** function (USS/UTM "Network Remote ID" over the user
/// plane), and network-based UAV location would use LCS (TS 23.273). This
/// simulator models the telemetry over an unassigned 5GMM message-type code for
/// a self-contained geofence demo; it has no conformant NAS equivalent and a
/// real network would not accept it. (Conformant UAS *registration* uses the
/// Service-level-AA container — IEI 0x72 — and conformant UUAA-MM uses the same
/// container over UL/DL NAS TRANSPORT with payload container type `0b1001`
/// (#58, [`super::UuaaProcedure`]); both are implemented.) Kept in sync with
/// `nextgcore-amfd`'s `gmm_build::message_type::UAV_TRACKING_REPORT`.
/// See §6 of `WAVE6-DOWNGRADED-FEATURES.md`, which lives in the `6g_docs`
/// repository's `.context/` rather than this one's — the old bare
/// `.context/...` path resolved to nothing from inside nextgsim.
pub const UAV_TRACKING_REPORT_MSG_TYPE: u8 = 0x6A;

/// Decode a GPRS Timer 2 IE value octet (3GPP TS 24.008 Section 10.5.7.4)
/// into seconds. Returns 0 when the timer is deactivated.
pub fn gprs_timer2_seconds(byte: u8) -> u32 {
    let value = (byte & 0x1F) as u32;
    match byte >> 5 {
        0b000 => value * 2,
        0b001 => value * 60,
        0b010 => value * 6 * 60, // decihours
        0b111 => 0,              // deactivated
        _ => value * 60,         // other values interpreted as 1 minute
    }
}

/// Octets of a 5G-S-TMSI (TS 23.003 §2.10.1): AMF Set ID (10 bits) and AMF
/// Pointer (6 bits) packed into two octets, then the 32-bit 5G-TMSI.
pub const FIVE_G_S_TMSI_OCTETS: usize = 6;

/// Outputs produced by the orchestrator for the caller (NAS task) to act on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MmOutput {
    /// A NAS PDU ready for transmission (already security protected when
    /// the security context is active)
    SendNasPdu(Vec<u8>),
    /// The registration procedure completed successfully
    RegistrationSucceeded,
    /// The equivalent-PLMN list was (re)signalled by the network in the
    /// Registration Accept (TS 24.501 §5.5.1.2.4). Each entry is a 3-octet
    /// BCD-encoded PLMN in the network-supplied priority order; an empty
    /// vector means the list was deleted. The caller wires this into the
    /// TS 23.122 PLMN selector so subsequent selection honours it.
    EquivalentPlmnsUpdated(Vec<[u8; 3]>),
    /// The registration procedure failed terminally with the given cause
    RegistrationFailed(MmCause),
    /// The network rejected authentication; the USIM is considered invalid
    AuthenticationRejected,
    /// The UE should perform PLMN selection (forbidden PLMN / TA)
    PlmnSearchNeeded,
    /// A plain (deciphered) 5GMM PDU the orchestrator does not own;
    /// the caller should dispatch it (identity, transport, config update,
    /// session management piggybacks, ...)
    NotHandled(Vec<u8>),
    /// KgNB for AS-security activation, derived from KAMF and the uplink NAS
    /// COUNT (TS 33.501 §6.9.4.1). Emitted once NAS security is active so the
    /// caller hands it to the RRC plane (`RrcMessage::AsSecurityKey`) to derive
    /// K_RRCint/K_RRCenc when the AS SecurityModeCommand arrives (Wave-6 I5).
    ///
    /// Produced whenever NAS security is active, in EVERY configuration (issue
    /// #201). It used to be gated on `UeConfig::as_security_enabled`, which starved
    /// the RRC plane of the key an RRC resume's `resumeMAC-I` needs
    /// (TS 38.331 §5.3.13.3) under both shipped configs. `KgNB` never crosses the
    /// air — both ends derive it from KAMF (TS 33.501 §6.2) — so this is in-process
    /// only and carrying it changes nothing on the wire. The wire gate still
    /// governs what RRC applies with it.
    AsSecurityKgnb([u8; 32]),
    /// The network signalled its view of PDU session state in a PDU session
    /// status IE on a REGISTRATION ACCEPT, a SERVICE ACCEPT or an
    /// integrity-protected SERVICE REJECT (TS 24.501 §5.5.1.3.4 a),
    /// §5.6.1.4.1 a), §5.6.1.5 a)).
    ///
    /// The UE must locally release every session that is active on the UE and
    /// **not** set in `status`. The diff is not computed in this orchestrator
    /// because session state lives in the SM orchestrator; the caller hands
    /// both fields to
    /// [`crate::nas::sm::SmOrchestrator::reconcile_pdu_session_status`], which
    /// owns both the state and the teardown.
    NetworkPduSessionStatus {
        /// Bit *n* set means PSI *n* is active in the network (§9.11.2.2)
        status: u16,
        /// The message that carried the IE, whose clause rules the release
        message: PduSessionStatusMessage,
    },
    /// The UE is de-registered over 3GPP access by the network, so it releases
    /// all its PDU sessions locally (TS 24.501 §5.5.2.1, §5.5.2.3.2). Session
    /// state lives in the SM orchestrator, so the caller does the release
    /// ([`crate::nas::sm::SmOrchestrator::release_all_locally`]) and the TUN
    /// teardown (nextgsim #272).
    ReleasePduSessionsLocally,
    /// Release the NAS signalling connection locally (TS 24.501 §5.5.1.2.7 c),
    /// §5.5.1.3.7 c)): the caller has RRC drop the connection without
    /// signalling (`RrcMessage::LocalReleaseConnection`). The orchestrator is
    /// already in CM-IDLE when this is emitted, so the next NAS message it
    /// builds is an initial NAS message on a fresh RRC connection.
    ReleaseConnectionLocally,
    /// The "5GS forbidden tracking areas for roaming" or "... for regional
    /// provision of service" list changed (TS 24.501 §5.3.13, §5.5.1.2.5,
    /// §5.6.1.5). Both lists, whole, as 6-octet TAIs (PLMN BCD + TAC). The caller
    /// hands them to RRC cell selection, which must not treat a cell in one of
    /// those TAs as suitable (TS 38.304 §4.5), so the UE leaves the TA it was
    /// told it may not use (nextgsim #322).
    ForbiddenTaisChanged {
        /// "5GS forbidden tracking areas for roaming".
        roaming: Vec<[u8; 6]>,
        /// "5GS forbidden tracking areas for regional provision of service".
        service: Vec<[u8; 6]>,
    },
}

/// The Uplink data status bit for `psi` (TS 24.501 §9.11.3.44).
///
/// Bit position *n* of the little-endian IE value corresponds to PSI *n*, so
/// PSI 1 is `0x0002` and PSI 13 is `0x2000`. PSI 0 is spare and PSIs above 15
/// do not exist (TS 24.501 §9.4), so both yield an empty bitmap rather than a
/// wrapped or panicking shift.
pub fn uplink_data_status_bit(psi: u8) -> u16 {
    if psi == 0 || psi > 15 {
        return 0;
    }
    1u16 << psi
}

/// The Uplink data status bitmap advertising pending uplink data for every PSI
/// in `psis` (TS 24.501 §5.6.1.2).
///
/// Returns `None` when no in-range PSI was given, so the caller omits the IE
/// entirely instead of sending an all-zero bitmap: zero means "no session has
/// pending data", which contradicts the SERVICE REQUEST it would ride on.
pub fn uplink_data_status(psis: &[u8]) -> Option<u16> {
    let bitmap = psis
        .iter()
        .fold(0u16, |acc, &psi| acc | uplink_data_status_bit(psi));
    (bitmap != 0).then_some(bitmap)
}

/// Why the network rejected an S-NSSAI (TS 24.501 §9.11.3.46, cause value in
/// bits 4-1 of a rejected S-NSSAI's first octet).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RejectedSNssaiCause {
    /// 0000: S-NSSAI not available in the current PLMN or SNPN. Scoped to the
    /// PLMN, so it outlives a change of registration area.
    NotAvailableInPlmn,
    /// 0001: S-NSSAI not available in the current registration area. Dropped
    /// when the registration area changes.
    NotAvailableInRegistrationArea,
    /// 0010: not available because network slice-specific authentication and
    /// authorization failed or was revoked.
    NssaaFailedOrRevoked,
    /// A value the spec reserves. Kept (so the S-NSSAI is still excluded) but
    /// never treated as registration-area scoped, because guessing the scope of
    /// an unknown cause could re-request a slice the network refused.
    Reserved(u8),
}

impl RejectedSNssaiCause {
    /// Decodes the 4-bit cause value.
    pub fn from_bits(bits: u8) -> Self {
        match bits & 0x0F {
            0 => Self::NotAvailableInPlmn,
            1 => Self::NotAvailableInRegistrationArea,
            2 => Self::NssaaFailedOrRevoked,
            other => Self::Reserved(other),
        }
    }
}

/// The UE implementation-specific maximum of the TS 24.501 §5.3.20.2 event
/// counter (at most 10). Once it is reached, a reject without integrity
/// protection is handled as if it were protected.
const USIM_INVALID_EVENTS_MAX: u8 = 5;

/// Additional 5G security information, octet 3 bit 1: the horizontal
/// derivation parameter, "K_AMF derivation is required" (TS 24.501
/// §9.11.3.12).
const ADDITIONAL_5G_SECURITY_HDP: u8 = 0x01;
/// Additional 5G security information, octet 3 bit 2: "retransmission of the
/// initial NAS message requested" (RINMR, TS 24.501 §9.11.3.12).
const ADDITIONAL_5G_SECURITY_RINMR: u8 = 0x02;

/// One entry of a Rejected NSSAI IE (TS 24.501 §9.11.3.46).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RejectedSNssai {
    /// Why it was rejected
    pub cause: RejectedSNssaiCause,
    /// Slice/Service Type
    pub sst: u8,
    /// Slice Differentiator, when the entry carried one
    pub sd: Option<[u8; 3]>,
}

/// Parses a Rejected NSSAI IE value (TS 24.501 §9.11.3.46).
///
/// Each entry is one octet carrying the length of the rejected S-NSSAI in bits
/// 8-5 and the cause value in bits 4-1, then the SST and (when the length says
/// so) the 3-octet SD. A truncated trailing entry ends the parse rather than
/// yielding a half-read S-NSSAI: an S-NSSAI read short is a *different* slice,
/// and excluding the wrong one would silently drop a slice the network allows.
pub fn parse_rejected_nssai(value: &[u8]) -> Vec<RejectedSNssai> {
    let mut entries = Vec::new();
    let mut index = 0;
    while index < value.len() {
        let header = value[index];
        let len = usize::from(header >> 4);
        let cause = RejectedSNssaiCause::from_bits(header);
        index += 1;
        if len == 0 || index + len > value.len() {
            break;
        }
        let contents = &value[index..index + len];
        index += len;
        let sd = if len >= 4 {
            Some([contents[1], contents[2], contents[3]])
        } else {
            None
        };
        entries.push(RejectedSNssai {
            cause,
            sst: contents[0],
            sd,
        });
    }
    entries
}

/// One entry of a length-prefixed NSSAI IE (Requested / Allowed / Configured
/// NSSAI: TS 24.501 §9.11.3.37, §9.11.3.28, §9.11.3.15), kept with its raw
/// octets so a filtered list can be rebuilt without re-encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
struct NssaiEntry {
    sst: u8,
    sd: Option<[u8; 3]>,
    /// The entry exactly as it appeared, length octet included
    raw: Vec<u8>,
}

/// Parses a length-prefixed NSSAI IE value into its entries.
///
/// An S-NSSAI's contents are 1, 2, 4, 5 or 8 octets (TS 24.501 §9.11.2.8): SST
/// alone, SST plus a mapped HPLMN SST, SST plus SD, and the combinations with
/// mapped values. The SD is present exactly when the contents are 4 octets or
/// more, and any mapped values that follow are carried through untouched.
fn parse_nssai_entries(value: &[u8]) -> Vec<NssaiEntry> {
    let mut entries = Vec::new();
    let mut index = 0;
    while index < value.len() {
        let len = usize::from(value[index]);
        let start = index;
        index += 1;
        if len == 0 || index + len > value.len() {
            break;
        }
        let contents = &value[index..index + len];
        index += len;
        let sd = if len >= 4 {
            Some([contents[1], contents[2], contents[3]])
        } else {
            None
        };
        entries.push(NssaiEntry {
            sst: contents[0],
            sd,
            raw: value[start..index].to_vec(),
        });
    }
    entries
}

/// UE identity and credential material used by the MM procedures.
#[derive(Debug, Clone)]
pub struct MmUeIdentity {
    /// SUPI value (IMSI digits, no prefix) as signalled to the network
    pub supi: String,
    /// Pre-built SUCI bytes for the 5GS mobile identity IE
    pub suci: Vec<u8>,
    /// Subscriber key K
    pub k: [u8; 16],
    /// Operator key OPc (already converted from OP if needed)
    pub opc: [u8; 16],
    /// Serving network name ("5G:mnc...mcc....3gppnetwork.org")
    pub sn_name: String,
    /// IMEISV digits (16) for the Security Mode Complete
    pub imei_sv: String,
    /// Advertised 5G-EA capability octet (bit 7 = EA0 ... bit 0 = EA7)
    pub ea_cap: u8,
    /// Advertised 5G-IA capability octet (bit 7 = IA0 ... bit 0 = IA7)
    pub ia_cap: u8,
    /// Requested NSSAI IE value (encoded S-NSSAI list), if configured
    pub requested_nssai: Option<Vec<u8>>,
    /// Home PLMN encoded as BCD (3 octets, TS 24.501 Section 9.11.3.4)
    pub plmn_bcd: [u8; 3],
    /// SNPN NID (Rel-17, TS 23.501 §5.30) when the UE is configured to access
    /// a Standalone Non-Public Network; included in the Registration Request.
    pub snpn_nid: Option<String>,
    /// The UE is configured for high priority access in the selected PLMN
    /// (`UeConfig::high_priority_access`; TS 24.501 §5.6.1.7 c) 4)).
    pub high_priority_access: bool,
    /// MINT disaster-roaming indication (Rel-18, TS 23.761 §4.2). Set on the
    /// identity of a MINT secondary subscription so its Registration Request
    /// carries the disaster-roaming indication. Independent of the SNPN field.
    pub disaster_roaming: bool,
    /// UAV indication (Rel-18, TS 23.256). `Some(caa_id)` when the UE registers
    /// as an aerial UE; the Registration Request then advertises the aerial-UE
    /// flag plus the UAV CAA-level ID so the AMF creates the UAV flight
    /// authorization (geofence) context.
    pub uav_indication: Option<String>,
    /// RedCap (Reduced Capability) indication (Rel-17, TS 38.101). Set from the
    /// UE config so the Registration Request carries the reduced-capability NAS
    /// indication and the AMF/SMF apply a reduced session-AMBR.
    pub redcap: bool,
}

impl MmUeIdentity {
    /// Build the MM identity from the UE configuration and a pre-computed
    /// SUCI (the SUCI scheme output is built by the caller).
    pub fn from_config(config: &UeConfig, suci: Vec<u8>) -> Self {
        let opc = match config.op_type {
            OpType::Opc => config.op,
            OpType::Op => compute_opc(&config.key, &config.op),
        };

        let mcc = config.hplmn.mcc;
        let mnc = config.hplmn.mnc;
        let sn_name = format!("5G:mnc{mnc:03}.mcc{mcc:03}.3gppnetwork.org");

        let supi = if let Some(ref supi) = config.supi {
            supi.value.clone()
        } else {
            format!("{mcc:03}{mnc:02}0000000001")
        };

        // Advertised security capabilities (EA0 always supported; IA0 is
        // null integrity and must not be advertised for normal service).
        let algs = &config.supported_algs;
        let ea_cap = 0x80
            | (u8::from(algs.nea1) << 6)
            | (u8::from(algs.nea2) << 5)
            | (u8::from(algs.nea3) << 4);
        let ia_cap =
            (u8::from(algs.nia1) << 6) | (u8::from(algs.nia2) << 5) | (u8::from(algs.nia3) << 4);

        // Requested NSSAI value: list of S-NSSAI entries (TS 24.501 9.11.3.37)
        let requested_nssai = if config.configured_nssai.slices.is_empty() {
            None
        } else {
            let mut value = Vec::new();
            for s in &config.configured_nssai.slices {
                if let Some(sd) = s.sd {
                    value.push(4);
                    value.push(s.sst);
                    value.extend_from_slice(&sd);
                } else {
                    value.push(1);
                    value.push(s.sst);
                }
            }
            Some(value)
        };

        let imei_sv = config
            .imei_sv
            .clone()
            .unwrap_or_else(|| DEFAULT_IMEISV.to_string());

        Self {
            supi,
            suci,
            k: config.key,
            opc,
            sn_name,
            imei_sv,
            ea_cap,
            ia_cap,
            requested_nssai,
            plmn_bcd: encode_plmn_bcd(mcc, mnc, config.hplmn.long_mnc),
            // SNPN access (Rel-17, TS 23.501 §5.30): carry the configured NID
            // so the Registration Request advertises the SNPN being accessed.
            snpn_nid: config.snpn_config.as_ref().map(|s| s.nid.clone()),
            high_priority_access: config.high_priority_access,
            // MINT (TS 23.761 §4.2, #419): a secondary subscription's UE
            // instance sets the disaster-roaming indication when configured;
            // the primary never does.
            disaster_roaming: config.subscription_index() != 0
                && config
                    .mint_config
                    .as_ref()
                    .is_some_and(|m| m.disaster_roaming),
            // UAV (Rel-18, TS 23.256): aerial UE registers with its CAA-level
            // ID so the AMF grants/tracks flight authorization. Inert (None)
            // unless the UE config enables the UAV feature.
            uav_indication: config
                .uav_config
                .as_ref()
                .filter(|u| u.is_aerial_ue)
                .map(|u| u.uav_id.clone().unwrap_or_default()),
            // RedCap (Rel-17, TS 38.101): carry the reduced-capability flag from
            // config so the Registration Request signals it to the AMF.
            redcap: config.redcap,
        }
    }
}

/// Encode MCC/MNC as the 3-octet BCD PLMN field of TS 24.501 9.11.3.4.
pub(crate) fn encode_plmn_bcd(mcc: u16, mnc: u16, long_mnc: bool) -> [u8; 3] {
    let mcc_d = [
        (mcc / 100 % 10) as u8,
        (mcc / 10 % 10) as u8,
        (mcc % 10) as u8,
    ];
    let (mnc_d3, mnc_d) = if long_mnc || mnc > 99 {
        (
            (mnc % 10) as u8,
            [(mnc / 100 % 10) as u8, (mnc / 10 % 10) as u8],
        )
    } else {
        (0x0F, [(mnc / 10 % 10) as u8, (mnc % 10) as u8])
    };
    [
        (mcc_d[1] << 4) | mcc_d[0],
        (mnc_d3 << 4) | mcc_d[2],
        (mnc_d[1] << 4) | mnc_d[0],
    ]
}

/// Build an IMEISV 5GS mobile identity (TS 24.501 Section 9.11.3.4).
fn build_imeisv_identity(imei_sv: &str) -> Ie5gsMobileIdentity {
    let digits: Vec<u8> = imei_sv
        .chars()
        .filter_map(|c| c.to_digit(10).map(|d| d as u8))
        .collect();
    let mut data = Vec::with_capacity(9);
    let first_digit = digits.first().copied().unwrap_or(0);
    // Even number of digits (16 for IMEISV): odd indicator = 0
    let odd = u8::from(digits.len() % 2 == 1);
    data.push((first_digit << 4) | (odd << 3) | (MobileIdentityType::ImeiSv as u8));
    let mut i = 1;
    while i < digits.len() {
        let low = digits[i];
        let high = digits.get(i + 1).copied().unwrap_or(0x0F);
        data.push((high << 4) | low);
        i += 2;
    }
    Ie5gsMobileIdentity::new(MobileIdentityType::ImeiSv, data)
}

/// Check whether the algorithm with the given identifier (0-7) is contained
/// in the advertised capability octet (bit 7 = algorithm 0).
fn alg_in_capability(cap_octet: u8, alg_id: u8) -> bool {
    if alg_id > 7 {
        return false;
    }
    cap_octet & (0x80 >> alg_id) != 0
}

/// Convert a 48-bit big-endian SQN to an integer.
fn sqn_to_u64(sqn: &[u8; 6]) -> u64 {
    let mut v = 0u64;
    for b in sqn {
        v = (v << 8) | u64::from(*b);
    }
    v
}

/// A stored UE policy section: the UE policy parts installed for one
/// `(PLMN, UPSC)` key (TS 24.501 D.2.1.3 / D.3). Owned by the MM plane
/// (never the SM orchestrator, which owns PDU-session logic).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredUePolicySection {
    /// The UE policy parts of the section (URSP, ANDSP, ...), as delivered.
    pub parts: Vec<UePolicyPart>,
}

impl StoredUePolicySection {
    /// The decoded URSP rules of the section's URSP part, if it carries one.
    pub fn ursp_rules(&self) -> Option<Vec<UrspRule>> {
        self.parts
            .iter()
            .find(|p| p.part_type == UePolicyPartType::Ursp)
            .and_then(|p| p.decode_ursp().ok())
    }
}

/// Result of handling a received "UE policy container": the UE policy delivery
/// service message content to carry uplink (or nothing).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UePolicyReaction {
    /// Encoded MANAGE UE POLICY COMPLETE / COMMAND REJECT content to send in a
    /// UL NAS TRANSPORT with payload container type "UE policy container"
    /// (0b0101).
    Reply(Vec<u8>),
    /// The command was too malformed to even echo a PCF PTI: drop it without
    /// replying (never a panic — remote-DoS caution).
    Ignore,
}

/// First wait before a data-triggered SERVICE REQUEST is retried after a SERVICE
/// REJECT that named no wait (no T3346) and left the UE registered (#313).
/// Doubled per consecutive reject up to [`SERVICE_REJECT_BACKOFF_MAX`].
pub const SERVICE_REJECT_BACKOFF_BASE: std::time::Duration = std::time::Duration::from_secs(5);

/// Ceiling of the Service Reject backoff.
pub const SERVICE_REJECT_BACKOFF_MAX: std::time::Duration = std::time::Duration::from_secs(80);

/// First wait before a session whose user plane the network did not re-establish
/// is asked for again (#601). Doubled per consecutive failure of that session, up
/// to [`UP_REESTABLISH_BACKOFF_MAX`], and reset when it comes back: TS 24.501
/// §5.6.1.4.1 NOTE 1 leaves the retry to the UE.
pub const UP_REESTABLISH_BACKOFF_BASE: std::time::Duration = std::time::Duration::from_secs(1);

/// Ceiling of the user-plane re-establishment backoff (#601).
pub const UP_REESTABLISH_BACKOFF_MAX: std::time::Duration = std::time::Duration::from_secs(60);

/// How long a session that a SERVICE ACCEPT or REGISTRATION ACCEPT reported
/// re-established, on a connection RRC set up, waits for the DRB that confirms
/// it (#643, [`MmOrchestrator::on_rrc_connection_setup`]). The Accept does not
/// imply the radio resources (TS 23.502 §4.2.3.2 step 13 NOTE 9): the gNB
/// forwards the Initial Context Setup's NAS PDU whatever becomes of each
/// session (TS 38.413 §8.3.1.2), and reports a session it fails to the AMF
/// only, in the PDU Session Resource Failed to Setup List. The DRBs follow the
/// NAS PDU within milliseconds; a DRB later than this still brings the session
/// up.
pub const INFERRED_USER_PLANE_DRB_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

/// One PDU session's user-plane re-establishment backoff (#601).
#[derive(Debug, Clone, Copy, Default)]
struct UpBackoff {
    /// Consecutive SERVICE ACCEPTs that reported the session's user plane not
    /// re-established. (A REGISTRATION ACCEPT that does is followed by a SERVICE
    /// REQUEST at once, #337; only that request's failure counts.)
    failures: u32,
    /// No SERVICE REQUEST is started for the session before this instant.
    until: Option<std::time::Instant>,
}

/// First wait before a data SERVICE REQUEST that a release or a lower-layer
/// failure aborted is retried for the uplink still held (#344, TS 24.501
/// §5.6.1.7 l)). Doubled per consecutive abort.
pub const SR_ABORT_RETRY_BASE: std::time::Duration = std::time::Duration::from_secs(1);

/// How many times in a row an aborted data SERVICE REQUEST is retried before
/// the held uplink waits for a new packet (#344). §5.6.1.7 l) bounds its own
/// retry case at "maximum re-attempts 5".
pub const SR_ABORT_RETRY_MAX: u32 = 5;
/// Service request attempt counter value at which T3525 starts (TS 24.501
/// §5.6.1.7 a): "greater than or equal to 5").
pub const SR_ATTEMPT_LIMIT: u32 = 5;

/// 5GMM procedure orchestrator (UE side).
pub struct MmOrchestrator {
    identity: MmUeIdentity,
    state: MmStateMachine,
    timers: NasTimerManager,
    sec: NasSecurityContext,
    /// The partial native 5G NAS security context that a primary authentication
    /// created while `sec` was in use (TS 24.501 §4.4.2.1.1 a), §5.4.1.3.3;
    /// TS 33.501 §3.1, NOTE 8): its KAUSF, KSEAF, KAMF, ABBA and ngKSI, with
    /// NAS COUNTs at zero. It is non-current: `sec` protects every NAS message
    /// until a SECURITY MODE COMMAND that names this ngKSI verifies with it and
    /// takes it into use (§5.4.2.3, TS 33.501 §6.7.2). Until then the KAUSF
    /// and KSEAF in use stay the valid ones (§5.4.1.3.1 NOTE 1, §5.4.2.1),
    /// unless the EAP-success of an AUTHENTICATION RESULT makes this context's
    /// the valid ones first (§5.4.1.2.2.8 c), #665).
    /// A new authentication replaces it (§4.4.2.1.1, limit a)). It is deleted
    /// with the registration context, by a SERVICE REJECT #10 (§5.6.1.5), and
    /// whenever the UE leaves 5GMM-REGISTERED for 5GMM-DEREGISTERED or
    /// 5GMM-NULL (§4.4.2.1.1, limit g)): its own de-registration, completed or
    /// aborted ([`Self::end_deregistration`]), a switch-off, and a
    /// network-initiated de-registration. Kept, a SECURITY MODE COMMAND naming
    /// its ngKSI after the next registration took the stale keys into use.
    ///
    /// With no context in use, authentication writes the new context into
    /// `sec`, the only context there is. Before #637 it always did, so a
    /// re-authentication threw away the context in use before any SECURITY
    /// MODE COMMAND: the AUTHENTICATION RESPONSE, a SECURITY MODE REJECT and
    /// every later uplink went out unprotected, and protected downlinks were
    /// discarded.
    partial_native: Option<NasSecurityContext>,
    /// Whether a secure exchange of NAS messages has been established FOR THE
    /// CURRENT NAS signalling connection (TS 24.501 §4.4.4.2, nextgsim #286).
    ///
    /// Distinct from `sec.is_active()`, which survives CM-IDLE: a UE that
    /// holds a security context and opens a new connection with an initial NAS
    /// message has no secure exchange on that connection until the AMF
    /// re-establishes it (§4.4.2.5): with a downlink message that is integrity
    /// protected AND ciphered under the current context and passes the integrity
    /// check (a)), or with a security mode control procedure (b)). Until then:
    /// - a downlink message is processed only if it is on the §4.4.4.2
    ///   allow-list, whether it came unprotected or integrity protected and not
    ///   ciphered (#633). That is what lets a new AMF incarnation that knows
    ///   nothing of the UE reject it with an unprotected SERVICE REJECT #9
    ///   (§5.6.1.5). Treating the stored context as an established exchange made
    ///   the UE discard that reject and sit out T3517 instead of re-registering.
    /// - uplink messages are integrity protected but not ciphered: §4.4.5
    ///   starts ciphering when the secure exchange is established on the
    ///   connection (#603).
    ///
    /// An RRC suspend does not end the N1 NAS signalling connection
    /// (§5.3.1.4), so the exchange is set aside in
    /// [`Self::suspended_secure_exchange`] and comes back with the resume.
    secure_exchange: bool,
    /// The secure exchange of an N1 NAS signalling connection whose RRC
    /// connection is suspended (RRC_INACTIVE, #603 review M1). TS 24.501
    /// §5.3.1.4: the UE stays in 5GMM-CONNECTED mode with RRC inactive
    /// indication, and §4.4.5 has it "send all NAS messages ciphered until the
    /// N1 NAS signalling connection is released". nextgsim's NAS treats the
    /// suspend as a release (CM-IDLE), so the exchange is kept here and only a
    /// successful RRC resume of that connection restores it
    /// ([`Self::on_rrc_connection_resumed`]). A release, a lower-layer failure,
    /// a failed resume or a new RRC connection (the resume fell back to a setup)
    /// drops it: that is a new connection with no exchange yet.
    suspended_secure_exchange: bool,
    /// The PDU sessions whose user-plane resources are not established (#288,
    /// #601), as a PDU session status bitmap (TS 24.501 §9.11.3.44, bit n = PSI
    /// n). TS 24.501 §5.6.1.1 NOTE 1 has the lower layers tell the UE that per
    /// session, and RRC does when a reconfiguration gives a session its first
    /// DRB or takes its last (nextgsim #605, [`Self::on_user_plane_indication`]):
    /// - a release of a registered UE's connection (RRC release or radio link
    ///   failure) sets every active session, and so does an RRC suspend
    ///   (`NasMessage::RrcConnectionSuspended`, #603), which
    ///   [`Self::on_rrc_connection_suspended`] handles as a release that keeps
    ///   the secure exchange;
    /// - RRC's indication clears a session ("established") or sets an active one
    ///   ("released");
    /// - a SERVICE ACCEPT or REGISTRATION ACCEPT clears the sessions the
    ///   request named in its Uplink data status and the PDU session
    ///   reactivation result does not report failed, unless RRC reported on
    ///   the session on this connection ([`Self::lower_layer_reported`]): the
    ///   fallback for a session whose DRB RRC never released, which the
    ///   network answers as already up. On a connection RRC set up that is
    ///   provisional ([`Self::inferred_up`]): a session no DRB follows sets it
    ///   again;
    /// - a session established on the connection, or released, leaves it;
    /// - a SERVICE REJECT whose cause releases the PDU sessions (#3/#6/#7,
    ///   #9/#10) clears it; any other reject leaves it (#313).
    ///
    /// A session in it holds its uplink, and its uplink starts a SERVICE REQUEST
    /// even in CM-CONNECTED (§5.6.1.1). A single flag, cleared by any SERVICE
    /// ACCEPT, made a UE whose page was answered with 0 sessions, or whose
    /// session the network failed to re-establish, send uplink to a gNB with no
    /// tunnel for it and never ask again (#601, #288).
    up_down: u16,
    /// The PDU sessions whose user plane RRC reported established or released
    /// on this NAS signalling connection (TS 24.501 §5.6.1.1 NOTE 1, nextgsim
    /// #605), as a bitmap; cleared when the connection goes. Once RRC has
    /// reported on a session, its report decides: the SERVICE ACCEPT and
    /// REGISTRATION ACCEPT inference leaves the session alone. Without it, an
    /// Accept that came with no DRB for a session RRC had released marked the
    /// session up, and its uplink went to a DRB that was gone (#605 review).
    lower_layer_reported: u16,
    /// Whether RRC indicates every DRB of the current connection (#643): it set
    /// the connection up from RRC_IDLE, which carries no DRB (TS 38.331
    /// §5.3.3.4), so a session with a user plane on it is one RRC indicated
    /// established (§5.3.5.6.5). False on a resumed connection: its DRBs came
    /// back with the resume and none was indicated (§5.3.13.4). A
    /// re-establishment keeps the connection, and this with it.
    drbs_indicated: bool,
    /// The sessions an Accept took out of [`Self::up_down`] on a connection
    /// whose DRBs RRC indicates ([`Self::drbs_indicated`]) before RRC
    /// indicated a DRB for them (#643). The Accept comes first: the Initial
    /// Context Setup's NAS PDU precedes its DRBs. But the Accept does not
    /// imply them (TS 23.502 §4.2.3.2 step 13 NOTE 9): the gNB can fail a
    /// session's setup and still forward it. RRC's indication confirms the
    /// session; at [`Self::inferred_up_until`] a session still here goes back
    /// down, with the backoff of a failed one. Before, it stayed up with no DRB
    /// until the next connection, its uplink sent nowhere and never asked for.
    inferred_up: u16,
    /// When the sessions in [`Self::inferred_up`] stop waiting for their DRB.
    inferred_up_until: Option<std::time::Instant>,
    /// The user-plane re-establishment backoff of each PSI (#601), indexed by PSI.
    up_backoff: [UpBackoff; 16],
    /// The Uplink data status the last SERVICE REQUEST carried, if any (#601):
    /// the sessions its SERVICE ACCEPT answers for.
    sr_uplink_data_status: Option<u16>,
    /// How far tests have moved the user-plane backoff clock forward (#601).
    #[cfg(test)]
    up_clock_advance: std::time::Duration,
    /// Consecutive SERVICE REJECTs that neither carried a T3346 value nor ended
    /// the UE's registration (#313). Sets [`Self::sr_backoff_until`]; cleared by
    /// SERVICE ACCEPT.
    sr_reject_count: u32,
    /// No data-triggered SERVICE REQUEST before this instant (#313). After a
    /// reject that leaves the UE registered with its user plane still down,
    /// asking again on the very next uplink packet would loop the AMF through
    /// reject after reject; see [`SERVICE_REJECT_BACKOFF_BASE`].
    sr_backoff_until: Option<std::time::Instant>,
    /// Uplink data waiting for a data SERVICE REQUEST that has not yet
    /// succeeded, as an Uplink data status bitmap (TS 24.501 §9.11.3.44; `0`
    /// when no PSI was named). The TUN forwarder holds the packets themselves.
    /// When the bar on the request lifts (T3346 expiry, the end of the backoff)
    /// the request is started from here: §5.6.1.5 #22 starts it "if still
    /// necessary, when timer T3346 expires", and a one-shot sender sends nothing
    /// more that could trigger it (#313 review). Cleared by SERVICE ACCEPT and by
    /// the rejects that release the PDU sessions.
    held_uplink_data_status: Option<u16>,
    /// Service type of the last SERVICE REQUEST sent (§5.6.1.5 #28 depends on it).
    pending_service_type: Option<ServiceType>,
    /// Consecutive data SERVICE REQUESTs a release or lower-layer failure
    /// aborted (#344). Cleared by SERVICE ACCEPT and by a registration that
    /// brought the user plane back.
    sr_abort_retries: u32,
    /// When the next retry of an aborted data SERVICE REQUEST is due (#344).
    sr_abort_retry_at: Option<std::time::Instant>,
    /// Whether the last SERVICE REQUEST was sent from 5GMM-IDLE (#323): T3517
    /// expiry then counts the attempt and releases the connection locally
    /// (TS 24.501 §5.6.1.7 a)).
    sr_from_idle: bool,
    /// The service request attempt counter (TS 24.501 §5.6.1.1, #323): SERVICE
    /// REQUESTs from 5GMM-IDLE the network never answered. At
    /// [`SR_ATTEMPT_LIMIT`] T3525 starts. Reset by a completed or rejected
    /// service request, a completed registration, and 5GMM-DEREGISTERED.
    sr_attempt_counter: u32,
    /// The PDU sessions that are not inactive in the UE, as a PDU session
    /// status bitmap (TS 24.501 §9.11.3.44, bit n = PSI n). Kept from the SM
    /// layer's established / released events (#334) for the PDU session status
    /// IE of a registration update from 5GMM-IDLE (§5.5.1.3.2).
    active_pdu_sessions: u16,
    /// The Uplink data status the last registration update carried (#313 review):
    /// the sessions whose user plane the Registration Accept is to bring back.
    registration_uplink_data_status: Option<u16>,
    /// Whether this UE is configured for high priority access
    /// (`UeConfig::high_priority_access`). §5.6.1.7 c) 4) exempts such a UE from
    /// T3346, and §5.3.5 from the non-allowed-area bar.
    high_priority_access: bool,

    // -- authentication state --
    /// The ABBA of the 5G NAS security context in `sec` (TS 33.501 Annex A.7
    /// input to KAMF derivation), from the AUTHENTICATION REQUEST that created
    /// it or the SECURITY MODE COMMAND that took it into use. A partial native
    /// context keeps its own in its keys (#637).
    abba: Vec<u8>,
    /// Highest accepted SQN (SQN_MS, TS 33.102 Annex C)
    sqn_ms: [u8; 6],
    /// Stored RES* (deleted on T3516 expiry, TS 24.501 Section 5.4.1.3.3)
    res_star: Option<[u8; 16]>,
    /// Consecutive authentication failure counter (Section 5.4.1.3.7)
    auth_failure_count: u32,

    // -- registration state --
    /// Plain encoding of the last Registration Request (for the Security
    /// Mode Complete NAS message container and retransmission)
    last_registration_request: Option<Vec<u8>>,
    /// Whether the last REGISTRATION REQUEST went out without a valid 5G NAS
    /// security context (none, or no USIM). A SECURITY MODE COMPLETE during
    /// that registration carries the whole request whatever RINMR says (TS
    /// 24.501 §5.4.2.3, §4.4.6) (#675).
    registration_sent_without_context: bool,
    /// The ngKSI and the uplink NAS COUNT the last REGISTRATION REQUEST was
    /// protected with: the inputs of a horizontal K'AMF derivation (TS 33.501
    /// §6.9.3, Annex A.13). `None` when it went out unprotected (#675).
    registration_ul_count: Option<(NasKeySetIdentifier, u32)>,
    /// Plain encoding of the last SERVICE REQUEST, for a SECURITY MODE COMPLETE
    /// whose command sets RINMR (TS 24.501 §5.4.2.3) (#675).
    last_service_request: Option<Vec<u8>>,
    pending_reg_type: RegistrationType,
    registration_attempt_counter: u32,
    stored_guti: Option<Ie5gsMobileIdentity>,
    /// The paging identity last handed to the AS
    /// ([`MmOrchestrator::take_paging_identity_update`]). Kept separately from
    /// `stored_guti` so a change can be detected by difference rather than by
    /// every GUTI-mutating path remembering to signal one.
    signalled_paging_identity: Option<[u8; FIVE_G_S_TMSI_OCTETS]>,
    tai_list: Option<Vec<u8>>,
    allowed_nssai: Option<Vec<u8>>,
    /// S-NSSAIs the network has rejected (TS 24.501 §9.11.3.46), excluded from
    /// the Requested NSSAI of subsequent registrations
    rejected_nssai: Vec<RejectedSNssai>,
    /// Pending NSSAI (TS 24.501 §9.11.3.39): S-NSSAIs awaiting network
    /// slice-specific authentication and authorization. Stored as signalled;
    /// NSSAA itself is not implemented, so this is what the UE knows is pending
    /// rather than a procedure state.
    pending_nssai: Option<Vec<u8>>,
    /// Network-assigned UE radio capability ID (RACS, TS 24.501 §9.11.3.68),
    /// only kept when `racs_store_assigned_id` is configured
    racs_id: Option<String>,
    /// Whether an assigned UE radio capability ID is kept at all
    /// (`UeConfig::racs_store_assigned_id`)
    racs_store_assigned_id: bool,
    current_tai: Option<[u8; 6]>,
    /// TAI of the cell the UE is camped on (PLMN + TAC as in the TAI list IE),
    /// reported by RRC on every cell change. Unlike `current_tai` (the first
    /// entry of the TAI list), this is where the UE actually is (#277).
    serving_tai: Option<[u8; 6]>,
    /// The serving TAI when the last registration update was sent (#277 review).
    /// While its retry is scheduled (T3511/T3502), a cell change triggers a new
    /// update only if the TAI differs from this one (TS 24.501 §5.2.3.2.3 d)).
    update_attempt_tai: Option<[u8; 6]>,
    /// Equivalent PLMN list signalled in the last Registration Accept
    /// (TS 24.501 §5.5.1.2.4 / IE 9.11.3.45). Each entry is a 3-octet
    /// BCD-encoded PLMN, in the network-supplied priority order. Replaced
    /// on every Registration Accept (deleted when the IE is absent).
    equivalent_plmns: Vec<[u8; 3]>,
    /// T3502 value signalled by the network (used at attempt exhaustion)
    t3502_value: Option<GprsTimer3>,

    // -- forbidden lists (TS 24.501 Section 5.3.13 / annexed lists) --
    forbidden_plmns: Vec<[u8; 3]>,
    forbidden_tais_roaming: Vec<[u8; 6]>,
    forbidden_tais_service: Vec<[u8; 6]>,
    snpn_temporarily_forbidden: bool,
    snpn_permanently_forbidden: bool,

    /// Set when the network signalled the USIM must be considered invalid
    usim_invalid: bool,
    /// Set when N1 mode was disabled by the network (cause #27)
    n1_mode_disabled: bool,
    /// TS 24.501 §5.3.20.2 e): the counter for "SIM/USIM considered invalid
    /// for GPRS services" events. While it is below its maximum, a reject
    /// without integrity protection does not invalidate the USIM. Kept in the
    /// state file and zeroed on USIM removal.
    usim_invalid_events: u8,
    /// The TAIs a reject without integrity protection put on the "5GS
    /// forbidden tracking areas for roaming" list (§5.3.20.2 "memorize"),
    /// taken off again when T3247 expires.
    unprotected_reject_tais: Vec<[u8; 6]>,

    // -- deregistration state --
    /// The DEREGISTRATION REQUEST of the UE-initiated de-registration in
    /// progress, kept for the T3521 retransmissions. `None` when none is in
    /// progress: a "switch off" one (a switch-off or a USIM removal, #624)
    /// waits for no answer and is over once sent.
    dereg_pdu: Option<Vec<u8>>,
    /// Why the de-registration in progress was started; `None` when none is
    /// in progress. One for disabling 5GS services ends in 5GMM-NULL, not
    /// 5GMM-DEREGISTERED, however it ends: completed (TS 24.501
    /// §5.5.2.2.3 a)) or aborted (§5.5.2.2.6 a) 1), c) 1)) (#606). A TAI change
    /// re-initiates it for the same cause (§5.5.2.2.6 f) 1), #610).
    dereg_cause: Option<DeregistrationCause>,
    /// A de-registration re-initiated once the registration update it waits
    /// for (the type beside it) completes: one a TAI change aborted, after a
    /// registration for mobility (TS 24.501 §5.5.2.2.6 f) 1), #610), or one
    /// started during a mobility or periodic update, after that update
    /// (§5.5.1.3.7 l), #695).
    deregistration_after_update: Option<(DeregistrationCause, RegistrationType)>,
    /// A network-initiated de-registration said "re-registration required"
    /// while the NAS signalling connection was up: the initial registration
    /// waits for that connection's release (TS 24.501 §5.5.2.3.2, issue #265).
    reregistration_on_release: bool,
    /// A SERVICE REJECT #28 asked for a registration for mobility and periodic
    /// update once the N1 NAS signalling connection is released (TS 24.501
    /// §5.6.1.5 #28, #313).
    mobility_registration_on_release: bool,
    /// The lower layers reported a radio link failure ("RRC Connection
    /// failure") and no registration has run since (#372): the next cell change
    /// recovers the NAS signalling connection with a mobility update, whatever
    /// its TA (TS 24.501 §5.5.1.3.2 f)).
    connection_recovery_pending: bool,

    // -- SUCI freshness (TS 24.501 §5.4.3.3 / §5.5.1.2.2) --
    /// The last SUCI sent to the network. Reused while T3519 is running instead
    /// of generating a fresh ECIES concealment on every IDENTITY/REGISTRATION
    /// request (TS 33.501 §6.12.4 frequency limit).
    stored_suci: Option<Vec<u8>>,

    // -- UE policy delivery service (UPDP, TS 24.501 Annex D) --
    /// UE policy sections stored by `(PLMN, UPSC)` (TS 24.501 D.2.1.3 / D.3).
    ue_policy_sections: HashMap<(PlmnId, u16), StoredUePolicySection>,
    /// Last UE-initiated UPDP PTI used (TS 24.501 D.1.2 range 01H-77H). `0` means
    /// none allocated yet, which is why it is not a valid PTI to send.
    updp_pti: u8,

    // -- non-volatile 5GMM parameters (TS 24.501 Annex C.1) --
    /// Where the Annex C.1 parameters are stored across restarts, when the
    /// operator configured a path. `None` disables persistence entirely.
    ///
    /// This is the one field that makes the orchestrator touch the filesystem.
    /// It is here rather than at the caller because the two moments that matter
    /// -- capturing on deregistration, and INVALIDATING when the registration
    /// context is deleted -- are both inside `delete_registration_context`,
    /// which is reached from a dozen reject paths that do not return outputs.
    /// Surfacing it as an `MmOutput` would mean threading a return value
    /// through all of them, and any one missed would leave a stale GUTI on disk
    /// that a restart would then present to the network.
    state_file: Option<std::path::PathBuf>,

    // -- LPP positioning (TS 37.355, over the NAS payload container) --
    /// The UE's LPP endpoint, which answers the LMF's capability and
    /// location-information requests (issue #46).
    lpp: LppEndpoint,
    /// The serving cell's latest measurements, as the RRC layer last reported them.
    ///
    /// Cached rather than fetched, because an LPP request arrives on the NAS task and
    /// the measurements live on the RRC task. The cost is staleness bounded by the
    /// RRC cycle (`RRC_CYCLE_INTERVAL_MS`, 2500 ms) -- a real E-CID report is a
    /// snapshot too, and one that old is still a measurement rather than a guess.
    serving_cell_measurements: ServingCellMeasurements,
    // -- SLPP sidelink positioning (TS 38.355, payload container type 12) --
    /// The UE's SLPP endpoint, which answers the LMF's SL-RTT transactions
    /// (nextgcore #557).
    slpp: SlppEndpoint,
    /// The SL-RTT measurements the SLPP endpoint reports to the LMF, pushed by
    /// the ranging task. Empty until it has measured something, which is what a
    /// UE with no sidelink peers honestly holds.
    sl_rtt_measurements: Vec<SlRttMeasurement>,

    // -- UAS service-level authentication (UUAA-MM, TS 23.256 §5.2.2) --
    /// The UE half of the UUAA exchange over UL/DL NAS TRANSPORT.
    uuaa: UuaaProcedure,
    /// NAS-level UAV context, present only for an aerial UE. This is what the
    /// UUAA result is *applied to*: without it the outcome would live in a
    /// private field and nothing about the aircraft would change.
    uav: Option<UavContext>,
}

impl MmOrchestrator {
    /// Create a new orchestrator for the given UE identity.
    pub fn new(identity: MmUeIdentity) -> Self {
        let high_priority_access = identity.high_priority_access;
        Self {
            high_priority_access,
            identity,
            state: MmStateMachine::new(),
            timers: NasTimerManager::new(),
            sec: NasSecurityContext::new_3gpp(),
            partial_native: None,
            secure_exchange: false,
            suspended_secure_exchange: false,
            up_down: 0,
            lower_layer_reported: 0,
            drbs_indicated: false,
            inferred_up: 0,
            inferred_up_until: None,
            up_backoff: [UpBackoff::default(); 16],
            sr_uplink_data_status: None,
            #[cfg(test)]
            up_clock_advance: std::time::Duration::ZERO,
            sr_reject_count: 0,
            sr_backoff_until: None,
            held_uplink_data_status: None,
            pending_service_type: None,
            sr_abort_retries: 0,
            sr_abort_retry_at: None,
            sr_from_idle: false,
            sr_attempt_counter: 0,
            active_pdu_sessions: 0,
            registration_uplink_data_status: None,
            abba: vec![0x00, 0x00],
            sqn_ms: [0u8; 6],
            res_star: None,
            auth_failure_count: 0,
            last_registration_request: None,
            registration_sent_without_context: false,
            registration_ul_count: None,
            last_service_request: None,
            pending_reg_type: RegistrationType::InitialRegistration,
            registration_attempt_counter: 0,
            stored_guti: None,
            signalled_paging_identity: None,
            tai_list: None,
            allowed_nssai: None,
            rejected_nssai: Vec::new(),
            pending_nssai: None,
            racs_id: None,
            racs_store_assigned_id: false,
            current_tai: None,
            serving_tai: None,
            update_attempt_tai: None,
            equivalent_plmns: Vec::new(),
            t3502_value: None,
            forbidden_plmns: Vec::new(),
            forbidden_tais_roaming: Vec::new(),
            forbidden_tais_service: Vec::new(),
            snpn_temporarily_forbidden: false,
            snpn_permanently_forbidden: false,
            usim_invalid: false,
            usim_invalid_events: 0,
            unprotected_reject_tais: Vec::new(),
            n1_mode_disabled: false,
            dereg_pdu: None,
            dereg_cause: None,
            deregistration_after_update: None,
            reregistration_on_release: false,
            mobility_registration_on_release: false,
            connection_recovery_pending: false,
            stored_suci: None,
            ue_policy_sections: HashMap::new(),
            updp_pti: 0,
            state_file: None,
            lpp: LppEndpoint::new(),
            slpp: SlppEndpoint::new(None),
            sl_rtt_measurements: Vec::new(),
            // Zero until RRC reports a camped cell. A location request answered
            // before then carries no RSRP at all rather than a made-up one -- see
            // `ServingCellMeasurements`.
            serving_cell_measurements: ServingCellMeasurements::default(),
            // No payload and no UAV context until `from_config` sees an aerial
            // UE: a non-UAV UE that answered a UUAA pending indication would be
            // claiming a UAS identity it does not have.
            uuaa: UuaaProcedure::with_initiation(None, cfg!(feature = "uuaa-mm")),
            uav: None,
        }
    }

    // ========================================================================
    // Non-volatile 5GMM parameters (TS 24.501 Annex C.1)
    // ========================================================================

    /// Build an orchestrator for `config`, rehydrating the Annex C.1 parameters
    /// from `config.state_file` when one is configured and readable.
    ///
    /// With no `state_file` this is exactly [`Self::new`]: no file is read, no
    /// file will be written, and the UE registers with a SUCI as before.
    ///
    /// A state file that exists but does not parse is reported and IGNORED
    /// rather than fatal: a UE that cannot start because of a corrupt cache is
    /// worse than one that registers from scratch, which is a spec-valid
    /// procedure the network completes normally. The distinction that matters is
    /// that it is never silently *replaced* -- it stays on disk for inspection
    /// until the next successful registration overwrites it.
    pub fn from_config(identity: MmUeIdentity, config: &UeConfig) -> Self {
        let mut orch = Self::new(identity);
        orch.racs_store_assigned_id = config.racs_store_assigned_id;
        orch.configure_uav(config);
        let Some(ref path) = config.state_file else {
            return orch;
        };
        orch.state_file = Some(path.clone());
        match UeStateSnapshot::load(path) {
            // TS 24.501 Annex C.1: parameters stored in the ME "can only be used
            // if the SUPI from the USIM matches the SUPI stored in the
            // non-volatile memory; else the UE shall delete the 5GMM
            // parameters". Before, a file was restored whatever USIM it came
            // from (#686).
            Ok(Some(snapshot)) if snapshot.supi.as_deref() != Some(orch.identity.supi.as_str()) => {
                warn!(
                    "stored 5GMM state at {} belongs to another USIM, or names none: deleted, \
                     registering with SUCI (TS 24.501 Annex C.1)",
                    path.display()
                );
                if let Err(e) = UeStateSnapshot::remove(path) {
                    warn!("could not delete {}: {e}", path.display());
                }
            }
            Ok(Some(snapshot)) => orch.restore_stored_state(snapshot),
            Ok(None) => info!(
                "no stored 5GMM state at {} yet; registering with SUCI",
                path.display()
            ),
            Err(e) => warn!(
                "stored 5GMM state at {} not usable ({e}); registering with SUCI",
                path.display()
            ),
        }
        orch
    }

    // ========================================================================
    // UAS service-level authentication (UUAA-MM, TS 23.256 §5.2.2)
    // ========================================================================

    /// Build the NAS-level UAV context and the UUAA procedure for an aerial UE.
    ///
    /// Only an aerial UE gets either. The UUAA payload is an opaque blob from
    /// configuration because TS 23.256 puts the credential exchange in the
    /// application layer, between the UE's UAS application and the USS: this
    /// simulator has no such application, so it carries what the operator
    /// configured rather than synthesising something credential-shaped.
    fn configure_uav(&mut self, config: &UeConfig) {
        let Some(uav_config) = config.uav_config.as_ref().filter(|u| u.is_aerial_ue) else {
            return;
        };

        // The UE config models the CAA-level ID only. The serial number,
        // manufacturer and model are ASTM F3411 remote-ID fields with no
        // configuration source in this tree, so they are left empty rather than
        // invented -- an invented serial number is a different aircraft.
        let mut identity = UavIdentity::new(String::new(), String::new(), String::new());
        identity.caa_level_id = uav_config.uav_id.clone();
        self.uav = Some(UavContext::new(identity));

        let payload = uav_config.uuaa_payload();
        if payload.is_none() && uav_config.uuaa_payload_hex.is_some() {
            warn!(
                "UAV config carries a uuaa_payload_hex that is not valid hex; UUAA uplinks will \
                 not be sent"
            );
        }
        self.uuaa = UuaaProcedure::with_initiation(payload, cfg!(feature = "uuaa-mm"));
    }

    /// Handle a Service-level-AA container that arrived in DL NAS TRANSPORT
    /// (payload container type `0b1001`, TS 24.501 §9.11.3.40).
    ///
    /// The network's outcome is applied to [`UavContext::auth_state`] here and
    /// not by the caller, so every path that consumes a container updates the
    /// aircraft's authorization -- a caller that forgot would leave a revoked
    /// UAV reading as authorized.
    pub fn handle_service_level_aa_container(&mut self, container: &[u8]) -> UuaaReaction {
        let reaction = self.uuaa.handle_downlink(container);
        let authorization = self.uuaa.authorization_state();
        if let Some(uav) = self.uav.as_mut() {
            if uav.auth_state != authorization {
                info!(
                    "UAV authorization state: {:?} -> {:?} (UUAA-MM)",
                    uav.auth_state, authorization
                );
                uav.auth_state = authorization;
            }
        } else {
            // A container addressed to a UE that is not configured as an aerial
            // UE. Recorded rather than acted on: there is no UAV to authorize.
            warn!(
                "UUAA-MM: Service-level-AA container received but this UE is not configured as an \
                 aerial UE; state recorded only"
            );
        }
        reaction
    }

    /// Handle an LPP payload container that arrived in DL NAS TRANSPORT (payload
    /// container type `0b0011`, TS 24.501 §5.4.5.3) and return the UL NAS TRANSPORT
    /// that answers it.
    ///
    /// Before issue #46 this container had no consumer at all: `main.rs` matched only
    /// the UE-policy and Service-level-AA types and let everything else fall through
    /// to the SM orchestrator, which owns N1 SM information and returns nothing for
    /// anything else -- so the LMF's transaction timed out with no reply and no error.
    pub fn handle_lpp_container(&mut self, container: &[u8]) -> LppUplink {
        self.lpp
            .handle_nas_container(container, &self.serving_cell_measurements)
    }

    /// Handle an SLPP payload container that arrived in DL NAS TRANSPORT (payload
    /// container type `1100`, TS 24.501 §5.4.5.3.3 c1) and return the UL NAS
    /// TRANSPORT that answers it (nextgcore #557). `additional_info` is the DL
    /// message's Additional information, echoed as the reply's routing information.
    pub fn handle_slpp_container(
        &mut self,
        container: &[u8],
        additional_info: Option<&[u8]>,
    ) -> SlppUplink {
        self.slpp
            .handle_nas_container(container, additional_info, &self.sl_rtt_measurements)
    }

    /// Set this UE's SLPP application layer ID (see `nas::slpp`).
    pub fn set_slpp_application_layer_id(&mut self, id: Option<Vec<u8>>) {
        self.slpp.set_application_layer_id(id);
    }

    /// Record the SL-RTT measurements, as reported by the ranging task.
    ///
    /// Held rather than fetched for the same reason the serving-cell measurements
    /// are: the SLPP endpoint is synchronous, and a location request has to be
    /// answered from what has already arrived.
    pub fn set_sl_rtt_measurements(&mut self, measurements: Vec<SlRttMeasurement>) {
        self.sl_rtt_measurements = measurements;
    }

    /// The SL-RTT measurements this UE would report to the LMF.
    pub fn sl_rtt_measurements(&self) -> &[SlRttMeasurement] {
        &self.sl_rtt_measurements
    }

    /// How many SLPP messages this UE has sent.
    pub fn slpp_messages_sent(&self) -> u32 {
        self.slpp.messages_sent()
    }

    /// Record the serving cell's measurements, as reported by the RRC layer.
    ///
    /// This is what an E-CID report is *made of*, so without it a location request
    /// could only be answered with invented values.
    pub fn set_serving_cell_measurements(&mut self, measurements: ServingCellMeasurements) {
        self.serving_cell_measurements = measurements;
    }

    /// The serving cell's measurements as the LPP endpoint would report them.
    pub fn serving_cell_measurements(&self) -> ServingCellMeasurements {
        self.serving_cell_measurements
    }

    /// How many LPP replies this UE has sent, for tests and status reporting.
    pub fn lpp_replies_sent(&self) -> u32 {
        self.lpp.replies_sent()
    }

    /// The UUAA exchange's state, for tests and status reporting.
    pub fn uuaa_state(&self) -> UuaaState {
        self.uuaa.state()
    }

    /// The UAV's authorization state, when this UE is an aerial UE.
    pub fn uav_authorization_state(&self) -> Option<UavAuthorizationState> {
        self.uav.as_ref().map(|uav| uav.auth_state)
    }

    /// Install a stored snapshot's 5GMM parameters (TS 24.501 Annex C.1).
    ///
    /// The security context is restored only if it restores CLEANLY. A GUTI
    /// without a usable security context is still installed, and is still worth
    /// having: §5.5.1.2.2 wants the GUTI presented whenever the UE has a valid
    /// one, and the network then runs a fresh authentication -- which is the
    /// pre-existing behaviour, not a regression.
    pub fn restore_stored_state(&mut self, snapshot: UeStateSnapshot) {
        self.usim_invalid_events = snapshot.usim_invalid_events.min(USIM_INVALID_EVENTS_MAX);
        if let Some(guti) = snapshot.guti_ie() {
            info!(
                "restored 5G-GUTI from non-volatile state: registration will be GUTI-first \
                 (TS 24.501 §5.5.1.2.2)"
            );
            self.stored_guti = Some(guti);
        }
        if let Some(tai_list) = snapshot.tai_list.clone() {
            self.current_tai = parse_first_tai(&tai_list);
            self.tai_list = Some(tai_list);
        }
        if let Some(tai) = snapshot.last_visited_tai {
            // The last visited registered TAI outranks whatever the TAI list's
            // first entry happened to be: Annex C.1 stores it separately
            // precisely because it is where the UE actually was.
            self.current_tai = Some(tai);
        }
        self.state
            .switch_update_status(UpdateStatus::from(snapshot.update_status));
        if let Some(ref security) = snapshot.security {
            match security.restore() {
                Ok(sec) => {
                    info!(
                        "restored native 5G NAS security context (ngKSI {}) with NAS COUNT \
                         continuity (TS 24.501 §4.4.2.1.3)",
                        sec.ng_ksi()
                    );
                    self.sec = sec;
                }
                Err(e) => warn!(
                    "stored 5G NAS security context not usable ({e}); a fresh primary \
                     authentication will run"
                ),
            }
        }
    }

    /// Capture the current Annex C.1 parameters.
    pub fn state_snapshot(&self) -> UeStateSnapshot {
        UeStateSnapshot {
            guti: self.stored_guti.as_ref().map(|g| g.data.clone()),
            tai_list: self.tai_list.clone(),
            last_visited_tai: self.current_tai,
            update_status: self.state.update_status().into(),
            security: SecurityContextSnapshot::capture(&self.sec),
            supi: Some(self.identity.supi.clone()),
            usim_invalid_events: self.usim_invalid_events,
        }
    }

    /// Persist the Annex C.1 parameters, if a state file is configured.
    ///
    /// Call on graceful shutdown and after deregistration. A snapshot with
    /// neither a GUTI nor a security context is not written: the next start
    /// would take the SUCI branch either way.
    pub fn persist_state(&self) {
        let Some(ref path) = self.state_file else {
            return;
        };
        let snapshot = self.state_snapshot();
        if snapshot.is_empty() {
            return;
        }
        match snapshot.store(path) {
            Ok(()) => info!("5GMM state persisted to {}", path.display()),
            Err(e) => warn!("could not persist 5GMM state to {}: {e}", path.display()),
        }
    }

    /// TS 24.501 §5.4.3.3 b): while T3519 is running the UE must reuse the SUCI
    /// it last sent instead of generating a fresh concealment. Returns the
    /// stored SUCI to reuse, or `None` when the caller must generate (and then
    /// store, via [`Self::store_suci_and_arm_t3519`]) a fresh one.
    pub fn stored_suci_while_t3519_running(&self) -> Option<Vec<u8>> {
        if self.timers.is_running(TIMER_T3519) == Some(true) {
            self.stored_suci.clone()
        } else {
            None
        }
    }

    /// Store a freshly generated SUCI and arm T3519 so subsequent
    /// IDENTITY/REGISTRATION requests reuse it until the timer expires
    /// (TS 24.501 §5.4.3.3 / §5.5.1.2.2, TS 33.501 §6.12.4).
    pub fn store_suci_and_arm_t3519(&mut self, suci: Vec<u8>) {
        self.stored_suci = Some(suci);
        self.timers.start(TIMER_T3519, true);
    }

    // ========================================================================
    // Accessors
    // ========================================================================

    /// Immutable access to the MM state machine
    pub fn state(&self) -> &MmStateMachine {
        &self.state
    }

    /// Mutable access to the MM state machine (CM transitions are driven
    /// by the RRC layer)
    pub fn state_mut(&mut self) -> &mut MmStateMachine {
        &mut self.state
    }

    /// Immutable access to the NAS timers
    pub fn timers(&self) -> &NasTimerManager {
        &self.timers
    }

    /// Immutable access to the NAS security context
    pub fn security_context(&self) -> &NasSecurityContext {
        &self.sec
    }

    /// The 5G-GUTI assigned by the network, if any
    pub fn stored_guti(&self) -> Option<&Ie5gsMobileIdentity> {
        self.stored_guti.as_ref()
    }

    /// The S-NSSAIs the network has rejected, with their cause
    /// (TS 24.501 §9.11.3.46). Excluded from the Requested NSSAI of subsequent
    /// registrations.
    pub fn rejected_nssai(&self) -> &[RejectedSNssai] {
        &self.rejected_nssai
    }

    /// The Pending NSSAI IE value last signalled by the network
    /// (TS 24.501 §9.11.3.39), if any.
    pub fn pending_nssai(&self) -> Option<&[u8]> {
        self.pending_nssai.as_deref()
    }

    /// The network-assigned UE radio capability ID (RACS), when one was
    /// assigned and `racs_store_assigned_id` is configured.
    pub fn racs_id(&self) -> Option<&str> {
        self.racs_id.as_deref()
    }

    /// Stores the Rejected NSSAI IE value the network signalled
    /// (TS 24.501 §9.11.3.46).
    ///
    /// The signalled set REPLACES the stored one for the causes it mentions and
    /// is merged with entries of other causes, rather than replacing everything:
    /// the registration-area and PLMN sets have different lifetimes (§4.6.2.2),
    /// so a Registration Accept that rejects one slice for the current
    /// registration area must not resurrect a slice the PLMN rejected earlier.
    fn store_rejected_nssai(&mut self, value: &[u8]) {
        let signalled = parse_rejected_nssai(value);
        if signalled.is_empty() {
            return;
        }
        for entry in signalled {
            if !self.rejected_nssai.contains(&entry) {
                // A slice can only be rejected for one reason at a time: drop a
                // previous entry for the same S-NSSAI so the newest cause (and
                // therefore the newest lifetime) is the one that applies.
                self.rejected_nssai
                    .retain(|stored| !(stored.sst == entry.sst && stored.sd == entry.sd));
                self.rejected_nssai.push(entry);
            }
        }
        info!(
            "rejected NSSAI now holds {} S-NSSAI(s); they are excluded from the next requested NSSAI",
            self.rejected_nssai.len()
        );
    }

    /// Drops from the rejected set every S-NSSAI the network has just allowed
    /// (TS 24.501 §4.6.2.2 a) 3): a slice in the new allowed NSSAI is no longer
    /// rejected, and leaving it in would suppress it from every later Requested
    /// NSSAI even though the network is offering it.
    ///
    /// Mapped S-NSSAIs are not modelled here, so the qualification about
    /// entries associated with mapped S-NSSAIs does not apply.
    fn drop_rejected_now_allowed(&mut self, allowed_nssai: &[u8]) {
        let allowed = parse_nssai_entries(allowed_nssai);
        if allowed.is_empty() {
            return;
        }
        let before = self.rejected_nssai.len();
        self.rejected_nssai.retain(|rejected| {
            !allowed
                .iter()
                .any(|entry| entry.sst == rejected.sst && entry.sd == rejected.sd)
        });
        if self.rejected_nssai.len() != before {
            info!(
                "dropped {} rejected S-NSSAI(s) that the new allowed NSSAI includes",
                before - self.rejected_nssai.len()
            );
        }
    }

    /// Drops the registration-area-scoped rejections when the registration area
    /// changes (TS 24.501 §4.6.2.2: those entries are associated with the
    /// tracking areas where the S-NSSAI is unavailable).
    ///
    /// PLMN-scoped and NSSAA rejections survive, because the PLMN and the
    /// authorization outcome have not changed.
    fn drop_registration_area_rejections(&mut self) {
        let before = self.rejected_nssai.len();
        self.rejected_nssai
            .retain(|entry| entry.cause != RejectedSNssaiCause::NotAvailableInRegistrationArea);
        if self.rejected_nssai.len() != before {
            info!(
                "registration area changed: {} registration-area-scoped rejection(s) dropped",
                before - self.rejected_nssai.len()
            );
        }
    }

    /// TS 24.501 §5.5.1.2.5 and §5.5.1.3.5 #62, sub-case 2): every S-NSSAI of
    /// the allowed NSSAI and the configured NSSAI is in the rejected NSSAI, and
    /// at least one is rejected as "S-NSSAI not available in the current
    /// registration area". False when the UE has no S-NSSAI at all.
    fn every_s_nssai_rejected_one_for_the_area(&self) -> bool {
        let mut own = Vec::new();
        for nssai in [&self.allowed_nssai, &self.identity.requested_nssai]
            .into_iter()
            .flatten()
        {
            own.extend(parse_nssai_entries(nssai));
        }
        let rejected_as = |entry: &NssaiEntry| {
            self.rejected_nssai
                .iter()
                .find(|r| r.sst == entry.sst && r.sd == entry.sd)
                .map(|r| r.cause)
        };
        !own.is_empty()
            && own.iter().all(|e| rejected_as(e).is_some())
            && own.iter().any(|e| {
                rejected_as(e) == Some(RejectedSNssaiCause::NotAvailableInRegistrationArea)
            })
    }

    /// The Requested NSSAI to send in the next REGISTRATION REQUEST: the
    /// configured requested NSSAI minus every S-NSSAI in the rejected NSSAI
    /// (TS 24.501 §4.6.2.2).
    ///
    /// Returns `None` when every configured S-NSSAI has been rejected — the IE
    /// is then omitted rather than sent empty, since an empty Requested NSSAI
    /// would ask the network for a slice set it just refused.
    fn requested_nssai_for_registration(&self) -> Option<Vec<u8>> {
        let configured = self.identity.requested_nssai.as_ref()?;
        if self.rejected_nssai.is_empty() {
            return Some(configured.clone());
        }
        let kept: Vec<u8> = parse_nssai_entries(configured)
            .into_iter()
            .filter(|entry| {
                !self
                    .rejected_nssai
                    .iter()
                    .any(|rejected| rejected.sst == entry.sst && rejected.sd == entry.sd)
            })
            .flat_map(|entry| entry.raw)
            .collect();
        if kept.is_empty() {
            warn!(
                "every configured S-NSSAI is in the rejected NSSAI: omitting the requested NSSAI"
            );
            return None;
        }
        Some(kept)
    }

    /// Applies a Generic UE Configuration Update (TS 24.501 §5.4.4.2): stores
    /// the parameters the network updated and restarts T3512 when a new value
    /// came with it.
    ///
    /// Before this the decoded parameters were logged and dropped, so a
    /// network-initiated 5G-GUTI reallocation, registration-area change or
    /// allowed-NSSAI update had no effect and the next REGISTRATION REQUEST
    /// still carried the old identity.
    ///
    /// The Annex C.1 snapshot is rewritten when the 5G-GUTI or the registration
    /// area changed, because those are exactly the parameters it exists to keep
    /// (a no-op unless a `state_file` is configured).
    pub fn apply_config_update(&mut self, result: &ConfigUpdateResult) {
        let mut persist = false;

        if let Some(ref guti) = result.new_guti {
            info!(
                "Configuration Update assigned a new 5G-GUTI ({} bytes)",
                guti.data.len()
            );
            self.stored_guti = Some(guti.clone());
            persist = true;
        }

        if let Some(ref tai_list) = result.new_tai_list {
            let area_changed = self.tai_list.as_ref() != Some(tai_list);
            self.current_tai = parse_first_tai(tai_list);
            self.tai_list = Some(tai_list.clone());
            if area_changed {
                self.drop_registration_area_rejections();
            }
            persist = true;
        }

        if let Some(ref nssai) = result.new_allowed_nssai {
            self.allowed_nssai = Some(nssai.clone());
            self.drop_rejected_now_allowed(nssai);
        }

        if let Some(ref nssai) = result.new_rejected_nssai {
            self.store_rejected_nssai(nssai);
        }

        if let Some(secs) = result.new_t3512_secs {
            if secs > 0 {
                self.timers.start_with_interval(TIMER_T3512, secs, true);
                info!("T3512 (periodic registration) restarted by Configuration Update: {secs}s");
            } else {
                self.timers.stop(TIMER_T3512, true);
                info!("T3512 deactivated by Configuration Update");
            }
        }

        // RACS (TS 24.501 §5.4.4.2): the deletion indication is applied before
        // an assignment in the same command, so a command that deletes the old
        // IDs and assigns a new one ends with the new one.
        if let Some(deletion) = result.racs_deletion {
            if deletion.deletes_network_assigned() {
                if self.racs_id.take().is_some() {
                    info!(
                        "Configuration Update deleted the network-assigned UE radio capability ID"
                    );
                }
            } else {
                debug!("UE radio capability ID deletion indication: {deletion:?}");
            }
        }
        if let Some(ref racs_id) = result.new_racs_id {
            if self.racs_store_assigned_id {
                info!("Configuration Update assigned UE radio capability ID {racs_id}");
                self.racs_id = Some(racs_id.clone());
            } else {
                debug!(
                    "UE radio capability ID {racs_id} assigned but not kept \
                     (racs_store_assigned_id is off)"
                );
            }
        }

        if persist {
            self.persist_state();
        }
    }

    /// The 5G-S-TMSI the access stratum must match PCCH paging records against,
    /// derived from the stored 5G-GUTI (TS 24.501 §9.11.3.4, TS 23.003
    /// §2.10.1): AMF Set ID (10 bits) + AMF Pointer (6 bits) in two octets,
    /// then the 32-bit 5G-TMSI.
    ///
    /// `None` when the UE holds no 5G-GUTI, in which case it has no paging
    /// identity at all and no paging record can be for it.
    pub fn paging_identity(&self) -> Option<[u8; FIVE_G_S_TMSI_OCTETS]> {
        let guti = self.stored_guti.as_ref()?;
        // GUTI layout: type(1) + PLMN(3) + AMF region(1) + AMF set/ptr(2) + TMSI(4)
        guti.data.get(5..11)?.try_into().ok()
    }

    /// Reports the paging identity to hand to the access stratum when it has
    /// CHANGED since the last call, otherwise `None`.
    ///
    /// The outer `Option` is "did it change"; the inner one is the identity,
    /// where `None` means *delete* — a UE whose GUTI was removed by
    /// deregistration must stop answering paging, and leaving the old identity
    /// installed in the AS would have it start a service request for an
    /// identity it no longer owns.
    ///
    /// Detection is by difference against what was last signalled rather than
    /// by each GUTI-mutating path emitting an output, so Registration Accept, a
    /// restored non-volatile snapshot, network deregistration and a local
    /// context delete are all covered without a per-site hook to forget.
    pub fn take_paging_identity_update(&mut self) -> Option<Option<[u8; FIVE_G_S_TMSI_OCTETS]>> {
        let current = self.paging_identity();
        if current == self.signalled_paging_identity {
            return None;
        }
        self.signalled_paging_identity = current;
        Some(current)
    }

    /// The SUPI this orchestrator registers (used by MINT to report a
    /// secondary subscription's identity, TS 23.761).
    pub fn supi(&self) -> &str {
        &self.identity.supi
    }

    /// Registration area (TAI list) assigned by the network, if any
    pub fn tai_list(&self) -> Option<&[u8]> {
        self.tai_list.as_deref()
    }

    /// Record the TAI of the cell the UE is now camped on (#277).
    ///
    /// A TAI outside the TAI list before a normal de-registration completes
    /// aborts it (TS 24.501 §5.5.2.2.6 f), #610): one for a USIM removal ends
    /// in a local de-registration; any other is re-initiated after the
    /// registration for mobility this cell change starts.
    pub fn set_serving_tai(&mut self, tai: [u8; 6]) {
        self.serving_tai = Some(tai);
        if self.deregistration_in_progress() && !self.serving_tai_in_tai_list() {
            self.abort_deregistration_on_tai_change();
        }
    }

    /// TS 24.501 §5.5.2.2.6 f) 1): the current TAI is not in the TAI list
    /// before the de-registration completes. T3521 stops and the UE is back in
    /// 5GMM-REGISTERED. The cell change then starts a registration for mobility
    /// ([`Self::registration_update_on_cell_change`]), and the de-registration
    /// is re-initiated once that registration completes.
    ///
    /// Item 2 (USIM removal, switch-off: abort and de-register locally) cannot
    /// arise: both send "switch off" and are over as soon as the request is
    /// sent ([`Self::start_deregistration_for`], #624), so none is in progress.
    /// (It covers the up to 5 s a UE may spend trying to send a switch-off
    /// request, §5.5.2.2.1; here the request goes to the lower layers at once.)
    ///
    /// Before #610 the update started and the de-registration was dropped.
    fn abort_deregistration_on_tai_change(&mut self) {
        let Some(cause) = self.dereg_cause else {
            return;
        };
        self.timers.stop(TIMER_T3521, true);
        self.dereg_pdu = None;
        self.dereg_cause = None;
        self.deregistration_after_update =
            Some((cause, RegistrationType::MobilityRegistrationUpdating));
        self.state
            .switch_mm_state(MmSubState::RegisteredNormalService);
        info!(
            "TAI not in the TAI list before the Deregistration Accept: de-registration \
             ({cause}) aborted, re-initiated after a registration for mobility \
             (TS 24.501 §5.5.2.2.6 f) 1))"
        );
    }

    /// Whether a cell change (RRC's `ActiveCellChanged`, the serving TAI already
    /// recorded) starts a registration for mobility and periodic registration
    /// update (TS 24.501 §5.5.1.3.2 a), §5.2.3.2.3).
    ///
    /// - Not registered: no (the initial registration has its own trigger).
    /// - 5GMM-REGISTERED.ATTEMPTING-REGISTRATION-UPDATE with T3346 running: no.
    ///   §5.2.3.2.3 d) starts the update on a TAI change only "if timer T3346 is
    ///   not running", and its expiry retries the update.
    /// - A failed update's retry scheduled (T3511 or T3502): only if the serving
    ///   TAI differs from the one the failed update was sent in. A re-camp in
    ///   the same TA must not bypass the retry timer (#275); a move to another TA
    ///   must not wait it out (§5.2.3.2.3 d), up to 12 minutes of T3502).
    /// - Otherwise, only when an update is due (#372):
    ///   - §5.5.1.3.2 a): the serving TAI is not in the TAI list (or either is
    ///     unknown, so nothing shows the UE is inside its registration area);
    ///   - §5.5.1.3.2 f): the lower layers reported an RRC connection failure
    ///     since the last registration (`on_radio_link_failure`), so the
    ///     connection is recovered with an update in any TA;
    ///   - the update status is 5U2 NOT UPDATED: the last update did not
    ///     complete. (5GMM-REGISTERED.ATTEMPTING-REGISTRATION-UPDATE is always
    ///     entered with 5U2, §5.5.1.3.7, so it needs no term of its own.)
    ///
    ///   A change to a cell in the TAI list starts nothing. Before #372 every
    ///   cell change ran an update.
    pub fn registration_update_on_cell_change(&self) -> bool {
        if !self.state.is_registered() {
            return false;
        }
        // Only one UE-initiated 5GMM specific procedure runs at a time
        // (TS 24.501 §5.1.2 b)): a de-registration in progress starts no
        // update. A TAI outside the list has already aborted it
        // (`set_serving_tai`, §5.5.2.2.6 f), #610).
        if self.deregistration_in_progress() {
            return false;
        }
        if self.state.mm_substate() == MmSubState::RegisteredAttemptingRegistrationUpdate
            && self.timers.t3346.is_running()
        {
            return false;
        }
        if self.timers.t3511.is_running() || self.timers.t3502.is_running() {
            return match (self.serving_tai, self.update_attempt_tai) {
                (Some(now), Some(then)) => now != then,
                // The TA of the failed attempt is unknown, or the serving one is:
                // nothing shows the TAI changed.
                _ => false,
            };
        }
        !self.serving_tai_in_tai_list()
            || self.connection_recovery_pending
            || self.state.update_status() == UpdateStatus::NotUpdated
    }

    /// Whether a cell change (RRC's `ActiveCellChanged`, the serving TAI already
    /// recorded) starts an initial registration. main.rs asks when
    /// [`Self::registration_update_on_cell_change`] says no; it is the only
    /// initial-registration trigger on camping (#30).
    ///
    /// - RM-DEREGISTERED, with no registration in flight: 5GMM-REGISTERED-INITIATED
    ///   still reports RM-DEREGISTERED, and a re-entrant cell change mid-attach
    ///   must not start another.
    /// - No retry scheduled: re-camping after the local release on T3510 expiry
    ///   must not bypass T3511 or T3502 (TS 24.501 §5.5.1.2.7, #275).
    /// - Not in 5GMM-NULL: "5GS services are disabled in the UE. No 5GS mobility
    ///   management function shall be performed in this state"
    ///   (§5.1.3.2.1.2.1). A switch-off (#624) and disabling 5GS services (#606)
    ///   leave the UE there.
    /// - Not without a valid USIM (5GMM-DEREGISTERED.NO-SUPI, §5.1.3.2.1.3.6),
    ///   where only an initial registration for emergency services may be
    ///   started (§5.2.2.3.5), not one for a cell change. A USIM removal leaves
    ///   the UE there (#610 review).
    ///
    /// Before #620 the first two were main.rs's own conditions, and
    /// [`Self::start_registration`] refused a UE without a valid USIM but not
    /// one in 5GMM-NULL: a switched-off UE, or one that had disabled 5GS
    /// services, sent a REGISTRATION REQUEST on its next cell change.
    pub fn initial_registration_on_cell_change(&self) -> bool {
        self.state.is_deregistered()
            && self.state.mm_substate() != MmSubState::RegisteredInitiated
            && self.state.mm_substate() != MmSubState::Null
            && !self.usim_invalid
            && !self.timers.t3511.is_running()
            && !self.timers.t3502.is_running()
    }

    /// Enable 5GS services again (#686). In 5GMM-NULL "5GS services are
    /// disabled in the UE" (TS 24.501 §5.1.3.2.1.2.1), after a switch-off or a
    /// de-registration that disabled them, and before #686 nothing left it: the
    /// UE stayed there until restarted. Enabling enters 5GMM-DEREGISTERED in
    /// the substate §5.1.3.2.1.3 chooses: NO-SUPI without a valid USIM,
    /// LIMITED-SERVICE on a cell in a forbidden tracking area,
    /// NORMAL-SERVICE on any other cell, PLMN-SEARCH with no cell yet. From
    /// there the UE registers as on a cell change
    /// ([`Self::initial_registration_on_cell_change`]); a T3346 still running
    /// holds it back as before (§5.3.9).
    ///
    /// Returns whether 5GS services were disabled; in any other state this
    /// does nothing.
    pub fn enable_5gs_services(&mut self) -> bool {
        if self.state.mm_substate() != MmSubState::Null {
            info!(
                "5GS services already enabled ({}): nothing to do",
                self.state.mm_substate()
            );
            return false;
        }
        let next = if self.usim_invalid {
            MmSubState::DeregisteredNoSupi
        } else if self.serving_tai.is_none() {
            MmSubState::DeregisteredPlmnSearch
        } else if self.serving_tai_forbidden() {
            MmSubState::DeregisteredLimitedService
        } else {
            MmSubState::DeregisteredNormalService
        };
        info!("5GS services enabled: 5GMM-NULL -> {next} (TS 24.501 §5.1.3.2.1.3)");
        self.state.switch_mm_state(next);
        true
    }

    /// The lower layers reported a radio link failure (#372). The NAS
    /// signalling connection is gone, and §5.5.1.3.2 f) recovers it with a
    /// mobility registration update once the UE camps again, in the same TA or
    /// another.
    pub fn on_radio_link_failure(&mut self) -> Vec<MmOutput> {
        // First, so a de-registration in progress, which counts as
        // RM-REGISTERED, arms no recovery update (§5.5.2.2.6 a), #606).
        self.abort_deregistration("Radio link failure");
        if self.state.is_registered() {
            self.connection_recovery_pending = true;
        }
        self.on_nas_signalling_connection_released()
    }

    /// Whether the serving cell's TAI is in the stored TAI list. False when
    /// either is unknown: nothing then shows the UE is inside its registration
    /// area (#277).
    fn serving_tai_in_tai_list(&self) -> bool {
        match (&self.serving_tai, &self.tai_list) {
            (Some(tai), Some(list)) => tai_list_contains(list, tai),
            _ => false,
        }
    }

    /// Equivalent PLMN list (TS 24.501 §5.5.1.2.4) signalled in the last
    /// Registration Accept, as 3-octet BCD PLMNs in priority order. Empty when
    /// the network never signalled one (or deleted it).
    pub fn equivalent_plmns(&self) -> &[[u8; 3]] {
        &self.equivalent_plmns
    }

    /// Allowed NSSAI assigned by the network, if any
    pub fn allowed_nssai(&self) -> Option<&[u8]> {
        self.allowed_nssai.as_deref()
    }

    /// Whether the USIM is considered invalid (after cause #3/#6/#7 or
    /// Authentication Reject)
    pub fn is_usim_invalid(&self) -> bool {
        self.usim_invalid
    }

    /// Stored RES* (kept until T3516 expiry)
    pub fn res_star(&self) -> Option<&[u8; 16]> {
        self.res_star.as_ref()
    }

    /// Forbidden PLMN list
    pub fn forbidden_plmns(&self) -> &[[u8; 3]] {
        &self.forbidden_plmns
    }

    /// "5GS forbidden tracking areas for roaming" list
    pub fn forbidden_tais_roaming(&self) -> &[[u8; 6]] {
        &self.forbidden_tais_roaming
    }

    /// "5GS forbidden tracking areas for regional provision of service" list
    pub fn forbidden_tais_service(&self) -> &[[u8; 6]] {
        &self.forbidden_tais_service
    }

    /// Whether the serving cell's TAI is in either forbidden-TA list, so the UE
    /// may not register or ask for service there (TS 24.501 §5.3.13). False when
    /// the serving TAI is unknown.
    pub fn serving_tai_forbidden(&self) -> bool {
        self.serving_tai.is_some_and(|tai| {
            self.forbidden_tais_roaming.contains(&tai) || self.forbidden_tais_service.contains(&tai)
        })
    }

    /// The TAI a reject's "current TAI" means: the serving cell's, as RRC last
    /// reported it, else the first TAI of the stored list.
    fn current_tai_for_reject(&self) -> Option<[u8; 6]> {
        self.serving_tai.or(self.current_tai)
    }

    /// Add `tai` to a forbidden-TA list unless already there. True if it was added.
    fn add_forbidden_tai(list: &mut Vec<[u8; 6]>, tai: [u8; 6]) -> bool {
        if list.contains(&tai) {
            return false;
        }
        list.push(tai);
        true
    }

    /// The current forbidden-TA lists, for RRC cell selection.
    fn forbidden_tais_output(&self) -> MmOutput {
        MmOutput::ForbiddenTaisChanged {
            roaming: self.forbidden_tais_roaming.clone(),
            service: self.forbidden_tais_service.clone(),
        }
    }

    /// Remove `tai` from the stored TAI list if present (TS 24.501 §5.6.1.5 #13,
    /// #15). The list is rebuilt as "list of TAIs belonging to different PLMNs"
    /// partial lists (§9.11.3.9 type 10); a list left empty is deleted.
    fn remove_tai_from_tai_list(&mut self, tai: &[u8; 6]) {
        let Some(list) = self.tai_list.as_ref() else {
            return;
        };
        if !tai_list_contains(list, tai) {
            return;
        }
        let kept: Vec<[u8; 6]> = tai_list_entries(list)
            .into_iter()
            .filter(|t| t != tai)
            .collect();
        self.tai_list = encode_tai_list(&kept);
        info!(
            "TAI {tai:02x?} removed from the stored TAI list ({} left)",
            kept.len()
        );
    }

    /// Registration attempt counter (TS 24.501 Section 5.5.1.2.7)
    pub fn registration_attempt_counter(&self) -> u32 {
        self.registration_attempt_counter
    }

    // ========================================================================
    // Timer driving
    // ========================================================================

    /// Drive all NAS timers; call roughly once a second.
    pub fn tick(&mut self) -> Vec<MmOutput> {
        // §5.6.1.1: 5GMM-DEREGISTERED resets the service request attempt
        // counter; Table 10.2.1: T3525 stops on leaving NORMAL-SERVICE and
        // NON-ALLOWED-SERVICE (#323). SERVICE-REQUEST-INITIATED is not leaving:
        // only exempt requests go out under T3525.
        let substate = self.state.mm_substate();
        if self.state.is_deregistered() {
            self.reset_service_request_attempts();
            if self.timers.t3525.is_running() {
                self.stop_t3525(&format!("entered {substate:?}"));
            }
        } else if self.timers.t3525.is_running()
            && !matches!(
                substate,
                MmSubState::RegisteredNormalService
                    | MmSubState::RegisteredNonAllowedService
                    | MmSubState::ServiceRequestInitiated
            )
        {
            self.stop_t3525(&format!("entered {substate:?}"));
        }
        let events = self.timers.perform_tick();
        let mut outs = Vec::new();
        for ev in events {
            outs.extend(self.handle_timer_expiry(ev));
        }
        // The end of the local Service Reject backoff (#313) is noticed here,
        // once: the deadline is cleared (the reject count, which sets the next
        // backoff, is not) and held uplink asks again.
        if self
            .sr_backoff_until
            .is_some_and(|until| std::time::Instant::now() >= until)
        {
            self.sr_backoff_until = None;
            outs.extend(self.retry_held_uplink_service_request("Service Reject backoff over"));
        }
        // The retry of a data Service Request a release aborted (#344)
        if self
            .sr_abort_retry_at
            .is_some_and(|at| std::time::Instant::now() >= at)
        {
            self.sr_abort_retry_at = None;
            outs.extend(
                self.retry_held_uplink_service_request("retry after an aborted Service Request"),
            );
        }
        // #643: no DRB came for a session an Accept reported re-established on a
        // connection RRC set up: the gNB failed it. It is down again, and is
        // asked for after the backoff of a session the network did not
        // re-establish (a gNB that keeps failing it is not asked every packet).
        let now = self.up_now();
        if self.inferred_up_until.is_some_and(|until| now >= until) {
            self.inferred_up_until = None;
            let no_drb = std::mem::take(&mut self.inferred_up) & self.active_pdu_sessions;
            if no_drb != 0 {
                warn!(
                    "No DRB followed the Accept for {no_drb:#06x} (TS 23.502 §4.2.3.2 NOTE 9): \
                     its user plane is down"
                );
                self.up_down |= no_drb;
                self.note_user_plane_failed(no_drb);
            }
        }
        // #601: a session's user-plane re-establishment backoff is over, noticed
        // once (the failure count, which sets the next wait, stays): its held
        // uplink asks again.
        let mut backoff_over = false;
        for b in self.up_backoff.iter_mut() {
            if b.until.is_some_and(|until| now >= until) {
                b.until = None;
                backoff_over = true;
            }
        }
        if backoff_over {
            outs.extend(
                self.retry_held_uplink_service_request("User-plane re-establishment backoff over"),
            );
        }
        outs
    }

    /// Start the data SERVICE REQUEST for uplink still held after a rejected one,
    /// once nothing bars it (#313 review). Nothing happens when no uplink is
    /// held, the user plane is up, or a request is already in flight.
    fn retry_held_uplink_service_request(&mut self, why: &str) -> Vec<MmOutput> {
        let Some(status) = self.uplink_data_status_to_request() else {
            return Vec::new();
        };
        if !self.state.is_registered() || self.timers.t3517.is_running() {
            return Vec::new();
        }
        if self.service_request_barred(ServiceType::Data).is_some() {
            return Vec::new();
        }
        info!("{why}: starting the Service Request for held uplink data ({status:#06x})");
        self.start_service_request(ServiceType::Data, Some(status))
    }

    /// The Uplink data status a data SERVICE REQUEST started now names (#601):
    /// the sessions with held uplink whose user plane is down (every session
    /// from 5GMM-IDLE). `None` when none of them may start one: a session inside
    /// its re-establishment backoff is named when a request goes anyway, but
    /// does not start one, so a network that keeps refusing it is not asked in
    /// a loop.
    fn uplink_data_status_to_request(&self) -> Option<u16> {
        let held = self.held_uplink_data_status?;
        let down = if self.state.is_idle() {
            u16::MAX
        } else {
            self.up_down
        };
        let pending = held & down;
        (pending & !self.up_backoff_mask() != 0).then_some(pending)
    }

    /// Now, on the clock of the user-plane re-establishment backoff (#601),
    /// which tests move forward.
    fn up_now(&self) -> std::time::Instant {
        std::time::Instant::now() + self.up_clock_advance()
    }

    #[cfg(test)]
    fn up_clock_advance(&self) -> std::time::Duration {
        self.up_clock_advance
    }

    #[cfg(not(test))]
    fn up_clock_advance(&self) -> std::time::Duration {
        std::time::Duration::ZERO
    }

    /// The PSIs inside their user-plane re-establishment backoff (#601).
    fn up_backoff_mask(&self) -> u16 {
        let now = self.up_now();
        self.up_backoff
            .iter()
            .enumerate()
            .filter(|(_, b)| b.until.is_some_and(|until| now < until))
            .fold(0, |mask, (psi, _)| mask | (1u16 << psi))
    }

    /// The user plane of the sessions in `restored` is established (#601): they
    /// leave [`Self::up_down`], and their backoff resets.
    fn note_user_plane_restored(&mut self, restored: u16) {
        self.up_down &= !restored;
        for psi in 1..16usize {
            if restored & (1 << psi) != 0 {
                self.up_backoff[psi] = UpBackoff::default();
            }
        }
    }

    /// A SERVICE ACCEPT or REGISTRATION ACCEPT reported the user plane of the
    /// sessions in `inferred` re-established, and RRC has said nothing about
    /// them on this connection (#601, #605). On a connection RRC set up
    /// ([`Self::drbs_indicated`]) each still needs its DRB (#643): it leaves
    /// [`Self::up_down`] now, because the Accept comes before the DRBs, but
    /// only RRC's indication confirms it and resets its backoff; one with no DRB
    /// by [`INFERRED_USER_PLANE_DRB_WAIT`] goes back down (`tick`). On a resumed
    /// connection the Accept decides: a kept DRB is never indicated.
    fn note_user_plane_inferred(&mut self, inferred: u16) {
        if !self.drbs_indicated {
            self.note_user_plane_restored(inferred);
            return;
        }
        if inferred == 0 {
            return;
        }
        self.up_down &= !inferred;
        self.inferred_up |= inferred;
        self.inferred_up_until = Some(self.up_now() + INFERRED_USER_PLANE_DRB_WAIT);
    }

    /// What a REGISTRATION ACCEPT that reports every requested session
    /// re-established did for the sessions in `requested` (#644): those whose
    /// user plane is up, of which those still waiting for their DRB (#643), and
    /// those still down because RRC released them on this connection and has
    /// not set them up again (#605). The log used to say "re-established the
    /// user plane for held uplink" whatever RRC had said.
    fn registration_accept_user_plane_report(&self, requested: u16) -> String {
        let still_down = requested & self.up_down;
        format!(
            "re-established the user plane of {:#06x} for held uplink ({:#06x} awaiting its \
             DRB); still down, released by RRC on this connection: {still_down:#06x}",
            requested & !still_down,
            requested & self.inferred_up,
        )
    }

    /// The network did not re-establish the user plane of the sessions in
    /// `failed` (#601): each backs off before it starts another SERVICE REQUEST,
    /// 1 s doubled per consecutive failure, at most 60 s.
    fn note_user_plane_failed(&mut self, failed: u16) {
        let now = self.up_now();
        for psi in 1..16usize {
            if failed & (1 << psi) == 0 {
                continue;
            }
            let b = &mut self.up_backoff[psi];
            b.failures = b.failures.saturating_add(1);
            let wait = UP_REESTABLISH_BACKOFF_BASE
                .saturating_mul(1u32 << (b.failures - 1).min(16))
                .min(UP_REESTABLISH_BACKOFF_MAX);
            b.until = Some(now + wait);
            info!(
                "PSI {psi}: user plane not re-established ({} time(s) in a row); asking again \
                 in {wait:?}",
                b.failures
            );
        }
    }

    /// No session's user plane is pending any more (#601): the PDU sessions are
    /// gone (a SERVICE REJECT that releases them, a de-registration).
    fn clear_user_plane_state(&mut self) {
        self.up_down = 0;
        self.lower_layer_reported = 0;
        self.up_backoff = [UpBackoff::default(); 16];
    }

    /// Keep only the held uplink of sessions whose user plane is still down
    /// (#601): the others' packets are sent by the TUN forwarder now.
    fn trim_held_uplink(&mut self) {
        if let Some(status) = self.held_uplink_data_status {
            let left = status & self.up_down;
            self.held_uplink_data_status = (left != 0).then_some(left);
        }
    }

    /// Handle a single timer expiry event.
    pub fn handle_timer_expiry(&mut self, ev: TimerExpiryEvent) -> Vec<MmOutput> {
        match ev.timer_code {
            TIMER_T3510 => {
                // T3510 runs in 5GMM-REGISTERED-INITIATED only (TS 24.501 Table
                // 10.2.1). An expiry anywhere else is stale: a de-registration
                // aborted the registration (§5.5.1.2.7 f), §5.5.1.3.7 l)), and
                // the abnormal case would move the UE out of the state it left
                // (#695).
                if self.state.mm_substate() != MmSubState::RegisteredInitiated {
                    debug!(
                        "T3510 expired outside 5GMM-REGISTERED-INITIATED ({}): ignored",
                        self.state.mm_substate()
                    );
                    return Vec::new();
                }
                // TS 24.501 5.5.1.2.7 case c: T3510 expiry -> abort the
                // procedure, abnormal case handling
                warn!("T3510 expired: registration procedure timed out");
                let mut outs = Vec::new();
                // TS 24.501 §5.5.1.2.7 c), §5.5.1.3.7 c): abort the procedure
                // and release the NAS signalling connection locally (unless the
                // request is for emergency services). Keeping it sent the T3511
                // retry as an uplink NAS transport on a connection the AMF never
                // answered, so the gNB, holding no AMF UE NGAP ID, dropped every
                // retry (nextgsim #275).
                if self.pending_reg_type != RegistrationType::EmergencyRegistration {
                    info!("T3510 expired: releasing the NAS signalling connection locally");
                    self.state.switch_cm_state(CmState::Idle);
                    self.forget_secure_exchange();
                    outs.push(MmOutput::ReleaseConnectionLocally);
                }
                outs.extend(self.abnormal_registration_failure());
                outs
            }
            TIMER_T3511 => {
                if self.may_retry_registration() {
                    info!("T3511 expired: retrying registration");
                    self.build_and_send_registration(self.pending_reg_type)
                } else {
                    Vec::new()
                }
            }
            TIMER_T3502 => {
                if self.may_retry_registration() {
                    info!("T3502 expired: restarting registration, attempt counter reset");
                    self.registration_attempt_counter = 0;
                    self.build_and_send_registration(self.pending_reg_type)
                } else {
                    Vec::new()
                }
            }
            TIMER_T3512 => {
                if self.state.is_registered() {
                    info!("T3512 expired: starting periodic registration update");
                    self.build_and_send_registration(RegistrationType::PeriodicRegistrationUpdating)
                } else {
                    Vec::new()
                }
            }
            TIMER_T3247 => self.handle_t3247_expiry(),
            TIMER_T3346 => {
                let update_waiting = self.state.mm_substate()
                    == MmSubState::RegisteredAttemptingRegistrationUpdate
                    && self.pending_is_registration_update();
                // An initial registration waits for T3346 in
                // 5GMM-DEREGISTERED.ATTEMPTING-REGISTRATION (§5.5.1.2.5 #22, a
                // deferred start). Anywhere else it is no longer "required"
                // (Table 10.2.1): a de-registration since then left 5GMM-NULL,
                // NO-SUPI or NORMAL-SERVICE, from which T3346 expiry registered
                // the UE again (#695).
                let registration_waiting =
                    self.state.mm_substate() == MmSubState::DeregisteredAttemptingRegistration;
                if (registration_waiting || update_waiting) && !self.usim_invalid {
                    info!("T3346 expired: congestion backoff over, retrying registration");
                    self.registration_attempt_counter = 0;
                    self.build_and_send_registration(self.pending_reg_type)
                } else {
                    // §5.6.1.5 #22, §5.6.1.7 c): "The service request procedure is
                    // started, if still necessary, when timer T3346 expires".
                    self.retry_held_uplink_service_request("T3346 expired")
                }
            }
            TIMER_T3516 => {
                // TS 24.501 5.4.1.3.3: delete the stored RES* on expiry
                debug!("T3516 expired: deleting stored RES*");
                self.res_star = None;
                Vec::new()
            }
            TIMER_T3519 => {
                // TS 24.501 §5.4.3.3: once T3519 expires the stored SUCI may be
                // regenerated, so drop it and let the next request build a fresh
                // concealment.
                debug!("T3519 expired: clearing stored SUCI");
                self.stored_suci = None;
                Vec::new()
            }
            TIMER_T3520 => {
                // TS 24.501 5.4.1.3.7: network failed to react to the
                // authentication failure in time
                warn!("T3520 expired: authentication failure procedure timed out");
                self.auth_failure_count = 0;
                Vec::new()
            }
            TIMER_T3521 => {
                // Only a de-registration still in progress retransmits or ends
                // (#606): a release or lower-layer failure has aborted it
                // (§5.5.2.2.6 a)), and a stale expiry after it ended otherwise
                // must not move the UE again.
                let Some(pdu) = self
                    .dereg_pdu
                    .clone()
                    .filter(|_| self.deregistration_in_progress())
                else {
                    debug!("T3521 expired with no de-registration in progress: ignored");
                    return Vec::new();
                };
                if ev.expiry_count < MAX_DEREGISTRATION_ATTEMPTS {
                    info!(
                        "T3521 expired ({} of {}): retransmitting Deregistration Request",
                        ev.expiry_count, MAX_DEREGISTRATION_ATTEMPTS
                    );
                    self.timers.start(TIMER_T3521, false);
                    let protected = self.protect_deregistration_request(pdu);
                    vec![MmOutput::SendNasPdu(protected)]
                } else {
                    // TS 24.501 §5.5.2.2.6 c): on the fifth expiry the procedure
                    // is aborted.
                    warn!("T3521 expired {MAX_DEREGISTRATION_ATTEMPTS} times: de-registration aborted");
                    self.end_deregistration();
                    Vec::new()
                }
            }
            TIMER_T3517 => self.handle_t3517_expiry(),
            TIMER_T3525 => {
                // §5.6.1.7 a): no service request "until expiry of timer
                // T3525"; held uplink asks again now
                info!("T3525 expired: service requests allowed again");
                self.retry_held_uplink_service_request("T3525 expired")
            }
            _ => Vec::new(),
        }
    }

    /// T3517 expired: TS 24.501 §5.6.1.7 a) (#323).
    ///
    /// The UE enters 5GMM-REGISTERED and the procedure is aborted. A request
    /// sent from 5GMM-IDLE also has its connection released locally, and,
    /// unless it was for emergency services fallback, counts against the
    /// service request attempt counter; at [`SR_ATTEMPT_LIMIT`] T3525 starts and
    /// bars new requests until it expires. Not counted: a request for an
    /// emergency PDU session, a response to paging or notification, and any
    /// request of a UE configured for high priority access. A request sent in
    /// 5GMM-CONNECTED is aborted and the UE stays connected.
    fn handle_t3517_expiry(&mut self) -> Vec<MmOutput> {
        warn!("T3517 expired: service request procedure timed out");
        if self.state.mm_substate() == MmSubState::ServiceRequestInitiated {
            self.state
                .switch_mm_state(MmSubState::RegisteredNormalService);
        }
        if !self.sr_from_idle {
            // §5.6.1.7 a): "abort the procedure, and stay in 5GMM-CONNECTED"
            return Vec::new();
        }
        self.sr_from_idle = false;
        let service_type = self.pending_service_type;
        let counted = !self.high_priority_access
            && !matches!(
                service_type,
                Some(
                    ServiceType::EmergencyServicesFallback
                        | ServiceType::EmergencyServices
                        | ServiceType::MobileTerminatedServices
                )
            );
        if counted {
            self.sr_attempt_counter = self.sr_attempt_counter.saturating_add(1);
            info!(
                "Service request attempt counter: {} of {SR_ATTEMPT_LIMIT}",
                self.sr_attempt_counter
            );
            if self.sr_attempt_counter >= SR_ATTEMPT_LIMIT {
                self.timers.start(TIMER_T3525, true);
                warn!(
                    "Service request attempt counter at {}: T3525 started ({}s), no service \
                     request until it expires",
                    self.sr_attempt_counter,
                    self.timers.t3525.interval()
                );
            }
        }
        // "release locally any resources allocated for the service request
        // procedure": the connection the request opened from 5GMM-IDLE
        info!("T3517 expired on a request from 5GMM-IDLE: releasing the NAS signalling connection locally");
        self.state.switch_cm_state(CmState::Idle);
        self.forget_secure_exchange();
        vec![MmOutput::ReleaseConnectionLocally]
    }

    /// Reset the service request attempt counter (TS 24.501 §5.6.1.1, #323).
    /// T3525 is not touched: Table 10.2.1 stops it on its own conditions, see
    /// [`Self::stop_t3525`].
    fn reset_service_request_attempts(&mut self) {
        self.sr_attempt_counter = 0;
    }

    /// Stop T3525 (Table 10.2.1: on entering a state other than
    /// 5GMM-REGISTERED.NORMAL-SERVICE or NON-ALLOWED-SERVICE, on a new PLMN, or
    /// when user-plane resources are established, #323).
    fn stop_t3525(&mut self, why: &str) {
        if self.timers.t3525.is_running() {
            info!("T3525 stopped: {why}");
        }
        self.timers.stop(TIMER_T3525, true);
    }

    /// Service request attempt counter (TS 24.501 §5.6.1.1)
    pub fn service_request_attempt_counter(&self) -> u32 {
        self.sr_attempt_counter
    }

    fn may_retry_registration(&self) -> bool {
        !self.usim_invalid
            && !self.n1_mode_disabled
            // A failed mobility/periodic update is retried from 5GMM-REGISTERED
            // (TS 24.501 §5.5.1.3.7, nextgsim #277).
            && (!self.state.is_registered() || self.pending_is_registration_update())
            && !self.timers.t3346.is_running()
    }

    /// Whether the pending registration is a mobility or periodic registration
    /// update (§5.5.1.3) rather than an initial or emergency registration.
    fn pending_is_registration_update(&self) -> bool {
        matches!(
            self.pending_reg_type,
            RegistrationType::MobilityRegistrationUpdating
                | RegistrationType::PeriodicRegistrationUpdating
        )
    }

    // ========================================================================
    // Registration procedure (TS 24.501 Section 5.5.1)
    // ========================================================================

    /// Start a registration procedure of the given type.
    pub fn start_registration(&mut self, reg_type: RegistrationType) -> Vec<MmOutput> {
        // TS 24.501 §5.1.3.2.1.2.1: in 5GMM-NULL "no 5GS mobility management
        // function shall be performed", a registration of any type included
        // (#620). Checked first: with T3346 running, the deferral below would
        // move the UE out of 5GMM-NULL.
        if self.state.mm_substate() == MmSubState::Null {
            warn!(
                "Registration ({reg_type:?}) not started: 5GMM-NULL, 5GS services are \
                 disabled (TS 24.501 §5.1.3.2.1.2.1)"
            );
            return Vec::new();
        }
        // TS 24.501 §5.2.2.3.5: without a valid USIM (5GMM-DEREGISTERED.NO-SUPI,
        // §5.1.3.2.1.3.6) "the UE may initiate the registration procedure for
        // initial registration for emergency services", and no other (#625).
        // Before, every type was refused.
        if self.usim_invalid && reg_type != RegistrationType::EmergencyRegistration {
            warn!("Registration ({reg_type:?}) not started: USIM considered invalid");
            return Vec::new();
        }
        if self.n1_mode_disabled {
            warn!("Registration not started: N1 mode disabled by the network");
            return Vec::new();
        }
        if self.timers.t3346.is_running() && reg_type != RegistrationType::EmergencyRegistration {
            info!(
                "Registration deferred: T3346 congestion backoff running ({}s left)",
                self.timers.t3346.remaining()
            );
            self.pending_reg_type = reg_type;
            if self.state.is_registered() && self.pending_is_registration_update() {
                // A deferred mobility or periodic update leaves the UE
                // registered: it is still known to the network, just not at its
                // current location (TS 24.501 §5.5.1.3.7, #277). T3346 expiry
                // runs the update.
                self.state.switch_update_status(UpdateStatus::NotUpdated);
                self.state
                    .switch_mm_state(MmSubState::RegisteredAttemptingRegistrationUpdate);
            } else {
                self.state
                    .switch_mm_state(MmSubState::DeregisteredAttemptingRegistration);
            }
            return Vec::new();
        }
        if self.state.mm_substate() == MmSubState::RegisteredInitiated {
            debug!("Registration already in progress");
            return Vec::new();
        }
        self.build_and_send_registration(reg_type)
    }

    /// Build, record and emit a Registration Request; arms T3510.
    fn build_and_send_registration(&mut self, reg_type: RegistrationType) -> Vec<MmOutput> {
        // TS 24.501 §5.1.3.2.1.2.1: none from 5GMM-NULL, whatever triggers it: a
        // T3511, T3502 or T3346 expiry, or a re-registration deferred to a
        // release, as well as `start_registration` (#620). T3346 keeps running
        // through a switch-off, and its expiry retried the registration of an
        // RM-DEREGISTERED UE.
        if self.state.mm_substate() == MmSubState::Null {
            info!(
                "Registration ({reg_type:?}) not sent: 5GMM-NULL, 5GS services are disabled \
                 (TS 24.501 §5.1.3.2.1.2.1)"
            );
            return Vec::new();
        }
        // Any registration recovers the connection (§5.5.1.3.2 f), #372)
        self.connection_recovery_pending = false;
        if matches!(
            reg_type,
            RegistrationType::MobilityRegistrationUpdating
                | RegistrationType::PeriodicRegistrationUpdating
        ) {
            self.update_attempt_tai = self.serving_tai;
        }
        // Without a valid USIM (5GMM-DEREGISTERED.NO-SUPI, §5.1.3.2.1.3.6) the
        // UE has no valid subscriber data. Its 5G-GUTI and 5G NAS security
        // context are the USIM's, or usable only with the USIM's SUPI (Annex
        // C.1), so neither is used: ngKSI "no key is available", the PEI as
        // identity (§5.5.1.2.2 f)), and the request unprotected. Only an
        // initial registration for emergency services gets here so
        // (`start_registration`, §5.2.2.3.5, #625).
        let no_usim = self.usim_invalid;
        let ng_ksi = if self.sec.is_active() && !no_usim {
            self.sec.nas_ksi()
        } else {
            NasKeySetIdentifier::no_key()
        };

        // TS 24.501 5.5.1.2.2: use the valid 5G-GUTI when available,
        // otherwise the SUCI. "If the SUCI is included ... and the timer T3519
        // is not running, the UE shall start timer T3519 and store the value of
        // the SUCI ... The UE shall include the stored SUCI ... while timer
        // T3519 is running": a REGISTRATION REQUEST sent while T3519 runs
        // carries the stored SUCI and leaves T3519 alone. Before, every one
        // stored `identity.suci` over it and restarted T3519 (the sibling of
        // #687). With neither, the PEI (f)): here the IMEISV, a PEI form (TS
        // 23.003 §6.4).
        let mobile_identity = if no_usim {
            build_imeisv_identity(&self.identity.imei_sv)
        } else if let Some(ref guti) = self.stored_guti {
            guti.clone()
        } else if let Some(suci) = self.stored_suci_while_t3519_running() {
            Ie5gsMobileIdentity::new(MobileIdentityType::Suci, suci)
        } else {
            let suci = self.identity.suci.clone();
            self.store_suci_and_arm_t3519(suci.clone());
            Ie5gsMobileIdentity::new(MobileIdentityType::Suci, suci)
        };

        // TS 24.501 §5.5.1.3.2: a registration update sent with uplink user data
        // pending names those PDU sessions in the Uplink data status IE, with
        // the follow-on request pending, so the network brings their user plane
        // back with the Registration Accept (#313 review: after SERVICE REJECT
        // #28 the held uplink otherwise waited for another packet).
        //
        // Two of §5.5.1.3.2's limits apply (#313 re-review):
        // - "For all cases except case b ... the UE may include the Uplink data
        //   status IE": case b is the periodic update on T3512 expiry in
        //   5GMM-IDLE, so a periodic update never carries it;
        // - "If the UE is in a non-allowed area or is not in an allowed area ...
        //   the UE shall not include the Uplink data status IE except for
        //   emergency services or for high priority access": the update after
        //   #28 (5GMM-REGISTERED.NON-ALLOWED-SERVICE) carries it only for a UE
        //   configured for high priority access. Its held uplink waits for an
        //   allowed area, or for a Service Request after the Accept.
        let non_allowed = self.state.mm_substate() == MmSubState::RegisteredNonAllowedService
            && !self.high_priority_access;
        let uplink_data_status = match reg_type {
            RegistrationType::MobilityRegistrationUpdating
                if !non_allowed && (self.state.is_idle() || self.up_down != 0) =>
            {
                // #601: the held sessions whose user plane is down.
                let down = if self.state.is_idle() {
                    u16::MAX
                } else {
                    self.up_down
                };
                self.held_uplink_data_status
                    .map(|status| status & down)
                    .filter(|status| *status != 0)
            }
            _ => None,
        };
        self.registration_uplink_data_status = uplink_data_status;
        let follow_on = if uplink_data_status.is_some() {
            FollowOnRequest::Pending
        } else {
            FollowOnRequest::NoPending
        };
        let mut req = RegistrationRequest::new(
            Ie5gsRegistrationType::new(follow_on, reg_type),
            ng_ksi,
            mobile_identity.clone(),
        );
        req.uplink_data_status = uplink_data_status;
        // TS 24.501 §5.5.1.3.2: a mobility or periodic update initiated in
        // 5GMM-IDLE "may include a PDU session status IE ... indicating which
        // ... PDU sessions ... are not inactive in the UE", so the AMF releases
        // the ones the UE no longer has (§5.5.1.3.4). An all-zero value is
        // meaningful too: the UE holds none. NON-CLEARTEXT (§4.4.6): set on
        // `req` only, which travels in the NAS message container (#334).
        if matches!(
            reg_type,
            RegistrationType::MobilityRegistrationUpdating
                | RegistrationType::PeriodicRegistrationUpdating
        ) && self.state.is_idle()
        {
            req.pdu_session_status = Some(self.active_pdu_sessions);
        }
        // Mandatory-for-security IEs: UE security capability (replayed by
        // the network in the Security Mode Command) and requested NSSAI
        req.ue_security_capability = Some(vec![self.identity.ea_cap, self.identity.ia_cap]);
        // TS 24.501 §4.6.2.2: an S-NSSAI in the rejected NSSAI must not be
        // requested again, so the configured set is filtered rather than sent
        // verbatim.
        req.requested_nssai = self.requested_nssai_for_registration();
        req.last_visited_tai = self.current_tai;
        // TS 24.501 §5.5.1.2.2: report the stored UE policy sections so the PCF
        // knows what this UE already holds. Before this the sections existed in
        // `ue_policy_sections` and were never signalled back, so a PCF that
        // optimises delivery on the reported UPSI list either re-pushed
        // everything or withheld it.
        if let Some(indication) = self.build_ue_state_indication() {
            req.payload_container_type = Some(PayloadContainerType::UePolicyContainer);
            req.payload_container = Some(indication);
        }
        // SNPN access (Rel-17, TS 23.501 §5.30): when configured, advertise the
        // NID so the AMF can validate SNPN authorization (TS 24.501).
        if let Some(ref nid) = self.identity.snpn_nid {
            req.snpn_nid = Some(nid.clone());
            info!("SNPN registration: including NID={nid}");
        }
        // MINT disaster-roaming indication (Rel-18, TS 23.761 §4.2): a MINT
        // secondary subscription advertises disaster-roaming so the AMF can
        // apply minimization-of-service-interruption handling.
        if self.identity.disaster_roaming {
            req.disaster_roaming = true;
            info!(
                "MINT registration: including disaster-roaming indication (SUPI={})",
                self.identity.supi
            );
        }
        // UAV indication (Rel-18, TS 23.256): an aerial UE advertises the
        // aerial-UE flag plus its CAA-level ID so the AMF creates the UAV
        // flight-authorization context for this registration.
        if let Some(ref caa_id) = self.identity.uav_indication {
            req.uav_indication = Some(caa_id.clone());
            info!("UAV registration: including aerial-UE indication (CAA-ID={caa_id})");
        }
        // RedCap (Rel-17, TS 38.101): a reduced-capability UE advertises the
        // indication so the AMF caps UE-AMBR and the SMF reduces session-AMBR.
        // (The RRCSetupComplete AS signalling is modelled in the lib RrcTask but
        // the runtime binary's RRC path does not exercise it; this NAS
        // indication is what actually reaches the core.)
        if self.identity.redcap {
            req.redcap = true;
            info!("RedCap registration: including reduced-capability indication");
        }
        // RACS (Rel-16, TS 23.501 §5.4.4.1a / TS 24.501 §8.2.6): present the
        // network-assigned UE radio capability ID so the AMF can resolve the
        // capability set from the UCMF instead of asking for the full one.
        //
        // NON-CLEARTEXT (§4.4.6): this is set on `req` only, which is the full
        // request replayed inside the SECURITY MODE COMPLETE NAS message
        // container. The unprotected `ct` request built below does not carry it.
        // The ID identifies the subscriber's device capabilities, so sending it in
        // the clear would leak exactly what §4.4.6 exists to protect -- the trap
        // #48 hit with the UE STATE INDICATION.
        if let Some(racs_id) = self.racs_id() {
            req.ue_radio_capability_id = Some(racs_id.to_string());
            info!("RACS registration: presenting UE radio capability ID {racs_id}");
        }
        // The 5GMM capability's RACS bit (TS 24.501 §9.11.3.1 octet 4 bit 8) is
        // what entitles the AMF to send a UE radio capability ID or its deletion
        // indication at all (§5.5.1.2.4); without it the network-side half of RACS
        // can never reach this UE. Every other capability bit is 0: this UE
        // supports none of them. Non-cleartext (§4.4.6), so `req` only.
        if self.racs_store_assigned_id {
            req.five_gmm_capability = Some(vec![
                0x00,
                nextgsim_nas::messages::mm::FIVE_GMM_CAPABILITY_OCTET4_RACS,
            ]);
        }

        let mut plain = Vec::new();
        req.encode(&mut plain);

        // The FULL request (all IEs) is replayed in the Security Mode Complete
        // NAS message container once security is up (TS 24.501 §4.4.6).
        self.last_registration_request = Some(plain.clone());
        self.pending_reg_type = reg_type;
        // TS 24.501 §5.6.1.7: a registration procedure for mobility or periodic
        // update triggered while a service request is in progress aborts it and
        // stops T3517 (#316). No other registration can start while one runs: a
        // service request is only started from 5GMM-REGISTERED.
        self.abort_service_request("registration procedure started");
        self.state.switch_mm_state(MmSubState::RegisteredInitiated);
        self.timers.start(TIMER_T3510, true);
        self.timers.stop(TIMER_T3511, true);

        // TS 24.501 §4.4.6: an initial registration request sent WITHOUT
        // integrity protection must carry cleartext IEs only. Non-cleartext IEs
        // (requested NSSAI, last visited TAI, the Rel-17/18 indications) are
        // deferred to the Security Mode Complete container above; a real AMF
        // (Open5GS) rejects them in the clear with 5GMM cause #95 "semantically
        // incorrect message". UE security capability and the NID *are* cleartext
        // IEs, so they stay. When a security context is already active the full
        // request is sent integrity-protected and all IEs are allowed.
        //
        // TS 24.501 §4.4.6 b) / §4.4.5: a request sent from 5GMM-IDLE WITH a
        // valid context (mobility or periodic registration update) is also an
        // initial NAS message. It is integrity protected but NOT ciphered, carries
        // the cleartext IEs only (with the current ngKSI, so the AMF can find the
        // context the MAC is checked under), and the full request travels ciphered
        // in the NAS message container. Ciphering the whole message instead hides
        // the 5G-GUTI the AMF needs to locate that context (nextgsim #258). From
        // 5GMM-CONNECTED the request rides an existing NAS signalling connection
        // and is ciphered as usual.
        let cleartext_request = |ksi: NasKeySetIdentifier| {
            let mut ct = RegistrationRequest::new(
                // The registration type IE is cleartext; its follow-on bit is the
                // full request's.
                Ie5gsRegistrationType::new(follow_on, reg_type),
                ksi,
                mobile_identity.clone(),
            );
            ct.ue_security_capability = Some(vec![self.identity.ea_cap, self.identity.ia_cap]);
            if let Some(ref nid) = self.identity.snpn_nid {
                ct.snpn_nid = Some(nid.clone());
            }
            // ue-05: "UE determined PLMN with disaster condition" is a permitted
            // cleartext IE (TS 24.501 §4.4.6), so when MINT disaster roaming is
            // active it stays in the unprotected initial request rather than
            // being deferred to the Security Mode Complete container.
            if self.identity.disaster_roaming {
                ct.disaster_roaming = true;
            }
            ct
        };
        let initial_protected = self.sec.is_active() && self.state.is_idle() && !no_usim;

        info!(
            "Sending Registration Request ({:?}), len={}, cleartext_only={}, initial_protected={}, T3510 started",
            reg_type,
            plain.len(),
            !self.sec.is_active() || no_usim,
            initial_protected
        );

        // What a SECURITY MODE COMMAND during this registration needs (#675):
        // whether the request went out without a valid context, so the
        // COMPLETE must carry it (§5.4.2.3, §4.4.6), and the ngKSI and uplink
        // NAS COUNT it was protected with, the K'AMF inputs of a command with
        // the horizontal derivation parameter (TS 33.501 §6.9.3). The COUNT is
        // the one the request is sent at, read before protecting advances it.
        let sent_protected = !no_usim && self.sec.is_active();
        self.registration_sent_without_context = !sent_protected;
        self.registration_ul_count =
            sent_protected.then(|| (self.sec.nas_ksi(), self.sec.uplink_count().to_u32()));
        let pdu = if no_usim {
            // No NAS security context without the USIM: the cleartext IEs,
            // unprotected (§4.4.6), as with no context at all.
            let mut ct_bytes = Vec::new();
            cleartext_request(NasKeySetIdentifier::no_key()).encode(&mut ct_bytes);
            ct_bytes
        } else if !self.sec.is_active() {
            let mut ct_bytes = Vec::new();
            cleartext_request(NasKeySetIdentifier::no_key()).encode(&mut ct_bytes);
            self.protect_if_active(ct_bytes)
        } else if initial_protected {
            let mut outer = cleartext_request(ng_ksi);
            let mut cleartext = Vec::new();
            outer.encode(&mut cleartext);
            self.protect_initial_nas(plain, cleartext, |container| {
                outer.nas_message_container = Some(container);
                let mut out = Vec::new();
                outer.encode(&mut out);
                out
            })
        } else {
            self.protect_if_active(plain)
        };
        vec![MmOutput::SendNasPdu(pdu)]
    }

    /// Build a UAV tracking report uplink NAS PDU (Rel-18, TS 23.256).
    ///
    /// The aerial UE periodically reports its position (Remote ID / flight
    /// position) to the network so the AMF can run the geofence and enforce
    /// flight authorization. This is carried as a plain 5GMM message with the
    /// AMF-private message type [`UAV_TRACKING_REPORT_MSG_TYPE`]; the value is a
    /// fixed layout of latitude/longitude/altitude (fixed point) plus a flight
    /// status octet. It is protected with the active NAS security context (the
    /// gNB relays it to the AMF as an Uplink NAS Transport), and returns `None`
    /// before security is established so it is never sent in the clear.
    ///
    /// `caa_id` is the UAV CAA-level identifier; `lat`/`lon` are decimal
    /// degrees and `alt` is metres; `flight_status` is 0=grounded, 1=flying,
    /// 2=emergency.
    pub fn build_uav_tracking_report(
        &mut self,
        caa_id: &str,
        lat: f64,
        lon: f64,
        alt: f64,
        flight_status: u8,
    ) -> Option<Vec<u8>> {
        if !self.sec.is_active() {
            warn!("UAV tracking report suppressed: NAS security not established");
            return None;
        }
        let mut plain = Vec::with_capacity(3 + 1 + caa_id.len() + 13);
        plain.push(0x7E); // 5GMM extended protocol discriminator
        plain.push(0x00); // plain NAS message (security applied below)
        plain.push(UAV_TRACKING_REPORT_MSG_TYPE);
        // CAA-level ID (length-prefixed)
        plain.push(caa_id.len() as u8);
        plain.extend_from_slice(caa_id.as_bytes());
        // Position: lat/lon as 1e-7 degree fixed point (i32), alt as 0.1 m (i32)
        plain.extend_from_slice(&((lat * 1e7) as i32).to_be_bytes());
        plain.extend_from_slice(&((lon * 1e7) as i32).to_be_bytes());
        plain.extend_from_slice(&((alt * 10.0) as i32).to_be_bytes());
        plain.push(flight_status);
        info!(
            "UAV tracking report: CAA-ID={caa_id}, pos=({lat:.6}, {lon:.6}), \
             alt={alt:.1}m, status={flight_status}"
        );
        Some(self.protect_if_active(plain))
    }

    /// Registration Accept handling (TS 24.501 Section 5.5.1.2.4)
    fn handle_registration_accept(&mut self, plain: &[u8]) -> Vec<MmOutput> {
        let acc = match RegistrationAccept::decode(&mut &plain[3..]) {
            Ok(acc) => acc,
            Err(e) => {
                warn!("Failed to decode Registration Accept: {e:?}");
                return self.send_invalid_mandatory_information_status();
            }
        };

        self.timers.stop(TIMER_T3510, true);
        self.timers.stop(TIMER_T3346, true);
        // §5.6.1.1: a completed registration resets the service request
        // attempt counter (an initial one follows 5GMM-DEREGISTERED, which
        // resets it too). T3525 stops below only if the registration brought
        // the user plane back (Table 10.2.1, #323).
        self.reset_service_request_attempts();
        // A retry scheduled by an earlier failed attempt is moot once one is
        // accepted; left running, its expiry would re-run a registration update
        // from 5GMM-REGISTERED (#277).
        self.timers.stop(TIMER_T3511, true);
        self.timers.stop(TIMER_T3502, true);
        // §5.5.1.3.4: for an update that carried the Uplink data status IE the
        // AMF re-establishes the user plane and "include[s] PDU session
        // reactivation result IE in the REGISTRATION ACCEPT message to indicate
        // the user-plane resources re-establishment result". A bit of 0 for a
        // requested session means its user plane "is successful" (§9.11.3.42);
        // 1, that it is not. An Accept WITHOUT the IE says nothing was
        // re-established: the requested sessions stay held, and the Service
        // Request below asks for them. Treating the absence as success left the
        // uplink held for good with nothing to ask for it (seen against amfd
        // after a gNB restart, #337 run).
        if let Some(requested) = self.registration_uplink_data_status.take() {
            let failed = match acc.pdu_session_reactivation_result {
                Some(result) => result & requested,
                None => {
                    warn!(
                        "Registration Accept carries no PDU session reactivation result for \
                         the requested {requested:#06x}: the user plane is not re-established"
                    );
                    requested
                }
            };
            // #601: per session. Only the requested sessions the result does not
            // report failed have their user plane back. A failed one is asked for
            // by the Service Request below at once; its backoff starts only if
            // that request fails too (`handle_service_accept`). #605: not one RRC
            // reported on this connection; RRC's report decides it. #643: on a
            // connection RRC set up, only until its DRB is due.
            self.note_user_plane_inferred(requested & !failed & !self.lower_layer_reported);
            self.trim_held_uplink();
            if failed == 0 {
                info!(
                    "Registration Accept {}",
                    self.registration_accept_user_plane_report(requested)
                );
                self.sr_abort_retries = 0;
                self.sr_abort_retry_at = None;
                self.stop_t3525("user-plane resources established");
            } else {
                warn!(
                    "Registration Accept: user-plane reactivation failed for {failed:#06x}; \
                     a Service Request will ask again"
                );
            }
        }
        // TS 24.501 5.4.1.3.3: stop T3516 and delete RES* on registration accept
        self.timers.stop(TIMER_T3516, true);
        self.res_star = None;
        self.registration_attempt_counter = 0;

        self.state
            .switch_mm_state(MmSubState::RegisteredNormalService);
        self.state.switch_update_status(UpdateStatus::Updated);
        info!("Received Registration Accept: UE is now {}", self.state);

        // Mandatory registration area / slice assignment from the network
        if let Some(ref tai_list) = acc.tai_list {
            let area_changed = self.tai_list.as_ref() != Some(tai_list);
            self.current_tai = parse_first_tai(tai_list);
            self.tai_list = Some(tai_list.clone());
            if area_changed {
                self.drop_registration_area_rejections();
            }
        } else {
            warn!("Registration Accept without TAI list (network not strict)");
        }
        if let Some(ref nssai) = acc.allowed_nssai {
            self.allowed_nssai = Some(nssai.clone());
            // TS 24.501 §4.6.2.2 a) 3): a slice the network now allows is no
            // longer rejected.
            self.drop_rejected_now_allowed(nssai);
        } else {
            warn!("Registration Accept without Allowed NSSAI (network not strict)");
        }
        // Slice-selection state the UE must keep (TS 24.501 §5.5.1.2.4): the
        // rejected NSSAI decides what a later Requested NSSAI may ask for, and
        // the pending NSSAI records what is awaiting NSSAA.
        if let Some(ref nssai) = acc.rejected_nssai {
            self.store_rejected_nssai(nssai);
        }
        if let Some(ref nssai) = acc.pending_nssai {
            info!(
                "Registration Accept signalled a pending NSSAI ({} octets): NSSAA outstanding",
                nssai.len()
            );
            self.pending_nssai = Some(nssai.clone());
        }

        // Equivalent PLMN list (TS 24.501 §5.5.1.2.4 / IE 9.11.3.45). The list
        // is replaced on every Registration Accept; an absent IE deletes it.
        // The IE value is a sequence of 3-octet BCD PLMNs.
        let new_equivalent_plmns: Vec<[u8; 3]> = acc
            .equivalent_plmns
            .as_deref()
            .map(parse_equivalent_plmns)
            .unwrap_or_default();
        let equivalent_plmns_changed = new_equivalent_plmns != self.equivalent_plmns;
        if equivalent_plmns_changed {
            self.equivalent_plmns = new_equivalent_plmns;
            info!(
                "Registration Accept signalled {} equivalent PLMN(s)",
                self.equivalent_plmns.len()
            );
        }

        // Periodic registration timer (T3512, GPRS timer 3)
        if let Some(t3512_byte) = acc.t3512_value {
            let timer3 = GprsTimer3::from_byte(t3512_byte);
            let secs = timer3.to_seconds();
            if secs > 0 {
                self.timers.start_with_timer3(TIMER_T3512, timer3, true);
                info!("T3512 (periodic registration) started: {secs}s");
            } else {
                self.timers.stop(TIMER_T3512, true);
            }
        }
        // T3502 value for attempt-counter exhaustion handling
        if let Some(t3502_byte) = acc.t3502_value {
            self.t3502_value = Some(GprsTimer3::from_byte(t3502_byte));
        }

        let mut outs = Vec::new();
        // TS 24.501 5.5.1.2.4: the UE acknowledges with Registration Complete
        // whenever the Accept assigns a new 5G-GUTI, carries a Pending NSSAI IE,
        // a Network slicing indication IE with the subscription-change indication
        // set to "changed", or negotiated DRX parameters. The AMF runs T3550
        // awaiting the acknowledgement, so gating the Complete on the GUTI alone
        // would leave that timer to expire on any of these other Accepts.
        // §5.5.1.2.4: a UE radio capability ID IE or its deletion indication IE
        // is acknowledged with REGISTRATION COMPLETE too (the AMF runs T3550).
        let racs_signalled =
            acc.ue_radio_capability_id.is_some() || acc.ue_radio_capability_id_deletion.is_some();
        let needs_ack = acc.guti.is_some()
            || acc.pending_nssai.is_some()
            || acc.network_slicing_subscription_change == Some(true)
            || acc.negotiated_drx_parameters.is_some()
            || racs_signalled;
        // §5.5.1.2.4 a)/b): delete on the deletion indication (then re-register
        // after this registration completes), store a newly assigned ID.
        let mut racs_reregister = false;
        if acc.ue_radio_capability_id_deletion == Some(1) {
            if self.racs_id.take().is_some() {
                info!("Registration Accept deleted the network-assigned UE radio capability ID");
            }
            racs_reregister = true;
        }
        if let Some(ref id) = acc.ue_radio_capability_id {
            if self.racs_store_assigned_id {
                info!("Registration Accept assigned UE radio capability ID {id}");
                self.racs_id = Some(id.clone());
            }
        }
        if let Some(guti) = acc.guti {
            info!(
                "Registration Accept assigned a new 5G-GUTI ({} bytes)",
                guti.data.len()
            );
            self.stored_guti = Some(guti);
        }
        if needs_ack {
            let mut complete = Vec::new();
            RegistrationComplete::new().encode(&mut complete);
            let pdu = self.protect_if_active(complete);
            info!("Sending Registration Complete");
            outs.push(MmOutput::SendNasPdu(pdu));
        }
        if racs_reregister && self.racs_store_assigned_id {
            // §5.5.1.2.4 a): "after the completion of the ongoing registration
            // procedure, initiate a registration procedure for mobility and periodic
            // registration update ... over the existing N1 NAS signalling connection".
            info!("RACS ID deleted: starting a mobility registration update (§5.5.1.2.4 a))");
            outs.extend(self.start_registration(RegistrationType::MobilityRegistrationUpdating));
        }
        // Surface the equivalent-PLMN list so the caller can wire it into the
        // TS 23.122 PLMN selector. Emitted only when the list changed (a list
        // becomes non-empty, or a previously signalled list is cleared by a
        // list-less Registration Accept), so a UE that never receives the IE
        // produces no spurious output.
        if equivalent_plmns_changed {
            outs.push(MmOutput::EquivalentPlmnsUpdated(
                self.equivalent_plmns.clone(),
            ));
        }
        // TS 24.501 §5.5.1.3.4 a): on a Registration Accept carrying a PDU
        // session status IE the UE locally releases the sessions that are
        // active on the UE but indicated as inactive by the network. Emitted BEFORE
        // RegistrationSucceeded so the caller reconciles away the stale sessions
        // before that arm establishes the configured default ones -- otherwise
        // the establish gate (`active_sessions().is_empty()`) still sees the
        // sessions the network just told us are gone, and the UE would neither
        // release them nor re-establish anything.
        if let Some(status) = acc.pdu_session_status {
            outs.push(MmOutput::NetworkPduSessionStatus {
                status,
                message: PduSessionStatusMessage::RegistrationAccept,
            });
        }
        // TS 24.501 §5.5.2.2.6 f) 1): the de-registration a TAI change aborted
        // is re-initiated once a registration for mobility completes (#610);
        // §5.5.1.3.7 l): one started during a mobility or periodic update, once
        // that update completes (#695). It goes out in place of
        // `RegistrationSucceeded`, on which the caller would establish the
        // default PDU sessions the de-registration released. Any other
        // registration completing drops it.
        if let Some((cause, after)) = self.deregistration_after_update.take() {
            if self.pending_reg_type == after {
                info!(
                    "{after:?} completed: re-initiating the de-registration ({cause}) (TS 24.501 \
                     §5.5.2.2.6 f) 1), §5.5.1.3.7 l))"
                );
                outs.extend(self.start_deregistration_for(cause));
                return outs;
            }
            // The user's de-registration is lost here: say so above INFO.
            warn!(
                "De-registration ({cause}) not re-initiated: a {:?} completed, not the \
                 {after:?} it waited for (TS 24.501 §5.5.2.2.6 f) 1), §5.5.1.3.7 l))",
                self.pending_reg_type
            );
        }
        outs.push(MmOutput::RegistrationSucceeded);
        // The Accept stopped T3346 (above). §5.6.1.5 #22 / §5.6.1.7 c): "The
        // service request procedure is started, if still necessary, when timer
        // T3346 expires or is stopped" -- uplink still held asks now (#313
        // re-review).
        outs.extend(self.retry_held_uplink_service_request("After the Registration Accept"));
        outs
    }

    /// PDU session `psi` is now active (#334): a registration update from
    /// 5GMM-IDLE names it in the PDU session status IE (TS 24.501 §5.5.1.3.2).
    pub fn on_pdu_session_established(&mut self, psi: u8) {
        let bit = uplink_data_status_bit(psi);
        self.active_pdu_sessions |= bit;
        // #601: its establishment set its user plane up on this connection.
        self.note_user_plane_restored(bit);
    }

    /// The lower layers indicate the user-plane resources of PDU session `psi`
    /// established (`established`) or released (TS 24.501 §5.6.1.1 NOTE 1,
    /// nextgsim #605). RRC sends one when a reconfiguration gives the session its
    /// first DRB or takes its last (TS 38.331 §5.3.5.6.5, §5.3.5.6.1), whatever
    /// procedure the network ran: a SERVICE REQUEST answering a page, which
    /// names no session; a PDU Session Resource Setup or Release the network
    /// started on its own.
    /// - Established: the session leaves [`Self::up_down`] and its backoff
    ///   resets, so its uplink is sent without another SERVICE REQUEST.
    /// - Released: an active session joins it, so its uplink is held and asks
    ///   for its user plane again with a SERVICE REQUEST (§5.6.1.1), as after a
    ///   release of the connection. A session the UE does not hold is ignored.
    ///
    /// Either way the session is now one RRC reported on, for the rest of this
    /// connection ([`Self::lower_layer_reported`]).
    pub fn on_user_plane_indication(&mut self, psi: u8, established: bool) {
        let bit = uplink_data_status_bit(psi);
        self.lower_layer_reported |= bit;
        // #643: RRC's report settles a session an Accept inferred up.
        self.inferred_up &= !bit;
        if established {
            self.note_user_plane_restored(bit);
            self.trim_held_uplink();
        } else if self.active_pdu_sessions & bit != 0 {
            self.up_down |= bit;
        }
    }

    /// The PDU session status bitmap the UE would report (#334).
    pub fn active_pdu_sessions(&self) -> u16 {
        self.active_pdu_sessions
    }

    /// PDU session `psi` was released (#313 re-review): it has no uplink data
    /// pending any more, so its bit leaves the held Uplink data status
    /// (§5.6.1.2 names only sessions with pending data).
    pub fn on_pdu_session_released(&mut self, psi: u8) {
        let bit = uplink_data_status_bit(psi);
        self.active_pdu_sessions &= !bit;
        // #601: a released session waits for no user plane any more, and its
        // backoff goes with it.
        self.note_user_plane_restored(bit);
        if let Some(status) = self.held_uplink_data_status.as_mut() {
            *status &= !bit;
            if *status == 0 {
                self.held_uplink_data_status = None;
            }
        }
    }

    /// Registration Reject handling with the full cause table of
    /// TS 24.501 Sections 5.5.1.2.5 and 5.5.1.3.5.
    /// TS 24.501 §5.3.20.2: the 5GMM causes whose REGISTRATION REJECT or
    /// SERVICE REJECT, received without integrity protection, starts T3247.
    fn is_t3247_cause(raw_cause: u8) -> bool {
        matches!(
            raw_cause,
            3 | 6 | 7 | 11 | 12 | 13 | 15 | 27 | 31 | 36 | 62 | 72 | 73 | 80
        )
    }

    /// Start T3247 with a value drawn uniformly from 30 to 60 minutes, unless
    /// it is running (TS 24.501 §5.3.20.2, §5.4.1.3.5 2)).
    fn start_t3247(&mut self) {
        if self.timers.t3247.is_running() {
            return;
        }
        use rand::Rng;
        let secs = rand::thread_rng().gen_range(30 * 60..=60 * 60);
        self.timers.t3247.start_with_interval(secs, true);
        warn!(
            "T3247 started: {secs}s (a reject without integrity protection, TS 24.501 §5.3.20.2)"
        );
    }

    /// Whether the serving PLMN is the HPLMN. EHPLMNs are not modelled; an
    /// unknown serving TAI counts as home.
    fn in_home_plmn(&self) -> bool {
        self.current_tai_for_reject()
            .is_none_or(|tai| tai[..3] == self.identity.plmn_bcd)
    }

    /// Reset the attempt counter of the procedure a reject ended.
    fn reset_attempt_counter_for(&mut self, service: bool) {
        if service {
            self.reset_service_request_attempts();
        } else {
            self.registration_attempt_counter = 0;
        }
    }

    /// Put `tai` on the "5GS forbidden tracking areas for roaming" list and
    /// memorize it for T3247 (TS 24.501 §5.3.20.2). A TAI already there stays
    /// unmemorized: an integrity protected reject put it there, and T3247's
    /// expiry must not undo that.
    fn forbid_tai_until_t3247(&mut self, tai: [u8; 6]) {
        if Self::add_forbidden_tai(&mut self.forbidden_tais_roaming, tai) {
            self.unprotected_reject_tais.push(tai);
        }
    }

    /// TS 24.501 §5.3.20.2 1) a) ii) and 3) a): what a reject without integrity
    /// protection does in place of invalidating the USIM or forbidding the
    /// PLMN. 5U3; the 5G-GUTI, the last visited registered TAI, the TAI list and
    /// the ngKSI deleted, and the equivalent PLMNs when `delete_eplmns`; the
    /// current TAI forbidden for roaming until T3247 expires; and
    /// 5GMM-DEREGISTERED.LIMITED-SERVICE, to look for a cell in another TA. The
    /// state file keeps the event counter.
    fn bar_ta_until_t3247(&mut self, delete_eplmns: bool) -> Vec<MmOutput> {
        self.state
            .switch_update_status(UpdateStatus::RoamingNotAllowed);
        let current = self.current_tai_for_reject();
        self.delete_registration_area_context();
        let mut outs: Vec<MmOutput> = if delete_eplmns {
            self.delete_equivalent_plmns().into_iter().collect()
        } else {
            Vec::new()
        };
        if let Some(tai) = current {
            self.forbid_tai_until_t3247(tai);
        }
        self.state
            .switch_mm_state(MmSubState::DeregisteredLimitedService);
        self.persist_state();
        outs.push(self.forbidden_tais_output());
        outs
    }

    /// TS 24.501 §5.3.20.2: a REGISTRATION REJECT (`service` false) or SERVICE
    /// REJECT received without integrity protection. That is before the secure
    /// exchange, as §4.4.4.2 discards one after it. For the listed causes T3510
    /// and T3517 stop and T3247 starts. A spoofed reject then costs the UE a TA
    /// for 30 to 60 minutes, not its USIM or its PLMN:
    /// - #3, #6, #7, while the event counter is below its maximum (1) a) ii)):
    ///   the counter incremented, the attempt counter reset, and
    ///   [`Self::bar_ta_until_t3247`] in place of the USIM invalid;
    /// - #11, #36, #73 in the HPLMN (3) a)): the attempt counter reset and
    ///   the TA barred in place of the PLMN forbidden;
    /// - #62 in a REGISTRATION REJECT (8)), the "should" alternative to
    ///   discarding it: 5U3 and the current TAI forbidden until T3247
    ///   expires, in LIMITED-SERVICE (DEREGISTERED for an initial
    ///   registration, REGISTERED for an update).
    ///
    /// Returns the outputs then, and `None` when the cause's own handling
    /// applies: the other causes, the counter at its maximum, and #11, #36 or
    /// #73 outside the HPLMN.
    fn handle_unprotected_reject(
        &mut self,
        raw_cause: u8,
        cause: MmCause,
        service: bool,
    ) -> Option<Vec<MmOutput>> {
        if !Self::is_t3247_cause(raw_cause) {
            return None;
        }
        self.timers.stop(TIMER_T3510, true);
        self.timers.stop(TIMER_T3517, true);
        self.start_t3247();
        let mut outs = match raw_cause {
            3 | 6 | 7 if self.usim_invalid_events < USIM_INVALID_EVENTS_MAX => {
                self.usim_invalid_events += 1;
                warn!(
                    "#{raw_cause} without integrity protection: the TA is barred until T3247 \
                     expires, the USIM stays valid (event {} of {USIM_INVALID_EVENTS_MAX})",
                    self.usim_invalid_events
                );
                self.reset_attempt_counter_for(service);
                self.bar_ta_until_t3247(raw_cause != 7)
            }
            11 | 36 | 73 if self.in_home_plmn() => {
                warn!(
                    "#{raw_cause} without integrity protection in the HPLMN: the TA is barred \
                     until T3247 expires, the PLMN is not forbidden"
                );
                self.reset_attempt_counter_for(service);
                self.bar_ta_until_t3247(true)
            }
            62 if !service => {
                warn!("#62 without integrity protection: the TA is barred until T3247 expires");
                self.state
                    .switch_update_status(UpdateStatus::RoamingNotAllowed);
                if let Some(tai) = self.current_tai_for_reject() {
                    self.forbid_tai_until_t3247(tai);
                }
                let substate = if self.pending_is_registration_update() {
                    MmSubState::RegisteredLimitedService
                } else {
                    MmSubState::DeregisteredLimitedService
                };
                self.state.switch_mm_state(substate);
                vec![self.forbidden_tais_output()]
            }
            _ => return None,
        };
        if service {
            // 5GMM-DEREGISTERED holds no PDU sessions (§5.6.1.5).
            outs.push(MmOutput::ReleasePduSessionsLocally);
        }
        outs.push(MmOutput::RegistrationFailed(cause));
        Some(outs)
    }

    /// TS 24.501 §5.3.20.2, "Upon expiry of timer T3247":
    /// - the TAIs that rejects without integrity protection forbade are
    ///   allowed again;
    /// - the USIM is valid again while the event counter is below its
    ///   maximum;
    /// - N1 mode is re-enabled for 3GPP access;
    /// - a registration starts "if still needed". From
    ///   5GMM-DEREGISTERED.LIMITED-SERVICE or NO-SUPI that is an initial
    ///   registration, and from 5GMM-REGISTERED.LIMITED-SERVICE a mobility
    ///   update. None starts while the serving TA is still forbidden or T3346
    ///   runs.
    ///
    /// The PLMN-specific attempt counters are not kept: the forbidden PLMNs
    /// they would release are not kept across a switch-off either.
    fn handle_t3247_expiry(&mut self) -> Vec<MmOutput> {
        let mut outs = Vec::new();
        let tais = std::mem::take(&mut self.unprotected_reject_tais);
        if !tais.is_empty() {
            self.forbidden_tais_roaming.retain(|t| !tais.contains(t));
            self.forbidden_tais_service.retain(|t| !tais.contains(t));
            outs.push(self.forbidden_tais_output());
        }
        if self.usim_invalid && self.usim_invalid_events < USIM_INVALID_EVENTS_MAX {
            info!("T3247 expired: the USIM is valid for 5GS services again");
            self.usim_invalid = false;
        }
        self.n1_mode_disabled = false;
        if self.usim_invalid || self.serving_tai_forbidden() || self.timers.t3346.is_running() {
            return outs;
        }
        let reg_type = match self.state.mm_substate() {
            MmSubState::DeregisteredLimitedService | MmSubState::DeregisteredNoSupi => {
                RegistrationType::InitialRegistration
            }
            MmSubState::RegisteredLimitedService => RegistrationType::MobilityRegistrationUpdating,
            _ => return outs,
        };
        info!("T3247 expired: registering again ({reg_type:?})");
        outs.extend(self.build_and_send_registration(reg_type));
        outs
    }

    fn handle_registration_reject(&mut self, plain: &[u8], protected: bool) -> Vec<MmOutput> {
        let rej = match RegistrationReject::decode(&mut &plain[3..]) {
            Ok(rej) => rej,
            Err(e) => {
                warn!("Failed to decode Registration Reject: {e:?}");
                return self.send_invalid_mandatory_information_status();
            }
        };
        let cause = rej.mm_cause.value;
        warn!("Registration Reject: cause {:?} (#{})", cause, cause as u8);

        self.timers.stop(TIMER_T3510, true);
        self.timers.stop(TIMER_T3516, true);
        self.res_star = None;
        if let Some(t3502_byte) = rej.t3502_value {
            self.t3502_value = Some(GprsTimer3::from_byte(t3502_byte));
        }
        if !protected {
            let raw_cause = plain.get(3).copied().unwrap_or(0);
            if let Some(outs) = self.handle_unprotected_reject(raw_cause, cause, false) {
                return outs;
            }
        }
        // A REGISTRATION REJECT may carry the rejected NSSAI too
        // (TS 24.501 §8.2.7). Storing it matters most here: the registration
        // that failed is the one whose requested NSSAI should not be repeated.
        if let Some(ref nssai) = rej.rejected_nssai {
            self.store_rejected_nssai(nssai);
        }

        match cause {
            // TS 24.501 §5.5.1.2.5, §5.5.1.3.5 #3, #6, #7: 5U3, the 5G-GUTI,
            // the last visited registered TAI, the TAI list and the ngKSI
            // deleted, the USIM invalid for 5GS services, the list of
            // equivalent PLMNs deleted, and 5GMM-DEREGISTERED.NO-SUPI, the
            // substate of a UE whose USIM is considered invalid
            // (§5.1.3.2.1.3.6, #685). Before, it entered the primary
            // 5GMM-DEREGISTERED and kept the last visited registered TAI and the
            // equivalent PLMNs.
            MmCause::IllegalUe | MmCause::IllegalMe | MmCause::FiveGsServicesNotAllowed => {
                self.state
                    .switch_update_status(UpdateStatus::RoamingNotAllowed);
                self.delete_registration_area_context();
                self.usim_invalid = true;
                // §5.5.1.2.5: an integrity checked one sets the §5.3.20.2 event
                // counter to its maximum, so T3247 cannot revalidate the USIM.
                if protected {
                    self.usim_invalid_events = USIM_INVALID_EVENTS_MAX;
                }
                self.persist_state();
                let mut outs: Vec<MmOutput> = self.delete_equivalent_plmns().into_iter().collect();
                self.state.switch_mm_state(MmSubState::DeregisteredNoSupi);
                outs.push(MmOutput::RegistrationFailed(cause));
                outs
            }
            // #11: also the last visited registered TAI and the list of
            // equivalent PLMNs (§5.5.1.2.5, #685).
            MmCause::PlmnNotAllowed => {
                self.state
                    .switch_update_status(UpdateStatus::RoamingNotAllowed);
                self.delete_registration_area_context();
                let mut outs: Vec<MmOutput> = self.delete_equivalent_plmns().into_iter().collect();
                self.forbidden_plmns.push(self.identity.plmn_bcd);
                self.registration_attempt_counter = 0;
                self.state
                    .switch_mm_state(MmSubState::DeregisteredPlmnSearch);
                outs.extend([
                    MmOutput::PlmnSearchNeeded,
                    MmOutput::RegistrationFailed(cause),
                ]);
                outs
            }
            // #12, #13 and #15 (initial registration) forbid "the current TAI":
            // the serving cell's, as for an update (#667) and a SERVICE REJECT.
            // Before, `current_tai`, the first TAI of the stored list, which an
            // initial registration may not have, so no TA was forbidden (#685).
            // The last visited registered TAI goes too (§5.5.1.2.5).
            MmCause::TrackingAreaNotAllowed => {
                self.state
                    .switch_update_status(UpdateStatus::RoamingNotAllowed);
                let current = self.current_tai_for_reject();
                self.delete_registration_area_context();
                if let Some(tai) = current {
                    Self::add_forbidden_tai(&mut self.forbidden_tais_service, tai);
                }
                self.registration_attempt_counter = 0;
                self.state
                    .switch_mm_state(MmSubState::DeregisteredLimitedService);
                vec![
                    self.forbidden_tais_output(),
                    MmOutput::RegistrationFailed(cause),
                ]
            }
            MmCause::RoamingNotAllowedInTa => {
                self.state
                    .switch_update_status(UpdateStatus::RoamingNotAllowed);
                let current = self.current_tai_for_reject();
                self.delete_registration_area_context();
                let mut outs: Vec<MmOutput> = self.delete_equivalent_plmns().into_iter().collect();
                if let Some(tai) = current {
                    Self::add_forbidden_tai(&mut self.forbidden_tais_roaming, tai);
                }
                self.registration_attempt_counter = 0;
                self.state
                    .switch_mm_state(MmSubState::DeregisteredPlmnSearch);
                outs.extend([
                    self.forbidden_tais_output(),
                    MmOutput::PlmnSearchNeeded,
                    MmOutput::RegistrationFailed(cause),
                ]);
                outs
            }
            // TS 24.501 §5.5.1.3.5 #15: a mobility or periodic registration
            // update rejected so leaves the UE registered (#667): 5U3, the
            // attempt counter reset, the current TAI on the "5GS forbidden
            // tracking areas for roaming" list and out of the stored TAI list,
            // and 5GMM-REGISTERED.LIMITED-SERVICE, from which the UE looks for a
            // suitable cell in another TA. The REGISTRATION REJECT's forbidden
            // TAI IE is not decoded, so the current TAI is always stored. It is
            // the serving cell's, as for a SERVICE REJECT #15. The 5G-GUTI and
            // the security contexts stay: the UE does not leave
            // 5GMM-REGISTERED (§4.4.2.1.1 g)). Before, it entered
            // 5GMM-DEREGISTERED.LIMITED-SERVICE, as for an initial registration.
            MmCause::NoSuitableCellsInTa if self.pending_is_registration_update() => {
                self.state
                    .switch_update_status(UpdateStatus::RoamingNotAllowed);
                if let Some(tai) = self.current_tai_for_reject() {
                    Self::add_forbidden_tai(&mut self.forbidden_tais_roaming, tai);
                    self.remove_tai_from_tai_list(&tai);
                }
                self.registration_attempt_counter = 0;
                self.state
                    .switch_mm_state(MmSubState::RegisteredLimitedService);
                vec![
                    self.forbidden_tais_output(),
                    MmOutput::RegistrationFailed(cause),
                ]
            }
            // §5.5.1.2.5 #15: 5U3, the last visited registered TAI, the TAI
            // list, and (a single-access UE) the 5G-GUTI and the ngKSI deleted,
            // the current TAI forbidden for roaming, the attempt counter reset,
            // 5GMM-DEREGISTERED.LIMITED-SERVICE (#685). Before, nothing was
            // deleted.
            MmCause::NoSuitableCellsInTa => {
                self.state
                    .switch_update_status(UpdateStatus::RoamingNotAllowed);
                let current = self.current_tai_for_reject();
                self.delete_registration_area_context();
                if let Some(tai) = current {
                    Self::add_forbidden_tai(&mut self.forbidden_tais_roaming, tai);
                }
                self.registration_attempt_counter = 0;
                self.state
                    .switch_mm_state(MmSubState::DeregisteredLimitedService);
                vec![
                    self.forbidden_tais_output(),
                    MmOutput::RegistrationFailed(cause),
                ]
            }
            MmCause::Congestion => {
                // TS 24.501 5.5.1.2.5 #22: start T3346 with the signalled
                // value; without a usable value treat as abnormal case.
                // §5.5.1.3.5 #22: for a mobility or periodic update the UE stays
                // registered, in 5GMM-REGISTERED.ATTEMPTING-REGISTRATION-UPDATE
                // (#277).
                let secs = rej.t3346_value.map(gprs_timer2_seconds).unwrap_or(0);
                if secs > 0 {
                    self.state.switch_update_status(UpdateStatus::NotUpdated);
                    self.registration_attempt_counter = 0;
                    self.timers
                        .start_with_timer2(TIMER_T3346, GprsTimer2::new(secs), true);
                    self.state
                        .switch_mm_state(if self.pending_is_registration_update() {
                            MmSubState::RegisteredAttemptingRegistrationUpdate
                        } else {
                            MmSubState::DeregisteredAttemptingRegistration
                        });
                    info!("T3346 (congestion backoff) started: {secs}s");
                    vec![MmOutput::RegistrationFailed(cause)]
                } else {
                    self.abnormal_registration_failure()
                }
            }
            MmCause::N1ModeNotAllowed => {
                self.state
                    .switch_update_status(UpdateStatus::RoamingNotAllowed);
                self.delete_registration_context();
                self.n1_mode_disabled = true;
                self.state.switch_mm_state(MmSubState::Deregistered);
                vec![MmOutput::RegistrationFailed(cause)]
            }
            // §5.5.1.3.5 #62: the update is aborted, 5U2 NOT UPDATED,
            // 5GMM-REGISTERED.ATTEMPTING-REGISTRATION-UPDATE, the attempt
            // counter reset (#667). The allowed NSSAI stays: with an S-NSSAI of
            // it not rejected, the UE may start a new update requesting it. The
            // rejected NSSAI was stored above. Before, the UE deleted its allowed
            // NSSAI and entered 5GMM-DEREGISTERED.LIMITED-SERVICE.
            //
            // Sub-case 2) i): with every S-NSSAI of the allowed and the
            // configured NSSAI rejected, one of them for the current
            // registration area, an integrity protected reject forbids the
            // registration area's TAIs for roaming (the current TAI alone when
            // the reject came from outside it) and the UE enters
            // 5GMM-REGISTERED.LIMITED-SERVICE to look for a cell in another TA.
            // An unprotected reject does not get here: §5.3.20.2 8) takes it
            // first (`handle_unprotected_reject`). The check keeps the arm
            // right on its own.
            MmCause::NoNetworkSlicesAvailable if self.pending_is_registration_update() => {
                self.state.switch_update_status(UpdateStatus::NotUpdated);
                self.registration_attempt_counter = 0;
                if protected && self.every_s_nssai_rejected_one_for_the_area() {
                    let ra = self.tai_list.as_deref().map(tai_list_entries);
                    let forbid = match (self.current_tai_for_reject(), ra) {
                        (Some(current), Some(ra)) if ra.contains(&current) => ra,
                        (Some(current), _) => vec![current],
                        (None, ra) => ra.unwrap_or_default(),
                    };
                    for tai in forbid {
                        Self::add_forbidden_tai(&mut self.forbidden_tais_roaming, tai);
                    }
                    self.state
                        .switch_mm_state(MmSubState::RegisteredLimitedService);
                    return vec![
                        self.forbidden_tais_output(),
                        MmOutput::RegistrationFailed(cause),
                    ];
                }
                self.state
                    .switch_mm_state(MmSubState::RegisteredAttemptingRegistrationUpdate);
                vec![MmOutput::RegistrationFailed(cause)]
            }
            // §5.5.1.2.5 #62: the initial registration is aborted, 5U2 NOT
            // UPDATED, the attempt counter reset, and
            // 5GMM-DEREGISTERED.ATTEMPTING-REGISTRATION (or PLMN-SEARCH). The
            // allowed NSSAI stays: with an S-NSSAI of it or of the configured
            // NSSAI not rejected, the UE may register again requesting it. The
            // rejected NSSAI was stored above (#685). Before, the UE deleted its
            // allowed NSSAI and entered 5GMM-DEREGISTERED.LIMITED-SERVICE with
            // its update status unchanged.
            //
            // Sub-case 2) i) (and its "neither allowed nor configured NSSAI"
            // twin, the configured NSSAI here being the configured one): with
            // every S-NSSAI rejected, one of them for the current registration
            // area, an integrity protected reject forbids the current TAI for
            // roaming and the UE enters 5GMM-DEREGISTERED.LIMITED-SERVICE to
            // look for a cell in another TA. An unprotected reject does not get
            // here: §5.3.20.2 8) takes it first. The check keeps the arm right
            // on its own.
            MmCause::NoNetworkSlicesAvailable => {
                self.state.switch_update_status(UpdateStatus::NotUpdated);
                self.registration_attempt_counter = 0;
                if protected && self.every_s_nssai_rejected_one_for_the_area() {
                    if let Some(tai) = self.current_tai_for_reject() {
                        Self::add_forbidden_tai(&mut self.forbidden_tais_roaming, tai);
                    }
                    self.state
                        .switch_mm_state(MmSubState::DeregisteredLimitedService);
                    return vec![
                        self.forbidden_tais_output(),
                        MmOutput::RegistrationFailed(cause),
                    ];
                }
                self.state
                    .switch_mm_state(MmSubState::DeregisteredAttemptingRegistration);
                vec![MmOutput::RegistrationFailed(cause)]
            }
            MmCause::Non3gppAccessTo5gcnNotAllowed => {
                // #72 applies to non-3GPP access; over 3GPP access this is
                // an abnormal case (TS 24.501 5.5.1.2.7)
                self.abnormal_registration_failure()
            }
            MmCause::ServingNetworkNotAuthorized => {
                self.state
                    .switch_update_status(UpdateStatus::RoamingNotAllowed);
                self.delete_registration_context();
                self.forbidden_plmns.push(self.identity.plmn_bcd);
                self.registration_attempt_counter = 0;
                self.state
                    .switch_mm_state(MmSubState::DeregisteredPlmnSearch);
                vec![
                    MmOutput::PlmnSearchNeeded,
                    MmOutput::RegistrationFailed(cause),
                ]
            }
            MmCause::TemporarilyNotAuthorizedForSnpn => {
                self.delete_registration_context();
                self.snpn_temporarily_forbidden = true;
                self.registration_attempt_counter = 0;
                self.state
                    .switch_mm_state(MmSubState::DeregisteredPlmnSearch);
                vec![
                    MmOutput::PlmnSearchNeeded,
                    MmOutput::RegistrationFailed(cause),
                ]
            }
            // TS 24.501 §5.5.1.3.5: a MOBILITY or PERIODIC registration rejected
            // with #9 / #10 (a restarted AMF that has no context for this UE)
            // deletes the 5G-GUTI and starts an initial registration. It used to
            // fall through to the abnormal case, which retried the same GUTI five
            // times and then waited out T3502.
            MmCause::UeIdentityCannotBeDerived | MmCause::ImplicitlyDeregistered
                if self.pending_reg_type != RegistrationType::InitialRegistration
                    && self.pending_reg_type != RegistrationType::EmergencyRegistration =>
            {
                self.state.switch_update_status(UpdateStatus::NotUpdated);
                self.delete_registration_context();
                self.registration_attempt_counter = 0;
                self.state
                    .switch_mm_state(MmSubState::DeregisteredNormalService);
                self.reregister_after_identity_loss()
            }
            MmCause::PermanentlyNotAuthorizedForSnpn => {
                self.delete_registration_context();
                self.snpn_permanently_forbidden = true;
                self.registration_attempt_counter = 0;
                self.state
                    .switch_mm_state(MmSubState::DeregisteredPlmnSearch);
                vec![
                    MmOutput::PlmnSearchNeeded,
                    MmOutput::RegistrationFailed(cause),
                ]
            }
            _ => self.abnormal_registration_failure(),
        }
    }

    /// The network lost this UE's identity (#9 / #10): the UE is now
    /// 5GMM-DEREGISTERED, which holds no PDU sessions, so they are released
    /// locally BEFORE the new initial registration (TS 24.501 §5.6.1.5,
    /// §5.5.1.3.5). The default sessions then come back after the Registration
    /// Accept, the #272 path.
    ///
    /// Keeping them was the devtest1 failure after an AMF restart: the new AMF
    /// had no SM context for PSI 1, traffic only flowed on the untouched old
    /// tunnels, and the first Service Request that tried to re-activate PSI 1
    /// (after a gNB restart) found nothing to activate.
    fn reregister_after_identity_loss(&mut self) -> Vec<MmOutput> {
        let mut outs = vec![MmOutput::ReleasePduSessionsLocally];
        outs.extend(self.build_and_send_registration(RegistrationType::InitialRegistration));
        outs
    }

    /// Abnormal registration failure (TS 24.501 Section 5.5.1.2.7):
    /// increment the attempt counter; below the limit retry via T3511,
    /// at the limit fall back to T3502.
    ///
    /// A mobility or periodic registration update follows §5.5.1.3.7 instead
    /// (nextgsim #277): the UE stays registered.
    fn abnormal_registration_failure(&mut self) -> Vec<MmOutput> {
        if self.pending_is_registration_update() {
            return self.abnormal_registration_update_failure();
        }
        // §5.5.1.2.7: "incremented, unless it was already set to 5"
        if self.registration_attempt_counter < MAX_REGISTRATION_ATTEMPTS {
            self.registration_attempt_counter += 1;
        }
        if self.registration_attempt_counter < MAX_REGISTRATION_ATTEMPTS {
            info!(
                "Registration attempt {} of {} failed; starting T3511",
                self.registration_attempt_counter, MAX_REGISTRATION_ATTEMPTS
            );
            self.state
                .switch_mm_state(MmSubState::DeregisteredAttemptingRegistration);
            self.timers.start(TIMER_T3511, true);
            Vec::new()
        } else {
            warn!(
                "Registration attempt counter reached {}; deleting the registration context, \
                 starting T3502",
                MAX_REGISTRATION_ATTEMPTS
            );
            // §5.5.1.2.7, counter equal to 5: delete the TAI list and the last
            // visited registered TAI and, for a UE not registered over both
            // accesses (this one is single access), the 5G-GUTI, the ngKSI and
            // the list of equivalent PLMNs (#343). Kept, the T3502 retry
            // presented the identity the network had failed on five times.
            // `delete_registration_context` also removes the stored copy
            // (Annex C.1).
            self.delete_registration_context();
            self.current_tai = None;
            self.state.switch_update_status(UpdateStatus::NotUpdated);
            self.state
                .switch_mm_state(MmSubState::DeregisteredAttemptingRegistration);
            // A network T3502 of zero starts a zero-length timer, which expires
            // on the next tick: "the actions defined for the expiry of the
            // timer T3502".
            if let Some(timer3) = self.t3502_value {
                self.timers.start_with_timer3(TIMER_T3502, timer3, true);
            } else {
                self.timers.start(TIMER_T3502, true);
            }
            if self.equivalent_plmns.is_empty() {
                Vec::new()
            } else {
                self.equivalent_plmns.clear();
                vec![MmOutput::EquivalentPlmnsUpdated(Vec::new())]
            }
        }
    }

    /// Abnormal failure of a mobility or periodic registration update
    /// (TS 24.501 §5.5.1.3.7). Below the attempt limit, T3511 runs. The UE
    /// re-enters 5GMM-REGISTERED.NORMAL-SERVICE when its update status is still
    /// 5U1 UPDATED and the current TAI is in its TAI list. Otherwise it goes to
    /// 5U2 NOT UPDATED and 5GMM-REGISTERED.ATTEMPTING-REGISTRATION-UPDATE. At
    /// the limit: T3502, 5U2, ATTEMPTING-REGISTRATION-UPDATE.
    ///
    /// "The TAI is in the list" is the serving cell's TAI, which RRC reports on
    /// every cell change, against the stored TAI list.
    fn abnormal_registration_update_failure(&mut self) -> Vec<MmOutput> {
        if self.registration_attempt_counter < MAX_REGISTRATION_ATTEMPTS {
            self.registration_attempt_counter += 1;
        }
        if self.registration_attempt_counter < MAX_REGISTRATION_ATTEMPTS {
            if self.serving_tai_in_tai_list() && self.state.update_status() == UpdateStatus::Updated
            {
                self.state
                    .switch_mm_state(MmSubState::RegisteredNormalService);
            } else {
                self.state.switch_update_status(UpdateStatus::NotUpdated);
                self.state
                    .switch_mm_state(MmSubState::RegisteredAttemptingRegistrationUpdate);
            }
            info!(
                "Registration update attempt {} of {} failed; {}, starting T3511",
                self.registration_attempt_counter,
                MAX_REGISTRATION_ATTEMPTS,
                self.state.mm_substate()
            );
            self.timers.start(TIMER_T3511, true);
        } else {
            warn!(
                "Registration attempt counter reached {}; starting T3502",
                MAX_REGISTRATION_ATTEMPTS
            );
            self.state.switch_update_status(UpdateStatus::NotUpdated);
            self.state
                .switch_mm_state(MmSubState::RegisteredAttemptingRegistrationUpdate);
            // A network T3502 of zero starts a zero-length timer, which expires
            // on the next tick: "the actions defined for the expiry of the timer
            // T3502", as §5.5.1.3.7 asks.
            if let Some(timer3) = self.t3502_value {
                self.timers.start_with_timer3(TIMER_T3502, timer3, true);
            } else {
                self.timers.start(TIMER_T3502, true);
            }
            // §5.5.1.3.7: at 5 attempts the list of equivalent PLMNs goes too
            // (single access: never registered over both accesses).
            if !self.equivalent_plmns.is_empty() {
                self.equivalent_plmns.clear();
                return vec![MmOutput::EquivalentPlmnsUpdated(Vec::new())];
            }
        }
        Vec::new()
    }

    /// [`Self::delete_registration_context`], and the last visited registered
    /// TAI with it, as the reject causes that list both ask (TS 24.501
    /// §5.5.1.2.5 #3, #6, #7, #11, #12, #13, #15; §5.4.1.3.5, #685).
    fn delete_registration_area_context(&mut self) {
        self.delete_registration_context();
        self.current_tai = None;
    }

    /// Delete the list of equivalent PLMNs, and tell main.rs when there was
    /// one (TS 24.501 §5.5.1.2.5 #3, #6, #7, #11, #13; §5.4.1.3.5, #685).
    fn delete_equivalent_plmns(&mut self) -> Option<MmOutput> {
        if self.equivalent_plmns.is_empty() {
            return None;
        }
        self.equivalent_plmns.clear();
        Some(MmOutput::EquivalentPlmnsUpdated(Vec::new()))
    }

    /// Delete the stored registration context (5G-GUTI, TAI list, ngKSI)
    fn delete_registration_context(&mut self) {
        self.stored_guti = None;
        self.tai_list = None;
        // De-registered: no session has uplink waiting for a service request,
        // nor a user plane to re-establish (#601).
        self.held_uplink_data_status = None;
        self.clear_user_plane_state();
        self.registration_uplink_data_status = None;
        self.sec.reset();
        // A partial native context goes with the ngKSI and keys (#637).
        self.partial_native = None;
        // TS 24.501 Annex C.1: the stored copy goes with the in-memory one.
        // Leaving the file behind would mean a restart presents a 5G-GUTI and a
        // security context the network has just told this UE to forget -- which
        // is worse than not persisting at all, because the UE would look
        // registered to itself and be rejected on every attempt.
        if let Some(ref path) = self.state_file {
            if let Err(e) = UeStateSnapshot::remove(path) {
                warn!(
                    "registration context deleted but stored state at {} survives ({e}): a \
                     restart may present a stale 5G-GUTI",
                    path.display()
                );
            }
        }
    }

    // ========================================================================
    // Authentication procedure (TS 24.501 Section 5.4.1, TS 33.501 6.1.3)
    // ========================================================================

    fn handle_authentication_request(&mut self, plain: &[u8]) -> Vec<MmOutput> {
        let req = match AuthenticationRequest::decode(&mut &plain[3..]) {
            Ok(req) => req,
            Err(e) => {
                warn!("Failed to decode Authentication Request: {e:?}");
                return self.send_invalid_mandatory_information_status();
            }
        };

        // A new authentication request stops T3520 (TS 24.501 5.4.1.3.6 h)
        self.timers.stop(TIMER_T3520, true);

        // The network-signalled ABBA is an input to this authentication's KAMF
        // (TS 33.501 Annex A.7). It belongs to the new context, kept with it
        // only once the challenge is accepted: a failed authentication leaves
        // the context in use as it was (#637).
        let abba = req.abba.value.clone();

        let (rand_ie, autn_ie) = match (&req.rand, &req.autn) {
            (Some(r), Some(a)) => (r, a),
            _ => {
                // EAP-AKA' primary auth (TS 24.501 5.4.1.2, TS 33.501 6.1.3.1):
                // RAND/AUTN are carried inside the EAP-Request/AKA'-Challenge.
                if let Some(ref eap_ie) = req.eap_message {
                    return self.handle_eap_aka_prime_challenge(&eap_ie.data, req.ng_ksi, abba);
                }
                warn!("Authentication Request without RAND/AUTN and without EAP message: ignored");
                return Vec::new();
            }
        };
        let rand = &rand_ie.value;
        let autn = &autn_ie.value;
        if autn.len() != 16 {
            warn!("AUTN has invalid length {} (expected 16)", autn.len());
            return self.send_authentication_failure(MmCause::MacFailure, None);
        }

        let m = Milenage::new(&self.identity.k, &self.identity.opc);
        let ak = m.f5(rand);

        // AUTN = (SQN xor AK) || AMF || MAC
        let mut sqn_xor_ak = [0u8; 6];
        sqn_xor_ak.copy_from_slice(&autn[0..6]);
        let mut amf_autn = [0u8; 2];
        amf_autn.copy_from_slice(&autn[6..8]);
        let mac_autn = &autn[8..16];

        let mut sqn = [0u8; 6];
        for i in 0..6 {
            sqn[i] = sqn_xor_ak[i] ^ ak[i];
        }

        // 1) MAC check (TS 24.501 5.4.1.3.6 c: cause #20)
        let expected_mac = m.f1(rand, &sqn, &amf_autn);
        if expected_mac != mac_autn {
            warn!(
                "AUTN MAC failure: expected {:02x?}, got {:02x?}",
                expected_mac, mac_autn
            );
            self.auth_failure_count += 1;
            let mut outs = self.send_authentication_failure(MmCause::MacFailure, None);
            if self.auth_failure_count >= MAX_AUTH_FAILURES {
                // TS 24.501 5.4.1.3.7: after the third consecutive failure
                // the UE may treat the network as failed and reselect
                warn!("{MAX_AUTH_FAILURES} consecutive authentication failures: network considered invalid");
                outs.push(MmOutput::PlmnSearchNeeded);
            }
            return outs;
        }
        // Log the success case too. This is where the UE decides the network
        // proved knowledge of K (TS 33.501 §6.1.3.2), so it is as diagnostic as
        // the failure branch above -- and previously only failures were visible,
        // leaving a successful authentication with no positive marker.
        info!("AUTN MAC verified");

        // 2) AMF separation bit check (TS 33.501 6.1.3.2: bit must be 1
        // for 5G authentication; cause #26 otherwise)
        if amf_autn[0] & 0x80 == 0 {
            warn!("AMF separation bit not set: non-5G authentication unacceptable");
            self.auth_failure_count += 1;
            return self
                .send_authentication_failure(MmCause::Non5gAuthenticationUnacceptable, None);
        }

        // 3) SQN range check (TS 33.102 Annex C.2: cause #21 with AUTS)
        if !self.sqn_in_range(&sqn) {
            warn!(
                "SQN out of range (received {:02x?}, SQN_MS {:02x?}): synch failure",
                sqn, self.sqn_ms
            );
            self.auth_failure_count += 1;
            let auts = self.compute_auts(&m, rand);
            return self.send_authentication_failure(MmCause::SynchFailure, Some(auts));
        }

        // Authentication accepted
        self.sqn_ms = sqn;
        self.auth_failure_count = 0;

        let res = m.f2(rand);
        let ck = m.f3(rand);
        let ik = m.f4(rand);

        let sn_name = self.identity.sn_name.as_bytes();
        let res_star = derive_res_star(&ck, &ik, sn_name, rand, &res);
        self.res_star = Some(res_star);
        // TS 24.501 5.4.1.3.3: RES* is kept while T3516 runs
        self.timers.start(TIMER_T3516, true);

        // Key hierarchy (TS 33.501 Annex A): KAUSF -> KSEAF -> KAMF with
        // the received ABBA and the UE's SUPI
        let kausf = derive_kausf(&ck, &ik, sn_name, &sqn_xor_ak);
        let kseaf = derive_kseaf(&kausf, sn_name);
        let kamf = derive_kamf(&kseaf, self.identity.supi.as_bytes(), &abba);
        self.keep_new_native_context(req.ng_ksi, &abba, &kausf, &kseaf, &kamf);

        info!(
            "5G-AKA succeeded: RES* computed, key hierarchy derived (ABBA {:02x?}, ngKSI {})",
            abba, req.ng_ksi.ksi
        );

        let response = AuthenticationResponse::with_res_star(res_star.to_vec());
        let mut pdu = Vec::new();
        response.encode(&mut pdu);
        let pdu = self.protect_if_active(pdu);
        info!(
            "Sending Authentication Response (RES* {} bytes)",
            res_star.len()
        );
        vec![MmOutput::SendNasPdu(pdu)]
    }

    /// EAP-AKA' primary authentication (TS 24.501 5.4.1.2, TS 33.501 6.1.3.1,
    /// RFC 9048): called when an AUTHENTICATION REQUEST carries the EAP-message
    /// IE instead of RAND/AUTN. Extracts AT_RAND/AT_AUTN/AT_KDF_INPUT from the
    /// EAP-Request/AKA'-Challenge, verifies the AUTN MAC, checks the SQN, builds
    /// an EAP-Response/AKA'-Challenge with AT_RES and AT_MAC, and derives the
    /// KAUSF/KSEAF/KAMF key hierarchy.
    fn handle_eap_aka_prime_challenge(
        &mut self,
        eap_bytes: &[u8],
        ng_ksi: NasKeySetIdentifier,
        abba: Vec<u8>,
    ) -> Vec<MmOutput> {
        use nextgsim_crypto::eap_aka_prime::run_eap_aka_prime;
        use nextgsim_crypto::kdf::hmac_sha256;
        use nextgsim_nas::{
            decode_eap, encode_eap_to_vec, Eap, EapAkaPrime, EapAkaSubType, EapCode,
        };

        let Ok(eap) = decode_eap(&mut &eap_bytes[..]) else {
            warn!("EAP-AKA': failed to decode EAP message");
            return Vec::new();
        };
        let Eap::AkaPrime(ch) = eap else {
            warn!("EAP-AKA': EAP message is not AKA'");
            return Vec::new();
        };
        if ch.sub_type != EapAkaSubType::AkaChallenge {
            warn!("EAP-AKA': expected AKA-Challenge, got {:?}", ch.sub_type);
            return Vec::new();
        }
        let (Some(rand_v), Some(autn_v), Some(net_name)) = (
            ch.attributes.get_rand(),
            ch.attributes.get_autn(),
            ch.attributes.get_kdf_input(),
        ) else {
            warn!("EAP-AKA' Challenge missing AT_RAND/AT_AUTN/AT_KDF_INPUT");
            return Vec::new();
        };
        if rand_v.len() != 16 || autn_v.len() != 16 {
            warn!(
                "EAP-AKA' RAND/AUTN length mismatch: rand={}, autn={}",
                rand_v.len(),
                autn_v.len()
            );
            return Vec::new();
        }
        let mut rand = [0u8; 16];
        rand.copy_from_slice(&rand_v);
        let autn = &autn_v;

        let m = Milenage::new(&self.identity.k, &self.identity.opc);
        let ak = m.f5(&rand);
        let mut sqn = [0u8; 6];
        for i in 0..6 {
            sqn[i] = autn[i] ^ ak[i];
        }
        let mut amf_autn = [0u8; 2];
        amf_autn.copy_from_slice(&autn[6..8]);
        let mac_autn = &autn[8..16];

        if m.f1(&rand, &sqn, &amf_autn) != mac_autn {
            warn!("EAP-AKA' AUTN MAC failure");
            let rej = EapAkaPrime::authentication_reject(EapCode::Response, ch.id);
            let resp =
                AuthenticationResponse::with_eap_message(encode_eap_to_vec(&Eap::AkaPrime(rej)));
            let mut pdu = Vec::new();
            resp.encode(&mut pdu);
            return vec![MmOutput::SendNasPdu(self.protect_if_active(pdu))];
        }

        if !self.sqn_in_range(&sqn) {
            warn!(
                "EAP-AKA' SQN out of range (received {:02x?}, SQN_MS {:02x?}): synch failure",
                sqn, self.sqn_ms
            );
            let auts = self.compute_auts(&m, &rand);
            let mut sync = EapAkaPrime::synchronization_failure(EapCode::Response, ch.id);
            sync.attributes.put_auts(auts);
            let resp =
                AuthenticationResponse::with_eap_message(encode_eap_to_vec(&Eap::AkaPrime(sync)));
            let mut pdu = Vec::new();
            resp.encode(&mut pdu);
            return vec![MmOutput::SendNasPdu(self.protect_if_active(pdu))];
        }

        self.sqn_ms = sqn;
        let res = m.f2(&rand);
        let ck = m.f3(&rand);
        let ik = m.f4(&rand);

        // SQN xor AK is the first 6 octets of AUTN (before MAC computation)
        let mut sqn_xor_ak = [0u8; 6];
        sqn_xor_ak.copy_from_slice(&autn[0..6]);

        let (keys, kausf) = run_eap_aka_prime(
            &ck,
            &ik,
            &net_name,
            &sqn_xor_ak,
            self.identity.supi.as_bytes(),
        );

        // Build EAP-Response/AKA'-Challenge with AT_RES and AT_MAC (RFC 9048 §9.4)
        let mut resp_eap = EapAkaPrime::new(EapCode::Response, ch.id, EapAkaSubType::AkaChallenge);
        resp_eap.attributes.put_res(&res);
        resp_eap.attributes.put_mac(&[0u8; 16]); // placeholder for MAC computation
        let mut eap_msg = Eap::AkaPrime(resp_eap);
        // MAC covers the full EAP packet with AT_MAC zeroed, keyed by K_aut (RFC 9048 §6.3)
        let full_mac = hmac_sha256(&keys.k_aut, &encode_eap_to_vec(&eap_msg));
        if let Eap::AkaPrime(ref mut a) = eap_msg {
            a.attributes.replace_mac(&full_mac[..16]);
        }
        let eap_response = encode_eap_to_vec(&eap_msg);

        let kseaf = derive_kseaf(&kausf, &net_name);
        let kamf = derive_kamf(&kseaf, self.identity.supi.as_bytes(), &abba);
        self.keep_new_native_context(ng_ksi, &abba, &kausf, &kseaf, &kamf);
        self.auth_failure_count = 0;

        info!(
            "EAP-AKA' challenge accepted; EAP-Response/AKA'-Challenge built, key hierarchy derived"
        );
        let resp = AuthenticationResponse::with_eap_message(eap_response);
        let mut pdu = Vec::new();
        resp.encode(&mut pdu);
        vec![MmOutput::SendNasPdu(self.protect_if_active(pdu))]
    }

    /// Keep the 5G NAS security context a successful primary authentication
    /// created (TS 24.501 §5.4.1.3.3 for 5G AKA, §5.4.1.2.2 for EAP-AKA'): a
    /// partial native context identified by the AUTHENTICATION REQUEST's
    /// ngKSI, holding the new KAUSF, KSEAF and KAMF and the ABBA the KAMF was
    /// derived with.
    ///
    /// While a context is in use the new one is kept beside it in
    /// [`Self::partial_native`] (§4.4.2.1.1 a)), and the context in use goes on
    /// protecting every NAS message, this AUTHENTICATION RESPONSE included. With
    /// none in use the new context is written into `sec`, as before #637.
    /// Either way it replaces an earlier non-current context (§4.4.2.1.1,
    /// limit a)).
    fn keep_new_native_context(
        &mut self,
        ng_ksi: NasKeySetIdentifier,
        abba: &[u8],
        kausf: &[u8; 32],
        kseaf: &[u8; 32],
        kamf: &[u8; 32],
    ) {
        let in_use = self.sec.is_active();
        let ctx = if in_use {
            self.partial_native.insert(NasSecurityContext::new_3gpp())
        } else {
            self.partial_native = None;
            &mut self.sec
        };
        ctx.keys_mut().set_kausf(kausf);
        ctx.keys_mut().set_kseaf(kseaf);
        ctx.keys_mut().set_kamf(kamf);
        ctx.keys_mut().abba = abba.to_vec();
        ctx.set_nas_ksi(ng_ksi);
        ctx.begin_establishing();
        if in_use {
            info!(
                "New partial native 5G NAS security context (ngKSI {}) kept beside the one in \
                 use (ngKSI {}) until a Security Mode Command takes it into use \
                 (TS 24.501 §4.4.2.1.1)",
                ng_ksi.ksi,
                self.sec.ng_ksi()
            );
        } else {
            self.abba = abba.to_vec();
        }
    }

    /// SQN acceptance check (TS 33.102 Annex C.2.1): the received SQN must
    /// be greater than the highest previously accepted SQN and within the
    /// wrap-around window delta.
    fn sqn_in_range(&self, sqn: &[u8; 6]) -> bool {
        let received = sqn_to_u64(sqn);
        let current = sqn_to_u64(&self.sqn_ms);
        received > current && (received - current) < SQN_DELTA
    }

    /// Compute the AUTS resynchronisation parameter
    /// (TS 33.102 Section 6.3.3): AUTS = (SQN_MS xor AK*) || MAC-S with
    /// AK* = f5*(RAND) and MAC-S = f1*(K, RAND, SQN_MS, AMF*) where AMF*
    /// is all zeros (TS 33.102 Annex C.2.2).
    fn compute_auts(&self, m: &Milenage, rand: &[u8; 16]) -> Vec<u8> {
        let ak_star = m.f5_star(rand);
        let amf_star = [0u8, 0u8];
        let mac_s = m.f1_star(rand, &self.sqn_ms, &amf_star);

        let mut auts = Vec::with_capacity(14);
        for (sqn_byte, ak_byte) in self.sqn_ms.iter().zip(ak_star.iter()) {
            auts.push(sqn_byte ^ ak_byte);
        }
        auts.extend_from_slice(&mac_s);
        auts
    }

    fn send_authentication_failure(
        &mut self,
        cause: MmCause,
        auts: Option<Vec<u8>>,
    ) -> Vec<MmOutput> {
        let failure = match auts {
            Some(auts) => AuthenticationFailure::synch_failure(auts),
            None => AuthenticationFailure::with_cause(cause),
        };
        let mut pdu = Vec::new();
        failure.encode(&mut pdu);
        // TS 24.501 5.4.1.3.6: start T3520 when sending Authentication Failure
        self.timers.start(TIMER_T3520, true);
        info!("Sending Authentication Failure (cause #{})", cause as u8);
        let pdu = self.protect_if_active(pdu);
        vec![MmOutput::SendNasPdu(pdu)]
    }

    /// Authentication Reject handling (TS 24.501 Section 5.4.1.3.5)
    ///
    /// The UE aborts any 5GMM procedure and stops T3510, T3516, T3517, T3519,
    /// T3520 and T3521, deletes any stored SUCI, sets 5U3, deletes the 5G-GUTI,
    /// the TAI list, the last visited registered TAI, the ngKSI and the list
    /// of equivalent PLMNs, resets the attempt counter of the registration or
    /// service request it was part of, and considers the USIM invalid. It
    /// enters 5GMM-DEREGISTERED, in NO-SUPI, the substate of a UE whose USIM is
    /// considered invalid (§5.1.3.2.1.3.6, #685). Before, it entered the
    /// primary 5GMM-DEREGISTERED, and T3519, the stored SUCI, the last visited
    /// registered TAI and the equivalent PLMNs stayed.
    fn handle_authentication_reject(&mut self, protected: bool) -> Vec<MmOutput> {
        // TS 24.501 §5.4.1.3.7 m): one without integrity protection while
        // neither T3516 nor T3520 runs answers no AUTHENTICATION RESPONSE or
        // AUTHENTICATION FAILURE of this UE, and is discarded. Before, it
        // invalidated the USIM.
        if !protected && !self.timers.t3516.is_running() && !self.timers.t3520.is_running() {
            warn!(
                "Authentication Reject without integrity protection, T3516 and T3520 not \
                 running: discarded (TS 24.501 §5.4.1.3.7 m))"
            );
            return Vec::new();
        }
        warn!("Authentication Reject received");
        match self.state.mm_substate() {
            MmSubState::RegisteredInitiated => self.registration_attempt_counter = 0,
            MmSubState::ServiceRequestInitiated => self.reset_service_request_attempts(),
            _ => {}
        }
        self.timers.stop(TIMER_T3510, true);
        self.timers.stop(TIMER_T3516, true);
        self.timers.stop(TIMER_T3517, true);
        self.timers.stop(TIMER_T3519, true);
        self.timers.stop(TIMER_T3520, true);
        self.timers.stop(TIMER_T3521, true);
        self.stored_suci = None;
        self.res_star = None;
        if protected {
            // §5.4.1.3.5 1): the event counters set to their maximum.
            self.usim_invalid_events = USIM_INVALID_EVENTS_MAX;
        } else {
            // §5.4.1.3.5 2) and a): T3247, and while the event counter is below
            // its maximum, §5.3.20.2 1) a) for #3 in place of the USIM invalid.
            self.start_t3247();
            if self.usim_invalid_events < USIM_INVALID_EVENTS_MAX {
                self.usim_invalid_events += 1;
                warn!(
                    "Authentication Reject without integrity protection: the TA is barred \
                     until T3247 expires, the USIM stays valid (event {} of \
                     {USIM_INVALID_EVENTS_MAX})",
                    self.usim_invalid_events
                );
                let mut outs = self.bar_ta_until_t3247(true);
                outs.push(MmOutput::AuthenticationRejected);
                return outs;
            }
        }
        warn!("USIM considered invalid for 5GS services");
        self.usim_invalid = true;
        self.state
            .switch_update_status(UpdateStatus::RoamingNotAllowed);
        self.delete_registration_area_context();
        self.persist_state();
        let mut outs: Vec<MmOutput> = self.delete_equivalent_plmns().into_iter().collect();
        self.state.switch_mm_state(MmSubState::DeregisteredNoSupi);
        outs.push(MmOutput::AuthenticationRejected);
        outs
    }

    /// AUTHENTICATION RESULT, the EAP result message transport procedure (TS
    /// 24.501 §5.4.1.2.5): the network's EAP-success or EAP-failure for an
    /// EAP-based primary authentication, the ngKSI it selected for it, and,
    /// optionally, the ABBA (#665). Before, the message was handed on to
    /// `main.rs`, which did not handle it.
    ///
    /// The EAP-AKA' challenge has already created the partial native context
    /// with the new KAUSF, KSEAF and KAMF (§5.4.1.2.2.3,
    /// [`Self::keep_new_native_context`]): beside the context in use, or in
    /// `sec` when there is none. The message's ngKSI names it.
    /// - EAP-success (§5.4.1.2.2.8): the new KAUSF and KSEAF become the valid
    ///   ones (a), c)). With a context in use they replace its KAUSF and KSEAF
    ///   now; its KAMF stays in use until a SECURITY MODE COMMAND takes the new
    ///   context into use. An ABBA other than the one the new KAMF was derived
    ///   with re-derives it (§5.4.1.2.5.2, TS 33.501 Annex A.7).
    /// - EAP-failure (§5.4.1.2.2.11): the partial native context, with the new
    ///   KAUSF and KSEAF, is deleted.
    ///
    /// Either way the procedure is complete. A message whose ngKSI names no
    /// partial native context, or whose EAP message is neither, is ignored.
    fn handle_authentication_result(&mut self, plain: &[u8]) -> Vec<MmOutput> {
        use nextgsim_nas::{decode_eap, EapCode};

        let msg = match AuthenticationResult::decode(&mut &plain[3..]) {
            Ok(msg) => msg,
            Err(e) => {
                // TS 24.501 §7.5.1: a mandatory-IE error is answered with 5GMM
                // STATUS #96, as for the other 5GMM messages.
                warn!("Failed to decode Authentication Result: {e:?}");
                return self.send_invalid_mandatory_information_status();
            }
        };
        let success = match decode_eap(&mut msg.eap_message.data.as_slice()).map(|e| e.code()) {
            Ok(EapCode::Success) => true,
            Ok(EapCode::Failure) => false,
            other => {
                warn!(
                    "Authentication Result carrying neither EAP-success nor EAP-failure \
                     ({other:?}): ignored"
                );
                return Vec::new();
            }
        };
        let ksi = msg.ng_ksi;
        let in_partial = self
            .partial_native
            .as_ref()
            .is_some_and(|p| p.nas_ksi() == ksi);
        let in_sec = !in_partial
            && !self.sec.is_active()
            && self.sec.keys().has_kamf()
            && self.sec.nas_ksi() == ksi;
        if !in_partial && !in_sec {
            warn!(
                "Authentication Result (EAP-{}) for ngKSI {}, which names no partial native \
                 context: ignored",
                if success { "success" } else { "failure" },
                ksi.ksi
            );
            return Vec::new();
        }

        if !success {
            if in_partial {
                self.partial_native = None;
            } else {
                self.sec.reset();
            }
            info!(
                "EAP-failure: partial native 5G NAS security context (ngKSI {}) deleted, \
                 EAP-based primary authentication complete (TS 24.501 §5.4.1.2.2.11)",
                ksi.ksi
            );
            return Vec::new();
        }

        let ctx = if in_partial {
            self.partial_native.as_mut().expect("checked above")
        } else {
            &mut self.sec
        };
        if let Some(abba) = msg.abba.map(|a| a.value) {
            if abba != ctx.keys().abba {
                let Some(kseaf) = ctx.keys().kseaf().copied() else {
                    warn!("Authentication Result carries a new ABBA, but no KSEAF is stored");
                    return Vec::new();
                };
                info!("Authentication Result carries ABBA {abba:02x?}: re-deriving the new KAMF");
                let kamf = derive_kamf(&kseaf, self.identity.supi.as_bytes(), &abba);
                ctx.keys_mut().set_kamf(&kamf);
                ctx.keys_mut().abba = abba.clone();
                if in_sec {
                    self.abba = abba;
                }
            }
        }
        if in_partial {
            let new = self.partial_native.as_ref().expect("checked above").keys();
            let (kausf, kseaf) = (new.kausf().copied(), new.kseaf().copied());
            if let Some(kausf) = kausf {
                self.sec.keys_mut().set_kausf(&kausf);
            }
            if let Some(kseaf) = kseaf {
                self.sec.keys_mut().set_kseaf(&kseaf);
            }
        }
        info!(
            "EAP-success: EAP-based primary authentication complete, the new KAUSF and KSEAF \
             (ngKSI {}) are the valid ones (TS 24.501 §5.4.1.2.2.8)",
            ksi.ksi
        );
        Vec::new()
    }

    // ========================================================================
    // Security mode control (TS 24.501 Section 5.4.2, TS 33.501 6.7.2)
    // ========================================================================

    /// Whether the UE is operating in an emergency-services context, in which
    /// the network is permitted to select NIA0 / NEA0 (TS 33.501 5.5.2).
    fn in_emergency_context(&self) -> bool {
        self.pending_reg_type == RegistrationType::EmergencyRegistration
    }

    /// Handle a Security Mode Command received with a "new security
    /// context" security header (SHT 0x03/0x04). The NAS-MAC is verified
    /// with the *new* keys before the context is activated. Until it verifies,
    /// the new keys exist only in a staged copy: a command the UE does not
    /// accept leaves the context in use unchanged (#619).
    ///
    /// A command taking a new context into use (the one an authentication
    /// created) is checked at downlink COUNT 0, and both COUNTs of the new
    /// context start at 0 (TS 24.501 §5.4.2.2 a), §5.4.2.3). A command about
    /// the context in use (§5.4.2.1 a), b), e.g. an algorithm change) is
    /// checked at that context's own downlink COUNT, and its COUNTs carry on
    /// (#663).
    fn handle_security_mode_command(
        &mut self,
        payload: &[u8],
        sqn: u8,
        mac: [u8; 4],
    ) -> Vec<MmOutput> {
        let smc = match SecurityModeCommand::decode(&mut &payload[3..]) {
            Ok(smc) => smc,
            Err(e) => {
                // TS 24.501 §7.5.1 (§7.5.2: no 5GMM exception): a mandatory-IE error is
                // answered with 5GMM STATUS #96. SECURITY MODE REJECT is for a command
                // the UE decoded and cannot accept (§5.4.2.5) (#384 review).
                warn!("Failed to decode Security Mode Command: {e:?}");
                return self.send_invalid_mandatory_information_status();
            }
        };

        // TS 24.501 §9.11.3.12, octet 3: bit 1 the horizontal derivation
        // parameter (HDP), bit 2 "retransmission of initial NAS message
        // requested" (RINMR). An IE without its octet is syntactically
        // incorrect, so not present (§7.7.1) (#675).
        let security_info = smc
            .additional_5g_security_information
            .as_deref()
            .and_then(<[u8]>::first)
            .copied()
            .unwrap_or(0);
        let hdp = security_info & ADDITIONAL_5G_SECURITY_HDP != 0;
        let rinmr = security_info & ADDITIONAL_5G_SECURITY_RINMR != 0;
        // TS 24.501 §5.4.2.3: "When the SECURITY MODE COMMAND message includes
        // an EAP-success message the UE handles the EAP-success message and the
        // ABBA as described in clause 5.4.1.2.2.8" (#676). §5.4.2.2 has the AMF
        // include one when the command takes into use the partial native
        // context an EAP-based authentication created. An EAP message that is
        // neither EAP-success nor EAP-failure is treated as not present
        // (§7.7.1).
        let eap = smc.eap_message.as_deref().and_then(|m| {
            use nextgsim_nas::{decode_eap, EapCode};
            match decode_eap(&mut &m[..]).map(|e| e.code()) {
                Ok(code @ (EapCode::Success | EapCode::Failure)) => Some(code),
                other => {
                    warn!("SMC EAP message is neither EAP-success nor EAP-failure ({other:?}): ignored");
                    None
                }
            }
        });

        // 1) Bidding-down check (TS 24.501 5.4.2.3): the replayed UE
        // security capabilities must match what the UE sent
        let mut replayed = Vec::new();
        smc.replayed_ue_security_capabilities.encode(&mut replayed);
        // encode() output is [len, EA octet, IA octet, ...]
        if replayed.len() < 3
            || replayed[1] != self.identity.ea_cap
            || replayed[2] != self.identity.ia_cap
        {
            warn!(
                "SMC replayed UE security capabilities mismatch: sent [{:02x} {:02x}], replayed {:02x?}",
                self.identity.ea_cap,
                self.identity.ia_cap,
                &replayed[1..]
            );
            return self.send_security_mode_reject(MmCause::UeSecurityCapabilitiesMismatch);
        }

        // 2) Selected algorithms must be valid and within the UE's
        // advertised capabilities
        let algs = &smc.selected_nas_security_algorithms;
        let Ok(cipher_alg) = CipheringAlgorithm::try_from(algs.ciphering) else {
            warn!(
                "SMC selected unknown ciphering algorithm {}",
                algs.ciphering
            );
            return self.send_security_mode_reject(MmCause::UeSecurityCapabilitiesMismatch);
        };
        let Ok(integ_alg) = IntegrityAlgorithm::try_from(algs.integrity) else {
            warn!(
                "SMC selected unknown integrity algorithm {}",
                algs.integrity
            );
            return self.send_security_mode_reject(MmCause::UeSecurityCapabilitiesMismatch);
        };
        // TS 33.501 5.5.2 / TS 24.501 5.4.2.3: NIA0 (null integrity) may be
        // selected only for an emergency-services / unauthenticated UE. Outside an
        // emergency context an SMC selecting NIA0 is out-of-capability and must be
        // rejected (otherwise it would silently drop NAS integrity protection).
        if integ_alg == IntegrityAlgorithm::Nia0 && !self.in_emergency_context() {
            warn!("SMC selected NIA0 (null integrity) outside an emergency context: rejecting");
            return self.send_security_mode_reject(MmCause::UeSecurityCapabilitiesMismatch);
        }
        if !alg_in_capability(self.identity.ea_cap, cipher_alg as u8)
            || (integ_alg != IntegrityAlgorithm::Nia0
                && !alg_in_capability(self.identity.ia_cap, integ_alg as u8))
        {
            warn!(
                "SMC selected algorithms outside UE capabilities: NEA{} / NIA{}",
                cipher_alg as u8, integ_alg as u8
            );
            return self.send_security_mode_reject(MmCause::UeSecurityCapabilitiesMismatch);
        }

        // Steps 3) to 5) work on a STAGED copy of the context: the ABBA, KAMF,
        // NAS keys, algorithms and COUNTs the command selects are committed only
        // once its NAS-MAC verifies with the staged KNASint (TS 33.501 §6.7.2). On
        // every failure the context in use stays exactly as it was, and the
        // SECURITY MODE REJECT is protected with it (TS 24.501 §5.4.2.5). Changing
        // it first let a command with a bad MAC switch a UE with an active context
        // to NEA0 and reset its COUNTs, though the command was rejected (#619).
        //
        // The copy is of the context the command names: TS 33.501 §6.7.2 2a)
        // verifies it with "the NAS integrity key based on the K_AMF indicated by
        // the ngKSI". That is the partial native context of a re-authentication
        // when the command names its ngKSI (#637), and the context in `sec`
        // otherwise (an algorithm change, §5.4.2.1 a), or the context the first
        // authentication wrote there). A rejected command leaves the partial
        // context where it was, for the retransmission.
        let from_partial = self
            .partial_native
            .as_ref()
            .filter(|p| p.nas_ksi() == smc.ng_ksi);
        let takes_partial = from_partial.is_some();
        // An emergency SECURITY MODE COMMAND with ngKSI "000" and 5G-IA0/5G-EA0
        // (TS 24.501 §5.4.2.2 a)) takes a new local context into use and
        // deletes any existing current 5G NAS security context (§5.4.2.3), and
        // replay protection is not applicable under 5G-IA0 (§4.4.3.2), so it is
        // never "about the context in use" even when the active context also
        // holds ngKSI 0 (#663).
        let emergency_null = smc.ng_ksi.ksi == 0
            && integ_alg == IntegrityAlgorithm::Nia0
            && cipher_alg == CipheringAlgorithm::Nea0
            && self.in_emergency_context();
        // A command about the context in use names its ngKSI while it is in
        // use. Any other takes a new context into use: the partial native one
        // of a re-authentication, the emergency null context, or the one the
        // first authentication wrote into `sec` (§5.4.2.3 a)).
        // A command with the horizontal derivation parameter names the context
        // in use too, but takes a new one, with K'AMF, into use (TS 33.501
        // §6.9.3): its COUNTs restart at zero (§5.4.2.3) (#675).
        let about_context_in_use = !takes_partial
            && !emergency_null
            && !hdp
            && self.sec.is_active()
            && smc.ng_ksi == self.sec.nas_ksi();
        // TS 33.501 §6.7.2 protects the command with "the K_AMF indicated by
        // the ngKSI". A command naming neither the partial native context nor
        // the context in `sec` names no KAMF the UE holds: it is not accepted
        // (TS 24.501 §5.4.2.5), and the context in use stays as it is (#664).
        // Before, it was staged from the context in `sec`, which then took the
        // ngKSI it named. The exception is the emergency command of §5.4.2.2
        // and §5.4.2.3 (`emergency_null` above), for which the UE takes a
        // context of its own into use (below).
        if !takes_partial && smc.ng_ksi != self.sec.nas_ksi() && !emergency_null {
            warn!(
                "SMC names ngKSI {} ({:?}), which the UE does not hold (in `sec`: {}, partial \
                 native: {:?}): rejecting",
                smc.ng_ksi.ksi,
                smc.ng_ksi.tsc,
                self.sec.ng_ksi(),
                self.partial_native.as_ref().map(NasSecurityContext::ng_ksi)
            );
            return self.send_security_mode_reject(MmCause::SecurityModeRejectedUnspecified);
        }
        let (mut staged, mut staged_abba) = match from_partial {
            Some(p) => (p.clone(), p.keys().abba.clone()),
            // TS 24.501 §5.4.2.3: on the emergency command "the UE shall locally
            // derive and take in use 5G NAS security context" and "shall delete
            // existing current 5G NAS security context" (#677). The local
            // context needs no K_AMF: 5G-IA0 and 5G-EA0 use no key. It gets an
            // all-zero placeholder, so the NAS key plumbing has keys to hold;
            // nothing is protected with them, and a 5G-IA0 context is never
            // written to the state file (`SecurityContextSnapshot::capture`).
            // The valid KAUSF and KSEAF are kept: they are not part of the NAS
            // security context (Annex C.1 stores them apart). Before, the
            // context in `sec` was staged, and a UE without a K_AMF (an
            // unauthenticated emergency registration) rejected the command.
            None if emergency_null => {
                let mut local = NasSecurityContext::new_3gpp();
                local.keys_mut().set_kamf(&[0u8; 32]);
                if let Some(kausf) = self.sec.keys().kausf().copied() {
                    local.keys_mut().set_kausf(&kausf);
                }
                if let Some(kseaf) = self.sec.keys().kseaf().copied() {
                    local.keys_mut().set_kseaf(&kseaf);
                }
                (local, self.abba.clone())
            }
            None => (self.sec.clone(), self.abba.clone()),
        };

        // 3) The named context must hold a KAMF: from an authentication, or the
        // context in use
        if !staged.keys().has_kamf() {
            warn!("SMC received without a partial security context (no KAMF)");
            return self.send_security_mode_reject(MmCause::SecurityModeRejectedUnspecified);
        }

        // 4) If the SMC signals a (different) ABBA, re-derive KAMF with it
        // (TS 33.501 Annex A.7: ABBA is a KAMF derivation input). Not for the
        // locally derived emergency context, which has no K_AMF to re-derive.
        if let Some(abba) = smc.abba.as_ref().filter(|_| !emergency_null) {
            if *abba != staged_abba {
                let Some(kseaf) = staged.keys().kseaf().copied() else {
                    warn!("SMC carries new ABBA but no KSEAF stored");
                    return self
                        .send_security_mode_reject(MmCause::SecurityModeRejectedUnspecified);
                };
                info!("SMC carries new ABBA {abba:02x?}: re-deriving KAMF");
                staged_abba = abba.clone();
                let kamf = derive_kamf(&kseaf, self.identity.supi.as_bytes(), &staged_abba);
                staged.keys_mut().set_kamf(&kamf);
                staged.keys_mut().abba = staged_abba.clone();
            }
        }

        // 4a) The horizontal derivation parameter (TS 24.501 §5.4.2.3, TS
        // 33.501 §6.9.3, #675): "the UE shall derive a new K_AMF from the
        // current active K_AMF identified by the received ngKSI ... using the
        // uplink NAS COUNT value that was sent in the Registration Request
        // message" (Annex A.13, DIRECTION 0x00 for idle mode mobility), and set
        // both NAS COUNTs to zero (below: not about the context in use). The
        // command must come during a registration whose request was protected
        // under that ngKSI; otherwise the UE holds no K_AMF it derives from,
        // and the command is not accepted (§5.4.2.5). The emergency null
        // command needs no key, so HDP is ignored there. Before, HDP was not
        // read: the command was checked under K_AMF and its MAC failed.
        if hdp && !emergency_null {
            let count = self
                .registration_ul_count
                .filter(|(ksi, _)| {
                    !takes_partial
                        && *ksi == smc.ng_ksi
                        && self.state.mm_substate() == MmSubState::RegisteredInitiated
                })
                .map(|(_, count)| count);
            let Some(count) = count else {
                warn!(
                    "SMC asks for K'AMF (HDP), but no REGISTRATION REQUEST in progress was \
                     protected under ngKSI {}: rejecting",
                    smc.ng_ksi.ksi
                );
                return self.send_security_mode_reject(MmCause::SecurityModeRejectedUnspecified);
            };
            let kamf = *staged.keys().kamf().expect("checked above");
            staged.keys_mut().set_kamf(&derive_kamf_prime(
                &kamf,
                KAMF_PRIME_DIRECTION_IDLE_MOBILITY,
                count,
            ));
            info!(
                "SMC asks for K'AMF (HDP): derived from the K_AMF of ngKSI {} at uplink NAS \
                 COUNT {count}",
                smc.ng_ksi.ksi
            );
        }

        // 5) Derive the NAS keys and verify the SMC NAS-MAC *before*
        // activating the new context (TS 33.501 6.7.2)
        if let Err(e) = staged.derive_nas_keys(cipher_alg, integ_alg) {
            warn!("NAS key derivation failed: {e}");
            return self.send_security_mode_reject(MmCause::SecurityModeRejectedUnspecified);
        }
        // TS 24.501 §5.4.2.2: the AMF resets its downlink COUNT, and protects
        // the command with it, only for a command taking a new context into use
        // (a), after a primary authentication) or a mapped one (b)). §5.4.2.3:
        // only then does the UE reset its uplink COUNT. For a command about the
        // context in use both COUNTs carry on (#663): before, they were reset
        // and the command checked at overflow 0, so one sent above downlink
        // COUNT 255 failed its MAC check, and the SECURITY MODE COMPLETE went
        // out at uplink COUNT 0 while the AMF's uplink COUNT did not restart.
        let count = if about_context_in_use {
            staged.estimate_downlink_count(sqn)
        } else {
            staged.reset_counts();
            NasCount::new(0, sqn)
        };
        let knas_int = *staged.keys().knas_int().expect("knas_int derived above");
        if let Err(e) = verify_nas_mac(
            integ_alg,
            &knas_int,
            &count,
            NasDirection::Downlink,
            sqn,
            payload,
            &mac,
        ) {
            warn!("SMC NAS-MAC verification failed ({e}): rejecting, context in use unchanged");
            return self.send_security_mode_reject(MmCause::SecurityModeRejectedUnspecified);
        }
        // §4.4.3.2: under the context in use, a downlink COUNT is accepted at
        // most once, so a replayed command is not accepted either (§5.4.2.5).
        // "Replay protection is not applicable when 5G-IA0 is used" (#677).
        if about_context_in_use
            && integ_alg != IntegrityAlgorithm::Nia0
            && !staged.is_acceptable_downlink_count(&count)
        {
            warn!(
                "SMC downlink NAS COUNT {} not greater than last accepted {}: replay, rejecting",
                count.to_u32(),
                self.sec.downlink_count().to_u32()
            );
            return self.send_security_mode_reject(MmCause::SecurityModeRejectedUnspecified);
        }

        // An EAP-failure says the EAP-based authentication that created the
        // context the command names failed (§5.4.1.2.2.11): the UE deletes
        // that partial native context, with its new KAUSF and KSEAF, and does
        // not take it into use (§5.4.2.5, #676). The context in use stays.
        // Checked after the MAC, so a forged EAP-failure deletes nothing.
        // Before, the EAP message was not read and the context was taken into
        // use.
        if eap == Some(nextgsim_nas::EapCode::Failure) {
            if takes_partial {
                self.partial_native = None;
            } else if !about_context_in_use && !emergency_null && !self.sec.is_active() {
                self.sec.reset();
            }
            warn!(
                "SMC carries an EAP-failure: the partial native context (ngKSI {}) is \
                 deleted, the command rejected (TS 24.501 §5.4.1.2.2.11)",
                smc.ng_ksi.ksi
            );
            return self.send_security_mode_reject(MmCause::SecurityModeRejectedUnspecified);
        }

        // MAC verified: commit the staged context and activate it. A partial
        // native context taken into use replaces the previously current one
        // (TS 24.501 §4.4.2.1.1, limit b)), and its KAUSF and KSEAF become the
        // valid ones (§5.4.2.1 a), b)) (#637).
        self.sec = staged;
        self.abba = staged_abba;
        if takes_partial {
            self.partial_native = None;
        }
        self.sec.set_nas_ksi(smc.ng_ksi);
        self.sec.update_downlink_count(&count);
        self.secure_exchange = true;
        self.sec.activate();
        // TS 24.501 5.4.1.3.3: stop T3516 on Security Mode Command
        self.timers.stop(TIMER_T3516, true);
        info!(
            "Security Mode Command accepted: security context activated (NEA{} / NIA{}, ngKSI {})",
            cipher_alg as u8, integ_alg as u8, smc.ng_ksi.ksi
        );
        // EAP-success (§5.4.1.2.2.8, #676): the new KAUSF and KSEAF of the
        // context taken into use are now the valid ones, and the EAP-based
        // authentication is complete. They came with it from the partial native
        // context, or were in `sec` already, and the ABBA was applied at step
        // 4. With a command about the context in use there is no new context
        // for it to complete.
        if eap == Some(nextgsim_nas::EapCode::Success) {
            if about_context_in_use {
                info!("SMC carries an EAP-success, but takes no new context into use: ignored");
            } else {
                info!(
                    "SMC carries an EAP-success: EAP-based primary authentication complete, the \
                     KAUSF and KSEAF of ngKSI {} are the valid ones (TS 24.501 §5.4.1.2.2.8)",
                    smc.ng_ksi.ksi
                );
            }
        }

        // Build the Security Mode Complete
        let mut complete = SecurityModeComplete::new();
        if smc.imeisv_request.is_some() {
            complete.imeisv = Some(build_imeisv_identity(&self.identity.imei_sv));
        }
        complete.nas_message_container = self.initial_nas_message_for_complete(rinmr);

        let mut plain = Vec::new();
        complete.encode(&mut plain);
        info!(
            "Sending Security Mode Complete (container={} bytes)",
            complete.nas_message_container.as_ref().map_or(0, Vec::len)
        );
        // The uplink NAS COUNT this Security Mode Complete is SENT under, captured
        // BEFORE `protect_uplink` consumes and advances it. That value — not the one
        // left behind afterwards — is the KgNB freshness parameter (issue #203; see
        // `derive_kgnb_for_as_security`).
        let smc_complete_ul_count = self.sec.uplink_count().to_u32();
        let pdu = self.protect_uplink(
            plain,
            SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext,
        );
        let mut outs = vec![MmOutput::SendNasPdu(pdu)];
        // Wave-6 I5: once NAS security is active, hand the derived KgNB to the
        // RRC plane so it can derive K_RRCint/K_RRCenc when the AS
        // SecurityModeCommand arrives (TS 33.501 §6.9.4.1).
        //
        // UNGATED since issue #201. This used to be behind `as_security_enabled`,
        // which made it the third and innermost of three gates that together made
        // RRC_INACTIVE unresumable in every shipped configuration: with the flag
        // off the RRC plane never received a KgNB, so it could derive no K_RRCint,
        // so `initiate_resume` had no `resumeMAC-I` to present and fell back to
        // RRC_IDLE — while the gNB, which derives the same key with no such check
        // (`activate_as_security`, nextgsim-gnb), had already committed to holding
        // an RRC_INACTIVE context.
        //
        // Ungating it protects nothing less: `KgNB` never crosses the air in either
        // direction (TS 33.501 §6.2 derives it independently at both ends from
        // KAMF), so this message is in-process only and changes no byte on the
        // wire. What the RRC plane DOES with it is still gated — see
        // `store_inactive_as_context` (nextgsim-ue/src/rrc/task.rs), which records
        // the keys for the `resumeMAC-I` of §5.3.13.3 without activating SRB1
        // protection.
        if let Some(kgnb) = self.derive_kgnb_for_as_security(smc_complete_ul_count) {
            outs.push(MmOutput::AsSecurityKgnb(kgnb));
        }
        outs
    }

    /// The initial NAS message a SECURITY MODE COMPLETE carries in its NAS
    /// message container (TS 24.501 §5.4.2.3, #675):
    /// - during a registration whose REGISTRATION REQUEST went out without a
    ///   valid 5G NAS security context, the whole request, RINMR or not
    ///   (§4.4.6);
    /// - with RINMR set, during a registration, service request or
    ///   de-registration procedure, the whole unciphered REGISTRATION REQUEST,
    ///   SERVICE REQUEST or DEREGISTRATION REQUEST of that procedure;
    /// - nothing otherwise.
    ///
    /// Before, it was always the last REGISTRATION REQUEST: during a service
    /// request too, and with RINMR clear, after the AMF had verified the
    /// protected request and asked for nothing.
    fn initial_nas_message_for_complete(&self, rinmr: bool) -> Option<Vec<u8>> {
        let substate = self.state.mm_substate();
        if substate == MmSubState::RegisteredInitiated && self.registration_sent_without_context {
            return self.last_registration_request.clone();
        }
        if !rinmr {
            return None;
        }
        match substate {
            MmSubState::RegisteredInitiated => self.last_registration_request.clone(),
            MmSubState::ServiceRequestInitiated => self.last_service_request.clone(),
            MmSubState::DeregisteredInitiated => self.dereg_pdu.clone(),
            _ => None,
        }
    }

    /// Derive KgNB for AS security from the active NAS context (TS 33.501 Annex
    /// A.9: `KgNB = KDF(KAMF, uplink NAS COUNT, access type distinguisher)`, with
    /// the distinguisher `0x01` for 3GPP access per table A.9-1). Returns `None`
    /// when no KAMF is available (NAS security not established).
    ///
    /// # Why the COUNT is a parameter (issue #203)
    ///
    /// It used to read `self.sec.uplink_count()` itself, and the sole caller
    /// invoked it AFTER `protect_uplink` had already sent the Security Mode
    /// Complete — and `protect_uplink` calls `increment_uplink_count`. So the
    /// derivation ran on the count of the NEXT uplink message rather than the one
    /// the SMComplete was protected with: a UE whose SMComplete went out at COUNT 0
    /// derived its KgNB at COUNT 1.
    ///
    /// TS 33.501 §6.8.1.1.2.2 requires "the uplink NAS COUNT of the most recent NAS
    /// Security Mode Complete", and §6.8.1.1.2.3 says "the NAS SMC complete message
    /// shall include the start value of the uplink NAS COUNT that is used as
    /// freshness parameter in the KgNB derivation" — i.e. the value carried in that
    /// message's own sequence number, which is the pre-increment one. §6.8.1.2.2
    /// repeats it for the CM-IDLE→CM-CONNECTED case. So the off-by-one was the UE's:
    /// the AMF derives from the count it accepted off the SMComplete's header.
    ///
    /// KgNB never crosses the air (§6.2 derives it independently at both ends from
    /// KAMF), so nothing on the wire reveals the skew. It stayed latent until #202
    /// made the RRC_INACTIVE resume reachable, because that made `K_RRCint` the key
    /// a `resumeMAC-I` is verified with — the first thing to compare the two ends'
    /// copies. Every AS key derived from a skewed KgNB differs, so the
    /// `resumeMAC-I` of TS 38.331 §5.3.13.3 could never verify and the gNB answered
    /// with silence, leaving the UE to fall back (§5.3.13.5).
    ///
    /// Taking the COUNT as an argument rather than re-reading it is the point: the
    /// caller must capture it before the send advances it, and a signature that
    /// forces that cannot silently regress to reading post-increment state.
    pub fn derive_kgnb_for_as_security(&self, uplink_nas_count: u32) -> Option<[u8; 32]> {
        let kamf = self.sec.keys().kamf()?;
        Some(derive_kgnb(kamf, uplink_nas_count, ACCESS_TYPE_3GPP))
    }

    fn send_security_mode_reject(&mut self, cause: MmCause) -> Vec<MmOutput> {
        let reject = SecurityModeReject::new(cause);
        let mut pdu = Vec::new();
        reject.encode(&mut pdu);
        info!("Sending Security Mode Reject (cause #{})", cause as u8);
        let pdu = self.protect_if_active(pdu);
        vec![MmOutput::SendNasPdu(pdu)]
    }

    // ========================================================================
    // Service request procedure (TS 24.501 Section 5.6.1)
    // ========================================================================

    /// Start a service request procedure. Requires a stored 5G-GUTI
    /// (the 5G-S-TMSI is derived from it).
    pub fn start_service_request(
        &mut self,
        service_type: ServiceType,
        uplink_data_status: Option<u16>,
    ) -> Vec<MmOutput> {
        if !self.state.is_registered() {
            warn!("Service Request not started: UE not registered");
            return Vec::new();
        }
        // Recorded first, so uplink for any PSI is remembered even when the
        // request itself does not go out now (in progress, or barred).
        if service_type == ServiceType::Data {
            self.held_uplink_data_status =
                Some(self.held_uplink_data_status.unwrap_or(0) | uplink_data_status.unwrap_or(0));
        }
        // TS 24.501 §5.6.1.2: a service request is initiated when the UE is not
        // already in 5GMM-SERVICE-REQUEST-INITIATED; while T3517 runs the
        // procedure is in progress. Before #317 every uplink packet that arrived
        // between the first SERVICE REQUEST and the RRC connection setup built
        // and sent another one, each with a new UL NAS COUNT and a restarted
        // T3517, which the AMF then saw as duplicates.
        if self.service_request_in_progress() {
            debug!("Service Request ({service_type:?}) not started: one is already in progress");
            return Vec::new();
        }
        if let Some(reason) = self.service_request_barred(service_type) {
            info!("Service Request ({service_type:?}) not started: {reason}");
            return Vec::new();
        }
        // 5GMM-REGISTERED.ATTEMPTING-REGISTRATION-UPDATE (TS 24.501 §5.2.3.2.3):
        // the registration area is not up to date, so the UE does not request
        // service for its own data until the update succeeds; answering a page
        // and emergency services are still allowed, and so is a UE configured
        // for high priority access -- the same configuration-keyed exemption the
        // T3346 bar uses, not the request's service type (#277, #333 review).
        if self.state.mm_substate() == MmSubState::RegisteredAttemptingRegistrationUpdate
            && !self.high_priority_access
            && !matches!(
                service_type,
                ServiceType::MobileTerminatedServices
                    | ServiceType::EmergencyServices
                    | ServiceType::EmergencyServicesFallback
            )
        {
            info!(
                "Service Request ({service_type:?}) not started: registration update pending \
                 (5GMM-REGISTERED.ATTEMPTING-REGISTRATION-UPDATE)"
            );
            return Vec::new();
        }
        if let Some(reason) = self.service_request_barred(service_type) {
            info!("Service Request ({service_type:?}) not started: {reason}");
            return Vec::new();
        }
        let Some(s_tmsi) = self.build_s_tmsi() else {
            warn!("Service Request not started: no stored 5G-GUTI");
            return Vec::new();
        };

        let ksi = self.sec.nas_ksi();
        let mut req = ServiceRequest::new(ksi, IeServiceType::new(service_type), s_tmsi.clone());
        req.uplink_data_status = uplink_data_status;

        let mut plain = Vec::new();
        req.encode(&mut plain);
        // The whole request, for a SECURITY MODE COMMAND with RINMR (#675).
        self.last_service_request = Some(plain.clone());

        // TS 24.501 §5.6.1.2.1 / §4.4.6 b): a SERVICE REQUEST sent from
        // 5GMM-IDLE is an initial NAS message. With a valid context it is sent
        // integrity protected but NOT ciphered (§4.4.5), carrying the cleartext
        // IEs only; any non-cleartext IE (Uplink data status, PDU session
        // status, Allowed PDU session status) travels inside the NAS message
        // container, whose value part is ciphered. Sending the whole message
        // ciphered (security header type 2) hides the 5G-S-TMSI the AMF needs to
        // find the UE's context, so the network can never answer it.
        let mut cleartext_only = ServiceRequest::new(ksi, IeServiceType::new(service_type), s_tmsi);
        let mut cleartext = Vec::new();
        cleartext_only.encode(&mut cleartext);
        let initial = self.state.is_idle();

        self.pending_service_type = Some(service_type);
        self.sr_from_idle = initial;
        self.sr_uplink_data_status = uplink_data_status;
        self.state
            .switch_mm_state(MmSubState::ServiceRequestInitiated);
        self.timers.start(TIMER_T3517, true);
        info!("Sending Service Request ({service_type:?}), T3517 started");
        let pdu = if initial && self.sec.is_active() {
            self.protect_initial_nas(plain, cleartext, |container| {
                cleartext_only.nas_message_container = Some(container);
                let mut out = Vec::new();
                cleartext_only.encode(&mut out);
                out
            })
        } else {
            self.protect_if_active(plain)
        };
        vec![MmOutput::SendNasPdu(pdu)]
    }

    /// Protect an initial NAS message sent from 5GMM-IDLE with a valid 5G NAS
    /// security context (TS 24.501 §4.4.6 b), §4.4.5).
    ///
    /// `full` is the message with every IE; `cleartext` the same message with
    /// the cleartext IEs only. When they are equal the message is sent as is
    /// (§4.4.6 b) 3)); otherwise `full` is ciphered and handed to
    /// `with_container` to be wrapped in the NAS message container of the
    /// cleartext message (§4.4.6 b) 1)). Either way the result is integrity
    /// protected but not ciphered: security header type 1. The container is
    /// ciphered with the same uplink NAS COUNT the MAC is computed over
    /// (TS 33.501 §6.4.6), so it is ciphered BEFORE the count advances.
    fn protect_initial_nas(
        &mut self,
        full: Vec<u8>,
        cleartext: Vec<u8>,
        with_container: impl FnOnce(Vec<u8>) -> Vec<u8>,
    ) -> Vec<u8> {
        let outer = if full == cleartext {
            full
        } else {
            let count = *self.sec.uplink_count();
            let mut value = full;
            if let Some(key) = self.sec.keys().knas_enc() {
                nas_cipher(
                    self.sec.ciphering_algorithm(),
                    key,
                    &count,
                    NAS_BEARER,
                    NasDirection::Uplink,
                    &mut value,
                );
            }
            with_container(value)
        };
        self.protect_uplink(outer, SecurityHeaderType::IntegrityProtected)
    }

    /// Derive the 5G-S-TMSI mobile identity from the stored 5G-GUTI
    /// (TS 24.501 Section 9.11.3.4: AMF set ID + AMF pointer + 5G-TMSI).
    fn build_s_tmsi(&self) -> Option<Ie5gsMobileIdentity> {
        let s_tmsi = self.paging_identity()?;
        let mut data = Vec::with_capacity(1 + FIVE_G_S_TMSI_OCTETS);
        data.push(0xF0 | (MobileIdentityType::Tmsi as u8));
        data.extend_from_slice(&s_tmsi);
        Some(Ie5gsMobileIdentity::new(MobileIdentityType::Tmsi, data))
    }

    /// Whether a service request procedure is in progress: T3517 running, or
    /// 5GMM-SERVICE-REQUEST-INITIATED (TS 24.501 §5.6.1.2, #317).
    pub fn service_request_in_progress(&self) -> bool {
        self.timers.t3517.is_running()
            || self.state.mm_substate() == MmSubState::ServiceRequestInitiated
    }

    /// Abort a service request procedure in progress: stop T3517 and leave
    /// 5GMM-SERVICE-REQUEST-INITIATED for 5GMM-REGISTERED.NORMAL-SERVICE
    /// (TS 24.501 §5.6.1.7, #316). Returns whether one was in progress.
    fn abort_service_request(&mut self, why: &str) -> bool {
        if !self.service_request_in_progress() {
            return false;
        }
        info!("Service request procedure aborted ({why}): T3517 stopped");
        self.timers.stop(TIMER_T3517, true);
        if self.state.mm_substate() == MmSubState::ServiceRequestInitiated {
            self.state
                .switch_mm_state(MmSubState::RegisteredNormalService);
        }
        true
    }

    /// The PSIs whose uplink user data can be sent now, as a bitmap (bit n =
    /// PSI n, #601): a NAS signalling connection is up and the session's user
    /// plane is established ([`Self::up_down`]).
    ///
    /// From CM-IDLE the user plane comes back only once the service request
    /// procedure completes (TS 24.501 §5.6.1.2, TS 23.502 §4.2.3.2 steps
    /// 12-13: the AMF's Initial Context Setup re-establishes the N3 tunnel the
    /// Service Accept rides with). Data written before that -- including the
    /// packet that triggered the procedure -- has nowhere to go and must be
    /// held (issue #267), so nothing is ready while a request from 5GMM-IDLE
    /// runs. A request from CM-CONNECTED holds only the sessions it asks for: a
    /// session whose user plane is up keeps sending.
    pub fn uplink_ready_psis(&self) -> u16 {
        let held_back = !self.state.is_connected()
            || (self.timers.t3517.is_running() && self.sr_from_idle)
            // §5.2.3.2.3 a): in ATTEMPTING-REGISTRATION-UPDATE the UE "shall not
            // send any user data", even over a user plane still up (#277 review).
            || self.state.mm_substate() == MmSubState::RegisteredAttemptingRegistrationUpdate;
        if held_back {
            0
        } else {
            !self.up_down
        }
    }

    /// Whether the uplink of every PDU session can be sent now
    /// ([`Self::uplink_ready_psis`]), and a NAS signalling connection is up.
    pub fn uplink_user_plane_ready(&self) -> bool {
        let ready = self.uplink_ready_psis();
        ready != 0 && ready & self.active_pdu_sessions == self.active_pdu_sessions
    }

    /// Whether uplink data in CM-CONNECTED for a session whose user plane is
    /// down would start a Service Request now (#288, #601): a session is down
    /// and outside its re-establishment backoff, no request runs, and none is
    /// barred.
    ///
    /// False while a new data Service Request is barred (#313): under T3346 after
    /// a #22 reject, in 5GMM-REGISTERED.NON-ALLOWED-SERVICE after #28, or inside
    /// the backoff after another reject. The user plane stays down meanwhile, so
    /// [`Self::uplink_ready_psis`] keeps holding the uplink.
    pub fn user_plane_reactivation_needed(&self) -> bool {
        self.up_down & !self.up_backoff_mask() != 0
            && self.state.is_registered()
            && self.state.is_connected()
            && !self.timers.t3517.is_running()
            && self.service_request_barred(ServiceType::Data).is_none()
    }

    /// Uplink user data is waiting for PSI `psi` (#601, TS 24.501 §5.6.1.1,
    /// §5.6.1.2). The TUN forwarder sends it when the session's user plane is up
    /// ([`Self::uplink_ready_psis`]) and holds it otherwise; this decides
    /// whether that takes a SERVICE REQUEST, from 5GMM-IDLE or from
    /// 5GMM-CONNECTED, and starts it.
    ///
    /// The request names in its Uplink data status the sessions with held
    /// uplink whose user plane is down. One procedure at a time: while one runs
    /// (T3517, §5.6.1.2, #317) the data is only recorded, and the Service Accept
    /// asks for whatever it did not cover. A session inside its re-establishment
    /// backoff starts no request, so a network that keeps refusing its user
    /// plane is not asked once per packet.
    pub fn uplink_pending(&mut self, psi: Option<u8>) -> Vec<MmOutput> {
        if !self.state.is_registered() {
            warn!(
                "Cannot send Service Request: not registered (RM={}, CM={})",
                self.state.rm_state(),
                self.state.cm_state()
            );
            return Vec::new();
        }
        let bit = psi.map_or(0, uplink_data_status_bit);
        if bit == 0 {
            // No session to name: from 5GMM-IDLE a request without the IE, as
            // before PSIs travelled with the trigger.
            if self.state.is_idle() && !self.service_request_in_progress() {
                return self.start_service_request(ServiceType::Data, None);
            }
            return Vec::new();
        }
        if self.uplink_ready_psis() & bit != 0 {
            // Its user plane is up: the forwarder sends it.
            return Vec::new();
        }
        if self.state.is_connected()
            && self.up_down & bit == 0
            && !self.service_request_in_progress()
        {
            // Connected and up, but held back for another reason (ATTEMPTING-
            // REGISTRATION-UPDATE): no Service Request would change that.
            return Vec::new();
        }
        self.held_uplink_data_status = Some(self.held_uplink_data_status.unwrap_or(0) | bit);
        if self.service_request_in_progress() {
            // The burst that follows the first packet (#317).
            debug!("Service Request already in progress; uplink for PSI {psi:?} held");
            return Vec::new();
        }
        let Some(status) = self.uplink_data_status_to_request() else {
            debug!("Uplink for PSI {psi:?} held: its user plane re-establishment is backing off");
            return Vec::new();
        };
        info!(
            "Initiating Service Request (data-triggered, {}), uplink data status {status:#06x} \
             for PSI {psi:?}",
            if self.state.is_idle() {
                "IDLE -> CONNECTED"
            } else {
                "CM-CONNECTED without user plane"
            }
        );
        self.start_service_request(ServiceType::Data, Some(status))
    }

    /// Why a SERVICE REQUEST of `service_type` may not be initiated now, if it
    /// may not (#313).
    ///
    /// - T3346 running (congestion, TS 24.501 §5.3.9, §5.6.1.5 #22) and
    ///   5GMM-REGISTERED.NON-ALLOWED-SERVICE (§5.3.5, §5.6.1.5 #28) both bar every
    ///   request except those the spec exempts: responding to paging (mobile
    ///   terminated services), emergency services, emergency services fallback
    ///   and high priority access.
    /// - The local backoff after another reject bars only the requests uplink data
    ///   triggers (data, signalling): it is this UE's choice, not the network's,
    ///   and must not stop the UE answering a page.
    fn service_request_barred(&self, service_type: ServiceType) -> Option<&'static str> {
        // §5.2.3.2.4-5: 5GMM-REGISTERED.LIMITED-SERVICE and PLMN-SEARCH offer no
        // normal service; the UE reselects (or selects a PLMN) and only an
        // emergency request may go out. After #27 N1 mode is disabled (§4.9).
        let emergency = matches!(
            service_type,
            ServiceType::EmergencyServices | ServiceType::EmergencyServicesFallback
        );
        if !emergency
            && matches!(
                self.state.mm_substate(),
                MmSubState::RegisteredLimitedService | MmSubState::RegisteredPlmnSearch
            )
        {
            return Some("5GMM-REGISTERED.LIMITED-SERVICE or PLMN-SEARCH (no normal service)");
        }
        if self.n1_mode_disabled {
            return Some("N1 mode is disabled (5GMM cause #27 or #31)");
        }
        // §5.6.1.7 c) 4) exempts "a UE configured for high priority access in
        // selected PLMN": the UE's configuration, not a request's service type.
        let exempt = matches!(
            service_type,
            ServiceType::MobileTerminatedServices
                | ServiceType::EmergencyServices
                | ServiceType::EmergencyServicesFallback
        ) || self.high_priority_access;
        // §5.6.1.7 c) 7): elevated signalling is also exempt from T3346.
        if !exempt
            && service_type != ServiceType::ElevatedSignalling
            && self.timers.t3346.is_running()
        {
            return Some("T3346 (congestion backoff) is running");
        }
        if exempt {
            return None;
        }
        // §5.6.1.7 a): no service request until T3525 expires. The exempt
        // requests above (paging response, emergency, emergency services
        // fallback, high priority access) are not held.
        if self.timers.t3525.is_running() {
            return Some("T3525 (service request attempts exhausted) is running");
        }
        // A configured high-priority UE passed the `exempt` check above, so it
        // is not held here. §5.6.1.5 #28 withdraws that exemption when the
        // network indicates "High priority access UEs are not exempt from
        // service area restrictions"; that indication is not parsed yet, so
        // such a UE is always treated as exempt.
        if self.state.mm_substate() == MmSubState::RegisteredNonAllowedService {
            return Some("5GMM-REGISTERED.NON-ALLOWED-SERVICE (restricted service area)");
        }
        if self
            .sr_backoff_until
            .is_some_and(|until| std::time::Instant::now() < until)
        {
            return Some("backing off after a Service Reject");
        }
        None
    }

    /// Start the local backoff after a SERVICE REJECT that left the user plane
    /// down and named no wait of its own (#313).
    fn start_service_reject_backoff(&mut self) {
        self.sr_reject_count = self.sr_reject_count.saturating_add(1);
        let doublings = (self.sr_reject_count - 1).min(16);
        let wait = SERVICE_REJECT_BACKOFF_BASE
            .saturating_mul(1u32 << doublings)
            .min(SERVICE_REJECT_BACKOFF_MAX);
        info!(
            "Service Request backoff {wait:?} after {} consecutive reject(s)",
            self.sr_reject_count
        );
        self.sr_backoff_until = Some(std::time::Instant::now() + wait);
    }

    fn handle_service_accept(&mut self, plain: &[u8]) -> Vec<MmOutput> {
        info!("Service Accept received");
        // §5.6.1.1: "a service request procedure is successfully completed"
        // resets the counter; Table 10.2.1 stops T3525 when user-plane
        // resources are established, which a SERVICE ACCEPT for signalling
        // does not do (#323)
        self.reset_service_request_attempts();
        if !matches!(
            self.pending_service_type,
            Some(ServiceType::Signalling | ServiceType::ElevatedSignalling)
        ) {
            self.stop_t3525("user-plane resources established");
        }
        let accept = ServiceAccept::decode(&mut &plain[3..]);
        // #601, TS 24.501 §5.6.1.4.1: the user plane is back only for the
        // sessions the request named in its Uplink data status and the PDU
        // session reactivation result does not report failed (bit n set = PSI
        // n's user plane not re-established, §9.11.3.42). The AMF includes the
        // result whenever the request named sessions; an Accept without it
        // reports none failed. Reading the absence as a failure instead would
        // hold a session's uplink for good against a network that omits the IE
        // after setting the user plane up, because every new request would end
        // the same way. (A Registration Accept without it is different: the
        // Service Request that follows it decides, #337.)
        //
        // A request that named no session (answering a page, signalling) brings
        // back none here. RRC indicates each session whose DRB the network sets
        // up (nextgsim #605, `on_user_plane_indication`); this inference is the
        // fallback for a session that kept its DRB, which no indication reports.
        // It leaves alone a session RRC reported on this connection: RRC's
        // report decides (`lower_layer_reported`). One RRC released and has not
        // set up again by now is still down: the network answered without a
        // DRB for it (from CM-CONNECTED the AMF builds the Accept before the
        // RAN's outcome, TS 23.502 §4.2.3.2 step 12, and the gNB can fail the
        // setup yet deliver it), so it backs off like a failed one rather than
        // asking again on its next packet. A DRB after the Accept brings it up and resets the
        // backoff. An Initial Context Setup delivers its NAS PDU before its DRBs,
        // on a new connection where nothing is reported yet, and still forwards
        // it when it fails a session (TS 38.413 §8.3.1.2): on a connection RRC
        // set up the inference waits for each session's DRB (#643,
        // `note_user_plane_inferred`).
        let requested = self.sr_uplink_data_status.take().unwrap_or(0);
        let failed = accept
            .as_ref()
            .ok()
            .and_then(|acc| acc.pdu_session_reactivation_result)
            .map_or(0, |result| result & requested);
        let reported = self.lower_layer_reported;
        self.note_user_plane_inferred(requested & !failed & !reported);
        self.note_user_plane_failed(failed | (requested & reported & self.up_down));
        self.trim_held_uplink();
        self.sr_reject_count = 0;
        self.sr_backoff_until = None;
        self.sr_abort_retries = 0;
        self.sr_abort_retry_at = None;
        self.timers.stop(TIMER_T3517, true);
        self.timers.stop(TIMER_T3516, true);
        self.res_star = None;
        self.state
            .switch_mm_state(MmSubState::RegisteredNormalService);
        self.state.switch_cm_state(CmState::Connected);

        // TS 24.501 §5.6.1.4.1 a): the UE shall locally release every PDU
        // session that is active on the UE but indicated as inactive in the
        // PDU session status IE. Before this the handler took no message bytes
        // at all, so the decoded IE was discarded and a session the network had
        // released stayed up on the UE with a live TUN device, black-holing
        // whatever was written to it.
        //
        // A decode failure must not undo the state transitions above: the
        // Service Accept has already been accepted and integrity-verified by
        // the time it reaches here, so the procedure completed. Only the
        // optional reconciliation is lost.
        let mut outs = Vec::new();
        match accept {
            Ok(acc) => {
                if let Some(status) = acc.pdu_session_status {
                    outs.push(MmOutput::NetworkPduSessionStatus {
                        status,
                        message: PduSessionStatusMessage::ServiceAccept,
                    });
                }
                // The reactivation result says which of the sessions the UE
                // ASKED to reactivate the network actually brought up. A
                // session the network refused is still active on the UE per
                // §5.6.1.4.1, so it is asked for again after its backoff (#601);
                // the PDU session status IE above is the member that decides
                // releases.
                if let Some(result) = acc.pdu_session_reactivation_result {
                    info!("Service Accept PDU session reactivation result: {result:#06x}");
                }
            }
            Err(e) => {
                warn!(
                    "Service Accept accepted but its body did not decode ({e:?}); \
                     PDU session status not reconciled"
                );
            }
        }
        // #601: uplink held for a session the request did not name (it arrived
        // while the request ran) asks now; a failed one waits for its backoff.
        outs.extend(self.retry_held_uplink_service_request("After the Service Accept"));
        outs
    }

    fn handle_service_reject(&mut self, plain: &[u8], protected: bool) -> Vec<MmOutput> {
        let rej = match ServiceReject::decode(&mut &plain[3..]) {
            Ok(rej) => rej,
            Err(e) => {
                warn!("Failed to decode Service Reject: {e:?}");
                return self.send_invalid_mandatory_information_status();
            }
        };
        // The cause octet as sent: #78 has no MmCause variant, so the decoded
        // value cannot tell it apart from any other unknown cause.
        let raw_cause = plain.get(3).copied().unwrap_or(0);
        // TS 24.501 §5.6.1.5: a SERVICE REJECT with #76 or #78 that is not
        // integrity protected is discarded, before anything else acts on it.
        // Defence in depth: the §4.4.4.2 allow-list (`allowed_before_secure_exchange`)
        // already drops such a reject before it reaches here (#361 review).
        if !protected && matches!(raw_cause, 76 | 78) {
            warn!("Service Reject with cause #{raw_cause} without integrity protection: discarded");
            return Vec::new();
        }
        let cause = rej.mm_cause.value;
        warn!("Service Reject: cause {:?} (#{raw_cause})", cause);
        self.timers.stop(TIMER_T3517, true);
        // §5.6.1.1: "a service request procedure is rejected" resets the
        // attempt counter (#323)
        self.reset_service_request_attempts();
        if !protected {
            if let Some(outs) = self.handle_unprotected_reject(raw_cause, cause, true) {
                return outs;
            }
        }
        // `up_down` is NOT cleared here (#313). Only the arms
        // that release the PDU sessions clear it; after any other reject the
        // user plane is still down, so uplink stays held and a new request is
        // gated on T3346, NON-ALLOWED-SERVICE, LIMITED-SERVICE, PLMN-SEARCH or
        // the backoff instead.

        let mut outs = Vec::new();
        // §5.6.1.5: an integrity-protected reject's PDU session status IE says
        // which sessions the AMF still has; the UE releases the others locally.
        // From an unprotected one it is ignored.
        if let Some(status) = rej.pdu_session_status {
            if protected {
                outs.push(MmOutput::NetworkPduSessionStatus {
                    status,
                    message: PduSessionStatusMessage::ServiceReject,
                });
            } else {
                warn!("Service Reject PDU session status ignored: not integrity protected");
            }
        }
        // §5.6.1.5, "Regardless of the 5GMM cause value received in the SERVICE
        // REJECT message via satellite NG-RAN": the forbidden-TAI IEs.
        let mut tais_changed = self.store_service_reject_forbidden_tais(&rej);
        let snpn = self.identity.snpn_nid.is_some();

        match cause {
            MmCause::IllegalUe | MmCause::IllegalMe | MmCause::FiveGsServicesNotAllowed => {
                // Same terminal handling as for registration (5.6.1.5)
                self.clear_user_plane_state();
                self.held_uplink_data_status = None;
                self.state
                    .switch_update_status(UpdateStatus::RoamingNotAllowed);
                self.delete_registration_context();
                if cause != MmCause::FiveGsServicesNotAllowed {
                    // #3/#6 also delete the equivalent PLMNs.
                    self.equivalent_plmns.clear();
                }
                self.usim_invalid = true;
                // As for a REGISTRATION REJECT: integrity checked, the event
                // counter goes to its maximum.
                if protected {
                    self.usim_invalid_events = USIM_INVALID_EVENTS_MAX;
                }
                self.persist_state();
                // §5.6.1.5 #3/#6/#7: "shall enter the state
                // 5GMM-DEREGISTERED.NO-SUPI" (#361 review).
                self.state.switch_mm_state(MmSubState::DeregisteredNoSupi);
                // 5GMM-DEREGISTERED holds no PDU sessions (TS 24.501 §5.6.1.5).
                outs.push(MmOutput::ReleasePduSessionsLocally);
                outs.push(MmOutput::RegistrationFailed(cause));
            }
            MmCause::UeIdentityCannotBeDerived => {
                // §5.6.1.5 #9: 5U2, delete the 5G-GUTI, last visited registered
                // TAI, TAI list and ngKSI, 5GMM-DEREGISTERED, and a new initial
                // registration.
                self.clear_user_plane_state();
                self.state.switch_update_status(UpdateStatus::NotUpdated);
                self.held_uplink_data_status = None;
                self.delete_registration_context();
                self.state
                    .switch_mm_state(MmSubState::DeregisteredNormalService);
                outs.extend(self.reregister_after_identity_loss());
            }
            MmCause::ImplicitlyDeregistered => {
                // §5.6.1.5 #10: "The UE shall enter the state
                // 5GMM-DEREGISTERED.NORMAL-SERVICE. The UE shall delete any mapped
                // 5G NAS security context or partial native 5G NAS security
                // context", then "perform a new initial registration procedure".
                // Nothing else is deleted: the 5G-GUTI and a full native context
                // stay, so the registration is GUTI-based and integrity protected
                // (#361 review; this used to share #9's deletions).
                self.clear_user_plane_state();
                self.held_uplink_data_status = None;
                let partial_or_mapped = self.sec.tsc() == SecurityContextType::Mapped
                    || self.sec.state() != SecurityContextState::Active;
                if partial_or_mapped {
                    self.sec.reset();
                }
                // The partial native context of a re-authentication, kept
                // beside the one in use (#637).
                self.partial_native = None;
                self.state
                    .switch_mm_state(MmSubState::DeregisteredNormalService);
                outs.extend(self.reregister_after_identity_loss());
            }
            // #11 PLMN not allowed, #73 serving network not authorized: leave
            // the PLMN. From an SNPN cell both are abnormal (§5.6.1.7).
            MmCause::PlmnNotAllowed | MmCause::ServingNetworkNotAuthorized if !snpn => {
                self.clear_user_plane_state();
                self.state
                    .switch_update_status(UpdateStatus::RoamingNotAllowed);
                self.delete_registration_context();
                self.equivalent_plmns.clear();
                if !self.forbidden_plmns.contains(&self.identity.plmn_bcd) {
                    self.forbidden_plmns.push(self.identity.plmn_bcd);
                }
                self.state
                    .switch_mm_state(MmSubState::DeregisteredPlmnSearch);
                outs.push(MmOutput::ReleasePduSessionsLocally);
                outs.push(MmOutput::PlmnSearchNeeded);
                outs.push(MmOutput::RegistrationFailed(cause));
            }
            // #12 tracking area not allowed: the TA goes on the "regional
            // provision of service" list and the UE de-registers.
            MmCause::TrackingAreaNotAllowed => {
                self.clear_user_plane_state();
                self.state
                    .switch_update_status(UpdateStatus::RoamingNotAllowed);
                let tai = self.current_tai_for_reject();
                self.delete_registration_context();
                if let Some(tai) = tai {
                    tais_changed |= Self::add_forbidden_tai(&mut self.forbidden_tais_service, tai);
                }
                self.state
                    .switch_mm_state(MmSubState::DeregisteredLimitedService);
                outs.push(MmOutput::ReleasePduSessionsLocally);
                outs.push(MmOutput::RegistrationFailed(cause));
            }
            // #13 roaming not allowed in this TA: the UE stays registered, the TA
            // goes on the "roaming" list and out of the TAI list, PLMN selection.
            MmCause::RoamingNotAllowedInTa => {
                self.state
                    .switch_update_status(UpdateStatus::RoamingNotAllowed);
                if let Some(tai) = self.current_tai_for_reject() {
                    tais_changed |= Self::add_forbidden_tai(&mut self.forbidden_tais_roaming, tai);
                    self.remove_tai_from_tai_list(&tai);
                }
                self.state.switch_mm_state(MmSubState::RegisteredPlmnSearch);
                outs.push(MmOutput::PlmnSearchNeeded);
            }
            // #15 no suitable cells in TA: REGISTERED.LIMITED-SERVICE and a
            // suitable cell in another TA. The current TAI is not stored when
            // the reject names the forbidden TAIs itself, or carries an access
            // technology utilization control IE under integrity protection.
            MmCause::NoSuitableCellsInTa => {
                let store_current = rej.forbidden_tais_roaming.is_none()
                    && !(rej.access_tech_utilization_control.is_some() && protected);
                if store_current {
                    if let Some(tai) = self.current_tai_for_reject() {
                        tais_changed |=
                            Self::add_forbidden_tai(&mut self.forbidden_tais_roaming, tai);
                        self.remove_tai_from_tai_list(&tai);
                    }
                }
                self.state
                    .switch_mm_state(MmSubState::RegisteredLimitedService);
            }
            // #27 N1 mode not allowed.
            MmCause::N1ModeNotAllowed => {
                self.state
                    .switch_update_status(UpdateStatus::RoamingNotAllowed);
                self.n1_mode_disabled = true;
                self.state
                    .switch_mm_state(MmSubState::RegisteredLimitedService);
            }
            // #74/#75 apply only from an SNPN cell (otherwise abnormal).
            MmCause::TemporarilyNotAuthorizedForSnpn | MmCause::PermanentlyNotAuthorizedForSnpn
                if snpn =>
            {
                self.clear_user_plane_state();
                self.state
                    .switch_update_status(UpdateStatus::RoamingNotAllowed);
                self.delete_registration_context();
                if cause == MmCause::TemporarilyNotAuthorizedForSnpn {
                    self.snpn_temporarily_forbidden = true;
                } else {
                    self.snpn_permanently_forbidden = true;
                }
                self.state
                    .switch_mm_state(MmSubState::DeregisteredPlmnSearch);
                outs.push(MmOutput::ReleasePduSessionsLocally);
                outs.push(MmOutput::PlmnSearchNeeded);
                outs.push(MmOutput::RegistrationFailed(cause));
            }
            MmCause::Congestion => {
                // §5.6.1.5 #22: with a T3346 value the UE starts T3346 and may
                // initiate the service request again once it expires. Without
                // one (or a zero value) nothing tells it when, so the local
                // backoff applies.
                let secs = rej.t3346_value.map(gprs_timer2_seconds).unwrap_or(0);
                if secs > 0 {
                    // An unprotected reject's value is not trusted: T3346 then
                    // runs for a random value from TS 24.008's default range,
                    // 15 to 30 minutes (§5.6.1.5 #22).
                    let secs = if protected {
                        secs
                    } else {
                        use rand::Rng;
                        rand::thread_rng().gen_range(15 * 60..=30 * 60)
                    };
                    self.timers
                        .start_with_timer2(TIMER_T3346, GprsTimer2::new(secs), true);
                    info!("T3346 (congestion backoff) started: {secs}s");
                } else {
                    // No usable T3346 value: an abnormal case (§5.6.1.7 i):
                    // REGISTERED, procedure aborted. The backoff is this UE's.
                    self.start_service_reject_backoff();
                }
                self.state
                    .switch_mm_state(MmSubState::RegisteredNormalService);
            }
            MmCause::RestrictedServiceArea => {
                // §5.6.1.5 #28: enter 5GMM-REGISTERED.NON-ALLOWED-SERVICE, wait
                // for the release of the N1 NAS signalling connection and perform
                // the registration procedure for mobility and periodic update
                // (unless the request was for elevated signalling, which then
                // waits for an allowed area). The PDU sessions stay; their user
                // plane cannot be activated meanwhile (§5.3.5).
                self.state
                    .switch_mm_state(MmSubState::RegisteredNonAllowedService);
                if self.pending_service_type != Some(ServiceType::ElevatedSignalling) {
                    if self.state.is_connected() {
                        self.mobility_registration_on_release = true;
                    } else {
                        outs.extend(self.build_and_send_registration(
                            RegistrationType::MobilityRegistrationUpdating,
                        ));
                    }
                }
            }
            // Every other cause, and those §5.6.1.5 itself calls abnormal here:
            // #11/#73 from an SNPN cell, #31 (this UE indicates no CIoT
            // optimization), #36 (not an IAB-node; no MmCause variant, so it
            // lands here), #72 over 3GPP access, #74/#75 from a non-SNPN cell,
            // #76 (this UE does not support CAG, so it holds no CAG lists to
            // update), #77 (not wireline), #78 (not a satellite cell). §5.6.1.7
            // i): 5GMM-REGISTERED, procedure aborted, resources released. Nothing
            // says when to retry, so the backoff is this UE's own.
            _ => {
                self.start_service_reject_backoff();
                self.state
                    .switch_mm_state(MmSubState::RegisteredNormalService);
            }
        }
        if tais_changed {
            outs.push(self.forbidden_tais_output());
        }
        outs
    }

    /// Store the TAIs of a SERVICE REJECT's forbidden-TAI IEs (TS 24.501
    /// §5.6.1.5, "Regardless of the 5GMM cause value received in the SERVICE
    /// REJECT message via satellite NG-RAN"), if not already stored.
    /// Only TAIs of the serving PLMN or an equivalent PLMN are kept; the rest
    /// are ignored. True if a list changed.
    ///
    /// Rel-19 scopes these IEs to a reject received via satellite NG-RAN, and
    /// the AMF includes them only then. This NAS layer does not know whether
    /// the cell is a satellite one, so it honours them whenever they arrive: an
    /// AMF that sends them means them.
    fn store_service_reject_forbidden_tais(&mut self, rej: &ServiceReject) -> bool {
        let serving_plmn: [u8; 3] = match self.serving_tai {
            Some(t) => [t[0], t[1], t[2]],
            None => self.identity.plmn_bcd,
        };
        let ours = |tai: &[u8; 6]| {
            let plmn = [tai[0], tai[1], tai[2]];
            plmn == serving_plmn || self.equivalent_plmns.contains(&plmn)
        };
        let mut roaming: Vec<[u8; 6]> = Vec::new();
        let mut service: Vec<[u8; 6]> = Vec::new();
        // §5.6.1.5: the roaming list takes the IE's TAIs only "if the UE receives
        // the Forbidden TAI(s) for the list of "5GS forbidden tracking areas for
        // roaming" IE and the Access technology utilization control IE is not
        // included in the SERVICE REJECT message" (#361 review). The regional
        // provision list has no such condition.
        if let (Some(ref v), None) = (
            &rej.forbidden_tais_roaming,
            &rej.access_tech_utilization_control,
        ) {
            roaming = tai_list_entries(v)
                .into_iter()
                .filter(|t| ours(t))
                .collect();
        }
        if let Some(ref v) = rej.forbidden_tais_service {
            service = tai_list_entries(v)
                .into_iter()
                .filter(|t| ours(t))
                .collect();
        }
        let mut changed = false;
        for tai in roaming {
            changed |= Self::add_forbidden_tai(&mut self.forbidden_tais_roaming, tai);
        }
        for tai in service {
            changed |= Self::add_forbidden_tai(&mut self.forbidden_tais_service, tai);
        }
        changed
    }

    // ========================================================================
    // Deregistration procedure (TS 24.501 Section 5.5.2)
    // ========================================================================

    /// Start a UE-originating deregistration: switch-off, or a normal
    /// de-registration.
    pub fn start_deregistration(&mut self, switch_off: bool) -> Vec<MmOutput> {
        self.start_deregistration_for(if switch_off {
            DeregistrationCause::SwitchOff
        } else {
            DeregistrationCause::ExplicitDeregistration
        })
    }

    /// Start a UE-originating deregistration for `cause`. A switch-off and a
    /// USIM removal send de-registration type "switch off": TS 24.501 §5.5.2.1,
    /// "If the de-registration procedure is triggered due to USIM removal, the
    /// UE shall indicate "switch off" in the De-registration type IE" (#624).
    /// Every other cause sends a normal de-registration, which
    /// [`DeregistrationCause::Disable5g`] ends in 5GMM-NULL (#606).
    ///
    /// A "switch off" de-registration is over once the request is sent: the UE
    /// starts no T3521 (§5.5.2.2.1) and the AMF sends no DEREGISTRATION ACCEPT
    /// (§5.5.2.2.2). [`Self::end_deregistration`] ends it at once, in the state
    /// its cause gives: 5GMM-NULL for a switch-off, 5GMM-DEREGISTERED.NO-SUPI
    /// for a USIM removal. Before #624 a USIM removal went as a normal
    /// de-registration, with T3521 and a wait for the Accept.
    pub fn start_deregistration_for(&mut self, cause: DeregistrationCause) -> Vec<MmOutput> {
        use nextgsim_nas::ies::ie1::{
            DeRegistrationAccessType, IeDeRegistrationType, ReRegistrationRequired,
            SwitchOff as NasSwitchOff,
        };

        let switch_off = matches!(
            cause,
            DeregistrationCause::SwitchOff | DeregistrationCause::UsimRemoval
        );
        // Not registered and no registration in progress: there is no
        // registration to end, so no DEREGISTRATION REQUEST is due (§5.5.2.2.1
        // starts the procedure for a UE registered over the access). The cause
        // still applies locally (#686): `disable-5g` enters 5GMM-NULL,
        // `remove-sim` NO-SUPI and drops the USIM's data, a switch-off
        // 5GMM-NULL. Reachable since the CLI accepts `disable-5g` and
        // `remove-sim` from 5GMM-DEREGISTERED; before, a request went out from
        // any state.
        if !self.state.is_registered() && !self.timers.t3510.is_running() {
            info!(
                "De-registration ({cause}) from {}: no registration to end, applied locally",
                self.state.mm_substate()
            );
            if cause == DeregistrationCause::ExplicitDeregistration {
                return Vec::new();
            }
            // 5GS services disabled stay disabled: a USIM removed in 5GMM-NULL
            // leaves the UE there, with the USIM unavailable.
            let was_null = self.state.mm_substate() == MmSubState::Null;
            self.dereg_cause = Some(cause);
            self.end_deregistration();
            if was_null {
                self.state.switch_mm_state(MmSubState::Null);
            }
            return if cause == DeregistrationCause::UsimRemoval {
                self.forget_removed_usim().into_iter().collect()
            } else {
                Vec::new()
            };
        }
        // A registration in progress (T3510 running) meets the de-registration
        // (#695):
        // - an initial registration is aborted, and the de-registration is
        //   performed (TS 24.501 §5.5.1.2.7 f));
        // - a mobility or periodic update is aborted for a switch-off or a USIM
        //   removal (§5.5.1.3.7 l)); for any other cause "the UE initiated
        //   de-registration procedure shall be initiated after successful
        //   completion of the registration procedure for mobility and periodic
        //   registration update", as a TAI change does it (#610).
        // Both clauses have the request carry the REGISTRATION REQUEST's
        // identity: the 5G-GUTI, else the SUCI, which §5.5.2.2.1 b) reuses
        // while T3519 runs ([`Self::deregistration_identity`], #687).
        // Before, T3510 ran on: its expiry moved the UE out of 5GMM-NULL,
        // NO-SUPI or DEREGISTERED-INITIATED, into 5GMM-REGISTERED for an update,
        // and the retry it scheduled registered the switched-off UE again.
        if self.timers.t3510.is_running() {
            if self.pending_is_registration_update() && !switch_off {
                self.deregistration_after_update = Some((cause, self.pending_reg_type));
                info!(
                    "De-registration ({cause}) deferred until the {:?} in progress completes \
                     (TS 24.501 §5.5.1.3.7 l))",
                    self.pending_reg_type
                );
                return Vec::new();
            }
            self.timers.stop(TIMER_T3510, true);
            info!(
                "{:?} in progress aborted for the de-registration ({cause}) (TS 24.501 \
                 §5.5.1.2.7 f), §5.5.1.3.7 l))",
                self.pending_reg_type
            );
        }
        self.dereg_cause = Some(cause);
        // It replaces one a TAI change left to re-initiate (#610).
        self.deregistration_after_update = None;
        let dereg_type = IeDeRegistrationType::new(
            DeRegistrationAccessType::ThreeGppAccess,
            ReRegistrationRequired::NotRequired,
            if switch_off {
                NasSwitchOff::SwitchOff
            } else {
                NasSwitchOff::NormalDeRegistration
            },
        );
        let mobile_identity = self.deregistration_identity(cause);
        let req = DeregistrationRequestUeOriginating::new(
            dereg_type,
            self.sec.nas_ksi(),
            mobile_identity,
        );
        let mut plain = Vec::new();
        req.encode(&mut plain);

        self.state
            .switch_mm_state(MmSubState::DeregisteredInitiated);
        if switch_off {
            // No response expected on "switch off" (§5.5.2.2.2).
            self.dereg_pdu = None;
        } else {
            self.dereg_pdu = Some(plain.clone());
            self.timers.start(TIMER_T3521, true);
        }
        info!("Sending Deregistration Request (switch_off={switch_off}, cause={cause})");
        let pdu = self.protect_deregistration_request(plain);
        if switch_off {
            // The AMF answers "switch off" with no DEREGISTRATION ACCEPT
            // (§5.5.2.2.2) and no T3521 runs (§5.5.2.2.1), so nothing would ever
            // move the UE out of 5GMM-DEREGISTERED-INITIATED: the procedure
            // ends now, in the state its cause gives
            // ([`Self::apply_own_deregistration_end`]). A switched-off UE may
            // power down as soon as the request is sent (§5.5.2.2.1): 5GMM-NULL.
            // A USIM removal leaves the UE in NO-SUPI (#624). Ended after
            // protecting, so the request still goes out under the active
            // context. T3512 stops (`end_deregistration`) as on the Accept:
            // left running, a switched-off UE started a periodic registration
            // update 9 minutes later against an AMF that had deleted its
            // context. Any partial native context goes with it (§4.4.2.1.1 g),
            // #637).
            self.end_deregistration();
        }
        let mut outs = vec![MmOutput::SendNasPdu(pdu)];
        if cause == DeregistrationCause::UsimRemoval {
            // After the request: it identifies the UE with the removed USIM's
            // 5G-GUTI, under its security context (#686).
            outs.extend(self.forget_removed_usim());
        }
        outs
    }

    /// The 5GS mobile identity of a DEREGISTRATION REQUEST for `cause`, by
    /// TS 24.501 §5.5.2.2.1 (#687): the valid 5G-GUTI; without one, the SUCI:
    /// - a) T3519 not running and the de-registration not due to USIM
    ///   removal: a fresh SUCI, stored, with T3519 started;
    /// - b) T3519 running: the stored SUCI, with T3519 left running;
    ///
    /// and with neither a 5G-GUTI nor a valid SUCI, the PEI (here the
    /// IMEISV, TS 23.003 §6.4): a USIM removal with T3519 not running, or a
    /// UE without a valid USIM, such as one registered for emergency services
    /// with the PEI (NOTE 2). Before, every cause sent `identity.suci`, stored
    /// it and restarted T3519, whether or not T3519 ran (and the comment
    /// cited §5.5.2.2.2).
    fn deregistration_identity(&mut self, cause: DeregistrationCause) -> Ie5gsMobileIdentity {
        if let Some(ref guti) = self.stored_guti {
            return guti.clone();
        }
        if let Some(suci) = self.stored_suci_while_t3519_running() {
            return Ie5gsMobileIdentity::new(MobileIdentityType::Suci, suci);
        }
        if cause != DeregistrationCause::UsimRemoval && !self.usim_invalid {
            let suci = self.identity.suci.clone();
            self.store_suci_and_arm_t3519(suci.clone());
            return Ie5gsMobileIdentity::new(MobileIdentityType::Suci, suci);
        }
        build_imeisv_identity(&self.identity.imei_sv)
    }

    /// Protect a DEREGISTRATION REQUEST (UE originating) for sending now (#600).
    ///
    /// Sent from 5GMM-IDLE, it is an initial NAS message (TS 24.501 §4.4.6). With
    /// a valid 5G NAS security context it is then integrity protected but not
    /// ciphered: security header type 1 (TS 33.501 §6.4.6). Every IE it has (the
    /// de-registration type, the ngKSI and the 5GS mobile identity) is a
    /// cleartext IE, so it goes as is, with no NAS message container (§4.4.6 b)
    /// 3)). The AMF reads the 5GS mobile identity to find the UE's context; sent
    /// ciphered, it could not, and dropped the request ("Unhandled NAS message
    /// type 0xa3"). On an established NAS signalling connection it is protected
    /// like any other uplink message. A T3521 retransmission is protected for
    /// the CM state it goes out in: from 5GMM-IDLE when T3521 expired before any
    /// connection came up, on the connection otherwise. A release of the
    /// connection before the DEREGISTRATION ACCEPT aborts the procedure instead
    /// (TS 24.501 §5.5.2.2.6 a), #606), so no retransmission follows it.
    fn protect_deregistration_request(&mut self, plain: Vec<u8>) -> Vec<u8> {
        if self.state.is_idle() && self.sec.is_active() {
            self.protect_uplink(plain, SecurityHeaderType::IntegrityProtected)
        } else {
            self.protect_if_active(plain)
        }
    }

    fn handle_deregistration_accept(&mut self) -> Vec<MmOutput> {
        if !self.deregistration_in_progress() {
            // Nothing to complete: an aborted de-registration (#606), or a
            // "switch off" one (a switch-off or a USIM removal, #624), already
            // left the UE in its final state.
            info!(
                "Deregistration Accept received with no de-registration in progress ({}): ignored",
                self.state.mm_substate()
            );
            return Vec::new();
        }
        info!("Deregistration Accept received");
        // TS 24.501 §5.5.2.2.2: T3521 stops (`end_deregistration`), T3519 stops
        // if running, and any stored SUCI is deleted (#610). Left, a SUCI sent
        // in the request was reused for up to 60 s after the de-registration.
        self.timers.stop(TIMER_T3519, true);
        self.stored_suci = None;
        self.end_deregistration();
        Vec::new()
    }

    /// A UE-initiated de-registration is in progress: 5GMM-DEREGISTERED-INITIATED
    /// and waiting for the DEREGISTRATION ACCEPT. Never for a "switch off" one
    /// (a switch-off or a USIM removal), which is over once sent (#624).
    fn deregistration_in_progress(&self) -> bool {
        self.state.mm_substate() == MmSubState::DeregisteredInitiated && self.dereg_pdu.is_some()
    }

    /// End the UE-initiated de-registration: completed, aborted, or, for a
    /// "switch off" one, sent (#624). T3521 and T3512 stopped, no uplink held,
    /// no partial native context (§4.4.2.1.1 g), #637), and what its cause
    /// leaves behind ([`Self::apply_own_deregistration_end`]): its state,
    /// 5GMM-DEREGISTERED.NORMAL-SERVICE otherwise (TS 24.501 §5.5.2.2.3,
    /// §5.5.2.2.6 a), c)).
    fn end_deregistration(&mut self) {
        self.held_uplink_data_status = None;
        self.clear_user_plane_state();
        self.timers.stop(TIMER_T3521, true);
        self.timers.stop(TIMER_T3512, true);
        // The de-registration leaves no registration to retry: T3511 and T3502
        // restart it only "if still required" (TS 24.501 Table 10.2.1). Left
        // running after a failed registration or update, their expiry sent a
        // REGISTRATION REQUEST from the state the de-registration left (#695).
        // T3346 keeps running (a switched-off UE restarts it with the time left
        // when switched on, §5.3.9), but registers only where it deferred one.
        self.timers.stop(TIMER_T3511, true);
        self.timers.stop(TIMER_T3502, true);
        self.dereg_pdu = None;
        // §4.4.2.1.1 g): leaving 5GMM-REGISTERED deletes any partial native
        // context (#637). The context in use stays for the next registration.
        self.partial_native = None;
        let cause = self.dereg_cause.take();
        let next = self
            .apply_own_deregistration_end(cause)
            .unwrap_or(MmSubState::DeregisteredNormalService);
        self.state.switch_mm_state(next);
    }

    /// Apply what a UE-initiated de-registration for `cause` leaves behind,
    /// however it ends (completed, aborted, ended by the network's
    /// DEREGISTRATION REQUEST, §5.5.2.2.6 d), or sent, for "switch off"): for a
    /// USIM removal, mark the USIM unavailable. Returns the state the UE ends
    /// in where the cause decides it (named `apply_` for that side effect,
    /// #647; it was `own_deregistration_end_state`):
    /// - switch-off: 5GMM-NULL. A switched-off UE may power down as soon as
    ///   the request is sent (§5.5.2.2.1), and 5GS services are disabled
    ///   (§5.1.3.2.1.1);
    /// - disabling 5GS services: 5GMM-NULL, the state where "5GS services are
    ///   disabled in the UE" (§5.1.3.2.1.2.1; §5.5.2.2.3 a)). Before the #610
    ///   review a collision left it in the network's substate, such as
    ///   DEREGISTERED.PLMN-SEARCH, from which the UE goes on to register;
    /// - USIM removal: the USIM is marked unavailable and the UE enters
    ///   5GMM-DEREGISTERED.NO-SUPI (§5.1.3.2.1.3.6, "USIM not available"),
    ///   where only an emergency registration may follow (§5.2.2.3.5). Before
    ///   the #610 review it entered NORMAL-SERVICE, and main.rs's cell-change
    ///   handler went on to send a normal REGISTRATION REQUEST.
    ///
    /// `None` for any other cause: the caller's state applies.
    fn apply_own_deregistration_end(
        &mut self,
        cause: Option<DeregistrationCause>,
    ) -> Option<MmSubState> {
        match cause? {
            DeregistrationCause::SwitchOff | DeregistrationCause::Disable5g => {
                Some(MmSubState::Null)
            }
            DeregistrationCause::UsimRemoval => {
                self.usim_invalid = true;
                Some(MmSubState::DeregisteredNoSupi)
            }
            _ => None,
        }
    }

    /// The USIM is gone (#686), and what belongs to it goes with it:
    /// - the 5GMM parameters TS 24.501 Annex C.1 keeps on the USIM, or in the
    ///   ME "together with the SUPI from the USIM": the 5G-GUTI, the last
    ///   visited registered TAI (and the TAI list it came from), the 5G NAS
    ///   security contexts with KAUSF and KSEAF (the partial native one too).
    ///   They are written to the state file first, when one is configured,
    ///   with the SUPI that binds them, so the same USIM finds them again and
    ///   another one deletes them ([`Self::from_config`]);
    /// - the SUCI stored with T3519 (§5.4.3.3), concealed from its SUPI;
    /// - the equivalent PLMNs (§5.3.14, "delete the stored list if the USIM is
    ///   removed") and the 5GS forbidden tracking areas (§5.3.13 a)).
    ///
    /// With no GUTI and no security context left, a later `persist_state`
    /// writes nothing over the stored copy. Before, all of it stayed in memory,
    /// and the shutdown `persist_state` wrote the GUTI and keys to a file any
    /// USIM would restore; only the emergency registration of #625 avoided
    /// using them.
    fn forget_removed_usim(&mut self) -> Option<MmOutput> {
        // TS 24.501 §5.3.20.2: the event counter is zeroed on USIM removal,
        // before the state file is written. T3247 stops so that its expiry
        // cannot make the missing USIM "valid" again. Its TAIs are cleared
        // with the forbidden lists below.
        self.usim_invalid_events = 0;
        self.unprotected_reject_tais.clear();
        self.timers.stop(TIMER_T3247, true);
        self.persist_state();
        self.stored_guti = None;
        self.tai_list = None;
        self.current_tai = None;
        self.sec.reset();
        self.partial_native = None;
        self.timers.stop(TIMER_T3519, true);
        self.stored_suci = None;
        self.forbidden_tais_roaming.clear();
        self.forbidden_tais_service.clear();
        info!(
            "USIM removed: its 5G-GUTI, TAI list and 5G NAS security context dropped \
             (TS 24.501 Annex C.1)"
        );
        self.delete_equivalent_plmns()
    }

    /// TS 24.501 §5.5.2.2.6 a): a lower-layer failure or a release of the N1
    /// NAS signalling connection before the DEREGISTRATION ACCEPT aborts the
    /// de-registration. T3521 stops and the UE enters 5GMM-DEREGISTERED, or
    /// 5GMM-NULL when it was disabling 5GS services. Left in progress, the UE
    /// sat in 5GMM-DEREGISTERED-INITIATED and retransmitted the request on each
    /// T3521 expiry (#606).
    fn abort_deregistration(&mut self, why: &str) {
        if !self.deregistration_in_progress() {
            return;
        }
        self.end_deregistration();
        warn!(
            "{why} before the Deregistration Accept: de-registration aborted, UE now {} \
             (TS 24.501 §5.5.2.2.6 a))",
            self.state.mm_substate()
        );
    }

    /// Handle a network-initiated DEREGISTRATION REQUEST (UE terminated, `0x47`).
    ///
    /// TS 24.501 §5.5.2.3.2: for a de-registration that is not "switch off" the
    /// UE sends a DEREGISTRATION ACCEPT and enters `5GMM-DEREGISTERED`; when the
    /// de-registration type indicates re-registration is required the UE locally
    /// releases its resources and initiates a fresh registration. `plain` is the
    /// deciphered 5GMM PDU (`plain[0..3]` = header, `plain[3..]` = the message
    /// body). The message reaches this arm only once the secure exchange is
    /// established on the connection: before it, a `0x47` is discarded earlier
    /// by the TS 24.501 §4.4.4.2 allow-list, plain or integrity protected (#633).
    fn handle_network_deregistration(&mut self, plain: &[u8]) -> Vec<MmOutput> {
        let mut body = &plain[3..];
        let msg = match DeregistrationRequestUeTerminated::decode(&mut body) {
            Ok(m) => m,
            Err(e) => {
                warn!("Malformed network DEREGISTRATION REQUEST: {e}");
                return self.send_invalid_mandatory_information_status();
            }
        };

        // TS 24.501 §5.5.2.2.6 d): it collides with a normal de-registration of
        // the UE's own. (A "switch off" one has none in progress. A switch-off
        // left the UE in 5GMM-NULL, where this message is ignored, see
        // `handle_downlink`. A USIM removal left it in NO-SUPI, RM-DEREGISTERED,
        // where the procedure below does not process it, #624.)
        let colliding = self.deregistration_in_progress();

        // Drive the TS 24.501 §5.5.2.3.2 receive-side procedure with the current
        // registration state.
        let rm_state = self.state.rm_state();
        let proc = DeregistrationProcedure::new();
        let result = match proc.receive_deregistration_request(&msg, rm_state) {
            Ok(r) => r,
            Err(e) => {
                warn!("Network de-registration not processed: {e}");
                return Vec::new();
            }
        };

        // Apply the network-signalled context clearing.
        if result.clear_guti {
            self.stored_guti = None;
        }
        if result.clear_tai_list {
            self.tai_list = None;
            self.current_tai = None;
        }
        if result.clear_equivalent_plmn {
            self.equivalent_plmns.clear();
        }
        if result.invalidate_usim {
            self.usim_invalid = true;
        }
        if let Some(status) = result.new_update_status {
            self.state.switch_update_status(status);
        }

        let mut outs = Vec::new();

        // Send DEREGISTRATION ACCEPT unless the procedure suppressed it (e.g. a
        // non-3GPP-access request, where an MM status is sent instead).
        if let Some(accept) = result.accept {
            let mut pdu = Vec::new();
            accept.encode(&mut pdu);
            info!("Network-initiated de-registration: sending Deregistration Accept");
            outs.push(MmOutput::SendNasPdu(self.protect_if_active(pdu)));
            // De-registered over 3GPP access: the PDU sessions go with it, so the
            // default session is re-established after the next registration
            // (nextgsim #272). The UE-initiated path already did this.
            outs.push(MmOutput::ReleasePduSessionsLocally);
        }

        if let Some(sub) = result.new_sub_state {
            // §4.4.2.1.1 g): leaving 5GMM-REGISTERED deletes any partial native
            // context (#637), whether or not a re-registration follows.
            self.partial_native = None;
            self.state.switch_mm_state(sub);
            if colliding {
                // §5.5.2.2.6 d): handled as §5.5.2.3.2 says, it ends the UE's
                // own de-registration. T3521 belongs to that procedure only
                // (Table 10.2.1): left running, its expiries were no-ops after
                // #606 but it outlived the procedure (#610).
                self.timers.stop(TIMER_T3521, true);
                // §5.5.2.3.2 handles the network's message; it re-enables
                // nothing the UE's own de-registration disabled: a Disable5g
                // one still ends in 5GMM-NULL. (A USIM removal never collides:
                // it is over once sent, #624.)
                let cause = self.dereg_cause.take();
                if let Some(end) = self.apply_own_deregistration_end(cause) {
                    self.state.switch_mm_state(end);
                }
            }
            self.dereg_pdu = None;
        }
        // A request this UE does not act on (for non-3GPP access only) leaves
        // its own 3GPP de-registration running: T3521 and the DEREGISTRATION
        // ACCEPT still end it. Before #610 it was dropped here, and the UE
        // stayed in 5GMM-DEREGISTERED-INITIATED with nothing to end it.

        // §5.5.2.3.2: re-registration required — release local resources and
        // initiate an initial registration "after the completion of the
        // de-registration procedure and the release of the existing NAS
        // signalling connection". Sending it at once put the REGISTRATION
        // REQUEST on the connection the AMF was already releasing after the
        // DEREGISTRATION ACCEPT: amfd took it into a UE context it then
        // released, nothing answered, and every such re-registration waited
        // out T3510 before the retry succeeded (issue #265).
        //
        // §5.5.2.2.6 d): not when it collided with the UE's own normal
        // de-registration. For the access type the UE named (3GPP access), the
        // UE "need not initiate the registration procedure for initial
        // registration": it was leaving. For 3GPP and non-3GPP access, the one
        // it owes is over non-3GPP access, which this UE does not have (#610).
        if result.re_registration_required && colliding {
            info!(
                "Re-registration required, but the network's de-registration collided with \
                 the UE's own: no initial registration (TS 24.501 §5.5.2.2.6 d))"
            );
        } else if result.re_registration_required {
            self.delete_registration_context();
            self.state
                .switch_mm_state(MmSubState::DeregisteredNormalService);
            if self.state.is_connected() {
                info!(
                    "Re-registration required: initial registration deferred until the \
                     NAS signalling connection is released (TS 24.501 §5.5.2.3.2)"
                );
                self.reregistration_on_release = true;
            } else {
                outs.extend(
                    self.build_and_send_registration(RegistrationType::InitialRegistration),
                );
            }
        }

        outs
    }

    /// The lower layers failed to establish the RRC connection a NAS message
    /// was waiting for (T300 expiry, RRC reject). A service request in progress
    /// is aborted: T3517 stopped, 5GMM-REGISTERED (TS 24.501 §5.6.1.7 l), #316),
    /// and so is a de-registration (§5.5.2.2.6 a), #606). A registration in
    /// progress is left to T3510.
    pub fn on_rrc_establishment_failure(&mut self) {
        // A resume that failed (T319, a reject, an RRCResume the UE could not
        // apply) ends the suspended connection (#603 review M1).
        self.suspended_secure_exchange = false;
        if self.abort_service_request("RRC connection establishment failed") {
            self.schedule_aborted_service_request_retry();
        }
        // A de-registration is aborted too (§5.5.2.2.6 a), #606).
        self.abort_deregistration("RRC connection establishment failed");
    }

    /// A SERVICE REQUEST was aborted by a release or a lower-layer failure
    /// (§5.6.1.7 l)) while uplink is held. The spec does not ask for a retry, but the
    /// uplink that triggered it is still held, and a one-shot sender (a single
    /// DNS query) sends nothing more that would trigger one (#344). So it is
    /// retried, after a doubling wait, at most [`SR_ABORT_RETRY_MAX`] times in
    /// a row; after that the held uplink waits for a new packet.
    fn schedule_aborted_service_request_retry(&mut self) {
        if self.held_uplink_data_status.is_none() {
            return;
        }
        if self.sr_abort_retries >= SR_ABORT_RETRY_MAX {
            info!(
                "Aborted Service Request not retried: {} retries in a row; held uplink waits \
                 for a new packet",
                self.sr_abort_retries
            );
            return;
        }
        let wait = SR_ABORT_RETRY_BASE.saturating_mul(1u32 << self.sr_abort_retries.min(16));
        self.sr_abort_retries += 1;
        info!(
            "Aborted Service Request retried in {wait:?} for held uplink (retry {} of \
             {SR_ABORT_RETRY_MAX})",
            self.sr_abort_retries
        );
        self.sr_abort_retry_at = Some(std::time::Instant::now() + wait);
    }

    /// No secure exchange of NAS messages any more, on this connection or on a
    /// suspended one (#603).
    fn forget_secure_exchange(&mut self) {
        self.secure_exchange = false;
        self.suspended_secure_exchange = false;
    }

    /// The RRC connection was suspended (RRC_INACTIVE, TS 38.331 §5.3.8.3).
    /// Handled as a release, as before, except that the secure exchange is
    /// kept for the resume: the N1 NAS signalling connection survives the
    /// suspend (TS 24.501 §5.3.1.4), and so does ciphering (§4.4.5). Clearing
    /// it sent every non-initial uplink after the resume unciphered (#603
    /// review M1). A suspend of a resumed-and-suspended connection (an RNA
    /// update answered with another suspend) keeps it as well.
    pub fn on_rrc_connection_suspended(&mut self) -> Vec<MmOutput> {
        let exchange = self.secure_exchange || self.suspended_secure_exchange;
        let outs = self.on_nas_signalling_connection_released();
        self.suspended_secure_exchange = exchange;
        outs
    }

    /// The suspended RRC connection was resumed (TS 38.331 §5.3.13.4): the UE
    /// is CM-CONNECTED on the same N1 NAS signalling connection, with the
    /// secure exchange it had before the suspend (#603 review M1).
    pub fn on_rrc_connection_resumed(&mut self) {
        self.state.switch_cm_state(CmState::Connected);
        // #643: the DRBs came back with the resume, and RRC indicated none.
        self.drbs_indicated = false;
        if std::mem::take(&mut self.suspended_secure_exchange) {
            self.secure_exchange = true;
        }
        debug!(
            "RRC connection resumed: secure exchange {}",
            if self.secure_exchange {
                "kept"
            } else {
                "not established"
            }
        );
    }

    /// An RRC connection was set up (TS 38.331 §5.3.3) or re-established
    /// (§5.3.7): the UE is CM-CONNECTED. A setup is a new connection, so a
    /// suspended exchange does not carry over to it (a resume that fell back to
    /// a setup, §5.3.13.5); a re-establishment keeps the connection, and its
    /// exchange, as it is.
    ///
    /// A setup, from CM-IDLE, starts with no DRB (§5.3.3.4), so RRC indicates
    /// every session's user plane on the connection, and an Accept's inference
    /// waits for it ([`Self::drbs_indicated`], #643). A re-establishment, from
    /// CM-CONNECTED, keeps the DRBs the connection had, indicated or not.
    pub fn on_rrc_connection_setup(&mut self) {
        if self.state.is_idle() {
            self.drbs_indicated = true;
        }
        self.state.switch_cm_state(CmState::Connected);
        self.suspended_secure_exchange = false;
    }

    /// The NAS signalling connection was released (RRC release or radio link
    /// failure; an RRC suspend comes here through
    /// [`Self::on_rrc_connection_suspended`], #603): the UE is CM-IDLE. Starts
    /// the initial registration a network-initiated de-registration deferred
    /// to this point (TS 24.501 §5.5.2.3.2), unless one has already been
    /// started.
    pub fn on_nas_signalling_connection_released(&mut self) -> Vec<MmOutput> {
        self.state.switch_cm_state(CmState::Idle);
        // TS 24.501 §5.5.2.2.6 a): so does a de-registration (#606).
        self.abort_deregistration("NAS signalling connection released");
        // TS 24.501 §5.6.1.7: a lower-layer release or failure before the
        // service request completes aborts the procedure; the UE stops T3517
        // and enters 5GMM-REGISTERED. Left running, T3517 kept the uplink held
        // and refused a new Service Request for up to 15 s after the connection
        // it belonged to was gone (#316).
        if self.abort_service_request("NAS signalling connection released") {
            self.schedule_aborted_service_request_retry();
        }
        // A secure exchange belongs to one connection (§4.4.4.2).
        self.forget_secure_exchange();
        // So do the user-plane resources, of every session (#288, #601), and
        // what RRC reported about them (#605): the next connection's RRC
        // reports afresh.
        if self.state.is_registered() {
            self.up_down = self.active_pdu_sessions;
        }
        self.lower_layer_reported = 0;
        // #643: no DRB is due on a connection that is gone.
        self.inferred_up = 0;
        if std::mem::take(&mut self.mobility_registration_on_release) && self.state.is_registered()
        {
            info!(
                "NAS signalling connection released after SERVICE REJECT #28: registration \
                 for mobility and periodic update (TS 24.501 §5.6.1.5)"
            );
            return self
                .build_and_send_registration(RegistrationType::MobilityRegistrationUpdating);
        }
        if !std::mem::take(&mut self.reregistration_on_release) {
            return Vec::new();
        }
        if !self.state.is_deregistered()
            || self.state.mm_substate() == MmSubState::RegisteredInitiated
        {
            debug!("Deferred re-registration dropped: a registration already ran");
            return Vec::new();
        }
        info!("NAS signalling connection released: initiating the deferred initial registration");
        self.build_and_send_registration(RegistrationType::InitialRegistration)
    }

    // ========================================================================
    // Downlink NAS handling (TS 24.501 Section 4.4)
    // ========================================================================

    /// Process a downlink 5GMM NAS PDU (raw, possibly security protected).
    ///
    /// Verifies/unwraps the outer security header, dispatches procedure
    /// messages owned by the orchestrator and returns
    /// [`MmOutput::NotHandled`] with the deciphered plain PDU for
    /// everything else.
    pub fn handle_downlink(&mut self, raw: &[u8]) -> Vec<MmOutput> {
        if raw.len() < 3 || raw[0] != 0x7E {
            warn!("Downlink NAS PDU too short or not 5GMM");
            return Vec::new();
        }
        // TS 24.501 §5.1.3.2.1.2.1: in 5GMM-NULL "no 5GS mobility management
        // function shall be performed". A switch-off puts the UE there as soon
        // as its request is sent, so this is also §5.5.2.2.6 d) and e) for a
        // switch-off: the network's DEREGISTRATION REQUEST and every 5GMM
        // common procedure message are ignored (#610). Before, an
        // AUTHENTICATION REQUEST or a SECURITY MODE COMMAND was answered and a
        // CONFIGURATION UPDATE COMMAND applied.
        if self.state.mm_substate() == MmSubState::Null {
            info!("5GMM message received in 5GMM-NULL: ignored");
            return Vec::new();
        }
        let sht_byte = raw[1] & 0x0F;
        let Ok(sht) = SecurityHeaderType::try_from(sht_byte) else {
            warn!("Unknown security header type 0x{sht_byte:02x}");
            return Vec::new();
        };

        if sht == SecurityHeaderType::NotProtected {
            // TS 24.501 4.4.4.2 (last paragraph): once a secure exchange of NAS
            // messages has been established FOR THIS NAS signalling connection,
            // the UE shall discard any NAS signalling message received without
            // integrity protection. Before that, `handle_plain`'s allow-list
            // decides (e.g. SERVICE REJECT #9 from an AMF that lost the UE).
            if self.sec.is_active() && self.secure_exchange {
                warn!(
                    "Unprotected NAS message received after security activation: discarded (TS 24.501 4.4.4.2)"
                );
                return Vec::new();
            }
            return self.handle_plain(raw.to_vec(), false);
        }

        if raw.len() < 8 {
            warn!("Secured NAS PDU too short: {} bytes", raw.len());
            return Vec::new();
        }
        let mut mac = [0u8; 4];
        mac.copy_from_slice(&raw[2..6]);
        let sqn = raw[6];
        let payload = &raw[7..];

        // A Security Mode Command with a new security context is verified
        // with the keys signalled inside the message itself
        if sht.is_new_security_context()
            && payload.len() >= 3
            && payload[0] == 0x7E
            && payload[2] == u8::from(MmMessageType::SecurityModeCommand)
        {
            return self.handle_security_mode_command(payload, sqn, mac);
        }

        if !self.sec.is_active() {
            warn!(
                "Protected NAS message (SHT 0x{sht_byte:02x}) received without an active security context: discarded"
            );
            return Vec::new();
        }
        // TS 24.501 §4.4.5: "Once the encryption of NAS messages has been
        // started between the AMF and the UE, the receiver shall discard the
        // unciphered NAS messages which shall have been ciphered". From the
        // secure exchange on, the AMF ciphers every message but the SECURITY
        // MODE COMMAND, which is routed above. So a downlink that is integrity
        // protected only (security header type 1) is discarded (#662). Before,
        // it was processed. The check comes before the MAC and COUNT: the
        // security header type is outside the NAS-MAC (§4.4.3.3, octets 7 to
        // n), so a ciphered message rewritten to type 1 still verifies. It
        // used up the COUNT of the genuine message, which was then discarded as
        // a replay.
        if self.secure_exchange && !sht.is_ciphered() {
            warn!(
                "Unciphered NAS message (SHT 0x{sht_byte:02x}) received after the secure exchange: \
                 discarded (TS 24.501 §4.4.5)"
            );
            return Vec::new();
        }

        // Estimate the downlink count and verify the MAC over SQN||payload
        // (the payload is still ciphered at this point, matching the
        // sender's cipher-then-MAC order)
        let count = self.sec.estimate_downlink_count(sqn);
        let knas_int = match self.sec.keys().knas_int() {
            Some(k) => *k,
            None => {
                warn!("Active security context without KNASint: discarding message");
                return Vec::new();
            }
        };
        if let Err(e) = verify_nas_mac(
            self.sec.integrity_algorithm(),
            &knas_int,
            &count,
            NasDirection::Downlink,
            sqn,
            payload,
            &mac,
        ) {
            // TS 24.501 4.4.4.2: discard messages failing the integrity check
            warn!("Downlink NAS-MAC verification failed ({e}): message discarded");
            return Vec::new();
        }
        // TS 24.501 4.4.3.1 / 4.4.4.2: after a successful integrity check the
        // estimated downlink NAS COUNT must be strictly greater than the last
        // accepted one; a replayed or non-monotonic COUNT is discarded.
        // §4.4.3.2: "Replay protection is not applicable when 5G-IA0 is used"
        // (#677): with no integrity check a COUNT proves nothing. Before, a
        // message repeated under 5G-IA0 (e.g. a retransmission at the same
        // SQN) was discarded.
        if self.sec.integrity_algorithm() != IntegrityAlgorithm::Nia0
            && !self.sec.is_acceptable_downlink_count(&count)
        {
            warn!(
                "Downlink NAS COUNT {} not greater than last accepted {}: replay / non-monotonic, discarded",
                count.to_u32(),
                self.sec.downlink_count().to_u32()
            );
            return Vec::new();
        }
        self.sec.update_downlink_count(&count);
        // TS 24.501 §4.4.2.5 a): the AMF re-establishes the secure exchange on
        // this connection "by replying with a NAS message that is integrity
        // protected and ciphered" under the current context. An integrity
        // protected message that is not ciphered does not establish it, so the
        // UE keeps the uplink unciphered (§4.4.5, #603). Only here, after the
        // MAC and COUNT checks: a forged or replayed ciphered message must not
        // start ciphering.
        if sht.is_ciphered() {
            self.secure_exchange = true;
        }

        let mut plain = payload.to_vec();
        if sht.is_ciphered() {
            if let Some(key) = self.sec.keys().knas_enc() {
                nas_cipher(
                    self.sec.ciphering_algorithm(),
                    key,
                    &count,
                    NAS_BEARER,
                    NasDirection::Downlink,
                    &mut plain,
                );
            }
        }

        self.handle_plain(plain, true)
    }

    /// Dispatch a plain (inner) 5GMM message.
    fn handle_plain(&mut self, plain: Vec<u8>, protected: bool) -> Vec<MmOutput> {
        if plain.len() < 3 {
            warn!("Plain NAS PDU too short: {} bytes", plain.len());
            return Vec::new();
        }
        let Ok(msg_type) = MmMessageType::try_from(plain[2]) else {
            warn!("Unknown 5GMM message type 0x{:02x}", plain[2]);
            return Vec::new();
        };
        debug!("5GMM message {:?} (protected={protected})", msg_type);

        // TS 24.501 §4.4.4.2: "Except the messages listed below, no NAS
        // signalling messages shall be processed by the receiving 5GMM entity in
        // the UE or forwarded to the 5GSM entity, unless the network has
        // established secure exchange of 5GS NAS messages for the NAS signalling
        // connection". The condition is the exchange, not the security header. A
        // message that is integrity protected and not ciphered (security header
        // type 1) passed its check here but did not establish the exchange
        // (§4.4.2.5 a), #603), so it is held to the list like a plain one (#633).
        // Before, only plain messages were: a REGISTRATION ACCEPT, a network
        // DEREGISTRATION REQUEST or a DL NAS TRANSPORT with header type 1 was
        // processed on a connection the AMF had not secured.
        let secure_exchange = protected && self.secure_exchange;
        if !secure_exchange && !self.allowed_before_secure_exchange(msg_type, &plain) {
            let received = if protected {
                "integrity protected"
            } else {
                "plain (unprotected)"
            };
            warn!(
                "{msg_type:?} received {received} before the secure exchange, not on the \
                 TS 24.501 §4.4.4.2 allow-list: discarded"
            );
            return Vec::new();
        }

        match msg_type {
            MmMessageType::AuthenticationRequest => self.handle_authentication_request(&plain),
            MmMessageType::AuthenticationReject => self.handle_authentication_reject(protected),
            MmMessageType::AuthenticationResult => self.handle_authentication_result(&plain),
            MmMessageType::RegistrationAccept => self.handle_registration_accept(&plain),
            MmMessageType::RegistrationReject => self.handle_registration_reject(&plain, protected),
            MmMessageType::ServiceAccept => self.handle_service_accept(&plain),
            MmMessageType::ServiceReject => self.handle_service_reject(&plain, protected),
            MmMessageType::DeregistrationAcceptUeOriginating => self.handle_deregistration_accept(),
            MmMessageType::DeregistrationRequestUeTerminated => {
                self.handle_network_deregistration(&plain)
            }
            MmMessageType::SecurityModeCommand => {
                // TS 24.501 §5.4.2.2: the AMF sends a SECURITY MODE COMMAND
                // under security header type "integrity protected with new 5G
                // NAS security context", and `handle_downlink` routes that one
                // to `handle_security_mode_command`. One in the clear never gets
                // here (the §4.4.4.2 allow-list above). So this one came
                // protected under another security header type, and it is
                // discarded. The log said "without integrity protection" (#662).
                warn!(
                    "Security Mode Command under a security header type other than \
                     \"new 5G NAS security context\": discarded (TS 24.501 §5.4.2.2)"
                );
                Vec::new()
            }
            // Owned by the caller, but their mandatory IEs are checked here so an
            // undecodable one is answered with 5GMM STATUS #96 like the rest
            // (TS 24.501 §7.5.1).
            MmMessageType::IdentityRequest
                if IdentityRequest::decode(&mut plain.as_slice()).is_err() =>
            {
                warn!("Failed to decode Identity Request");
                self.send_invalid_mandatory_information_status()
            }
            MmMessageType::DlNasTransport if DlNasTransport::decode(&mut &plain[3..]).is_err() => {
                warn!("Failed to decode DL NAS Transport");
                self.send_invalid_mandatory_information_status()
            }
            MmMessageType::DlNasTransport
                if DlNasTransport::decode(&mut &plain[3..]).is_ok_and(|dl| {
                    dl.payload_container_type
                        == nextgsim_nas::ies::ie1::PayloadContainerType::MultiplePayloads
                }) =>
            {
                self.handle_multiple_payloads(&plain)
            }
            // TS 24.501 §5.5.2.2.6 e), during a normal de-registration: a
            // CONFIGURATION UPDATE COMMAND, and a DL NAS TRANSPORT carrying a
            // Service-level-AA container, are ignored and the de-registration
            // continues. The other 5GMM common procedures run alongside it. (A
            // switch-off ignores them all: see `handle_downlink`.) Before #610
            // the command was applied, and its "registration requested" started
            // a registration for mobility that abandoned the de-registration.
            //
            // A "Multiple payloads" DL NAS TRANSPORT is handled entry by entry
            // (`handle_multiple_payloads`), so e) applies per entry (#621, #688).
            MmMessageType::ConfigurationUpdateCommand if self.deregistration_in_progress() => {
                info!(
                    "Configuration Update Command during de-registration: ignored \
                     (TS 24.501 §5.5.2.2.6 e))"
                );
                Vec::new()
            }
            MmMessageType::DlNasTransport
                if self.deregistration_in_progress()
                    && DlNasTransport::decode(&mut &plain[3..]).is_ok_and(|dl| {
                        dl.payload_container_type
                            == nextgsim_nas::ies::ie1::PayloadContainerType::ServiceLevelAa
                    }) =>
            {
                info!(
                    "Service-level-AA container during de-registration: ignored \
                     (TS 24.501 §5.5.2.2.6 e))"
                );
                Vec::new()
            }
            _ => vec![MmOutput::NotHandled(plain)],
        }
    }

    /// A DL NAS TRANSPORT with payload container type "Multiple payloads"
    /// (TS 24.501 §5.4.5.3.3 n)): the UE decodes the container (§9.11.3.39)
    /// and handles each entry "the same as the content of the Payload
    /// container IE and the associated optional IEs as specified in bullets
    /// a) to m3)" (#688). Each entry goes out as the single DL NAS TRANSPORT
    /// it stands for, in order, for the handling of its type (main.rs). A
    /// container that does not decode is a syntactically incorrect mandatory
    /// IE: 5GMM STATUS #96 (§7.5.1), and no entry is handled. An entry of a
    /// type this UE has no handling for is ignored. During a normal
    /// de-registration a Service-level-AA entry is ignored (§5.5.2.2.6 e),
    /// per entry as decided for #621); a switch-off ignored the message before
    /// it got here. Before, the message went to the SM orchestrator as it
    /// was, which acts on N1 SM information only: every entry was lost.
    fn handle_multiple_payloads(&mut self, plain: &[u8]) -> Vec<MmOutput> {
        use nextgsim_nas::ies::ie1::PayloadContainerType;
        let entries = match DlNasTransport::decode(&mut &plain[3..])
            .and_then(|dl| DlNasTransport::decode_multiple_payloads(&dl.payload_container))
        {
            Ok(entries) => entries,
            Err(e) => {
                warn!("DL NAS Transport with Multiple payloads: {e}");
                return self.send_invalid_mandatory_information_status();
            }
        };
        let deregistering = self.deregistration_in_progress();
        let count = entries.len();
        let mut outs = Vec::with_capacity(count);
        for (i, entry) in entries.into_iter().enumerate() {
            let Some(single) = entry.to_dl_nas_transport() else {
                warn!(
                    "Multiple payloads entry {} of {count}: payload container type {} not \
                     supported: ignored",
                    i + 1,
                    entry.payload_container_type
                );
                continue;
            };
            if deregistering
                && single.payload_container_type == PayloadContainerType::ServiceLevelAa
            {
                info!(
                    "Multiple payloads entry {} of {count}: Service-level-AA container during \
                     de-registration: ignored (TS 24.501 §5.5.2.2.6 e))",
                    i + 1
                );
                continue;
            }
            debug!(
                "Multiple payloads entry {} of {count}: {:?}, handed on",
                i + 1,
                single.payload_container_type
            );
            let mut pdu = Vec::new();
            single.encode(&mut pdu);
            outs.push(MmOutput::NotHandled(pdu));
        }
        outs
    }

    /// 5GMM STATUS with cause #96 "invalid mandatory information" (TS 24.501
    /// §7.5.1, §8.2.29), the UE's answer to a 5GMM message with an imperative
    /// part error, a missing or syntactically incorrect mandatory IE, or an
    /// unknown "comprehension required" IE. §7.5.2 lists no 5GMM exception, so
    /// the procedure the message belonged to is otherwise left as it was: its
    /// timer keeps running and its retransmission decides what happens next.
    /// Before #932 (nextgcore) the UE logged the failure and sent nothing.
    fn send_invalid_mandatory_information_status(&mut self) -> Vec<MmOutput> {
        let mut pdu = Vec::new();
        FiveGMmStatus::new(MmCause::InvalidMandatoryInformation).encode(&mut pdu);
        info!("Sending 5GMM STATUS (cause #96, invalid mandatory information)");
        let pdu = self.protect_if_active(pdu);
        vec![MmOutput::SendNasPdu(pdu)]
    }

    /// TS 24.501 §4.4.4.2 allow-list: the messages the UE may process before
    /// the network has established the secure exchange of NAS messages on the
    /// connection, whether they arrive plain or integrity protected (#633).
    ///
    /// `plain` is the inner 5GMM message (`plain[2]` = message type, `plain[3]`
    /// = the first mandatory IE octet — the 5GMM cause for reject messages, or
    /// the 5GS identity type for IDENTITY REQUEST).
    fn allowed_before_secure_exchange(&self, msg_type: MmMessageType, plain: &[u8]) -> bool {
        match msg_type {
            // Authentication exchange runs before security is established.
            MmMessageType::AuthenticationRequest
            | MmMessageType::AuthenticationReject
            | MmMessageType::AuthenticationResult => true,
            // IDENTITY REQUEST is acceptable in the clear only when it requests
            // the SUCI (5GS identity type 0b001); any other requested identity
            // would leak a persistent identifier and must be protected.
            MmMessageType::IdentityRequest => plain.get(3).is_some_and(|b| b & 0x0F == 0x01),
            // A UE-originating DEREGISTRATION ACCEPT (non switch-off) is allowed.
            MmMessageType::DeregistrationAcceptUeOriginating => true,
            // REGISTRATION REJECT is processable in the clear only if its 5GMM
            // cause is not #76/#78/#81/#82 (those drive persistent forbidden-list
            // / SNPN state and must be integrity protected).
            MmMessageType::RegistrationReject => !matches!(plain.get(3), Some(76 | 78 | 81 | 82)),
            // SERVICE REJECT is processable in the clear only if its 5GMM cause
            // is not #76/#78.
            MmMessageType::ServiceReject => !matches!(plain.get(3), Some(76 | 78)),
            // Everything else (REGISTRATION ACCEPT, SERVICE ACCEPT, CONFIGURATION
            // UPDATE COMMAND, SECURITY MODE COMMAND, ...) must be protected.
            _ => false,
        }
    }

    // ========================================================================
    // UE policy delivery service (UPDP) — TS 24.501 Annex D (Wave-6 E8)
    // ========================================================================

    /// Every URSP rule across all stored UE policy sections (TS 24.526 §5.2).
    ///
    /// The rules were decoded and stored and had no reader other than a unit
    /// test, so a PCF's URSP had no runtime effect at all (#47). This is what
    /// hands them to the SM orchestrator's evaluation engine.
    ///
    /// Rules from ALL sections are returned together, not per section: a section
    /// is a delivery/versioning unit (its UPSC is how the PCF replaces or deletes
    /// it), while the URSP the UE evaluates is the union of what it holds. §5.2
    /// orders by precedence across the whole policy, not within a section.
    pub fn all_ursp_rules(&self) -> Vec<UrspRule> {
        self.ue_policy_sections
            .values()
            .filter_map(StoredUePolicySection::ursp_rules)
            .flatten()
            .collect()
    }

    /// Number of UE policy sections currently stored (test/observability hook).
    pub fn ue_policy_section_count(&self) -> usize {
        self.ue_policy_sections.len()
    }

    /// The stored UE policy section for `(plmn, upsc)`, if any (test hook).
    pub fn ue_policy_section(&self, plmn: PlmnId, upsc: u16) -> Option<&StoredUePolicySection> {
        self.ue_policy_sections.get(&(plmn, upsc))
    }

    /// The next UE-initiated UPDP PTI (TS 24.501 D.1.2: 01H-77H).
    ///
    /// D.2.2.2 a) wants "a PTI value currently not used", so this cycles the
    /// whole range rather than reusing one value. **Not zero:** the issue that
    /// asked for this suggested PTI 0, but D.1.2 reserves 01H-77H for the UE and
    /// 0 means "no procedure transaction identity assigned".
    fn next_ue_updp_pti(&mut self) -> u8 {
        // Cycle 0x01..=0x77. UE STATE INDICATION draws no response (D.2.2.3), so
        // nothing outstanding can collide; cycling is about not repeating a
        // value the PCF has just seen.
        self.updp_pti = if self.updp_pti >= ue_policy::UE_PTI_MAX {
            ue_policy::UE_PTI_MIN
        } else {
            self.updp_pti + 1
        };
        self.updp_pti
    }

    /// The UE policy classmark this UE advertises (TS 24.501 D.6.5).
    ///
    /// ANDSP is claimed because the UPDP codec decodes and stores an ANDSP part
    /// (`UePolicyPartType::Andsp`). The other three are **not**: there is no EPS
    /// URSP path, no VPS URSP, and nothing reports URSP rule enforcement in this
    /// tree, and claiming a capability the UE does not have is worse than not
    /// claiming it — a PCF that trusts the bit withholds or mis-targets policy.
    fn ue_policy_classmark(&self) -> UePolicyClassmark {
        UePolicyClassmark {
            andsp: true,
            ursp_in_eps: false,
            vps_ursp: false,
            report_ursp_rule_enforcement: false,
        }
    }

    /// Build the UE STATE INDICATION to carry in the REGISTRATION REQUEST
    /// Payload container (TS 24.501 §5.5.1.2.2, D.5.4), or `None` when there is
    /// nothing to report.
    ///
    /// Returns `None` — and so omits the Payload container entirely — when no
    /// section is stored for the selected PLMN. §5.5.1.2.2's second paragraph
    /// does allow a section-less indication, but only when "the UE needs to send
    /// a UE policy container to the network", and this UE has no other reason
    /// to: its classmark has not changed and it reports no OS Id. Sending one
    /// anyway would make every clean first attach carry a container it has
    /// nothing to say in.
    fn build_ue_state_indication(&mut self) -> Option<Vec<u8>> {
        // §5.5.1.2.2: sections identified by a UPSI whose PLMN ID part is the
        // HPLMN or the selected PLMN. In this simulator the camped cell
        // broadcasts the configured PLMN, so those are the same value.
        let selected = PlmnId::from_bcd(self.identity.plmn_bcd).ok()?;
        let mut upscs: Vec<u16> = self
            .ue_policy_sections
            .keys()
            .filter(|(plmn, _)| *plmn == selected)
            .map(|(_, upsc)| *upsc)
            .collect();
        if upscs.is_empty() {
            return None;
        }
        // HashMap iteration order is arbitrary; sort so the encoded bytes are a
        // function of the stored state and a test can assert them.
        upscs.sort_unstable();

        let indication = UeStateIndication {
            pti: self.next_ue_updp_pti(),
            upsi_list: vec![UpsiSublist {
                plmn_id: selected,
                upscs,
            }],
            classmark: self.ue_policy_classmark(),
        };
        match indication.encode() {
            Ok(bytes) => {
                info!(
                    "REGISTRATION REQUEST will report {} stored UE policy section(s) in a UE \
                     STATE INDICATION (TS 24.501 §5.5.1.2.2)",
                    indication
                        .upsi_list
                        .iter()
                        .map(|s| s.upscs.len())
                        .sum::<usize>()
                );
                Some(bytes)
            }
            Err(e) => {
                warn!("Cannot encode UE STATE INDICATION ({e}); omitting the Payload container");
                None
            }
        }
    }

    /// Handle a received "UE policy container" payload (the MANAGE UE POLICY
    /// COMMAND content carried in a DL NAS TRANSPORT, TS 24.501 D.2.1.3).
    ///
    /// Decodes the command, installs/replaces/deletes the addressed sections
    /// keyed by `(PLMN, UPSC)` and returns the UE policy delivery service
    /// message content to send back uplink:
    ///
    /// - all instructions stored → MANAGE UE POLICY COMPLETE (echoing the PTI);
    /// - one or more instructions unstorable → MANAGE UE POLICY COMMAND REJECT
    ///   with a per-instruction D.6.3 result (fail-closed: the UE never
    ///   COMPLETEs a section it did not store);
    /// - a malformed command still carrying a recoverable PCF PTI → REJECT
    ///   (never a panic — remote-DoS caution mirroring the SM plane);
    /// - a command too short to carry a PTI → [`UePolicyReaction::Ignore`].
    pub fn handle_ue_policy_command(&mut self, container: &[u8]) -> UePolicyReaction {
        match ManageUePolicyCommand::decode(container) {
            Ok(cmd) => self.apply_ue_policy_command(&cmd),
            Err(e) => {
                warn!("MANAGE UE POLICY COMMAND decode failed ({e}); rejecting");
                self.reject_unparseable_command(container)
            }
        }
    }

    /// Install/replace/delete the sections of a decoded command and build the
    /// COMPLETE or COMMAND REJECT reply.
    fn apply_ue_policy_command(&mut self, cmd: &ManageUePolicyCommand) -> UePolicyReaction {
        let mut subresults: Vec<UePolicySectionManagementSubresult> = Vec::new();
        for sublist in &cmd.sublists {
            let mut failed: Vec<UePolicyResult> = Vec::new();
            for (idx, instr) in sublist.instructions.iter().enumerate() {
                // 1-based instruction order within the sublist contents (D.6.3).
                let order = (idx + 1) as u16;
                if instr.parts.is_empty() {
                    // D.2.1.3: an instruction with no parts deletes the section.
                    self.ue_policy_sections
                        .remove(&(sublist.plmn_id, instr.upsc));
                    debug!(
                        "UE policy: deleted section (PLMN {:?}, UPSC {})",
                        sublist.plmn_id, instr.upsc
                    );
                    continue;
                }
                // Fail-closed: validate every URSP part BEFORE storing anything
                // for this instruction — never store a half-decoded section.
                let storable = instr.parts.iter().all(|part| {
                    if part.part_type == UePolicyPartType::Ursp {
                        match part.decode_ursp() {
                            Ok(_) => true,
                            Err(e) => {
                                warn!(
                                    "UE policy: URSP part of (PLMN {:?}, UPSC {}) is \
                                     undecodable: {e}",
                                    sublist.plmn_id, instr.upsc
                                );
                                false
                            }
                        }
                    } else {
                        // Non-URSP part types are stored opaquely (framing was
                        // already validated by the command decoder).
                        true
                    }
                });
                if storable {
                    self.ue_policy_sections.insert(
                        (sublist.plmn_id, instr.upsc),
                        StoredUePolicySection {
                            parts: instr.parts.clone(),
                        },
                    );
                    debug!(
                        "UE policy: stored section (PLMN {:?}, UPSC {}, {} part(s))",
                        sublist.plmn_id,
                        instr.upsc,
                        instr.parts.len()
                    );
                } else {
                    failed.push(UePolicyResult {
                        upsc: instr.upsc,
                        failed_instruction_order: order,
                        cause: CAUSE_PROTOCOL_ERROR_UNSPECIFIED,
                    });
                }
            }
            if !failed.is_empty() {
                subresults.push(UePolicySectionManagementSubresult {
                    plmn_id: sublist.plmn_id,
                    results: failed,
                });
            }
        }

        if subresults.is_empty() {
            self.encode_updp_reply(
                ManageUePolicyComplete { pti: cmd.pti }.encode(),
                "MANAGE UE POLICY COMPLETE",
            )
        } else {
            self.encode_updp_reply(
                ManageUePolicyCommandReject {
                    pti: cmd.pti,
                    result: UePolicySectionManagementResult { subresults },
                }
                .encode(),
                "MANAGE UE POLICY COMMAND REJECT",
            )
        }
    }

    /// Best-effort REJECT for a command that failed to frame-decode. Recovers
    /// the PTI (octet 1) only when the message is at least PTI + message type,
    /// is a MANAGE UE POLICY COMMAND and carries a PCF-allocated PTI; otherwise
    /// a spec-valid (PTI 80H-FEH) REJECT cannot be formed and the command is
    /// dropped.
    fn reject_unparseable_command(&self, container: &[u8]) -> UePolicyReaction {
        if container.len() < 2
            || container[1] != UPDP_MSG_MANAGE_UE_POLICY_COMMAND
            || !(PCF_PTI_MIN..=PCF_PTI_MAX).contains(&container[0])
        {
            return UePolicyReaction::Ignore;
        }
        let pti = container[0];
        // The specific failed instruction cannot be identified in an
        // unparseable command; report the home PLMN, UPSC 0, order 1.
        let Ok(plmn_id) = PlmnId::from_bcd(self.identity.plmn_bcd) else {
            return UePolicyReaction::Ignore;
        };
        let reject = ManageUePolicyCommandReject {
            pti,
            result: UePolicySectionManagementResult {
                subresults: vec![UePolicySectionManagementSubresult {
                    plmn_id,
                    results: vec![UePolicyResult {
                        upsc: 0,
                        failed_instruction_order: 1,
                        cause: CAUSE_PROTOCOL_ERROR_UNSPECIFIED,
                    }],
                }],
            },
        };
        self.encode_updp_reply(reject.encode(), "MANAGE UE POLICY COMMAND REJECT")
    }

    /// Wrap an encoder result into a [`UePolicyReaction`]; an (unexpected)
    /// encode failure drops the reply rather than sending malformed bytes.
    fn encode_updp_reply(
        &self,
        encoded: Result<Vec<u8>, UePolicyError>,
        what: &str,
    ) -> UePolicyReaction {
        match encoded {
            Ok(bytes) => UePolicyReaction::Reply(bytes),
            Err(e) => {
                warn!("UE policy: failed to encode {what}: {e}");
                UePolicyReaction::Ignore
            }
        }
    }

    // ========================================================================
    // Uplink NAS protection (TS 24.501 Section 4.4)
    // ========================================================================

    /// Protect a non-initial uplink plain NAS message with the current 5G NAS
    /// security context, if one is active; pass it through otherwise.
    ///
    /// TS 24.501 §4.4.5: "The UE shall start the ciphering and deciphering of
    /// NAS messages when the secure exchange of NAS messages has been
    /// established for an N1 NAS signalling connection". So the message is
    /// integrity protected and ciphered (security header type 2) once the
    /// secure exchange is established on the current connection, and only
    /// integrity protected (type 1) before that: for example a T3521
    /// retransmission on the connection the DEREGISTRATION REQUEST opened,
    /// before any downlink message (#603), which used to go out ciphered as soon
    /// as a context was active. Integrity protection stays on while the context
    /// exists (TS 33.501 §6.4.3.2), and §5.4.2.5 applies the same rules to a
    /// SECURITY MODE REJECT under the context in use before the command.
    pub fn protect_if_active(&mut self, plain: Vec<u8>) -> Vec<u8> {
        if !self.sec.is_active() {
            plain
        } else if self.secure_exchange {
            self.protect_uplink(plain, SecurityHeaderType::IntegrityProtectedAndCiphered)
        } else {
            self.protect_uplink(plain, SecurityHeaderType::IntegrityProtected)
        }
    }

    /// Apply uplink ciphering and integrity protection with the given
    /// security header type (cipher first, then MAC over SQN || payload,
    /// matching TS 24.501 Section 4.4).
    fn protect_uplink(&mut self, plain: Vec<u8>, sht: SecurityHeaderType) -> Vec<u8> {
        let count = *self.sec.uplink_count();
        let mut payload = plain;

        if sht.is_ciphered() {
            if let Some(key) = self.sec.keys().knas_enc() {
                nas_cipher(
                    self.sec.ciphering_algorithm(),
                    key,
                    &count,
                    NAS_BEARER,
                    NasDirection::Uplink,
                    &mut payload,
                );
            }
        }

        let mac = match self.sec.keys().knas_int() {
            Some(key) => compute_nas_mac(
                self.sec.integrity_algorithm(),
                key,
                &count,
                NasDirection::Uplink,
                count.sqn,
                &payload,
            ),
            None => [0u8; 4],
        };

        if self.sec.increment_uplink_count().is_err() {
            warn!("Uplink NAS COUNT overflow: security context must be re-established");
        }

        let mut out = Vec::with_capacity(7 + payload.len());
        out.push(0x7E);
        out.push(u8::from(sht));
        out.extend_from_slice(&mac);
        out.push(count.sqn);
        out.extend_from_slice(&payload);
        out
    }
}

/// Parse the first TAI from a TAI list IE value (list type 00,
/// TS 24.501 Section 9.11.3.9): PLMN (3 octets) + TAC (3 octets).
fn parse_first_tai(tai_list: &[u8]) -> Option<[u8; 6]> {
    if tai_list.len() < 7 {
        return None;
    }
    let mut tai = [0u8; 6];
    tai.copy_from_slice(&tai_list[1..7]);
    Some(tai)
}

/// Whether `tai` (PLMN + TAC, 6 octets) is in a 5GS tracking area identity list
/// IE value (TS 24.501 §9.11.3.9).
///
/// The value is a sequence of partial lists. Each starts with an octet whose
/// bits 7-6 give the type and bits 5-1 the number of elements minus one:
/// - `00`: one PLMN, then that many TACs;
/// - `01`: one PLMN and one TAC, standing for that many consecutive TACs;
/// - `10`: that many PLMN + TAC pairs.
///
/// A truncated or unknown partial list ends the scan: what was parsed so far
/// still counts, and nothing past it is guessed at.
fn tai_list_contains(list: &[u8], tai: &[u8; 6]) -> bool {
    let (plmn, tac) = (&tai[..3], &tai[3..]);
    let tac_value = |t: &[u8]| (u32::from(t[0]) << 16) | (u32::from(t[1]) << 8) | u32::from(t[2]);
    let mut rest = list;
    while let Some((&head, body)) = rest.split_first() {
        let kind = (head >> 5) & 0x03;
        let n = usize::from(head & 0x1F) + 1;
        match kind {
            0b00 => {
                let Some(part) = body.get(..3 + 3 * n) else {
                    return false;
                };
                if &part[..3] == plmn && part[3..].chunks_exact(3).any(|t| t == tac) {
                    return true;
                }
                rest = &body[3 + 3 * n..];
            }
            0b01 => {
                let Some(part) = body.get(..6) else {
                    return false;
                };
                if &part[..3] == plmn {
                    let first = tac_value(&part[3..6]);
                    let want = tac_value(tac);
                    // n consecutive TACs from `first`; u64 so the end cannot wrap.
                    if want >= first && u64::from(want) < u64::from(first) + n as u64 {
                        return true;
                    }
                }
                rest = &body[6..];
            }
            0b10 => {
                let Some(part) = body.get(..6 * n) else {
                    return false;
                };
                if part.chunks_exact(6).any(|t| t == tai) {
                    return true;
                }
                rest = &body[6 * n..];
            }
            _ => return false,
        }
    }
    false
}

/// Every TAI in a 5GS tracking area identity list IE value (TS 24.501
/// §9.11.3.9), in order. A type `01` partial list (consecutive TACs) is
/// expanded. A truncated or unknown partial list ends the walk, as in
/// [`tai_list_contains`].
fn tai_list_entries(list: &[u8]) -> Vec<[u8; 6]> {
    let mut out = Vec::new();
    let tai_of = |plmn: &[u8], tac: u32| {
        let mut t = [0u8; 6];
        t[..3].copy_from_slice(plmn);
        t[3..].copy_from_slice(&tac.to_be_bytes()[1..]);
        t
    };
    let mut rest = list;
    while let Some((&head, body)) = rest.split_first() {
        let n = usize::from(head & 0x1F) + 1;
        match (head >> 5) & 0x03 {
            0b00 => {
                let Some(part) = body.get(..3 + 3 * n) else {
                    break;
                };
                for tac in part[3..].chunks_exact(3) {
                    out.push(tai_of(
                        &part[..3],
                        u32::from_be_bytes([0, tac[0], tac[1], tac[2]]),
                    ));
                }
                rest = &body[3 + 3 * n..];
            }
            0b01 => {
                let Some(part) = body.get(..6) else {
                    break;
                };
                let first = u32::from_be_bytes([0, part[3], part[4], part[5]]);
                // TACs are 24 bits; a run past 0xFFFFFF does not exist.
                for i in 0..n as u32 {
                    let Some(tac) = first.checked_add(i).filter(|t| *t <= 0x00FF_FFFF) else {
                        break;
                    };
                    out.push(tai_of(&part[..3], tac));
                }
                rest = &body[6..];
            }
            0b10 => {
                let Some(part) = body.get(..6 * n) else {
                    break;
                };
                for t in part.chunks_exact(6) {
                    out.push([t[0], t[1], t[2], t[3], t[4], t[5]]);
                }
                rest = &body[6 * n..];
            }
            _ => break,
        }
    }
    out
}

/// Encode `tais` as a 5GS tracking area identity list IE value of type `10`
/// partial lists (TS 24.501 §9.11.3.9), at most 16 elements each. `None` for no
/// TAIs: an empty list is not a list.
fn encode_tai_list(tais: &[[u8; 6]]) -> Option<Vec<u8>> {
    if tais.is_empty() {
        return None;
    }
    let mut out = Vec::new();
    for chunk in tais.chunks(16) {
        out.push(0x40 | (chunk.len() as u8 - 1));
        for t in chunk {
            out.extend_from_slice(t);
        }
    }
    Some(out)
}

/// Parse the Equivalent PLMNs IE value (TS 24.501 §9.11.3.45): a sequence of
/// 3-octet BCD-encoded PLMNs. A trailing partial octet group is ignored.
fn parse_equivalent_plmns(value: &[u8]) -> Vec<[u8; 3]> {
    value.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nas::mm::config_update::{
        ConfigUpdateProcedure, ConfigurationUpdateCommand, RacsDeletionRequest,
    };
    use nextgsim_nas::ies::service_level_aa::{
        ServiceLevelAaContainer, ServiceLevelAaResponse, ServiceLevelAaResult,
    };
    use nextgsim_nas::messages::mm::{
        Abba, Ie5gMmCause, Ie5gsRegistrationResult, IeNasSecurityAlgorithms,
        IeUeSecurityCapability, RegistrationResultValue, SmsOverNasAllowed,
    };
    use nextgsim_nas::security::SecurityContextState;

    /// 3GPP TS 35.207 Test Set 1 credentials (real Milenage vectors)
    const TEST_K: [u8; 16] = [
        0x46, 0x5b, 0x5c, 0xe8, 0xb1, 0x99, 0xb4, 0x9f, 0xaa, 0x5f, 0x0a, 0x2e, 0xe2, 0x38, 0xa6,
        0xbc,
    ];
    const TEST_OP: [u8; 16] = [
        0xcd, 0xc2, 0x02, 0xd5, 0x12, 0x3e, 0x20, 0xf6, 0x2b, 0x6d, 0x67, 0x6a, 0xc7, 0x2c, 0xb3,
        0x18,
    ];
    const TEST_RAND: [u8; 16] = [
        0x23, 0x55, 0x3c, 0xbe, 0x96, 0x37, 0xa8, 0x9d, 0x21, 0x8a, 0xe6, 0x4d, 0xae, 0x47, 0xbf,
        0x35,
    ];
    /// Expected AK from TS 35.207 Test Set 1 (f5)
    const TEST_AK: [u8; 6] = [0xaa, 0x68, 0x9c, 0x64, 0x83, 0x70];
    /// Expected AK* from TS 35.207 Test Set 1 (f5*)
    const TEST_AK_STAR: [u8; 6] = [0x45, 0x1e, 0x8b, 0xec, 0xa4, 0x3b];

    fn test_identity() -> MmUeIdentity {
        MmUeIdentity {
            supi: "999700000000001".to_string(),
            suci: vec![
                0x01, 0x09, 0xF9, 0x07, 0x00, 0xF0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10,
            ],
            k: TEST_K,
            opc: compute_opc(&TEST_K, &TEST_OP),
            sn_name: "5G:mnc070.mcc999.3gppnetwork.org".to_string(),
            imei_sv: DEFAULT_IMEISV.to_string(),
            ea_cap: 0xF0, // EA0-EA3
            ia_cap: 0x70, // IA1-IA3 (no IA0)
            requested_nssai: Some(vec![0x01, 0x01]),
            plmn_bcd: encode_plmn_bcd(999, 70, false),
            snpn_nid: None,
            high_priority_access: false,
            disaster_roaming: false,
            uav_indication: None,
            redcap: false,
        }
    }

    fn new_orch() -> MmOrchestrator {
        MmOrchestrator::new(test_identity())
    }

    // ========================================================================
    // Non-volatile 5GMM parameters (TS 24.501 Annex C.1) — #53
    // ========================================================================

    /// A UE config pointing at a private state file. PID- and
    /// nanosecond-tagged: these tests run concurrently in one process, and a
    /// shared path would have them read each other's snapshots.
    fn state_file_config(name: &str) -> (UeConfig, std::path::PathBuf) {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir()
            .join(format!(
                "nextgsim-mm-state-{}-{name}-{nanos}",
                std::process::id()
            ))
            .join("state.json");
        let config = UeConfig {
            state_file: Some(path.clone()),
            ..UeConfig::default()
        };
        (config, path)
    }

    /// The identity a UE presents in its Registration Request, decoded off the
    /// PDU it actually emits, plus whether that PDU was security protected.
    ///
    /// Both forms have to be handled, and the difference is itself a result of
    /// #53: a UE with no stored context sends a PLAIN request (there is no key),
    /// while one that restored a native context sends an INTEGRITY-PROTECTED and
    /// ciphered one. Decoding only the plain shape would have made the restored
    /// case unreadable rather than wrong.
    fn registration_identity(orch: &mut MmOrchestrator) -> (MobileIdentityType, u8, bool) {
        let outs = orch.start_registration(RegistrationType::InitialRegistration);
        let pdu = first_sent_pdu(&outs).to_vec();
        let protected = pdu[1] != 0x00;
        let (_, req) = open_registration_request(orch, &pdu);
        (req.mobile_identity.identity_type, req.ng_ksi.ksi, protected)
    }

    /// #53: a UE that completed registration, was persisted and restarted
    /// registers GUTI-FIRST with the stored ngKSI (TS 24.501 Annex C.1,
    /// §5.5.1.2.2), instead of falling back to SUCI as it did before.
    ///
    /// "Restart" is a genuinely fresh orchestrator built through
    /// `from_config` — the same path `main` uses — so this exercises the load,
    /// not an in-memory copy.
    #[test]
    fn a_restarted_ue_registers_guti_first_with_the_stored_ngksi() {
        let (config, path) = state_file_config("guti-first");

        // First life: register, receive a 5G-GUTI, persist.
        let fresh = MmOrchestrator::from_config(test_identity(), &config);
        assert!(
            fresh.stored_guti().is_none(),
            "precondition: nothing stored yet"
        );
        let orch = {
            let mut orch = establish_security_context();
            orch.state_file = Some(path.clone());
            let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
            orch.handle_downlink(&acc);
            assert!(orch.stored_guti().is_some(), "the Accept assigned a GUTI");
            orch.persist_state();
            orch
        };
        let stored_ksi = orch.security_context().ng_ksi();
        assert!(path.exists(), "persist_state must have written the file");

        // Second life: a fresh orchestrator loading that file.
        let mut restarted = MmOrchestrator::from_config(test_identity(), &config);
        assert!(
            restarted.stored_guti().is_some(),
            "the 5G-GUTI must be rehydrated BEFORE the first registration"
        );
        assert!(
            restarted.security_context().is_active(),
            "the native security context must come back active, or the ngKSI is meaningless"
        );

        let (identity_type, ng_ksi, protected) = registration_identity(&mut restarted);
        assert_eq!(
            identity_type,
            MobileIdentityType::Guti,
            "a restarted UE with a stored GUTI must not take the SUCI fallback"
        );
        assert_eq!(
            ng_ksi, stored_ksi,
            "the request must carry the STORED key set identifier, not 'no key'"
        );
        assert!(
            protected,
            "with a restored native context the request is integrity protected, not plain -- \
             which is the point of storing the context rather than only the GUTI"
        );

        UeStateSnapshot::remove(&path).unwrap();
    }

    /// #53: with no state file the behaviour is unchanged — SUCI, no key.
    ///
    /// This is the default path, so it is the one that must not regress.
    #[test]
    fn without_a_state_file_the_ue_still_registers_with_suci() {
        let mut orch = MmOrchestrator::from_config(test_identity(), &UeConfig::default());
        let (identity_type, ng_ksi, protected) = registration_identity(&mut orch);
        assert_eq!(identity_type, MobileIdentityType::Suci);
        assert_eq!(ng_ksi, NasKeySetIdentifier::NO_KEY_AVAILABLE);
        assert!(!protected, "no stored context means a plain request");
    }

    /// #53: a corrupt state file is ignored, not fatal, and the UE registers
    /// cleanly with a SUCI.
    ///
    /// A UE that cannot start because of a damaged cache is worse than one that
    /// re-registers, which is a spec-valid procedure the network completes.
    #[test]
    fn a_corrupt_state_file_falls_back_to_suci_without_panicking() {
        let (config, path) = state_file_config("corrupt");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"{\"guti\": ").unwrap();

        let mut orch = MmOrchestrator::from_config(test_identity(), &config);
        assert!(orch.stored_guti().is_none());
        let (identity_type, _, _) = registration_identity(&mut orch);
        assert_eq!(identity_type, MobileIdentityType::Suci);

        UeStateSnapshot::remove(&path).unwrap();
    }

    /// #53: deleting the registration context removes the stored copy, so a
    /// restart cannot present a 5G-GUTI the network has told this UE to forget.
    ///
    /// Driven through a real reject (#3 ILLEGAL UE) rather than by calling the
    /// private helper, so the wiring is what is under test.
    #[test]
    fn a_deleted_registration_context_takes_the_stored_state_with_it() {
        let (config, path) = state_file_config("invalidate");

        let mut orch = establish_security_context();
        orch.state_file = Some(path.clone());
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.persist_state();
        assert!(path.exists(), "precondition: state was persisted");

        // ILLEGAL UE is one of the causes whose handling deletes the
        // registration context (TS 24.501 §5.5.1.2.5).
        let rej = build_registration_reject_pdu(MmCause::IllegalUe, None);
        orch.handle_downlink(&protect_downlink(&orch, &rej, 2));

        assert!(orch.stored_guti().is_none(), "in-memory GUTI is gone");
        // The file now keeps only the §5.3.20.2 event counter (at its maximum,
        // the reject being integrity protected).
        let stored = UeStateSnapshot::load(&path).unwrap().unwrap();
        assert!(
            stored.guti.is_none() && stored.security.is_none(),
            "the stored copy must go with it, or a restart presents a stale 5G-GUTI"
        );
        assert_eq!(stored.usim_invalid_events, USIM_INVALID_EVENTS_MAX);
        // And a fresh start really does fall back to SUCI.
        let mut restarted = MmOrchestrator::from_config(test_identity(), &config);
        let (identity_type, _, _) = registration_identity(&mut restarted);
        assert_eq!(identity_type, MobileIdentityType::Suci);
    }

    /// #53: NAS COUNT continuity across the restart.
    ///
    /// Asserted separately from the GUTI because it is the half that has a
    /// security consequence: a restored context whose uplink COUNT went back to
    /// zero reuses the keystream for COUNTs the network has already seen.
    #[test]
    fn a_restored_context_keeps_its_nas_counts() {
        let (config, path) = state_file_config("counts");

        let mut orch = establish_security_context();
        orch.state_file = Some(path.clone());
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        let uplink = *orch.security_context().uplink_count();
        let downlink = *orch.security_context().downlink_count();
        assert!(
            uplink.to_u32() > 0,
            "the fixture must have sent something, or continuity is untestable"
        );
        orch.persist_state();

        let restarted = MmOrchestrator::from_config(test_identity(), &config);
        assert_eq!(restarted.security_context().uplink_count(), &uplink);
        assert_eq!(restarted.security_context().downlink_count(), &downlink);

        UeStateSnapshot::remove(&path).unwrap();
    }

    /// The same subscriber with another USIM's SUPI (#686).
    fn other_usim_identity() -> MmUeIdentity {
        MmUeIdentity {
            supi: "999700000000002".to_string(),
            ..test_identity()
        }
    }

    /// #686, TS 24.501 Annex C.1: a USIM removal takes what belongs to the
    /// USIM with it. The UE keeps no 5G-GUTI, TAI, NAS security context,
    /// stored SUCI, equivalent PLMNs or forbidden TAs, and main.rs is told the
    /// equivalent PLMNs are gone. The parameters are stored once, bound to the
    /// removed USIM's SUPI, and nothing later writes over them: the same USIM
    /// finds them again, another one does not.
    ///
    /// REVERT-VERIFIED: without `forget_removed_usim` this fails at "no
    /// 5G-GUTI left"; without the SUPI check in `from_config`, at "another
    /// USIM restores nothing".
    #[test]
    fn a_usim_removal_leaves_nothing_of_the_usim_to_use_or_persist_686() {
        let (config, path) = state_file_config("usim-removal");
        let mut orch = registered_idle_updated();
        orch.state_file = Some(path.clone());
        orch.equivalent_plmns = vec![[0x99, 0xF9, 0x08]];
        orch.forbidden_tais_roaming.push(TAI_NOT_IN_LIST);
        orch.forbidden_tais_service.push(TAI_NOT_IN_LIST);
        orch.store_suci_and_arm_t3519(orch.identity.suci.clone());
        let guti = orch
            .stored_guti()
            .cloned()
            .expect("the Accept assigned a 5G-GUTI");

        let outs = orch.start_deregistration_for(DeregistrationCause::UsimRemoval);

        let pdu = first_sent_pdu(&outs);
        assert_ne!(pdu[1], 0x00, "the request still goes protected");
        assert_eq!(orch.state().mm_substate(), MmSubState::DeregisteredNoSupi);
        assert!(orch.stored_guti().is_none(), "no 5G-GUTI left");
        assert!(
            outs.iter()
                .any(|o| matches!(o, MmOutput::EquivalentPlmnsUpdated(l) if l.is_empty())),
            "main.rs is told the equivalent PLMNs are gone: {outs:?}"
        );
        assert!(
            orch.tai_list.is_none() && orch.current_tai.is_none(),
            "no TAI left"
        );
        assert!(
            !orch.security_context().is_active(),
            "no security context left"
        );
        assert_eq!(
            orch.security_context().ng_ksi(),
            NasKeySetIdentifier::NO_KEY_AVAILABLE,
            "no ngKSI left"
        );
        assert!(orch.stored_suci.is_none(), "no stored SUCI left");
        assert_eq!(
            orch.timers.is_running(TIMER_T3519),
            Some(false),
            "T3519 stopped"
        );
        assert!(
            orch.equivalent_plmns().is_empty(),
            "no equivalent PLMNs left"
        );
        assert!(
            orch.forbidden_tais_roaming.is_empty() && orch.forbidden_tais_service.is_empty(),
            "no forbidden TAs left"
        );
        assert!(orch.state_snapshot().is_empty(), "nothing left to persist");

        // Stored once, with the SUPI that binds it; the shutdown
        // `persist_state` writes nothing over it.
        let stored = UeStateSnapshot::load(&path)
            .unwrap()
            .expect("stored on removal");
        assert_eq!(stored.supi.as_deref(), Some(test_identity().supi.as_str()));
        assert_eq!(stored.guti.as_deref(), Some(guti.data.as_slice()));
        orch.persist_state();
        assert_eq!(UeStateSnapshot::load(&path).unwrap(), Some(stored));

        // Another USIM finds nothing, and the file is deleted.
        let other = MmOrchestrator::from_config(other_usim_identity(), &config);
        assert!(
            other.stored_guti().is_none(),
            "another USIM restores nothing"
        );
        assert!(!other.security_context().is_active());
        assert!(!path.exists(), "and the parameters are deleted (Annex C.1)");
    }

    /// #686, TS 24.501 Annex C.1: stored parameters are used only with the
    /// USIM whose SUPI they were stored with. A file written before #686 has
    /// no SUPI, and matches none.
    ///
    /// REVERT-VERIFIED: without the SUPI check in `from_config` this fails at
    /// "another USIM".
    #[test]
    fn stored_parameters_are_restored_only_for_their_usim_686() {
        let (config, path) = state_file_config("supi-bound");
        let mut orch = registered_idle_updated();
        orch.state_file = Some(path.clone());
        orch.persist_state();
        let stored = UeStateSnapshot::load(&path).unwrap().unwrap();
        assert_eq!(stored.supi.as_deref(), Some(test_identity().supi.as_str()));

        let same = MmOrchestrator::from_config(test_identity(), &config);
        assert!(same.stored_guti().is_some(), "the same USIM restores them");
        assert!(same.security_context().is_active());

        for (what, snapshot, identity) in [
            ("another USIM", stored.clone(), other_usim_identity()),
            (
                "a file with no SUPI",
                UeStateSnapshot {
                    supi: None,
                    ..stored.clone()
                },
                test_identity(),
            ),
        ] {
            snapshot.store(&path).unwrap();
            let restarted = MmOrchestrator::from_config(identity, &config);
            assert!(restarted.stored_guti().is_none(), "{what}: no 5G-GUTI");
            assert!(!restarted.security_context().is_active(), "{what}: no keys");
            assert!(!path.exists(), "{what}: deleted");
        }
    }

    /// #686, TS 24.501 §5.1.3.2.1.2.1: `enable_5gs_services` leaves 5GMM-NULL
    /// for the 5GMM-DEREGISTERED substate §5.1.3.2.1.3 chooses, from where a
    /// cell change registers. Before, nothing left 5GMM-NULL. Outside it,
    /// it does nothing.
    ///
    /// REVERT-VERIFIED: with `enable_5gs_services` returning before the state
    /// change this fails at "a cell: NORMAL-SERVICE"; with the substate fixed
    /// at NORMAL-SERVICE, at "no cell yet".
    #[test]
    fn enabling_5gs_services_leaves_5gmm_null_686() {
        let switched_off = || {
            let mut orch = registered_idle_updated();
            orch.start_deregistration_for(DeregistrationCause::SwitchOff);
            assert_eq!(orch.state().mm_substate(), MmSubState::Null);
            assert!(!orch.initial_registration_on_cell_change(), "precondition");
            orch
        };
        type Setup = fn(&mut MmOrchestrator);
        let cases: [(&str, Setup, MmSubState); 4] = [
            (
                "a cell: NORMAL-SERVICE",
                |o| o.set_serving_tai(TAI_IN_LIST),
                MmSubState::DeregisteredNormalService,
            ),
            (
                "no cell yet: PLMN-SEARCH",
                |o| o.serving_tai = None,
                MmSubState::DeregisteredPlmnSearch,
            ),
            (
                "a forbidden TA: LIMITED-SERVICE",
                |o| {
                    o.set_serving_tai(TAI_NOT_IN_LIST);
                    o.forbidden_tais_roaming.push(TAI_NOT_IN_LIST);
                },
                MmSubState::DeregisteredLimitedService,
            ),
            (
                "no valid USIM: NO-SUPI",
                |o| {
                    o.set_serving_tai(TAI_IN_LIST);
                    o.usim_invalid = true;
                },
                MmSubState::DeregisteredNoSupi,
            ),
        ];
        for (what, setup, expected) in cases {
            let mut orch = switched_off();
            setup(&mut orch);
            assert!(orch.enable_5gs_services(), "{what}: enabled");
            assert_eq!(orch.state().mm_substate(), expected, "{what}");
            assert!(
                !orch.enable_5gs_services(),
                "{what}: a second call does nothing"
            );
            assert_eq!(orch.state().mm_substate(), expected, "{what}: unchanged");
        }

        let mut orch = switched_off();
        orch.set_serving_tai(TAI_IN_LIST);
        orch.enable_5gs_services();
        assert!(
            orch.initial_registration_on_cell_change(),
            "a cell change registers again"
        );
        let outs = orch.start_registration(RegistrationType::InitialRegistration);
        first_sent_pdu(&outs);
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredInitiated,
            "and the REGISTRATION REQUEST goes"
        );

        // §5.3.9: a T3346 that survived the switch-off holds the
        // registration back, and its expiry sends it.
        let mut orch = switched_off();
        orch.set_serving_tai(TAI_IN_LIST);
        orch.timers.start(TIMER_T3346, true);
        orch.enable_5gs_services();
        assert!(
            orch.start_registration(RegistrationType::InitialRegistration)
                .is_empty(),
            "T3346 running: deferred"
        );
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredAttemptingRegistration
        );
        orch.timers.stop(TIMER_T3346, true);
        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3346, true, 1));
        first_sent_pdu(&outs);
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredInitiated,
            "T3346 expiry: the REGISTRATION REQUEST goes"
        );

        let mut registered = registered_idle_updated();
        assert!(
            !registered.enable_5gs_services(),
            "registered: nothing to do"
        );
        assert_eq!(
            registered.state().mm_substate(),
            MmSubState::RegisteredNormalService
        );
    }

    /// Build a valid AUTN for the test credentials with the given SQN and AMF
    fn build_autn(sqn: [u8; 6], amf: [u8; 2]) -> Vec<u8> {
        let m = Milenage::new(&TEST_K, &compute_opc(&TEST_K, &TEST_OP));
        let mac = m.f1(&TEST_RAND, &sqn, &amf);
        let mut autn = Vec::with_capacity(16);
        for i in 0..6 {
            autn.push(sqn[i] ^ TEST_AK[i]);
        }
        autn.extend_from_slice(&amf);
        autn.extend_from_slice(&mac);
        autn
    }

    fn build_auth_request_pdu(sqn: [u8; 6], amf: [u8; 2]) -> Vec<u8> {
        let req = AuthenticationRequest::for_5g_aka(
            NasKeySetIdentifier::new(nextgsim_nas::security::SecurityContextType::Native, 0),
            Abba::new(vec![0x00, 0x00]),
            TEST_RAND,
            build_autn(sqn, amf),
        );
        let mut pdu = Vec::new();
        req.encode(&mut pdu);
        pdu
    }

    fn first_sent_pdu(outs: &[MmOutput]) -> &[u8] {
        for out in outs {
            if let MmOutput::SendNasPdu(pdu) = out {
                return pdu;
            }
        }
        panic!("no SendNasPdu in outputs: {outs:?}");
    }

    /// Opens a REGISTRATION REQUEST PDU in whichever of the three forms the UE
    /// sends it (nextgsim #258) and returns `(outer, full)`:
    /// - security header type 0: no context, plain request (`outer == full`);
    /// - type 1: an initial NAS message from 5GMM-IDLE with a valid context
    ///   (TS 24.501 §4.4.6 b)) -- the MAC is checked, the outer request carries
    ///   the cleartext IEs only, and `full` is the NAS message container
    ///   deciphered with the uplink COUNT the MAC was computed over (or the outer
    ///   request itself when it needed no container, §4.4.6 b) 3));
    /// - type 2: from 5GMM-CONNECTED, the whole message ciphered.
    fn open_registration_request(
        orch: &MmOrchestrator,
        pdu: &[u8],
    ) -> (RegistrationRequest, RegistrationRequest) {
        assert_eq!(pdu[0], 0x7E);
        let decipher = |v: &mut Vec<u8>| {
            let sec = orch.security_context();
            let count = NasCount::new(0, sec.uplink_count().sqn.wrapping_sub(1));
            nas_cipher(
                sec.ciphering_algorithm(),
                sec.keys().knas_enc().unwrap(),
                &count,
                NAS_BEARER,
                NasDirection::Uplink,
                v,
            );
        };
        match pdu[1] {
            0x00 => {
                let r = RegistrationRequest::decode(&mut &pdu[3..]).unwrap();
                (r.clone(), r)
            }
            0x01 => {
                let sec = orch.security_context();
                let count = NasCount::new(0, sec.uplink_count().sqn.wrapping_sub(1));
                assert_eq!(pdu[6], count.sqn, "sequence number");
                let mac = compute_nas_mac(
                    sec.integrity_algorithm(),
                    sec.keys().knas_int().unwrap(),
                    &count,
                    NasDirection::Uplink,
                    count.sqn,
                    &pdu[7..],
                );
                assert_eq!(&pdu[2..6], &mac, "MAC over the cleartext request");
                let outer = RegistrationRequest::decode(&mut &pdu[10..]).unwrap();
                let full = match outer.nas_message_container.as_ref() {
                    Some(c) => {
                        let mut v = c.clone();
                        decipher(&mut v);
                        RegistrationRequest::decode(&mut &v[3..]).unwrap()
                    }
                    None => outer.clone(),
                };
                (outer, full)
            }
            0x02 => {
                let mut v = pdu[7..].to_vec();
                decipher(&mut v);
                let r = RegistrationRequest::decode(&mut &v[3..]).unwrap();
                (r.clone(), r)
            }
            other => panic!("unexpected security header type {other:#04x}"),
        }
    }

    /// Opens an initial SERVICE REQUEST sent from 5GMM-IDLE (TS 24.501
    /// §4.4.6 b)): asserts security header type 1 (integrity protected, NOT
    /// ciphered) and a valid MAC, decodes the cleartext outer message, and
    /// deciphers the NAS message container, if present, with the same uplink
    /// COUNT the MAC was computed over.
    fn open_initial_service_request(
        orch: &MmOrchestrator,
        pdu: &[u8],
    ) -> (ServiceRequest, Option<ServiceRequest>) {
        assert_eq!(pdu[0], 0x7E);
        assert_eq!(
            pdu[1], 0x01,
            "an initial NAS message from 5GMM-IDLE is integrity protected, not ciphered"
        );
        let sec = orch.security_context();
        let count = NasCount::new(0, sec.uplink_count().sqn.wrapping_sub(1));
        assert_eq!(pdu[6], count.sqn, "sequence number");
        let mac = compute_nas_mac(
            sec.integrity_algorithm(),
            sec.keys().knas_int().unwrap(),
            &count,
            NasDirection::Uplink,
            count.sqn,
            &pdu[7..],
        );
        assert_eq!(&pdu[2..6], &mac, "MAC over the cleartext message");
        let outer = ServiceRequest::decode(&mut &pdu[10..]).unwrap();
        let inner = outer.nas_message_container.as_ref().map(|c| {
            let mut v = c.clone();
            nas_cipher(
                sec.ciphering_algorithm(),
                sec.keys().knas_enc().unwrap(),
                &count,
                NAS_BEARER,
                NasDirection::Uplink,
                &mut v,
            );
            ServiceRequest::decode(&mut &v[3..]).unwrap()
        });
        (outer, inner)
    }

    /// Drive a full successful registration + authentication + SMC sequence;
    /// returns the orchestrator with an active security context.
    fn establish_security_context() -> MmOrchestrator {
        establish_security_context_with(MmOrchestrator::new(test_identity()))
    }

    /// As [`establish_security_context`], for an orchestrator built with a
    /// different identity (e.g. a multi-slice requested NSSAI).
    fn establish_security_context_with(mut orch: MmOrchestrator) -> MmOrchestrator {
        let outs = orch.start_registration(RegistrationType::InitialRegistration);
        assert_eq!(outs.len(), 1);
        assert!(orch.timers().t3510.is_running());

        // Authentication (valid AUTN, separation bit set)
        let auth_pdu = build_auth_request_pdu([0, 0, 0, 0, 0, 1], [0x80, 0x00]);
        let outs = orch.handle_downlink(&auth_pdu);
        let resp = first_sent_pdu(&outs);
        assert_eq!(resp[2], u8::from(MmMessageType::AuthenticationResponse));
        assert!(orch.res_star().is_some());
        assert!(orch.timers().t3516.is_running());

        // Security Mode Command, integrity protected with new context
        let smc_pdu = build_protected_smc(&orch, 2, 2, None);
        let outs = orch.handle_downlink(&smc_pdu);
        let complete = first_sent_pdu(&outs);
        assert_eq!(complete[1], 0x04, "SMC Complete must use SHT 0x04");
        assert!(orch.security_context().is_active());
        orch
    }

    /// Build an SMC the way the strict core does: plain inner SMC,
    /// ciphering NOT applied (SHT 0x03), MAC computed with the new keys.
    fn build_protected_smc(
        orch: &MmOrchestrator,
        enc_alg: u8,
        int_alg: u8,
        bad_mac: Option<[u8; 4]>,
    ) -> Vec<u8> {
        let smc = SecurityModeCommand::new(
            IeNasSecurityAlgorithms::new(enc_alg, int_alg),
            NasKeySetIdentifier::new(nextgsim_nas::security::SecurityContextType::Native, 0),
            replayed_caps(orch),
        );
        let mut inner = Vec::new();
        smc.encode(&mut inner);

        // Derive the same KNASint the UE will derive
        let kamf = *orch.security_context().keys().kamf().expect("kamf");
        let knas_int = nextgsim_crypto::kdf::derive_knas_int(&kamf, int_alg);

        let count = NasCount::new(0, 0);
        let mac = bad_mac.unwrap_or_else(|| {
            compute_nas_mac(
                IntegrityAlgorithm::try_from(int_alg).unwrap(),
                &knas_int,
                &count,
                NasDirection::Downlink,
                0,
                &inner,
            )
        });

        let mut out = vec![0x7E, 0x03];
        out.extend_from_slice(&mac);
        out.push(0);
        out.extend_from_slice(&inner);
        out
    }

    fn replayed_caps(orch: &MmOrchestrator) -> IeUeSecurityCapability {
        // Decode the UE's advertised capability octets into the IE
        let raw = vec![2u8, orch.identity.ea_cap, orch.identity.ia_cap];
        IeUeSecurityCapability::decode(&mut raw.as_slice()).unwrap()
    }

    /// Protect a downlink plain message the way the core does
    /// (cipher, then MAC over SQN || ciphered payload).
    fn protect_downlink(orch: &MmOrchestrator, plain: &[u8], sqn: u8) -> Vec<u8> {
        protect_downlink_under(orch.security_context(), plain, sqn)
    }

    /// [`protect_downlink`] under `sec`: a context the UE no longer holds, as
    /// after a USIM removal (#686), the network still does.
    fn protect_downlink_under(sec: &NasSecurityContext, plain: &[u8], sqn: u8) -> Vec<u8> {
        let count = sec.estimate_downlink_count(sqn);
        let mut payload = plain.to_vec();
        nas_cipher(
            sec.ciphering_algorithm(),
            sec.keys().knas_enc().unwrap(),
            &count,
            NAS_BEARER,
            NasDirection::Downlink,
            &mut payload,
        );
        let mac = compute_nas_mac(
            sec.integrity_algorithm(),
            sec.keys().knas_int().unwrap(),
            &count,
            NasDirection::Downlink,
            sqn,
            &payload,
        );
        let mut out = vec![0x7E, 0x02];
        out.extend_from_slice(&mac);
        out.push(sqn);
        out.extend_from_slice(&payload);
        out
    }

    fn build_registration_accept_pdu(with_guti: bool) -> Vec<u8> {
        let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
            SmsOverNasAllowed::NotAllowed,
            RegistrationResultValue::ThreeGppAccess,
        ));
        // TAI list: type 00, one entry, PLMN 999/70, TAC 1
        acc.tai_list = Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x01]);
        acc.allowed_nssai = Some(vec![0x01, 0x01]);
        acc.t3512_value = Some(0x49); // unit 010 = 10 hours, value 9 (as sent by the core)
        acc.t3502_value = Some(0xAC); // unit 101 = 1 minute, value 12
        if with_guti {
            let mut guti_data = vec![0xF2]; // type GUTI
            guti_data.extend_from_slice(&[0x99, 0xF9, 0x07]); // PLMN
            guti_data.push(0x01); // AMF region
            guti_data.extend_from_slice(&[0x00, 0x40]); // AMF set/ptr
            guti_data.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]); // TMSI
            acc.guti = Some(Ie5gsMobileIdentity::new(
                MobileIdentityType::Guti,
                guti_data,
            ));
        }
        let mut pdu = Vec::new();
        acc.encode(&mut pdu);
        pdu
    }

    fn build_registration_reject_pdu(cause: MmCause, t3346: Option<u8>) -> Vec<u8> {
        let mut rej = RegistrationReject::new(Ie5gMmCause::new(cause));
        rej.t3346_value = t3346;
        let mut pdu = Vec::new();
        rej.encode(&mut pdu);
        pdu
    }

    // ========================================================================
    // Registration procedure tests
    // ========================================================================

    #[test]
    fn test_registration_request_arms_t3510_and_includes_capabilities() {
        let mut orch = new_orch();
        let outs = orch.start_registration(RegistrationType::InitialRegistration);
        let pdu = first_sent_pdu(&outs);
        assert_eq!(pdu[0], 0x7E);
        assert_eq!(pdu[1], 0x00, "initial registration must be plain");
        assert_eq!(pdu[2], u8::from(MmMessageType::RegistrationRequest));
        assert!(orch.timers().t3510.is_running());
        assert_eq!(orch.state().mm_substate(), MmSubState::RegisteredInitiated);

        // TS 24.501 §4.4.6: the initial *unprotected* request carries cleartext
        // IEs only. UE security capability is a cleartext IE (present); the
        // requested NSSAI is non-cleartext and must NOT appear here (it is
        // deferred to the Security Mode Complete NAS message container).
        let decoded = RegistrationRequest::decode(&mut &pdu[3..]).unwrap();
        assert_eq!(decoded.ue_security_capability, Some(vec![0xF0, 0x70]));
        assert_eq!(
            decoded.requested_nssai, None,
            "requested NSSAI is non-cleartext; it must not be sent in the clear"
        );
        assert_eq!(
            decoded.mobile_identity.identity_type,
            MobileIdentityType::Suci
        );

        // The FULL request (including the non-cleartext IEs) is stashed for
        // replay inside the Security Mode Complete NAS message container.
        let full = orch
            .last_registration_request
            .as_ref()
            .expect("full registration request stashed for the SMC container");
        let full_decoded = RegistrationRequest::decode(&mut &full[3..]).unwrap();
        assert_eq!(full_decoded.requested_nssai, Some(vec![0x01, 0x01]));
        assert_eq!(full_decoded.ue_security_capability, Some(vec![0xF0, 0x70]));
    }

    #[test]
    fn test_registration_accept_with_guti_sends_registration_complete() {
        let mut orch = establish_security_context();
        let plain_acc = build_registration_accept_pdu(true);
        let protected = protect_downlink(&orch, &plain_acc, 1);

        let outs = orch.handle_downlink(&protected);
        // First output: Registration Complete; second: RegistrationSucceeded
        let complete = first_sent_pdu(&outs);
        assert_eq!(complete[0], 0x7E);
        assert_eq!(complete[1], 0x02, "Registration Complete must be protected");
        assert!(outs.contains(&MmOutput::RegistrationSucceeded));

        assert!(orch.stored_guti().is_some());
        assert!(orch.tai_list().is_some());
        assert!(orch.allowed_nssai().is_some());
        assert!(!orch.timers().t3510.is_running());
        assert!(orch.timers().t3512.is_running());
        // 0x49: TS 24.008 10.5.7.4a unit 010 = 10 hours, value 9
        assert_eq!(orch.timers().t3512.interval(), 9 * 10 * 3600);
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredNormalService
        );
        assert_eq!(orch.state().update_status(), UpdateStatus::Updated);
    }

    #[test]
    fn test_registration_accept_without_guti_no_complete() {
        let mut orch = establish_security_context();
        let plain_acc = build_registration_accept_pdu(false);
        let protected = protect_downlink(&orch, &plain_acc, 1);

        let outs = orch.handle_downlink(&protected);
        assert_eq!(outs, vec![MmOutput::RegistrationSucceeded]);
        assert!(orch.stored_guti().is_none());
    }

    /// Build a Registration Accept (no GUTI) carrying an Equivalent PLMNs IE
    /// with the given 3-octet BCD PLMNs.
    fn build_registration_accept_with_equivalent_plmns(plmns: &[[u8; 3]]) -> Vec<u8> {
        let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
            SmsOverNasAllowed::NotAllowed,
            RegistrationResultValue::ThreeGppAccess,
        ));
        acc.tai_list = Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x01]);
        acc.allowed_nssai = Some(vec![0x01, 0x01]);
        let mut eq = Vec::new();
        for p in plmns {
            eq.extend_from_slice(p);
        }
        acc.equivalent_plmns = Some(eq);
        let mut pdu = Vec::new();
        acc.encode(&mut pdu);
        pdu
    }

    #[test]
    fn test_registration_accept_equivalent_plmns_parsed_and_emitted() {
        let mut orch = establish_security_context();
        // 999/71 BCD = [0x99, 0xF9, 0x17]; 310/410 (3-digit MNC) = [0x13, 0x00, 0x14]
        let plmn_a = [0x99u8, 0xF9, 0x17];
        let plmn_b = [0x13u8, 0x00, 0x14];
        let plain_acc = build_registration_accept_with_equivalent_plmns(&[plmn_a, plmn_b]);
        let protected = protect_downlink(&orch, &plain_acc, 1);

        let outs = orch.handle_downlink(&protected);

        // The orchestrator stored the decoded equivalent-PLMN list...
        assert_eq!(orch.equivalent_plmns(), &[plmn_a, plmn_b]);
        // ...and surfaced it to the caller before RegistrationSucceeded.
        assert!(outs.contains(&MmOutput::EquivalentPlmnsUpdated(vec![plmn_a, plmn_b])));
        assert!(outs.contains(&MmOutput::RegistrationSucceeded));
        let eq_idx = outs
            .iter()
            .position(|o| matches!(o, MmOutput::EquivalentPlmnsUpdated(_)));
        let ok_idx = outs
            .iter()
            .position(|o| matches!(o, MmOutput::RegistrationSucceeded));
        assert!(eq_idx < ok_idx, "equivalent PLMNs must precede success");
    }

    #[test]
    fn test_registration_accept_without_equivalent_plmns_no_emit() {
        // A Registration Accept without the IE on a fresh UE leaves the list
        // empty and produces no EquivalentPlmnsUpdated output.
        let mut orch = establish_security_context();
        let plain_acc = build_registration_accept_pdu(false);
        let protected = protect_downlink(&orch, &plain_acc, 1);
        let outs = orch.handle_downlink(&protected);
        assert!(orch.equivalent_plmns().is_empty());
        assert!(!outs
            .iter()
            .any(|o| matches!(o, MmOutput::EquivalentPlmnsUpdated(_))));
    }

    #[test]
    fn test_equivalent_plmn_from_accept_is_honored_by_selection() {
        // End-to-end of T3.7a: an equivalent PLMN signalled in Registration
        // Accept, parsed by the orchestrator, decoded into a Plmn and fed to
        // the TS 23.122 PLMN selector, is chosen ahead of the HPLMN when the
        // RPLMN is unavailable (TS 23.122 §4.4.3.1.1 step 1).
        use crate::rrc::cell_selection::{plmn_from_bcd, Plmn, PlmnSelector};

        let mut orch = establish_security_context();
        // RPLMN = 999/71 (the visited network), equivalent PLMN = 310/410.
        let rplmn_bcd = [0x99u8, 0xF9, 0x17]; // 999/71
        let equiv_bcd = [0x13u8, 0x00, 0x14]; // 310/410
        let plain_acc = build_registration_accept_with_equivalent_plmns(&[equiv_bcd]);
        let protected = protect_downlink(&orch, &plain_acc, 1);
        let outs = orch.handle_downlink(&protected);

        // Extract the equivalent-PLMN list exactly as main.rs does.
        let bcd_plmns = outs
            .iter()
            .find_map(|o| match o {
                MmOutput::EquivalentPlmnsUpdated(p) => Some(p.clone()),
                _ => None,
            })
            .expect("EquivalentPlmnsUpdated output present");

        let home = Plmn::new(999, 70, false);
        let rplmn = plmn_from_bcd(&rplmn_bcd);
        let equiv = plmn_from_bcd(&equiv_bcd);
        assert_eq!(equiv, Plmn::new(310, 410, true));

        let mut selector = PlmnSelector::new(home);
        selector.set_registered_plmn(Some(rplmn));
        selector.set_equivalent_plmns(bcd_plmns.iter().map(plmn_from_bcd).collect());

        // RPLMN not in coverage; HPLMN and the equivalent PLMN are. The
        // equivalent PLMN (of the RPLMN) outranks the HPLMN.
        assert_eq!(selector.select(&[home, equiv]), Some(equiv));
    }

    #[test]
    fn test_registration_reject_cause_3_terminal() {
        let mut orch = new_orch();
        // The §5.3.20.2 event counter at its maximum: a reject without
        // integrity protection is handled as a protected one.
        orch.usim_invalid_events = USIM_INVALID_EVENTS_MAX;
        orch.start_registration(RegistrationType::InitialRegistration);
        let pdu = build_registration_reject_pdu(MmCause::IllegalUe, None);
        let outs = orch.handle_downlink(&pdu);
        assert_eq!(outs, vec![MmOutput::RegistrationFailed(MmCause::IllegalUe)]);
        assert!(orch.is_usim_invalid());
        // #685: the USIM considered invalid: NO-SUPI (§5.1.3.2.1.3.6)
        assert_eq!(orch.state().mm_substate(), MmSubState::DeregisteredNoSupi);
        assert_eq!(
            orch.state().update_status(),
            UpdateStatus::RoamingNotAllowed
        );
        assert!(!orch.timers().t3510.is_running());
        // No retry possible
        assert!(orch
            .start_registration(RegistrationType::InitialRegistration)
            .is_empty());
    }

    #[test]
    fn test_registration_reject_cause_11_forbidden_plmn() {
        let mut orch = new_orch();
        // Roaming: outside the HPLMN #11 forbids the PLMN even without
        // integrity protection (§5.3.20.2 4)).
        orch.set_serving_tai(VISITED_TAI);
        orch.start_registration(RegistrationType::InitialRegistration);
        let pdu = build_registration_reject_pdu(MmCause::PlmnNotAllowed, None);
        let outs = orch.handle_downlink(&pdu);
        assert!(outs.contains(&MmOutput::PlmnSearchNeeded));
        assert_eq!(orch.forbidden_plmns().len(), 1);
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredPlmnSearch
        );
    }

    // ---- TS 24.501 4.4.4.2 downlink integrity-protection gating (ue-01) ----

    #[test]
    fn test_plain_registration_accept_discarded() {
        // REGISTRATION ACCEPT is not on the 4.4.4.2 plain allow-list; received
        // unprotected it must be discarded (no Registration Complete emitted).
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        let plain_accept = build_registration_accept_pdu(true);
        let outs = orch.handle_downlink(&plain_accept);
        assert!(
            outs.is_empty(),
            "plain RegistrationAccept must be discarded"
        );
    }

    #[test]
    fn test_plain_registration_reject_cause76_discarded() {
        // 4.4.4.2: a plain REGISTRATION REJECT with 5GMM cause #76 is discarded.
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        let pdu = build_registration_reject_pdu(MmCause::NotAuthorizedForCag, None);
        assert_eq!(pdu[3], 76, "cause octet should be #76");
        let outs = orch.handle_downlink(&pdu);
        assert!(
            outs.is_empty(),
            "plain RegistrationReject #76 must be discarded"
        );
        assert!(!outs.contains(&MmOutput::PlmnSearchNeeded));
    }

    #[test]
    fn test_plain_registration_reject_cause11_processed() {
        // 4.4.4.2: cause #11 (PLMN not allowed) is not in the excluded set, so a
        // plain REGISTRATION REJECT carrying it is still processed.
        let mut orch = new_orch();
        // Roaming: outside the HPLMN #11 forbids the PLMN even without
        // integrity protection (§5.3.20.2 4)).
        orch.set_serving_tai(VISITED_TAI);
        orch.start_registration(RegistrationType::InitialRegistration);
        let pdu = build_registration_reject_pdu(MmCause::PlmnNotAllowed, None);
        assert_eq!(pdu[3], 11);
        let outs = orch.handle_downlink(&pdu);
        assert!(outs.contains(&MmOutput::PlmnSearchNeeded));
    }

    #[test]
    fn test_unprotected_discarded_after_security_activation() {
        // 4.4.4.2 (last paragraph): after a secure exchange is established, ANY
        // unprotected NAS message is discarded - even one otherwise on the plain
        // allow-list (e.g. AUTHENTICATION REQUEST).
        let mut orch = establish_security_context();
        let plain_auth = build_auth_request_pdu([0, 0, 0, 0, 0, 2], [0x80, 0x00]);
        assert!(orch.handle_downlink(&plain_auth).is_empty());
        let plain_accept = build_registration_accept_pdu(true);
        assert!(orch.handle_downlink(&plain_accept).is_empty());
    }

    #[test]
    fn test_plain_auth_request_still_processed() {
        // 4.4.4.2: AUTHENTICATION REQUEST stays processable before security is
        // established (it is on the plain allow-list).
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        let auth = build_auth_request_pdu([0, 0, 0, 0, 0, 1], [0x80, 0x00]);
        let outs = orch.handle_downlink(&auth);
        let resp = first_sent_pdu(&outs);
        assert_eq!(resp[2], u8::from(MmMessageType::AuthenticationResponse));
    }

    #[test]
    fn test_duplicate_downlink_pdu_replay_rejected() {
        // TS 24.501 4.4.3.1 / 4.4.4.2 (ue-02): a replayed (duplicated) protected
        // downlink message is discarded on the second delivery (non-monotonic
        // NAS COUNT), producing no further MmOutput.
        let mut orch = establish_security_context();
        let accept = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        let first = orch.handle_downlink(&accept);
        assert!(!first.is_empty(), "first delivery must be processed");
        let second = orch.handle_downlink(&accept);
        assert!(second.is_empty(), "replayed downlink PDU must be discarded");
    }

    #[test]
    fn test_smc_nia0_rejected_outside_emergency() {
        // ue-04: an SMC selecting NIA0 (null integrity) in a normal registration
        // is rejected and does not activate the context (TS 33.501 5.5.2).
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        let auth_pdu = build_auth_request_pdu([0, 0, 0, 0, 0, 1], [0x80, 0x00]);
        orch.handle_downlink(&auth_pdu);
        let smc = build_protected_smc(&orch, 2, 0, None); // NEA2 / NIA0
        let outs = orch.handle_downlink(&smc);
        let resp = first_sent_pdu(&outs);
        assert_eq!(resp[2], u8::from(MmMessageType::SecurityModeReject));
        assert!(!orch.security_context().is_active());
    }

    #[test]
    fn test_smc_nia0_accepted_in_emergency() {
        // ue-04: NIA0 is permitted during an emergency registration.
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::EmergencyRegistration);
        let auth_pdu = build_auth_request_pdu([0, 0, 0, 0, 0, 1], [0x80, 0x00]);
        orch.handle_downlink(&auth_pdu);
        let smc = build_protected_smc(&orch, 2, 0, None); // NEA2 / NIA0
        let outs = orch.handle_downlink(&smc);
        let resp = first_sent_pdu(&outs);
        // The SMC Complete is returned protected with the new context (SHT 0x04);
        // an active context proves the NIA0 selection was accepted.
        assert_eq!(resp[1], 0x04, "SMC Complete must use SHT 0x04");
        assert!(orch.security_context().is_active());
    }

    #[test]
    fn test_registration_complete_on_drx_without_guti() {
        // ue-03: a Registration Accept that carries negotiated DRX parameters
        // but assigns no new 5G-GUTI still triggers Registration Complete
        // (TS 24.501 5.5.1.2.4); previously only a GUTI did.
        let mut orch = establish_security_context();
        let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
            SmsOverNasAllowed::NotAllowed,
            RegistrationResultValue::ThreeGppAccess,
        ));
        acc.tai_list = Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x01]);
        acc.allowed_nssai = Some(vec![0x01, 0x01]);
        acc.negotiated_drx_parameters = Some(0x01);
        let mut plain = Vec::new();
        acc.encode(&mut plain);
        let protected = protect_downlink(&orch, &plain, 1);
        let outs = orch.handle_downlink(&protected);
        assert!(
            outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))),
            "DRX-only Accept must trigger Registration Complete"
        );
    }

    #[test]
    fn test_no_registration_complete_without_ack_ie() {
        // ue-03: an Accept with neither a new GUTI nor any ack-triggering IE
        // sends no Registration Complete.
        let mut orch = establish_security_context();
        let plain = build_registration_accept_pdu(false); // no GUTI, no DRX
        let protected = protect_downlink(&orch, &plain, 1);
        let outs = orch.handle_downlink(&protected);
        assert!(
            !outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))),
            "Accept without an ack-triggering IE must not send Registration Complete"
        );
    }

    #[test]
    fn test_registration_complete_on_pending_nssai_without_guti() {
        // ue-03-tail: a Registration Accept carrying a Pending NSSAI IE
        // (TS 24.501 Table 8.2.7.1.1, IEI 0x39) but no new 5G-GUTI must still
        // trigger Registration Complete (TS 24.501 5.5.1.2.4).
        let mut orch = establish_security_context();
        let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
            SmsOverNasAllowed::NotAllowed,
            RegistrationResultValue::ThreeGppAccess,
        ));
        acc.tai_list = Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x01]);
        acc.allowed_nssai = Some(vec![0x01, 0x01]);
        // One S-NSSAI (length 2: length-of-SST + SST)
        acc.pending_nssai = Some(vec![0x02, 0x01, 0x01]);
        let mut plain = Vec::new();
        acc.encode(&mut plain);
        // The IE survives a round-trip (correct IEI framing, trailing IEs intact)
        let decoded = RegistrationAccept::decode(&mut &plain[3..]).unwrap();
        assert_eq!(decoded.pending_nssai, Some(vec![0x02, 0x01, 0x01]));
        let protected = protect_downlink(&orch, &plain, 1);
        let outs = orch.handle_downlink(&protected);
        assert!(
            outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))),
            "Pending-NSSAI Accept must trigger Registration Complete"
        );
    }

    #[test]
    fn test_registration_complete_on_network_slicing_subscription_change() {
        // ue-03-tail: a Network slicing indication IE with NSSCI = "changed"
        // (TS 24.501 9.11.3.36, IEI nibble 0x9, octet-1 bit 1) triggers
        // Registration Complete (TS 24.501 5.5.1.2.4 item a).
        let mut orch = establish_security_context();
        let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
            SmsOverNasAllowed::NotAllowed,
            RegistrationResultValue::ThreeGppAccess,
        ));
        acc.tai_list = Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x01]);
        acc.allowed_nssai = Some(vec![0x01, 0x01]);
        acc.network_slicing_subscription_change = Some(true);
        let mut plain = Vec::new();
        acc.encode(&mut plain);
        // 0x91 = IEI nibble 0x9 in the high nibble + NSSCI bit set
        assert!(plain.contains(&0x91), "encoded NSSCI octet must be 0x91");
        let decoded = RegistrationAccept::decode(&mut &plain[3..]).unwrap();
        assert_eq!(decoded.network_slicing_subscription_change, Some(true));
        let protected = protect_downlink(&orch, &plain, 1);
        let outs = orch.handle_downlink(&protected);
        assert!(
            outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))),
            "NSSCI=changed Accept must trigger Registration Complete"
        );
    }

    #[test]
    fn test_no_registration_complete_on_slicing_indication_not_changed() {
        // ue-03-tail: a Network slicing indication IE present but with NSSCI = 0
        // ("not changed") and no other ack-triggering IE must NOT send a
        // Registration Complete.
        let mut orch = establish_security_context();
        let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
            SmsOverNasAllowed::NotAllowed,
            RegistrationResultValue::ThreeGppAccess,
        ));
        acc.tai_list = Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x01]);
        acc.allowed_nssai = Some(vec![0x01, 0x01]);
        acc.network_slicing_subscription_change = Some(false);
        let mut plain = Vec::new();
        acc.encode(&mut plain);
        let decoded = RegistrationAccept::decode(&mut &plain[3..]).unwrap();
        assert_eq!(decoded.network_slicing_subscription_change, Some(false));
        let protected = protect_downlink(&orch, &plain, 1);
        let outs = orch.handle_downlink(&protected);
        assert!(
            !outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))),
            "NSSCI=not-changed alone must not send Registration Complete"
        );
    }

    /// Locate a contiguous byte subsequence; returns the start index if found.
    fn find_subseq(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        haystack.windows(needle.len()).position(|w| w == needle)
    }

    /// #419: a MINT secondary subscription's own UE instance registers with
    /// its own SUPI and, when configured, the disaster-roaming indication;
    /// the primary's never carries it.
    #[test]
    fn a_secondary_subscription_instance_registers_with_disaster_roaming() {
        use nextgsim_common::config::MintConfig;
        let mut config = UeConfig {
            supi: Some(nextgsim_common::Supi::imsi("999700000000001".to_string())),
            mint_config: Some(MintConfig {
                enabled: true,
                secondary_supis: vec!["999700000000101".to_string()],
                disaster_roaming: true,
                simultaneous_registration: true,
                ..MintConfig::default()
            }),
            ..UeConfig::default()
        };
        config.hplmn.mcc = 999;
        config.hplmn.mnc = 70;
        let subs = config.subscription_configs();
        let identity = |c: &UeConfig| {
            let suci = crate::nas::mm::suci::build_suci(c).expect("SUCI");
            MmUeIdentity::from_config(c, suci)
        };
        let primary = identity(&subs[0]);
        let secondary = identity(&subs[1]);
        assert!(!primary.disaster_roaming);
        assert!(secondary.disaster_roaming);
        assert_eq!(secondary.supi, "999700000000101");
        assert_ne!(primary.supi, secondary.supi);

        let mut orch = MmOrchestrator::new(secondary);
        let outs = orch.start_registration(RegistrationType::InitialRegistration);
        let wire = first_sent_pdu(&outs).to_vec();
        let decoded = RegistrationRequest::decode(&mut &wire[3..]).unwrap();
        assert!(decoded.disaster_roaming, "the indication is in its request");
    }

    #[test]
    fn test_cleartext_registration_omits_disaster_ie_by_default() {
        // ue-05 baseline: with disaster roaming inactive, the unprotected
        // initial Registration Request carries no disaster-condition IE.
        let mut orch = new_orch();
        let outs = orch.start_registration(RegistrationType::InitialRegistration);
        let wire = first_sent_pdu(&outs).to_vec();
        // Not security-protected yet, so the wire is the raw cleartext request.
        assert_eq!(wire[1], 0x00, "initial request must be plain (SHT 0)");
        let decoded = RegistrationRequest::decode(&mut &wire[3..]).unwrap();
        assert!(!decoded.disaster_roaming);
        // MINT disaster-roaming IE (IEI 0xA7, TLV) must be absent.
        assert!(
            find_subseq(&wire, &[0xA7, 0x01, 0x01]).is_none(),
            "no disaster-condition IE expected by default"
        );
    }

    #[test]
    fn test_cleartext_registration_includes_disaster_ie_when_active() {
        // ue-05: when MINT disaster roaming is active the "UE determined PLMN
        // with disaster condition" IE is a permitted cleartext IE (TS 24.501
        // §4.4.6) and must appear in the unprotected initial request, which
        // must remain decodable.
        let mut id = test_identity();
        id.disaster_roaming = true;
        let mut orch = MmOrchestrator::new(id);
        let outs = orch.start_registration(RegistrationType::InitialRegistration);
        let wire = first_sent_pdu(&outs).to_vec();
        assert_eq!(wire[1], 0x00, "initial request must be plain (SHT 0)");
        let decoded = RegistrationRequest::decode(&mut &wire[3..]).unwrap();
        assert!(
            decoded.disaster_roaming,
            "decoded request must carry the IE"
        );
        let ie_pos = find_subseq(&wire, &[0xA7, 0x01, 0x01])
            .expect("disaster-condition IE must be present in the cleartext request");

        // "Byte-identical to today" guarantee: the ONLY difference from the
        // disaster-inactive cleartext request is the inserted 3-byte IE.
        let mut baseline = new_orch();
        let baseline_wire =
            first_sent_pdu(&baseline.start_registration(RegistrationType::InitialRegistration))
                .to_vec();
        let mut without_ie = wire.clone();
        without_ie.drain(ie_pos..ie_pos + 3);
        assert_eq!(
            without_ie, baseline_wire,
            "disaster IE must be the sole addition to the cleartext request"
        );
    }

    #[test]
    fn test_registration_reject_cause_12_13_15_forbidden_tais() {
        // The UE must know its TAI to populate the forbidden lists:
        // run a full attach first so the TAI list is stored
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);

        // #12 Tracking area not allowed
        let pdu = build_registration_reject_pdu(MmCause::TrackingAreaNotAllowed, None);
        let protected = protect_downlink(&orch, &pdu, 2);
        orch.handle_downlink(&protected);
        assert_eq!(orch.forbidden_tais_service().len(), 1);
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredLimitedService
        );

        // #13 / #15 populate the roaming list
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        let pdu = build_registration_reject_pdu(MmCause::RoamingNotAllowedInTa, None);
        let protected = protect_downlink(&orch, &pdu, 2);
        let outs = orch.handle_downlink(&protected);
        assert!(outs.contains(&MmOutput::PlmnSearchNeeded));
        assert_eq!(orch.forbidden_tais_roaming().len(), 1);
    }

    #[test]
    fn test_registration_reject_cause_22_arms_t3346() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        // T3346 = unit 1 minute, value 2 -> 120s (GPRS timer 2: 0b001_00010)
        let pdu = build_registration_reject_pdu(MmCause::Congestion, Some(0x22));
        orch.handle_downlink(&pdu);
        assert!(orch.timers().t3346.is_running());
        assert_eq!(orch.timers().t3346.interval(), 120);
        assert_eq!(orch.state().update_status(), UpdateStatus::NotUpdated);
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredAttemptingRegistration
        );
        // While T3346 runs, new registrations are deferred
        assert!(orch
            .start_registration(RegistrationType::InitialRegistration)
            .is_empty());
    }

    #[test]
    fn test_registration_reject_cause_22_without_timer_is_abnormal() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        let pdu = build_registration_reject_pdu(MmCause::Congestion, None);
        orch.handle_downlink(&pdu);
        assert!(!orch.timers().t3346.is_running());
        assert!(orch.timers().t3511.is_running());
        assert_eq!(orch.registration_attempt_counter(), 1);
    }

    #[test]
    fn test_registration_reject_cause_27_disables_n1() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        let pdu = build_registration_reject_pdu(MmCause::N1ModeNotAllowed, None);
        let outs = orch.handle_downlink(&pdu);
        assert_eq!(
            outs,
            vec![MmOutput::RegistrationFailed(MmCause::N1ModeNotAllowed)]
        );
        assert!(orch
            .start_registration(RegistrationType::InitialRegistration)
            .is_empty());
    }

    /// **#685**, TS 24.501 §5.5.1.2.5: an initial registration rejected with
    /// #3, #6, #7, #11, #12, #13 or #15 deletes what its clause lists, and
    /// #12, #13 and #15 forbid the current TAI, the serving cell's:
    /// - all: the 5G-GUTI, the TAI list, the ngKSI and the last visited
    ///   registered TAI;
    /// - #3, #6, #7, #11, #13: the list of equivalent PLMNs too;
    /// - #3, #6, #7: 5GMM-DEREGISTERED.NO-SUPI, the USIM being invalid
    ///   (§5.1.3.2.1.3.6).
    ///
    /// The UE camps on TAI_NOT_IN_LIST; the first TAI of its stored list,
    /// TAI_IN_LIST, is not the current one. Before, #12, #13 and #15 forbade
    /// TAI_IN_LIST, #15 deleted nothing, none deleted the last visited
    /// registered TAI, #3/#6/#7 entered the primary 5GMM-DEREGISTERED, and the
    /// equivalent PLMNs stayed.
    ///
    /// REVERT-VERIFIED: with the forbidden TAI taken from `current_tai` again,
    /// this fails at "the serving cell's TAI forbidden"; with
    /// `delete_registration_context` in place of
    /// `delete_registration_area_context`, at "the last visited registered
    /// TAI"; without `delete_equivalent_plmns`, at "the equivalent PLMNs"; with
    /// #3/#6/#7 entering 5GMM-DEREGISTERED again, at "the substate".
    #[test]
    fn an_initial_registration_reject_deletes_what_its_clause_lists_685() {
        const EPLMN: [u8; 3] = [0x99, 0xF9, 0x08];
        let roaming = |o: &MmOrchestrator| o.forbidden_tais_roaming().to_vec();
        let service = |o: &MmOrchestrator| o.forbidden_tais_service().to_vec();
        type Forbidden = Option<fn(&MmOrchestrator) -> Vec<[u8; 6]>>;
        let cases: [(MmCause, MmSubState, bool, Forbidden); 7] = [
            (
                MmCause::IllegalUe,
                MmSubState::DeregisteredNoSupi,
                true,
                None,
            ),
            (
                MmCause::IllegalMe,
                MmSubState::DeregisteredNoSupi,
                true,
                None,
            ),
            (
                MmCause::FiveGsServicesNotAllowed,
                MmSubState::DeregisteredNoSupi,
                true,
                None,
            ),
            (
                MmCause::PlmnNotAllowed,
                MmSubState::DeregisteredPlmnSearch,
                true,
                None,
            ),
            (
                MmCause::TrackingAreaNotAllowed,
                MmSubState::DeregisteredLimitedService,
                false,
                Some(service),
            ),
            (
                MmCause::RoamingNotAllowedInTa,
                MmSubState::DeregisteredPlmnSearch,
                true,
                Some(roaming),
            ),
            (
                MmCause::NoSuitableCellsInTa,
                MmSubState::DeregisteredLimitedService,
                false,
                Some(roaming),
            ),
        ];
        for (cause, state, eplmns_deleted, forbidden) in cases {
            let what = format!("#{}", cause as u8);
            let mut orch = establish_security_context();
            let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
            orch.handle_downlink(&acc);
            orch.equivalent_plmns = vec![EPLMN];
            orch.set_serving_tai(TAI_NOT_IN_LIST);
            assert!(orch.stored_guti.is_some(), "{what}: precondition");
            assert_eq!(orch.current_tai, Some(TAI_IN_LIST), "{what}: precondition");
            assert_eq!(
                orch.pending_reg_type,
                RegistrationType::InitialRegistration,
                "{what}: precondition"
            );

            let rej = protect_downlink(&orch, &build_registration_reject_pdu(cause, None), 2);
            let outs = orch.handle_downlink(&rej);
            assert!(
                outs.contains(&MmOutput::RegistrationFailed(cause)),
                "{what}: {outs:?}"
            );
            assert_eq!(orch.state().mm_substate(), state, "{what}: the substate");
            assert_eq!(
                orch.state().update_status(),
                UpdateStatus::RoamingNotAllowed,
                "{what}"
            );
            assert!(orch.stored_guti.is_none(), "{what}: the 5G-GUTI");
            assert!(orch.tai_list.is_none(), "{what}: the TAI list");
            assert!(!orch.security_context().is_active(), "{what}: the ngKSI");
            assert_eq!(
                orch.current_tai, None,
                "{what}: the last visited registered TAI"
            );
            assert_eq!(
                orch.equivalent_plmns.is_empty(),
                eplmns_deleted,
                "{what}: the equivalent PLMNs"
            );
            assert_eq!(
                outs.contains(&MmOutput::EquivalentPlmnsUpdated(Vec::new())),
                eplmns_deleted,
                "{what}: main.rs told: {outs:?}"
            );
            if let Some(list) = forbidden {
                assert_eq!(
                    list(&orch),
                    vec![TAI_NOT_IN_LIST],
                    "{what}: the serving cell's TAI forbidden"
                );
            }
        }
    }

    /// **#685**, TS 24.501 §5.5.1.2.5 #15: an initial registration with no TAI
    /// list stored, rejected with #15, forbids the serving cell's TAI. Before,
    /// it forbade `current_tai`, which was `None`: no TA was forbidden, and
    /// cell selection could pick the same TA again.
    ///
    /// REVERT-VERIFIED: with the forbidden TAI taken from `current_tai` again,
    /// this fails at "forbidden".
    #[test]
    fn a_cause_15_reject_without_a_tai_list_forbids_the_serving_tai_685() {
        let mut orch = new_orch();
        orch.set_serving_tai(TAI_NOT_IN_LIST);
        orch.start_registration(RegistrationType::InitialRegistration);
        let outs = orch.handle_downlink(&build_registration_reject_pdu(
            MmCause::NoSuitableCellsInTa,
            None,
        ));
        assert_eq!(
            orch.forbidden_tais_roaming(),
            &[TAI_NOT_IN_LIST],
            "forbidden: {outs:?}"
        );
        assert!(outs.contains(&MmOutput::ForbiddenTaisChanged {
            roaming: vec![TAI_NOT_IN_LIST],
            service: Vec::new(),
        }));
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredLimitedService
        );
    }

    /// **#685**, TS 24.501 §5.4.1.3.5: an AUTHENTICATION REJECT received
    /// during a registration stops T3519 and deletes the stored SUCI, deletes
    /// the last visited registered TAI and the list of equivalent PLMNs (and
    /// tells main.rs), resets the registration attempt counter, and leaves the
    /// UE in 5GMM-DEREGISTERED.NO-SUPI (§5.1.3.2.1.3.6). Before, T3519, the SUCI,
    /// the TAI, the equivalent PLMNs and the counter stayed, in the primary
    /// 5GMM-DEREGISTERED.
    ///
    /// REVERT-VERIFIED: without the T3519 stop and the SUCI deletion, this
    /// fails at "T3519"; without `delete_equivalent_plmns`, at "the equivalent
    /// PLMNs"; without the counter reset, at "the registration attempt
    /// counter"; entering 5GMM-DEREGISTERED again, at "NO-SUPI".
    #[test]
    fn an_authentication_reject_deletes_what_section_5_4_1_3_5_lists_685() {
        let mut orch = new_orch();
        // The §5.3.20.2 event counter at its maximum: a reject without
        // integrity protection is handled as a protected one.
        orch.usim_invalid_events = USIM_INVALID_EVENTS_MAX;
        orch.equivalent_plmns = vec![[0x99, 0xF9, 0x08]];
        orch.current_tai = Some(TAI_IN_LIST);
        orch.registration_attempt_counter = 2;
        orch.start_registration(RegistrationType::InitialRegistration);
        assert!(orch.timers().t3519.is_running(), "precondition: SUCI sent");
        let pdu = build_auth_request_pdu([0, 0, 0, 0, 0, 1], [0x80, 0x00]);
        orch.handle_downlink(&pdu);

        let mut pdu = Vec::new();
        nextgsim_nas::messages::mm::AuthenticationReject::new().encode(&mut pdu);
        let outs = orch.handle_downlink(&pdu);
        assert!(outs.contains(&MmOutput::AuthenticationRejected), "{outs:?}");
        assert!(
            !orch.timers().t3519.is_running() && orch.stored_suci.is_none(),
            "T3519 stopped, the SUCI deleted"
        );
        assert_eq!(orch.current_tai, None, "the last visited registered TAI");
        assert!(
            orch.equivalent_plmns.is_empty()
                && outs.contains(&MmOutput::EquivalentPlmnsUpdated(Vec::new())),
            "the equivalent PLMNs: {outs:?}"
        );
        assert_eq!(
            orch.registration_attempt_counter(),
            0,
            "the registration attempt counter"
        );
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredNoSupi,
            "NO-SUPI"
        );
    }

    /// **#685**, TS 24.501 §5.5.1.2.5 #62: an initial registration rejected
    /// with #62 is aborted: 5U2 NOT UPDATED, the attempt counter reset,
    /// 5GMM-DEREGISTERED.ATTEMPTING-REGISTRATION, and the allowed NSSAI kept.
    /// This test pinned the old behaviour: the allowed NSSAI deleted and
    /// 5GMM-DEREGISTERED.LIMITED-SERVICE.
    ///
    /// REVERT-VERIFIED: with the old arm, this fails at "the allowed NSSAI
    /// stays".
    #[test]
    fn an_initial_registration_rejected_with_62_keeps_the_allowed_nssai_685() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        assert!(orch.allowed_nssai().is_some());
        orch.registration_attempt_counter = 3;

        let pdu = build_registration_reject_pdu(MmCause::NoNetworkSlicesAvailable, None);
        let protected = protect_downlink(&orch, &pdu, 2);
        orch.handle_downlink(&protected);
        assert!(orch.allowed_nssai().is_some(), "the allowed NSSAI stays");
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredAttemptingRegistration
        );
        assert_eq!(orch.state().update_status(), UpdateStatus::NotUpdated);
        assert_eq!(orch.registration_attempt_counter(), 0);
    }

    #[test]
    fn test_registration_reject_snpn_causes() {
        for cause in [
            MmCause::TemporarilyNotAuthorizedForSnpn,
            MmCause::PermanentlyNotAuthorizedForSnpn,
            MmCause::ServingNetworkNotAuthorized,
        ] {
            let mut orch = new_orch();
            // Roaming: #73 outside the HPLMN keeps its own handling without
            // integrity protection (§5.3.20.2 4)).
            orch.set_serving_tai(VISITED_TAI);
            orch.start_registration(RegistrationType::InitialRegistration);
            let pdu = build_registration_reject_pdu(cause, None);
            let outs = orch.handle_downlink(&pdu);
            assert!(
                outs.contains(&MmOutput::PlmnSearchNeeded),
                "cause {cause:?} must trigger PLMN search"
            );
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::DeregisteredPlmnSearch
            );
        }
    }

    #[test]
    fn test_registration_reject_unknown_cause_abnormal_retry() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        let pdu = build_registration_reject_pdu(MmCause::ProtocolErrorUnspecified, None);
        orch.handle_downlink(&pdu);
        assert!(orch.timers().t3511.is_running());
        assert_eq!(orch.registration_attempt_counter(), 1);

        // T3511 expiry retries the registration
        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3511, true, 1));
        let pdu = first_sent_pdu(&outs);
        assert_eq!(pdu[2], u8::from(MmMessageType::RegistrationRequest));
        assert!(orch.timers().t3510.is_running());
    }

    #[test]
    fn test_registration_attempt_exhaustion_starts_t3502() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        for i in 1..=MAX_REGISTRATION_ATTEMPTS {
            let pdu = build_registration_reject_pdu(MmCause::ProtocolErrorUnspecified, None);
            orch.handle_downlink(&pdu);
            if i < MAX_REGISTRATION_ATTEMPTS {
                assert!(orch.timers().t3511.is_running());
                // retry
                orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3511, true, i));
            }
        }
        assert_eq!(
            orch.registration_attempt_counter(),
            MAX_REGISTRATION_ATTEMPTS
        );
        assert!(orch.timers().t3502.is_running());
        assert!(!orch.timers().t3511.is_running());
        assert_eq!(orch.state().update_status(), UpdateStatus::NotUpdated);

        // T3502 expiry resets the counter and retries
        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3502, true, 1));
        assert!(!outs.is_empty());
        assert_eq!(orch.registration_attempt_counter(), 0);
    }

    /// #343, TS 24.501 §5.5.1.2.7: the fifth failed initial registration
    /// deletes the TAI list, the last visited registered TAI, the 5G-GUTI, the
    /// ngKSI and the equivalent PLMNs (and the stored copy), so the T3502 retry
    /// registers with the SUCI and no stale context. The first four keep them.
    #[test]
    fn the_fifth_failed_initial_registration_deletes_the_registration_context() {
        let (_, path) = state_file_config("fifth-failure");
        let mut orch = establish_security_context();
        orch.state_file = Some(path.clone());
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.persist_state();
        assert!(path.exists(), "precondition: state persisted");
        orch.equivalent_plmns = vec![[0x00, 0xF1, 0x10]];
        assert!(orch.stored_guti().is_some() && orch.tai_list.is_some());
        assert!(orch.current_tai.is_some());

        // Network de-registration, then initial registrations the network
        // never answers
        orch.state_mut()
            .switch_mm_state(MmSubState::DeregisteredNormalService);
        orch.start_registration(RegistrationType::InitialRegistration);
        let mut last = Vec::new();
        for i in 1..=MAX_REGISTRATION_ATTEMPTS {
            // The network never answers: T3510 expires (§5.5.1.2.7 c))
            last = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3510, true, 1));
            if i < MAX_REGISTRATION_ATTEMPTS {
                assert!(orch.stored_guti().is_some(), "attempt {i}: kept");
                assert!(orch.sec.is_active(), "attempt {i}: ngKSI kept");
                orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3511, true, i));
            }
        }
        assert_eq!(
            orch.registration_attempt_counter(),
            MAX_REGISTRATION_ATTEMPTS
        );
        assert!(orch.timers().t3502.is_running());
        assert!(orch.stored_guti().is_none(), "5G-GUTI deleted");
        assert!(orch.tai_list.is_none(), "TAI list deleted");
        assert!(
            orch.current_tai.is_none(),
            "last visited registered TAI deleted"
        );
        assert!(!orch.sec.is_active(), "ngKSI deleted");
        assert!(orch.equivalent_plmns.is_empty());
        assert!(
            last.contains(&MmOutput::EquivalentPlmnsUpdated(Vec::new())),
            "{last:?}"
        );
        assert!(!path.exists(), "the stored copy goes too");

        // The T3502 retry registers with the SUCI and no last visited TAI
        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3502, true, 1));
        let (_, full) = open_registration_request(&orch, first_sent_pdu(&outs));
        assert_eq!(full.mobile_identity.identity_type, MobileIdentityType::Suci);
        assert_eq!(full.last_visited_tai, None);
    }

    /// #343, §5.5.1.2.7: the counter is not incremented past 5.
    #[test]
    fn the_registration_attempt_counter_stops_at_five() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        for _ in 0..MAX_REGISTRATION_ATTEMPTS + 2 {
            let pdu = build_registration_reject_pdu(MmCause::ProtocolErrorUnspecified, None);
            orch.handle_downlink(&pdu);
        }
        assert_eq!(
            orch.registration_attempt_counter(),
            MAX_REGISTRATION_ATTEMPTS
        );
    }

    /// The TAI the test registration accept's TAI list holds: PLMN 999/70, TAC 1.
    const TAI_IN_LIST: [u8; 6] = [0x99, 0xF9, 0x07, 0x00, 0x00, 0x01];
    /// A TAI the list does not hold: same PLMN, TAC 2.
    const TAI_NOT_IN_LIST: [u8; 6] = [0x99, 0xF9, 0x07, 0x00, 0x00, 0x02];
    /// A TAI of a visited PLMN (001/01), not the test identity's HPLMN 999/70.
    const VISITED_TAI: [u8; 6] = [0x00, 0xF1, 0x10, 0x00, 0x00, 0x01];

    /// A registered UE, camped on `serving_tai`, whose registration update of
    /// `reg_type` is in flight.
    fn registered_with_update_in_flight(
        reg_type: RegistrationType,
        serving_tai: [u8; 6],
    ) -> MmOrchestrator {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        assert!(orch.state().is_registered());
        orch.set_serving_tai(serving_tai);
        assert!(!orch.start_registration(reg_type).is_empty());
        assert!(orch.timers().t3510.is_running());
        orch
    }

    /// #277 review, TS 24.501 §5.2.3.2.3 d): while a failed update's retry is
    /// scheduled, a cell change re-registers at once only if the TAI changed; a
    /// re-camp in the same TA waits for the timer. With T3346 running in
    /// ATTEMPTING-REGISTRATION-UPDATE, not even a TAI change does.
    #[test]
    fn a_tai_change_bypasses_a_scheduled_update_retry_but_a_recamp_does_not() {
        let mut orch = registered_with_update_in_flight(
            RegistrationType::MobilityRegistrationUpdating,
            TAI_NOT_IN_LIST,
        );
        orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3510, true, 1));
        assert!(
            orch.timers().t3511.is_running(),
            "precondition: retry scheduled"
        );

        orch.set_serving_tai(TAI_NOT_IN_LIST);
        assert!(
            !orch.registration_update_on_cell_change(),
            "same TA: T3511 decides"
        );
        orch.set_serving_tai(TAI_IN_LIST);
        assert!(
            orch.registration_update_on_cell_change(),
            "a new TA: the update starts now"
        );

        // T3502 stage: the same rule.
        orch.timers.stop(TIMER_T3511, true);
        orch.timers.start(TIMER_T3502, true);
        orch.set_serving_tai(TAI_NOT_IN_LIST);
        assert!(!orch.registration_update_on_cell_change());
        orch.set_serving_tai(TAI_IN_LIST);
        assert!(orch.registration_update_on_cell_change());

        // T3346 in ATTEMPTING-REGISTRATION-UPDATE: no update on any cell change.
        orch.timers.stop(TIMER_T3502, true);
        orch.state_mut()
            .switch_mm_state(MmSubState::RegisteredAttemptingRegistrationUpdate);
        orch.timers
            .start_with_timer2(TIMER_T3346, GprsTimer2::new(60), true);
        assert!(!orch.registration_update_on_cell_change());
        orch.timers.stop(TIMER_T3346, true);
        assert!(
            orch.registration_update_on_cell_change(),
            "no timer: as before"
        );
    }

    /// #277 review, §5.2.3.2.3 a): no user data in ATTEMPTING-REGISTRATION-UPDATE,
    /// even with the user plane still up; back in NORMAL-SERVICE it flows again.
    #[test]
    fn no_user_data_in_attempting_registration_update() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Connected);
        assert!(orch.uplink_user_plane_ready(), "precondition");
        orch.state_mut()
            .switch_mm_state(MmSubState::RegisteredAttemptingRegistrationUpdate);
        assert!(!orch.uplink_user_plane_ready());
        orch.state_mut()
            .switch_mm_state(MmSubState::RegisteredNormalService);
        assert!(orch.uplink_user_plane_ready());
    }

    /// A registered UE, 5U1 UPDATED, in 5GMM-IDLE, whose TAI list holds
    /// TAI_IN_LIST (#372).
    fn registered_idle_updated() -> MmOrchestrator {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.on_nas_signalling_connection_released();
        assert_eq!(orch.state().update_status(), UpdateStatus::Updated);
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredNormalService
        );
        orch
    }

    /// #372, TS 24.501 §5.5.1.3.2 a): a cell change inside the TAI list starts
    /// no update; one into a TA outside the list does, and so does one with no
    /// TAI list or no serving TAI known.
    #[test]
    fn only_a_cell_change_out_of_the_tai_list_starts_an_update() {
        let mut orch = registered_idle_updated();
        orch.set_serving_tai(TAI_IN_LIST);
        assert!(
            !orch.registration_update_on_cell_change(),
            "inside the TAI list"
        );
        orch.set_serving_tai(TAI_NOT_IN_LIST);
        assert!(orch.registration_update_on_cell_change(), "a new TA");

        let mut orch = registered_idle_updated();
        assert!(
            orch.registration_update_on_cell_change(),
            "serving TAI unknown"
        );
        orch.set_serving_tai(TAI_IN_LIST);
        orch.tai_list = None;
        assert!(
            orch.registration_update_on_cell_change(),
            "TAI list unknown"
        );
    }

    /// #372, §5.5.1.3.2 f): after a radio link failure the next camp recovers
    /// the connection with an update even inside the TAI list (the #264 / #337
    /// recovery). A plain RRC release does not, and the registration clears it.
    #[test]
    fn a_radio_link_failure_recovers_with_an_update_in_the_same_ta() {
        let mut orch = registered_idle_updated();
        orch.state_mut().switch_cm_state(CmState::Connected);
        orch.set_serving_tai(TAI_IN_LIST);
        orch.on_nas_signalling_connection_released();
        assert!(
            !orch.registration_update_on_cell_change(),
            "a plain release"
        );

        orch.state_mut().switch_cm_state(CmState::Connected);
        orch.on_radio_link_failure();
        assert!(orch.state().is_idle());
        assert!(orch.registration_update_on_cell_change(), "after an RLF");
        let outs = orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
        assert!(!outs.is_empty());
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 2);
        orch.handle_downlink(&acc);
        assert!(!orch.registration_update_on_cell_change(), "recovered");
    }

    /// #372: an update that did not complete (5U2 NOT UPDATED) is still due on
    /// a cell change inside the TAI list.
    #[test]
    fn a_not_updated_ue_updates_on_any_cell_change() {
        let mut orch = registered_idle_updated();
        orch.set_serving_tai(TAI_IN_LIST);
        orch.state_mut()
            .switch_update_status(UpdateStatus::NotUpdated);
        assert!(orch.registration_update_on_cell_change());
    }

    /// A UE that is not registered never starts an update on a cell change.
    #[test]
    fn a_deregistered_ue_starts_no_update_on_a_cell_change() {
        let orch = registered_orch();
        assert!(!orch.registration_update_on_cell_change());
    }

    /// #277 review, §5.5.1.3.7: at five failed update attempts the equivalent
    /// PLMN list is deleted, and PLMN selection is told.
    #[test]
    fn the_fifth_failed_update_deletes_the_equivalent_plmns() {
        let mut orch = registered_with_update_in_flight(
            RegistrationType::MobilityRegistrationUpdating,
            TAI_IN_LIST,
        );
        orch.equivalent_plmns = vec![[0x00, 0xF1, 0x10]];
        orch.registration_attempt_counter = MAX_REGISTRATION_ATTEMPTS - 1;
        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3510, true, 1));
        assert!(orch.timers().t3502.is_running());
        assert!(orch.equivalent_plmns().is_empty());
        assert!(
            outs.contains(&MmOutput::EquivalentPlmnsUpdated(Vec::new())),
            "{outs:?}"
        );
    }

    /// nextgsim #277, TS 24.501 §5.5.1.3.7: a failed periodic update with the UE
    /// still 5U1 UPDATED and its serving TAI in the TAI list returns to
    /// 5GMM-REGISTERED.NORMAL-SERVICE, and T3511 retries the same update. Before,
    /// the UE dropped to 5GMM-DEREGISTERED.
    #[test]
    fn a_failed_periodic_update_keeps_the_ue_registered_and_retries_it() {
        let mut orch = registered_with_update_in_flight(
            RegistrationType::PeriodicRegistrationUpdating,
            TAI_IN_LIST,
        );
        orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3510, true, 1));

        assert!(
            orch.state().is_registered(),
            "{}",
            orch.state().mm_substate()
        );
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredNormalService
        );
        assert_eq!(orch.state().update_status(), UpdateStatus::Updated);
        assert!(orch.timers().t3511.is_running());

        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3511, true, 1));
        let pdu = first_sent_pdu(&outs);
        let (_outer, full) = open_registration_request(&orch, pdu);
        assert_eq!(
            full.registration_type.registration_type,
            RegistrationType::PeriodicRegistrationUpdating
        );
    }

    /// nextgsim #277: a failed update whose serving TAI is NOT in the TAI list
    /// goes to 5U2 NOT UPDATED and 5GMM-REGISTERED.ATTEMPTING-REGISTRATION-UPDATE,
    /// still registered. At the attempt limit T3502 runs, and its expiry retries
    /// the update from that state.
    #[test]
    fn a_failed_mobility_update_attempts_the_update_while_registered() {
        let mut orch = registered_with_update_in_flight(
            RegistrationType::MobilityRegistrationUpdating,
            TAI_NOT_IN_LIST,
        );
        for i in 1..=MAX_REGISTRATION_ATTEMPTS {
            orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3510, true, i));
            assert!(orch.state().is_registered(), "attempt {i}");
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::RegisteredAttemptingRegistrationUpdate
            );
            assert_eq!(orch.state().update_status(), UpdateStatus::NotUpdated);
            if i < MAX_REGISTRATION_ATTEMPTS {
                assert!(orch.timers().t3511.is_running());
                let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3511, true, i));
                assert!(!outs.is_empty(), "T3511 retries the update");
            }
        }
        assert_eq!(
            orch.registration_attempt_counter(),
            MAX_REGISTRATION_ATTEMPTS
        );
        assert!(orch.timers().t3502.is_running());
        assert!(!orch.timers().t3511.is_running());

        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3502, true, 1));
        let pdu = first_sent_pdu(&outs);
        let (_outer, full) = open_registration_request(&orch, pdu);
        assert_eq!(
            full.registration_type.registration_type,
            RegistrationType::MobilityRegistrationUpdating
        );
    }

    /// #277: the serving TAI decides the substate, not the update's type. A
    /// mobility update (sent for another reason) that fails inside the TAI list
    /// with 5U1 keeps NORMAL-SERVICE; a periodic one outside it does not.
    #[test]
    fn the_serving_tai_decides_the_substate_after_a_failed_update() {
        let mut orch = registered_with_update_in_flight(
            RegistrationType::MobilityRegistrationUpdating,
            TAI_IN_LIST,
        );
        orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3510, true, 1));
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredNormalService
        );

        let mut orch = registered_with_update_in_flight(
            RegistrationType::PeriodicRegistrationUpdating,
            TAI_NOT_IN_LIST,
        );
        orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3510, true, 1));
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredAttemptingRegistrationUpdate
        );
    }

    /// #277: an initial registration that fails still follows §5.5.1.2.7, i.e.
    /// 5GMM-DEREGISTERED.ATTEMPTING-REGISTRATION.
    #[test]
    fn a_failed_initial_registration_still_deregisters() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3510, true, 1));
        assert!(!orch.state().is_registered());
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredAttemptingRegistration
        );
    }

    /// #277, §5.5.1.3.5 #22: a congestion reject of a registration update keeps
    /// the UE registered (ATTEMPTING-REGISTRATION-UPDATE, 5U2) under T3346, and
    /// T3346 expiry runs the update.
    #[test]
    fn a_congestion_reject_of_an_update_keeps_the_ue_registered() {
        let mut orch = registered_with_update_in_flight(
            RegistrationType::MobilityRegistrationUpdating,
            TAI_NOT_IN_LIST,
        );
        let rej = protect_downlink(
            &orch,
            &build_registration_reject_pdu(MmCause::Congestion, Some(0x05)),
            2,
        );
        orch.handle_downlink(&rej);
        assert!(orch.state().is_registered());
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredAttemptingRegistrationUpdate
        );
        assert_eq!(orch.state().update_status(), UpdateStatus::NotUpdated);
        assert!(orch.timers().t3346.is_running());

        orch.timers.stop(TIMER_T3346, true);
        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3346, true, 1));
        let pdu = first_sent_pdu(&outs);
        let (_outer, full) = open_registration_request(&orch, pdu);
        assert_eq!(
            full.registration_type.registration_type,
            RegistrationType::MobilityRegistrationUpdating
        );
    }

    /// **#667**, TS 24.501 §5.5.1.3.5 #15: a mobility or periodic registration
    /// update rejected with "no suitable cells in tracking area" leaves the UE
    /// registered: 5U3 ROAMING NOT ALLOWED, the attempt counter reset, the
    /// current (serving) TAI on the "5GS forbidden tracking areas for roaming"
    /// list and out of the stored TAI list, RRC told, and
    /// 5GMM-REGISTERED.LIMITED-SERVICE. The 5G-GUTI and the NAS security
    /// context stay. An initial registration (§5.5.1.2.5) still ends in
    /// 5GMM-DEREGISTERED.LIMITED-SERVICE. Before, the update case did too.
    ///
    /// REVERT-VERIFIED: without the update arm, this fails at
    /// "MobilityRegistrationUpdating: still registered"; with it but without
    /// the TAI handling, at "MobilityRegistrationUpdating: the current TAI is
    /// forbidden for roaming".
    #[test]
    fn a_cause_15_reject_of_an_update_keeps_the_ue_registered_in_limited_service_667() {
        for (reg_type, tai) in [
            (
                RegistrationType::MobilityRegistrationUpdating,
                TAI_NOT_IN_LIST,
            ),
            (RegistrationType::PeriodicRegistrationUpdating, TAI_IN_LIST),
        ] {
            let what = format!("{reg_type:?}");
            let mut orch = registered_with_update_in_flight(reg_type, tai);
            orch.registration_attempt_counter = 2;
            let kept = (
                orch.stored_guti.clone(),
                true,
                orch.security_context().nas_ksi(),
            );
            let rej = protect_downlink(
                &orch,
                &build_registration_reject_pdu(MmCause::NoSuitableCellsInTa, None),
                2,
            );
            let outs = orch.handle_downlink(&rej);
            assert!(orch.state().is_registered(), "{what}: still registered");
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::RegisteredLimitedService,
                "{what}"
            );
            assert_eq!(
                orch.state().update_status(),
                UpdateStatus::RoamingNotAllowed,
                "{what}: 5U3"
            );
            assert_eq!(
                orch.registration_attempt_counter(),
                0,
                "{what}: the attempt counter reset"
            );
            assert_eq!(
                orch.forbidden_tais_roaming,
                vec![tai],
                "{what}: the current TAI is forbidden for roaming"
            );
            assert!(
                !orch
                    .tai_list
                    .as_deref()
                    .is_some_and(|l| tai_list_contains(l, &tai)),
                "{what}: and out of the TAI list"
            );
            assert!(
                outs.contains(&orch.forbidden_tais_output()),
                "{what}: RRC told: {outs:?}"
            );
            assert_eq!(
                (
                    orch.stored_guti.clone(),
                    orch.security_context().is_active(),
                    orch.security_context().nas_ksi()
                ),
                kept,
                "{what}: the 5G-GUTI and the context stay"
            );
        }

        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        orch.handle_downlink(&build_registration_reject_pdu(
            MmCause::NoSuitableCellsInTa,
            None,
        ));
        assert!(!orch.state().is_registered(), "initial: de-registered");
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredLimitedService,
            "initial"
        );
    }

    /// **#667**, TS 24.501 §5.5.1.3.5 #62: a mobility or periodic registration
    /// update rejected with "no network slices available" leaves the UE
    /// registered: the update aborted, 5U2 NOT UPDATED,
    /// 5GMM-REGISTERED.ATTEMPTING-REGISTRATION-UPDATE, the attempt counter
    /// reset. The allowed NSSAI, the 5G-GUTI and the NAS security context stay,
    /// and a cell change runs the update again (5U2, §5.2.3.2.3). An initial
    /// registration (§5.5.1.2.5) still ends in 5GMM-DEREGISTERED. Before, the
    /// update case entered 5GMM-DEREGISTERED.LIMITED-SERVICE and deleted the
    /// allowed NSSAI.
    ///
    /// REVERT-VERIFIED: without the update arm, this fails at
    /// "MobilityRegistrationUpdating: still registered"; deleting the allowed
    /// NSSAI in it, at "MobilityRegistrationUpdating: the allowed NSSAI stays";
    /// without 5U2, at "MobilityRegistrationUpdating: 5U2".
    #[test]
    fn a_cause_62_reject_of_an_update_keeps_the_ue_registered_attempting_the_update_667() {
        for (reg_type, tai) in [
            (
                RegistrationType::MobilityRegistrationUpdating,
                TAI_NOT_IN_LIST,
            ),
            (RegistrationType::PeriodicRegistrationUpdating, TAI_IN_LIST),
        ] {
            let what = format!("{reg_type:?}");
            let mut orch = registered_with_update_in_flight(reg_type, tai);
            orch.registration_attempt_counter = 2;
            let nssai = orch.allowed_nssai.clone();
            assert!(nssai.is_some(), "{what}: precondition");
            let kept = (
                orch.stored_guti.clone(),
                true,
                orch.security_context().nas_ksi(),
            );
            let rej = protect_downlink(
                &orch,
                &build_registration_reject_pdu(MmCause::NoNetworkSlicesAvailable, None),
                2,
            );
            orch.handle_downlink(&rej);
            assert!(orch.state().is_registered(), "{what}: still registered");
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::RegisteredAttemptingRegistrationUpdate,
                "{what}"
            );
            assert_eq!(
                orch.state().update_status(),
                UpdateStatus::NotUpdated,
                "{what}: 5U2"
            );
            assert_eq!(
                orch.registration_attempt_counter(),
                0,
                "{what}: the attempt counter reset"
            );
            assert_eq!(orch.allowed_nssai, nssai, "{what}: the allowed NSSAI stays");
            assert_eq!(
                (
                    orch.stored_guti.clone(),
                    orch.security_context().is_active(),
                    orch.security_context().nas_ksi()
                ),
                kept,
                "{what}: the 5G-GUTI and the context stay"
            );
            assert!(
                orch.registration_update_on_cell_change(),
                "{what}: a cell change runs the update again"
            );
        }

        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        orch.handle_downlink(&build_registration_reject_pdu(
            MmCause::NoNetworkSlicesAvailable,
            None,
        ));
        assert!(!orch.state().is_registered(), "initial: de-registered");
        assert_eq!(
            orch.state().mm_state(),
            crate::nas::mm::state::MmState::Deregistered,
            "initial: 5GMM-DEREGISTERED"
        );
    }

    /// A REGISTRATION REJECT #62 carrying `rejected` as its Rejected NSSAI IE.
    fn reject_62_with(rejected: &[u8]) -> Vec<u8> {
        let mut rej = RegistrationReject::new(Ie5gMmCause::new(MmCause::NoNetworkSlicesAvailable));
        rej.rejected_nssai = Some(rejected.to_vec());
        let mut pdu = Vec::new();
        rej.encode(&mut pdu);
        pdu
    }

    /// SST 1 rejected "not available in the current registration area".
    const SST1_REJECTED_FOR_THE_AREA: [u8; 2] = [0x11, 0x01];
    /// SST 1 rejected "not available in the current PLMN".
    const SST1_REJECTED_FOR_THE_PLMN: [u8; 2] = [0x10, 0x01];

    /// #685 self-review, TS 24.501 §5.5.1.2.5 #62 sub-case 2) i): an initial
    /// registration rejected, under integrity protection, with every S-NSSAI of
    /// the allowed and the configured NSSAI rejected and one of them for the
    /// current registration area: the current TAI forbidden for roaming and
    /// 5GMM-DEREGISTERED.LIMITED-SERVICE. Any other case keeps
    /// ATTEMPTING-REGISTRATION and forbids nothing: an S-NSSAI left, or every
    /// one rejected for the PLMN. The abuse case, the same reject without
    /// integrity protection, gets §5.3.20.2 8) instead: the current TAI only
    /// until T3247 expires, and its rejected NSSAI is not stored.
    ///
    /// REVERT-VERIFIED: without the sub-case this fails at "all rejected, one
    /// for the area"; with `all` turned to `any`, at "one S-NSSAI left";
    /// without the registration area condition, at "all rejected for the
    /// PLMN"; without §5.3.20.2 8), at "unprotected: 5U3".
    #[test]
    fn a_62_reject_of_every_s_nssai_for_the_area_forbids_the_ta_685() {
        type Setup = fn(&mut MmOrchestrator);
        let nothing: Setup = |_| {};
        let second_slice: Setup = |o| o.allowed_nssai = Some(vec![0x01, 0x01, 0x01, 0x02]);
        for (what, setup, rejected, limited) in [
            (
                "all rejected, one for the area",
                nothing,
                &SST1_REJECTED_FOR_THE_AREA,
                true,
            ),
            (
                "one S-NSSAI left",
                second_slice,
                &SST1_REJECTED_FOR_THE_AREA,
                false,
            ),
            (
                "all rejected for the PLMN",
                nothing,
                &SST1_REJECTED_FOR_THE_PLMN,
                false,
            ),
        ] {
            let mut orch = establish_security_context();
            orch.allowed_nssai = Some(vec![0x01, 0x01]);
            setup(&mut orch);
            orch.set_serving_tai(TAI_NOT_IN_LIST);
            let pdu = protect_downlink(&orch, &reject_62_with(rejected), 1);
            let outs = orch.handle_downlink(&pdu);
            assert!(
                outs.contains(&MmOutput::RegistrationFailed(
                    MmCause::NoNetworkSlicesAvailable
                )),
                "{what}: the reject was processed: {outs:?}"
            );
            let (substate, forbidden): (_, &[[u8; 6]]) = if limited {
                (MmSubState::DeregisteredLimitedService, &[TAI_NOT_IN_LIST])
            } else {
                (MmSubState::DeregisteredAttemptingRegistration, &[])
            };
            assert_eq!(orch.state().mm_substate(), substate, "{what}");
            assert_eq!(orch.forbidden_tais_roaming(), forbidden, "{what}");
            assert_eq!(
                orch.state().update_status(),
                UpdateStatus::NotUpdated,
                "{what}"
            );
            assert_eq!(orch.registration_attempt_counter(), 0, "{what}");
        }

        // The abuse case: the reject in the clear, before security is activated
        // (§4.4.4.2 lets it through). §5.3.20.2 8): 5U3, the current TAI
        // forbidden until T3247 expires, nothing of the reject's NSSAI kept.
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        orch.allowed_nssai = Some(vec![0x01, 0x01]);
        orch.set_serving_tai(TAI_NOT_IN_LIST);
        orch.handle_downlink(&reject_62_with(&SST1_REJECTED_FOR_THE_AREA));
        assert_eq!(
            orch.state().update_status(),
            UpdateStatus::RoamingNotAllowed,
            "unprotected: 5U3"
        );
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredLimitedService
        );
        assert_eq!(orch.forbidden_tais_roaming(), &[TAI_NOT_IN_LIST]);
        assert_eq!(orch.unprotected_reject_tais, vec![TAI_NOT_IN_LIST]);
        assert!(orch.timers().t3247.is_running(), "unprotected: T3247");
        assert!(orch.rejected_nssai().is_empty(), "unprotected: not stored");

        // The abuse case once security is active: a plain reject is discarded
        // whole (§4.4.4.2), so nothing changes.
        let mut orch = establish_security_context();
        orch.allowed_nssai = Some(vec![0x01, 0x01]);
        orch.set_serving_tai(TAI_NOT_IN_LIST);
        let outs = orch.handle_downlink(&reject_62_with(&SST1_REJECTED_FOR_THE_AREA));
        assert!(outs.is_empty(), "plain, after the SMC: {outs:?}");
        assert_eq!(orch.state().mm_substate(), MmSubState::RegisteredInitiated);
        assert!(orch.forbidden_tais_roaming().is_empty());
        assert!(orch.rejected_nssai().is_empty(), "nothing stored either");
    }

    /// #667 self-review, TS 24.501 §5.5.1.3.5 #62 sub-case 2) i): an update
    /// rejected so forbids for roaming the TAIs of the registration area when
    /// the reject came from one of them, the current TAI alone when it came
    /// from outside, and enters 5GMM-REGISTERED.LIMITED-SERVICE. The 5G-GUTI and
    /// the security context stay. An S-NSSAI left keeps
    /// ATTEMPTING-REGISTRATION-UPDATE. The abuse case, the reject in the clear
    /// on a new connection before the secure exchange (§4.4.4.2 lets it
    /// through), forbids the current TAI alone, until T3247 expires
    /// (§5.3.20.2 8)).
    ///
    /// REVERT-VERIFIED: without the sub-case this fails at "from the area";
    /// forbidding the current TAI alone, at "from the area: the area's TAIs";
    /// forbidding the area from outside it, at "from outside: the current TAI".
    #[test]
    fn a_62_reject_of_an_update_for_every_s_nssai_forbids_the_area_667() {
        const TAI_3: [u8; 6] = [0x99, 0xF9, 0x07, 0x00, 0x00, 0x03];
        for (what, serving, left, expected) in [
            (
                "from the area",
                TAI_IN_LIST,
                false,
                vec![TAI_IN_LIST, TAI_3],
            ),
            (
                "from outside",
                TAI_NOT_IN_LIST,
                false,
                vec![TAI_NOT_IN_LIST],
            ),
            ("one S-NSSAI left", TAI_IN_LIST, true, vec![]),
            ("unprotected", TAI_IN_LIST, false, vec![TAI_IN_LIST]),
        ] {
            let mut orch = registered_with_update_in_flight(
                RegistrationType::MobilityRegistrationUpdating,
                serving,
            );
            // A two-TAI registration area: TAC 1 and TAC 3.
            orch.tai_list = Some(vec![
                0x01, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x01, 0x00, 0x00, 0x03,
            ]);
            if left {
                orch.allowed_nssai = Some(vec![0x01, 0x01, 0x01, 0x02]);
            }
            let plain = reject_62_with(&SST1_REJECTED_FOR_THE_AREA);
            let rej = if what == "unprotected" {
                // A new NAS signalling connection: no secure exchange on it yet.
                orch.secure_exchange = false;
                plain
            } else {
                protect_downlink(&orch, &plain, 2)
            };
            let outs = orch.handle_downlink(&rej);
            assert!(
                outs.contains(&MmOutput::RegistrationFailed(
                    MmCause::NoNetworkSlicesAvailable
                )),
                "{what}: the reject was processed: {outs:?}"
            );
            let substate = if left || expected.is_empty() {
                MmSubState::RegisteredAttemptingRegistrationUpdate
            } else {
                MmSubState::RegisteredLimitedService
            };
            assert_eq!(orch.state().mm_substate(), substate, "{what}");
            assert_eq!(
                orch.forbidden_tais_roaming(),
                expected.as_slice(),
                "{what}: {}",
                if serving == TAI_IN_LIST {
                    "the area's TAIs"
                } else {
                    "the current TAI"
                }
            );
            assert!(orch.stored_guti().is_some(), "{what}: the 5G-GUTI stays");
            assert!(
                orch.security_context().is_active(),
                "{what}: the context stays"
            );
        }
    }

    // ---- TS 24.501 §5.3.20.2: rejects without integrity protection, T3247 ----

    fn plain_service_reject(cause: MmCause) -> Vec<u8> {
        let mut pdu = Vec::new();
        ServiceReject::new(cause).encode(&mut pdu);
        pdu
    }

    fn plain_authentication_reject() -> Vec<u8> {
        let mut pdu = Vec::new();
        nextgsim_nas::messages::mm::AuthenticationReject::new().encode(&mut pdu);
        pdu
    }

    /// T3247 runs with a value from 30 to 60 minutes.
    fn t3247_started(orch: &MmOrchestrator) -> bool {
        orch.timers().t3247.is_running()
            && (30 * 60 - 5..=60 * 60).contains(&orch.timers().t3247.remaining())
    }

    /// A UE registering from TAI_NOT_IN_LIST, with an equivalent PLMN.
    fn registering_from_tai_not_in_list() -> MmOrchestrator {
        let mut orch = new_orch();
        orch.equivalent_plmns = vec![[0x99, 0xF9, 0x08]];
        orch.serving_tai = Some(TAI_NOT_IN_LIST);
        orch.registration_attempt_counter = 2;
        orch.start_registration(RegistrationType::InitialRegistration);
        assert!(orch.timers().t3510.is_running(), "precondition");
        orch
    }

    /// TS 24.501 §5.3.20.2 1) a) ii), §5.4.1.3.5 2) a): a REGISTRATION REJECT
    /// or SERVICE REJECT #3, #6 or #7, or an AUTHENTICATION REJECT, received
    /// without integrity protection, so possibly spoofed, does not invalidate
    /// the USIM. T3510 and T3517 stop, T3247 starts (30 to 60 minutes), the
    /// event counter goes up, and the UE does what it would for the cause
    /// except invalidating the USIM: 5U3, the 5G-GUTI, the TAI list and the
    /// context deleted, the equivalent PLMNs too (not for #7), the current
    /// TAI forbidden for roaming until T3247 expires, and
    /// 5GMM-DEREGISTERED.LIMITED-SERVICE. Before, every one invalidated the
    /// USIM until switch-off, which made a one-message denial of service.
    ///
    /// REVERT-VERIFIED: without the #3/#6/#7 arm this fails at "REGISTRATION
    /// REJECT #3: the USIM stays valid"; without the SERVICE REJECT hook, at
    /// "SERVICE REJECT #3: the USIM stays valid"; without the AUTHENTICATION
    /// REJECT path, at "AUTHENTICATION REJECT: the USIM stays valid"; deleting
    /// the equivalent PLMNs for #7, at "REGISTRATION REJECT #7: the equivalent
    /// PLMNs"; without the PDU sessions released, at "SERVICE REJECT #3: the
    /// PDU sessions".
    #[test]
    fn a_reject_without_integrity_protection_bars_the_ta_not_the_usim_5320() {
        let mut cases: Vec<(String, MmOrchestrator, Vec<u8>, bool)> = Vec::new();
        for cause in [
            MmCause::IllegalUe,
            MmCause::IllegalMe,
            MmCause::FiveGsServicesNotAllowed,
        ] {
            cases.push((
                format!("REGISTRATION REJECT #{}", cause as u8),
                registering_from_tai_not_in_list(),
                build_registration_reject_pdu(cause, None),
                cause != MmCause::FiveGsServicesNotAllowed,
            ));
        }
        let mut orch = registering_from_tai_not_in_list();
        orch.handle_downlink(&build_auth_request_pdu([0, 0, 0, 0, 0, 1], [0x80, 0x00]));
        assert!(orch.timers().t3516.is_running(), "precondition");
        cases.push((
            "AUTHENTICATION REJECT".to_string(),
            orch,
            plain_authentication_reject(),
            true,
        ));
        let mut orch = connected_without_user_plane_with_sr_in_flight();
        orch.equivalent_plmns = vec![[0x99, 0xF9, 0x08]];
        orch.serving_tai = Some(TAI_NOT_IN_LIST);
        cases.push((
            "SERVICE REJECT #3".to_string(),
            orch,
            plain_service_reject(MmCause::IllegalUe),
            true,
        ));

        for (what, mut orch, pdu, eplmns_go) in cases {
            let outs = orch.handle_downlink(&pdu);
            assert!(!orch.is_usim_invalid(), "{what}: the USIM stays valid");
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::DeregisteredLimitedService,
                "{what}"
            );
            assert_eq!(
                orch.state().update_status(),
                UpdateStatus::RoamingNotAllowed,
                "{what}"
            );
            assert!(orch.stored_guti().is_none(), "{what}: the 5G-GUTI");
            assert!(!orch.security_context().is_active(), "{what}: the context");
            assert_eq!(orch.forbidden_tais_roaming(), &[TAI_NOT_IN_LIST], "{what}");
            assert_eq!(
                orch.unprotected_reject_tais,
                vec![TAI_NOT_IN_LIST],
                "{what}"
            );
            assert!(t3247_started(&orch), "{what}: T3247");
            assert_eq!(orch.usim_invalid_events, 1, "{what}: the event counter");
            assert_eq!(
                orch.equivalent_plmns.is_empty(),
                eplmns_go,
                "{what}: the equivalent PLMNs"
            );
            assert!(
                !orch.timers().t3510.is_running() && !orch.timers().t3517.is_running(),
                "{what}: T3510 and T3517"
            );
            if what.starts_with("SERVICE") {
                assert!(
                    outs.contains(&MmOutput::ReleasePduSessionsLocally),
                    "{what}: the PDU sessions: {outs:?}"
                );
            } else {
                assert_eq!(orch.registration_attempt_counter(), 0, "{what}");
            }
        }
    }

    /// TS 24.501 §5.3.20.2 e): the event counter caps how many unprotected
    /// rejects are spared. Below the maximum one is, and the counter reaches
    /// it. At the maximum the cause's own handling applies (the USIM invalid,
    /// NO-SUPI), and T3247 still starts. Its expiry then leaves the USIM
    /// invalid. An integrity checked #3 (§5.5.1.2.5) or AUTHENTICATION REJECT
    /// (§5.4.1.3.5 1)) sets the counter to the maximum, so a running T3247
    /// cannot revalidate the USIM either.
    ///
    /// REVERT-VERIFIED: with `<=` for `<` this fails at "at the maximum:
    /// invalid"; without the counter check on expiry, at "at the maximum:
    /// still invalid after T3247"; without the protected #3 setting the
    /// counter, at "protected #3: the counter"; likewise for the
    /// AUTHENTICATION REJECT, at "protected AUTHENTICATION REJECT: the
    /// counter".
    #[test]
    fn the_event_counter_caps_what_unprotected_rejects_spare_5320() {
        let mut orch = registering_from_tai_not_in_list();
        orch.usim_invalid_events = USIM_INVALID_EVENTS_MAX - 1;
        orch.handle_downlink(&build_registration_reject_pdu(MmCause::IllegalUe, None));
        assert!(!orch.is_usim_invalid(), "below the maximum: spared");
        assert_eq!(orch.usim_invalid_events, USIM_INVALID_EVENTS_MAX);

        let mut orch = registering_from_tai_not_in_list();
        orch.usim_invalid_events = USIM_INVALID_EVENTS_MAX;
        orch.handle_downlink(&build_registration_reject_pdu(MmCause::IllegalUe, None));
        assert!(orch.is_usim_invalid(), "at the maximum: invalid");
        assert_eq!(orch.state().mm_substate(), MmSubState::DeregisteredNoSupi);
        assert!(t3247_started(&orch), "at the maximum: T3247 all the same");
        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3247, true, 1));
        assert!(
            orch.is_usim_invalid(),
            "at the maximum: still invalid after T3247"
        );
        assert!(!outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))));

        let mut orch = establish_security_context();
        orch.start_t3247();
        let rej = build_registration_reject_pdu(MmCause::IllegalUe, None);
        orch.handle_downlink(&protect_downlink(&orch, &rej, 1));
        assert_eq!(
            orch.usim_invalid_events, USIM_INVALID_EVENTS_MAX,
            "protected #3: the counter"
        );
        orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3247, true, 1));
        assert!(orch.is_usim_invalid(), "protected #3: still invalid");

        let mut orch = establish_security_context();
        orch.start_t3247();
        orch.timers.t3520.start(true);
        let rej = protect_downlink(&orch, &plain_authentication_reject(), 1);
        orch.handle_downlink(&rej);
        assert_eq!(
            orch.usim_invalid_events, USIM_INVALID_EVENTS_MAX,
            "protected AUTHENTICATION REJECT: the counter"
        );
        assert!(orch.is_usim_invalid());
    }

    /// TS 24.501 §5.3.20.2, "Upon expiry of timer T3247": the TAIs the
    /// unprotected rejects forbade are allowed again, N1 mode is re-enabled,
    /// and the UE registers again. A TAI an integrity protected reject
    /// forbade stays forbidden, even when an unprotected reject named it
    /// again, and the UE does not register there. While T3346 runs it does not
    /// register either.
    ///
    /// REVERT-VERIFIED: without the TAIs freed this fails at "the TA is
    /// free"; memorizing a TAI already forbidden, at "a protected reject's TAI
    /// stays"; without the registration, in `first_sent_pdu` ("no SendNasPdu
    /// in outputs"); without N1 mode
    /// re-enabled, at "N1 mode".
    #[test]
    fn t3247_expiry_frees_the_ta_and_registers_again_5320() {
        const PROTECTED_TAI: [u8; 6] = [0x99, 0xF9, 0x07, 0x00, 0x00, 0x04];
        let mut orch = registering_from_tai_not_in_list();
        orch.forbidden_tais_roaming.push(PROTECTED_TAI);
        orch.handle_downlink(&build_registration_reject_pdu(MmCause::IllegalUe, None));
        orch.n1_mode_disabled = true;
        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3247, true, 1));
        assert_eq!(
            orch.forbidden_tais_roaming(),
            &[PROTECTED_TAI],
            "the TA is free"
        );
        assert!(orch.unprotected_reject_tais.is_empty());
        assert!(
            outs.iter()
                .any(|o| matches!(o, MmOutput::ForbiddenTaisChanged { .. })),
            "RRC told: {outs:?}"
        );
        let pdu = first_sent_pdu(&outs);
        assert_eq!(
            pdu[2],
            u8::from(MmMessageType::RegistrationRequest),
            "registers again"
        );
        assert!(!orch.n1_mode_disabled, "N1 mode");

        // The serving TAI was already forbidden by a protected reject.
        let mut orch = registering_from_tai_not_in_list();
        orch.forbidden_tais_roaming.push(TAI_NOT_IN_LIST);
        orch.handle_downlink(&build_registration_reject_pdu(MmCause::IllegalUe, None));
        assert!(orch.unprotected_reject_tais.is_empty());
        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3247, true, 1));
        assert_eq!(
            orch.forbidden_tais_roaming(),
            &[TAI_NOT_IN_LIST],
            "a protected reject's TAI stays"
        );
        assert!(!outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))));

        // T3346 running: the TA is freed, the registration waits.
        let mut orch = registering_from_tai_not_in_list();
        orch.handle_downlink(&build_registration_reject_pdu(MmCause::IllegalUe, None));
        orch.timers.t3346.start(true);
        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3247, true, 1));
        assert!(orch.forbidden_tais_roaming().is_empty());
        assert!(!outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))));
    }

    /// TS 24.501 §5.3.20.2 3) a): #11 or #73 without integrity protection in
    /// the HPLMN bars the TA, not the PLMN. No PLMN is forbidden and no PLMN
    /// selection runs. Outside the HPLMN (4)) the cause's own handling
    /// applies: the PLMN forbidden, PLMN-SEARCH. T3247 starts either way.
    ///
    /// REVERT-VERIFIED: without the HPLMN arm this fails at "PlmnNotAllowed,
    /// HPLMN: no PLMN forbidden"; with every PLMN taken as home, at
    /// "PlmnNotAllowed, visited: the PLMN forbidden".
    #[test]
    fn a_plmn_reject_without_integrity_protection_in_the_hplmn_bars_the_ta_5320() {
        for cause in [
            MmCause::PlmnNotAllowed,
            MmCause::ServingNetworkNotAuthorized,
        ] {
            let mut orch = registering_from_tai_not_in_list();
            let outs = orch.handle_downlink(&build_registration_reject_pdu(cause, None));
            assert!(
                orch.forbidden_plmns().is_empty(),
                "{cause:?}, HPLMN: no PLMN forbidden"
            );
            assert!(!outs.contains(&MmOutput::PlmnSearchNeeded), "{cause:?}");
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::DeregisteredLimitedService,
                "{cause:?}, HPLMN"
            );
            assert_eq!(orch.forbidden_tais_roaming(), &[TAI_NOT_IN_LIST]);
            assert!(orch.equivalent_plmns.is_empty(), "{cause:?}");
            assert!(t3247_started(&orch), "{cause:?}, HPLMN: T3247");

            let mut orch = new_orch();
            orch.serving_tai = Some(VISITED_TAI);
            orch.start_registration(RegistrationType::InitialRegistration);
            let outs = orch.handle_downlink(&build_registration_reject_pdu(cause, None));
            assert!(
                !orch.forbidden_plmns().is_empty(),
                "{cause:?}, visited: the PLMN forbidden"
            );
            assert!(outs.contains(&MmOutput::PlmnSearchNeeded), "{cause:?}");
            assert!(t3247_started(&orch), "{cause:?}, visited: T3247");
        }
    }

    /// TS 24.501 §5.4.1.3.7 m): an AUTHENTICATION REJECT without integrity
    /// protection while neither T3516 nor T3520 runs answers nothing of this
    /// UE and is discarded: nothing changes. With T3520 running it is
    /// processed (§5.3.20.2 handling, as above). Other causes: #15 without
    /// integrity protection keeps its own handling and starts T3247, without
    /// memorizing the TAI; #22 is not a §5.3.20.2 cause and starts no T3247.
    ///
    /// REVERT-VERIFIED: without the discard this fails at "unsolicited:
    /// discarded"; with every cause starting T3247, at "#22: no T3247".
    #[test]
    fn an_unsolicited_plain_authentication_reject_is_discarded_5320() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        let outs = orch.handle_downlink(&plain_authentication_reject());
        assert!(outs.is_empty(), "unsolicited: discarded: {outs:?}");
        assert!(!orch.is_usim_invalid());
        assert_eq!(orch.state().mm_substate(), MmSubState::RegisteredInitiated);
        assert!(orch.timers().t3510.is_running() && !orch.timers().t3247.is_running());

        orch.timers.t3520.start(true);
        let outs = orch.handle_downlink(&plain_authentication_reject());
        assert!(outs.contains(&MmOutput::AuthenticationRejected), "{outs:?}");
        assert!(!orch.is_usim_invalid() && t3247_started(&orch));

        let mut orch = registering_from_tai_not_in_list();
        orch.handle_downlink(&build_registration_reject_pdu(
            MmCause::NoSuitableCellsInTa,
            None,
        ));
        assert_eq!(orch.forbidden_tais_roaming(), &[TAI_NOT_IN_LIST], "#15");
        assert!(
            orch.unprotected_reject_tais.is_empty(),
            "#15: not memorized"
        );
        assert!(t3247_started(&orch), "#15: T3247");

        let mut orch = registering_from_tai_not_in_list();
        orch.handle_downlink(&build_registration_reject_pdu(MmCause::Congestion, None));
        assert!(!orch.timers().t3247.is_running(), "#22: no T3247");
    }

    /// TS 24.501 §5.3.20.2: the event counter is kept in non-volatile memory,
    /// so a restart does not reset what spoofed rejects have used up. It is
    /// zeroed on USIM removal, which also stops T3247: its expiry must not make
    /// a USIM that is gone valid again.
    ///
    /// REVERT-VERIFIED: without the counter restored this fails at "restored";
    /// without the reset on removal, at "removal: the counter"; without T3247
    /// stopped, at "removal: T3247".
    #[test]
    fn the_event_counter_survives_a_restart_and_not_a_usim_removal_5320() {
        let (config, path) = state_file_config("t3247-counter");
        let mut orch = MmOrchestrator::from_config(test_identity(), &config);
        orch.serving_tai = Some(TAI_NOT_IN_LIST);
        orch.start_registration(RegistrationType::InitialRegistration);
        orch.handle_downlink(&build_registration_reject_pdu(MmCause::IllegalUe, None));
        assert_eq!(orch.usim_invalid_events, 1);
        let stored = UeStateSnapshot::load(&path).unwrap().unwrap();
        assert_eq!(stored.usim_invalid_events, 1, "stored");
        let restarted = MmOrchestrator::from_config(test_identity(), &config);
        assert_eq!(restarted.usim_invalid_events, 1, "restored");

        let outs = orch.start_deregistration_for(DeregistrationCause::UsimRemoval);
        assert!(!outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))));
        assert_eq!(orch.usim_invalid_events, 0, "removal: the counter");
        assert!(!orch.timers().t3247.is_running(), "removal: T3247");
        assert!(orch.unprotected_reject_tais.is_empty());
        let _ = std::fs::remove_file(&path);
    }

    /// #277, §5.2.3.2.3: in ATTEMPTING-REGISTRATION-UPDATE no data Service Request
    /// is started, but a paging response is.
    #[test]
    fn attempting_registration_update_bars_data_service_requests() {
        let mut orch = registered_with_update_in_flight(
            RegistrationType::MobilityRegistrationUpdating,
            TAI_NOT_IN_LIST,
        );
        orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3510, true, 1));
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredAttemptingRegistrationUpdate
        );
        assert!(orch
            .start_service_request(ServiceType::Data, uplink_data_status(&[1]))
            .is_empty());
        assert!(!orch
            .start_service_request(ServiceType::MobileTerminatedServices, None)
            .is_empty());
    }

    /// #333 review: in ATTEMPTING-REGISTRATION-UPDATE the high-priority exemption
    /// follows the UE's configuration, as the T3346 bar's does. The request's
    /// service type alone exempts nothing.
    #[test]
    fn the_attempting_update_gate_exempts_a_configured_high_priority_ue_only() {
        for configured in [false, true] {
            let mut orch = registered_with_update_in_flight(
                RegistrationType::MobilityRegistrationUpdating,
                TAI_NOT_IN_LIST,
            );
            orch.high_priority_access = configured;
            orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3510, true, 1));
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::RegisteredAttemptingRegistrationUpdate
            );
            let sent = !orch
                .start_service_request(ServiceType::Data, uplink_data_status(&[1]))
                .is_empty();
            assert_eq!(sent, configured, "configured={configured}");
        }
        let mut orch = registered_with_update_in_flight(
            RegistrationType::MobilityRegistrationUpdating,
            TAI_NOT_IN_LIST,
        );
        orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3510, true, 1));
        assert!(
            orch.start_service_request(ServiceType::HighPriorityAccess, None)
                .is_empty(),
            "the service type alone exempts nothing"
        );
    }

    /// #277: an accepted registration stops a retry timer an earlier failure left
    /// running, so it cannot re-run an update from 5GMM-REGISTERED.
    #[test]
    fn a_registration_accept_stops_t3511() {
        let mut orch = registered_with_update_in_flight(
            RegistrationType::PeriodicRegistrationUpdating,
            TAI_IN_LIST,
        );
        orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3510, true, 1));
        assert!(orch.timers().t3511.is_running());
        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3511, true, 1));
        assert!(!outs.is_empty());
        orch.timers.start(TIMER_T3511, true);
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 2);
        orch.handle_downlink(&acc);
        assert!(!orch.timers().t3511.is_running());
        assert!(!orch.timers().t3502.is_running());
    }

    /// The 5GS TAI list parser, all three partial-list types (TS 24.501 §9.11.3.9).
    #[test]
    fn tai_list_contains_reads_every_partial_list_type() {
        let plmn = [0x99, 0xF9, 0x07];
        let tai = |tac: u32| {
            let mut t = [0u8; 6];
            t[..3].copy_from_slice(&plmn);
            t[3..].copy_from_slice(&tac.to_be_bytes()[1..]);
            t
        };
        // Type 00, two TACs (count-1 = 1): 5 and 9.
        let t00 = [0x01, 0x99, 0xF9, 0x07, 0, 0, 5, 0, 0, 9];
        assert!(tai_list_contains(&t00, &tai(5)));
        assert!(tai_list_contains(&t00, &tai(9)));
        assert!(!tai_list_contains(&t00, &tai(7)));
        // Type 01, three consecutive TACs from 0x0000FF: FF, 100, 101.
        let t01 = [0x22, 0x99, 0xF9, 0x07, 0, 0, 0xFF];
        assert!(tai_list_contains(&t01, &tai(0xFF)));
        assert!(tai_list_contains(&t01, &tai(0x101)));
        assert!(!tai_list_contains(&t01, &tai(0x102)));
        assert!(!tai_list_contains(&t01, &tai(0xFE)));
        // Type 10, two TAIs with different PLMNs; then a type 00 partial list.
        let mut t10 = vec![0x41, 0x00, 0xF1, 0x10, 0, 0, 1];
        t10.extend_from_slice(&tai(3));
        t10.extend_from_slice(&[0x00, 0x99, 0xF9, 0x07, 0, 0, 8]);
        assert!(tai_list_contains(&t10, &tai(3)));
        assert!(tai_list_contains(&t10, &tai(8)));
        assert!(
            !tai_list_contains(&t10, &tai(1)),
            "TAC 1 is in another PLMN"
        );
        // Truncated and empty input: no panic, no match.
        assert!(!tai_list_contains(&t00[..6], &tai(9)));
        assert!(!tai_list_contains(&[], &tai(1)));
        assert!(
            !tai_list_contains(&[0x60, 1, 2, 3], &tai(1)),
            "type 11 is reserved"
        );
        // The last TAC of a 32-element type 01 list at the top of the TAC range.
        let top = [0x3F, 0x99, 0xF9, 0x07, 0xFF, 0xFF, 0xE0];
        assert!(tai_list_contains(&top, &tai(0xFF_FFFF)));
    }

    #[test]
    fn test_t3510_expiry_is_abnormal_case() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3510, true, 1));
        assert_eq!(outs, vec![MmOutput::ReleaseConnectionLocally]);
        assert!(orch.timers().t3511.is_running());
        assert_eq!(orch.registration_attempt_counter(), 1);
    }

    /// nextgsim #275, TS 24.501 §5.5.1.2.7 c): T3510 expiry releases the NAS
    /// signalling connection locally, so the T3511 retry is a new initial NAS
    /// message (integrity protected, not ciphered: SHT 0x01) rather than an
    /// uplink NAS transport on the connection the AMF never answered.
    #[test]
    fn t3510_expiry_releases_the_connection_and_the_retry_is_an_initial_nas_message() {
        let mut orch = establish_security_context();
        // The RRC connection carrying the request is up (main.rs sets this on
        // RRC connection setup).
        orch.state_mut().switch_cm_state(CmState::Connected);
        assert!(orch.timers().t3510.is_running());

        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3510, true, 1));
        assert!(
            outs.contains(&MmOutput::ReleaseConnectionLocally),
            "T3510 expiry must release the connection locally: {outs:?}"
        );
        assert!(orch.state().is_idle());
        assert!(orch.timers().t3511.is_running());

        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3511, true, 1));
        let pdu = first_sent_pdu(&outs);
        assert_eq!(
            pdu[1], 0x01,
            "the retry is an initial NAS message: integrity protected, not ciphered"
        );
        let (_outer, full) = open_registration_request(&orch, pdu);
        assert_eq!(
            full.registration_type.registration_type,
            RegistrationType::InitialRegistration
        );
    }

    /// The release is skipped for an emergency registration (§5.5.1.2.7 c).
    #[test]
    fn t3510_expiry_keeps_the_connection_for_an_emergency_registration() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::EmergencyRegistration);
        orch.state_mut().switch_cm_state(CmState::Connected);
        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3510, true, 1));
        assert!(!outs.contains(&MmOutput::ReleaseConnectionLocally));
        assert!(!orch.state().is_idle());
    }

    #[test]
    fn test_t3512_expiry_triggers_periodic_registration_with_guti() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        assert!(orch.timers().t3512.is_running());

        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3512, true, 1));
        let pdu = first_sent_pdu(&outs).to_vec();
        // A periodic registration is sent from 5GMM-IDLE with the active
        // context: an initial NAS message, so integrity protected but NOT
        // ciphered (TS 24.501 §4.4.6 b), §4.4.5; nextgsim #258). This assertion
        // used to pin header type 2, which hid the 5G-GUTI from the AMF.
        assert_eq!(pdu[1], 0x01);
        let (outer, full) = open_registration_request(&orch, &pdu);
        assert_eq!(
            outer.mobile_identity.identity_type,
            MobileIdentityType::Guti,
            "the 5G-GUTI is cleartext, so the AMF can find the context"
        );
        assert_eq!(
            full.registration_type.registration_type,
            RegistrationType::PeriodicRegistrationUpdating
        );
        assert!(orch.timers().t3510.is_running());
    }

    #[test]
    fn test_t3346_expiry_retries_registration() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        let pdu = build_registration_reject_pdu(MmCause::Congestion, Some(0x22));
        orch.handle_downlink(&pdu);
        assert!(orch.timers().t3346.is_running());

        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3346, true, 1));
        let pdu = first_sent_pdu(&outs);
        assert_eq!(pdu[2], u8::from(MmMessageType::RegistrationRequest));
    }

    // ========================================================================
    // Authentication tests
    // ========================================================================

    #[test]
    fn test_authentication_success_with_real_vectors() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        let pdu = build_auth_request_pdu([0, 0, 0, 0, 0, 1], [0x80, 0x00]);
        let outs = orch.handle_downlink(&pdu);
        let resp = first_sent_pdu(&outs);
        assert_eq!(resp[2], u8::from(MmMessageType::AuthenticationResponse));

        // Round-trip the Authentication Response and check RES* presence
        let decoded = AuthenticationResponse::decode(&mut &resp[3..]).unwrap();
        let res_star = decoded.auth_response_parameter.unwrap().value;
        assert_eq!(res_star.len(), 16);
        assert_eq!(&res_star[..], orch.res_star().unwrap());

        assert!(orch.timers().t3516.is_running());
        assert!(orch.security_context().keys().has_kamf());
        assert_eq!(
            orch.security_context().state(),
            SecurityContextState::Establishing
        );
    }

    #[test]
    fn test_authentication_mac_failure_sends_cause_20() {
        let mut orch = new_orch();
        // Corrupt the AUTN MAC
        let mut autn = build_autn([0, 0, 0, 0, 0, 1], [0x80, 0x00]);
        autn[15] ^= 0xFF;
        let req = AuthenticationRequest::for_5g_aka(
            NasKeySetIdentifier::new(nextgsim_nas::security::SecurityContextType::Native, 0),
            Abba::new(vec![0x00, 0x00]),
            TEST_RAND,
            autn,
        );
        let mut pdu = Vec::new();
        req.encode(&mut pdu);

        let outs = orch.handle_downlink(&pdu);
        let failure = first_sent_pdu(&outs);
        assert_eq!(failure[2], u8::from(MmMessageType::AuthenticationFailure));
        let decoded = AuthenticationFailure::decode(&mut &failure[3..]).unwrap();
        assert_eq!(decoded.mm_cause.value, MmCause::MacFailure);
        assert!(decoded.auth_failure_parameter.is_none());
        assert!(orch.timers().t3520.is_running());
    }

    #[test]
    fn test_authentication_wrong_amf_separation_bit_cause_26() {
        let mut orch = new_orch();
        // AMF separation bit (bit 7 of octet 0) cleared -> non-5G vector
        let pdu = build_auth_request_pdu([0, 0, 0, 0, 0, 1], [0x00, 0x00]);
        let outs = orch.handle_downlink(&pdu);
        let failure = first_sent_pdu(&outs);
        let decoded = AuthenticationFailure::decode(&mut &failure[3..]).unwrap();
        assert_eq!(
            decoded.mm_cause.value,
            MmCause::Non5gAuthenticationUnacceptable
        );
    }

    #[test]
    fn test_authentication_sqn_replay_sends_auts_cause_21() {
        let mut orch = new_orch();

        // First authentication succeeds with SQN = 5
        let pdu = build_auth_request_pdu([0, 0, 0, 0, 0, 5], [0x80, 0x00]);
        let outs = orch.handle_downlink(&pdu);
        assert_eq!(
            first_sent_pdu(&outs)[2],
            u8::from(MmMessageType::AuthenticationResponse)
        );

        // Replay with SQN = 3 (not greater than SQN_MS) -> synch failure
        let pdu = build_auth_request_pdu([0, 0, 0, 0, 0, 3], [0x80, 0x00]);
        let outs = orch.handle_downlink(&pdu);
        let failure = first_sent_pdu(&outs);
        let decoded = AuthenticationFailure::decode(&mut &failure[3..]).unwrap();
        assert_eq!(decoded.mm_cause.value, MmCause::SynchFailure);

        // Verify AUTS against the TS 35.207 f1*/f5* vectors:
        // AUTS = (SQN_MS xor AK*) || MAC-S
        let auts = decoded.auth_failure_parameter.unwrap().value;
        assert_eq!(auts.len(), 14);
        let sqn_ms = [0u8, 0, 0, 0, 0, 5];
        let m = Milenage::new(&TEST_K, &compute_opc(&TEST_K, &TEST_OP));
        let expected_mac_s = m.f1_star(&TEST_RAND, &sqn_ms, &[0x00, 0x00]);
        for i in 0..6 {
            assert_eq!(auts[i], sqn_ms[i] ^ TEST_AK_STAR[i], "AUTS SQN byte {i}");
        }
        assert_eq!(&auts[6..14], &expected_mac_s, "AUTS MAC-S");
    }

    #[test]
    fn test_authentication_sqn_too_far_ahead_is_synch_failure() {
        let mut orch = new_orch();
        // SQN jump beyond the delta window (2^28) -> out of range
        let huge_sqn = [0x10, 0x00, 0x00, 0x00, 0x00, 0x00];
        let pdu = build_auth_request_pdu(huge_sqn, [0x80, 0x00]);
        let outs = orch.handle_downlink(&pdu);
        let failure = first_sent_pdu(&outs);
        let decoded = AuthenticationFailure::decode(&mut &failure[3..]).unwrap();
        assert_eq!(decoded.mm_cause.value, MmCause::SynchFailure);
    }

    #[test]
    fn test_three_consecutive_mac_failures_trigger_plmn_search() {
        let mut orch = new_orch();
        let mut autn = build_autn([0, 0, 0, 0, 0, 1], [0x80, 0x00]);
        autn[15] ^= 0xFF;
        for i in 1..=MAX_AUTH_FAILURES {
            let req = AuthenticationRequest::for_5g_aka(
                NasKeySetIdentifier::new(nextgsim_nas::security::SecurityContextType::Native, 0),
                Abba::new(vec![0x00, 0x00]),
                TEST_RAND,
                autn.clone(),
            );
            let mut pdu = Vec::new();
            req.encode(&mut pdu);
            let outs = orch.handle_downlink(&pdu);
            if i == MAX_AUTH_FAILURES {
                assert!(outs.contains(&MmOutput::PlmnSearchNeeded));
            } else {
                assert!(!outs.contains(&MmOutput::PlmnSearchNeeded));
            }
        }
    }

    #[test]
    fn test_authentication_reject_invalidates_usim() {
        let mut orch = new_orch();
        // The §5.3.20.2 event counter at its maximum: a reject without
        // integrity protection is handled as a protected one.
        orch.usim_invalid_events = USIM_INVALID_EVENTS_MAX;
        orch.start_registration(RegistrationType::InitialRegistration);
        let pdu = build_auth_request_pdu([0, 0, 0, 0, 0, 1], [0x80, 0x00]);
        orch.handle_downlink(&pdu);

        let reject = nextgsim_nas::messages::mm::AuthenticationReject::new();
        let mut pdu = Vec::new();
        reject.encode(&mut pdu);
        let outs = orch.handle_downlink(&pdu);
        assert_eq!(outs, vec![MmOutput::AuthenticationRejected]);
        assert!(orch.is_usim_invalid());
        assert!(orch.res_star().is_none());
        assert!(!orch.timers().t3516.is_running());
        // #685: the USIM considered invalid: NO-SUPI (§5.1.3.2.1.3.6)
        assert_eq!(orch.state().mm_substate(), MmSubState::DeregisteredNoSupi);
    }

    #[test]
    fn test_t3516_expiry_deletes_res_star() {
        let mut orch = new_orch();
        let pdu = build_auth_request_pdu([0, 0, 0, 0, 0, 1], [0x80, 0x00]);
        orch.handle_downlink(&pdu);
        assert!(orch.res_star().is_some());

        orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3516, true, 1));
        assert!(orch.res_star().is_none());
    }

    // ========================================================================
    // Security mode control tests
    // ========================================================================

    #[test]
    fn test_smc_success_activates_and_replays_registration_request() {
        let orch = establish_security_context();
        assert!(orch.security_context().is_active());
        assert_eq!(
            orch.security_context().ciphering_algorithm(),
            CipheringAlgorithm::Nea2
        );
        assert_eq!(
            orch.security_context().integrity_algorithm(),
            IntegrityAlgorithm::Nia2
        );
    }

    #[test]
    fn test_smc_complete_round_trip_contains_container_and_imeisv() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        let auth = build_auth_request_pdu([0, 0, 0, 0, 0, 1], [0x80, 0x00]);
        orch.handle_downlink(&auth);

        // SMC with IMEISV request
        let mut smc = SecurityModeCommand::new(
            IeNasSecurityAlgorithms::new(2, 2),
            NasKeySetIdentifier::new(nextgsim_nas::security::SecurityContextType::Native, 0),
            replayed_caps(&orch),
        );
        smc.imeisv_request = Some(nextgsim_nas::ies::ie1::IeImeiSvRequest::new(
            nextgsim_nas::ies::ie1::ImeiSvRequest::Requested,
        ));
        let mut inner = Vec::new();
        smc.encode(&mut inner);
        let kamf = *orch.security_context().keys().kamf().unwrap();
        let knas_int = nextgsim_crypto::kdf::derive_knas_int(&kamf, 2);
        let mac = compute_nas_mac(
            IntegrityAlgorithm::Nia2,
            &knas_int,
            &NasCount::new(0, 0),
            NasDirection::Downlink,
            0,
            &inner,
        );
        let mut pdu = vec![0x7E, 0x03];
        pdu.extend_from_slice(&mac);
        pdu.push(0);
        pdu.extend_from_slice(&inner);

        let outs = orch.handle_downlink(&pdu);
        let complete_pdu = first_sent_pdu(&outs);
        assert_eq!(complete_pdu[1], 0x04);

        // Decipher the SMC Complete the way the core would (count 0, uplink)
        let mut payload = complete_pdu[7..].to_vec();
        let knas_enc = nextgsim_crypto::kdf::derive_knas_enc(&kamf, 2);
        nas_cipher(
            CipheringAlgorithm::Nea2,
            &knas_enc,
            &NasCount::new(0, 0),
            NAS_BEARER,
            NasDirection::Uplink,
            &mut payload,
        );
        assert_eq!(payload[2], u8::from(MmMessageType::SecurityModeComplete));
        let complete = SecurityModeComplete::decode(&mut &payload[3..]).unwrap();
        let container = complete.nas_message_container.expect("NAS msg container");
        assert_eq!(
            container[2],
            u8::from(MmMessageType::RegistrationRequest),
            "container must replay the Registration Request"
        );
        let imeisv = complete.imeisv.expect("IMEISV");
        assert_eq!(imeisv.identity_type, MobileIdentityType::ImeiSv);

        // Verify the MAC of the SMC Complete with the same keys
        let mut mac_in = [0u8; 4];
        mac_in.copy_from_slice(&complete_pdu[2..6]);
        verify_nas_mac(
            IntegrityAlgorithm::Nia2,
            &knas_int,
            &NasCount::new(0, 0),
            NasDirection::Uplink,
            0,
            &complete_pdu[7..],
            &mac_in,
        )
        .expect("SMC Complete MAC must verify");
    }

    /// A first SMC (no context in use) whose NAS-MAC fails is rejected, and
    /// neither activates the keys nor establishes the secure exchange (#648 n2:
    /// the exchange is set only after the MAC check, TS 24.501 §4.4.2.5 b)).
    ///
    /// REVERT-VERIFIED: with `secure_exchange = true` moved before the MAC
    /// check, this fails at "no secure exchange from a rejected SMC".
    #[test]
    fn test_smc_with_bad_mac_is_rejected_and_keys_not_activated() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        let auth = build_auth_request_pdu([0, 0, 0, 0, 0, 1], [0x80, 0x00]);
        orch.handle_downlink(&auth);

        let pdu = build_protected_smc(&orch, 2, 2, Some([0xDE, 0xAD, 0xBE, 0xEF]));
        let outs = orch.handle_downlink(&pdu);
        let reject = first_sent_pdu(&outs);
        assert_eq!(reject[2], u8::from(MmMessageType::SecurityModeReject));
        let decoded = SecurityModeReject::decode(&mut &reject[3..]).unwrap();
        assert_eq!(
            decoded.mm_cause.value,
            MmCause::SecurityModeRejectedUnspecified
        );
        assert!(
            !orch.security_context().is_active(),
            "keys must NOT be activated on MAC failure"
        );
        assert!(
            !orch.secure_exchange,
            "no secure exchange from a rejected SMC"
        );
    }

    /// The first SMC after authentication (no context in use): a bad MAC leaves
    /// no derived NAS keys and a valid retransmission is then accepted from a
    /// clean state.
    ///
    /// #648 n3, from the review of #619 (PR #636), adopted as written, with
    /// #648 n2's assertion added after the reject.
    ///
    /// REVERT-VERIFIED: with the staged context committed on a MAC failure too
    /// (the context in use changed before the check, as before #619), this
    /// fails at "no NAS keys left from the rejected SMC"; with
    /// `secure_exchange = true` moved before the MAC check, at "no secure
    /// exchange from the rejected SMC".
    #[test]
    fn first_smc_bad_mac_then_valid_smc_619() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        let auth = build_auth_request_pdu([0, 0, 0, 0, 0, 1], [0x80, 0x00]);
        orch.handle_downlink(&auth);
        let before = format!("{:?}", orch.security_context());
        let bad = build_protected_smc(&orch, 2, 2, Some([0xDE, 0xAD, 0xBE, 0xEF]));
        let outs = orch.handle_downlink(&bad);
        let reject = first_sent_pdu(&outs);
        assert_eq!(reject[1], 0, "no context in use: the REJECT goes plain");
        assert!(
            orch.security_context().keys().knas_int().is_none(),
            "no NAS keys left from the rejected SMC"
        );
        assert_eq!(
            format!("{:?}", orch.security_context()),
            before,
            "inactive context unchanged"
        );
        assert!(
            !orch.secure_exchange,
            "no secure exchange from the rejected SMC"
        );
        let good = build_protected_smc(&orch, 2, 2, None);
        let outs = orch.handle_downlink(&good);
        let complete = first_sent_pdu(&outs);
        assert_eq!(complete[1], 0x04);
        assert_eq!(complete[6], 0);
        assert!(orch.security_context().is_active());
    }

    #[test]
    fn test_smc_bidding_down_detected() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        let auth = build_auth_request_pdu([0, 0, 0, 0, 0, 1], [0x80, 0x00]);
        orch.handle_downlink(&auth);

        // Replayed capabilities differ from what the UE advertised
        let weak_caps = IeUeSecurityCapability::decode(&mut [2u8, 0x80, 0x00].as_slice()).unwrap();
        let smc = SecurityModeCommand::new(
            IeNasSecurityAlgorithms::new(0, 0),
            NasKeySetIdentifier::new(nextgsim_nas::security::SecurityContextType::Native, 0),
            weak_caps,
        );
        let mut inner = Vec::new();
        smc.encode(&mut inner);
        let mut pdu = vec![0x7E, 0x03, 0, 0, 0, 0, 0];
        pdu.extend_from_slice(&inner);

        let outs = orch.handle_downlink(&pdu);
        let reject = first_sent_pdu(&outs);
        let decoded = SecurityModeReject::decode(&mut &reject[3..]).unwrap();
        assert_eq!(
            decoded.mm_cause.value,
            MmCause::UeSecurityCapabilitiesMismatch
        );
        assert!(!orch.security_context().is_active());
    }

    #[test]
    fn test_smc_unsupported_algorithm_rejected() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        let auth = build_auth_request_pdu([0, 0, 0, 0, 0, 1], [0x80, 0x00]);
        orch.handle_downlink(&auth);

        // The test identity does not advertise NIA0 for integrity, and the
        // algorithm id 5 is undefined
        let smc = SecurityModeCommand::new(
            IeNasSecurityAlgorithms::new(5, 5),
            NasKeySetIdentifier::new(nextgsim_nas::security::SecurityContextType::Native, 0),
            replayed_caps(&orch),
        );
        let mut inner = Vec::new();
        smc.encode(&mut inner);
        let mut pdu = vec![0x7E, 0x03, 0, 0, 0, 0, 0];
        pdu.extend_from_slice(&inner);

        let outs = orch.handle_downlink(&pdu);
        let reject = first_sent_pdu(&outs);
        let decoded = SecurityModeReject::decode(&mut &reject[3..]).unwrap();
        assert_eq!(
            decoded.mm_cause.value,
            MmCause::UeSecurityCapabilitiesMismatch
        );
    }

    #[test]
    fn test_smc_without_authentication_rejected() {
        let mut orch = new_orch();
        // No authentication ran: no KAMF available
        let smc = SecurityModeCommand::new(
            IeNasSecurityAlgorithms::new(2, 2),
            NasKeySetIdentifier::new(nextgsim_nas::security::SecurityContextType::Native, 0),
            replayed_caps(&orch),
        );
        let mut inner = Vec::new();
        smc.encode(&mut inner);
        let mut pdu = vec![0x7E, 0x03, 0, 0, 0, 0, 0];
        pdu.extend_from_slice(&inner);

        let outs = orch.handle_downlink(&pdu);
        let reject = first_sent_pdu(&outs);
        let decoded = SecurityModeReject::decode(&mut &reject[3..]).unwrap();
        assert_eq!(
            decoded.mm_cause.value,
            MmCause::SecurityModeRejectedUnspecified
        );
    }

    #[test]
    fn test_plain_smc_is_discarded() {
        let mut orch = new_orch();
        let auth = build_auth_request_pdu([0, 0, 0, 0, 0, 1], [0x80, 0x00]);
        orch.handle_downlink(&auth);

        let smc = SecurityModeCommand::new(
            IeNasSecurityAlgorithms::new(2, 2),
            NasKeySetIdentifier::new(nextgsim_nas::security::SecurityContextType::Native, 0),
            replayed_caps(&orch),
        );
        let mut pdu = Vec::new();
        smc.encode(&mut pdu);
        // Plain SMC (SHT 0x00) must be discarded, not answered
        let outs = orch.handle_downlink(&pdu);
        assert!(outs.is_empty());
        assert!(!orch.security_context().is_active());
    }

    #[test]
    fn test_smc_with_abba_rederives_kamf() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        let auth = build_auth_request_pdu([0, 0, 0, 0, 0, 1], [0x80, 0x00]);
        orch.handle_downlink(&auth);
        let kamf_before = *orch.security_context().keys().kamf().unwrap();

        // SMC signalling a different ABBA: the MAC must be computed with
        // the re-derived KAMF for the UE to accept it
        let new_abba = vec![0x00, 0x01];
        let mut smc = SecurityModeCommand::new(
            IeNasSecurityAlgorithms::new(2, 2),
            NasKeySetIdentifier::new(nextgsim_nas::security::SecurityContextType::Native, 0),
            replayed_caps(&orch),
        );
        smc.abba = Some(new_abba.clone());
        let mut inner = Vec::new();
        smc.encode(&mut inner);

        let kseaf = *orch.security_context().keys().kseaf().unwrap();
        let kamf_new = derive_kamf(&kseaf, orch.identity.supi.as_bytes(), &new_abba);
        assert_ne!(kamf_before, kamf_new, "different ABBA must change KAMF");
        let knas_int = nextgsim_crypto::kdf::derive_knas_int(&kamf_new, 2);
        let mac = compute_nas_mac(
            IntegrityAlgorithm::Nia2,
            &knas_int,
            &NasCount::new(0, 0),
            NasDirection::Downlink,
            0,
            &inner,
        );
        let mut pdu = vec![0x7E, 0x03];
        pdu.extend_from_slice(&mac);
        pdu.push(0);
        pdu.extend_from_slice(&inner);

        let outs = orch.handle_downlink(&pdu);
        let complete = first_sent_pdu(&outs);
        assert_eq!(complete[1], 0x04);
        assert!(orch.security_context().is_active());
        assert_eq!(
            orch.security_context().keys().kamf().unwrap(),
            &kamf_new,
            "KAMF must be re-derived from the signalled ABBA"
        );
    }

    /// Everything a Security Mode Command could change, for comparing a UE
    /// before and after one (#619): the whole NAS security context (state,
    /// ngKSI, COUNTs, every key, the algorithms), the ABBA, the secure exchange.
    fn security_state_619(orch: &MmOrchestrator) -> String {
        state_of_619(orch.security_context(), orch)
    }

    fn state_of_619(sec: &NasSecurityContext, orch: &MmOrchestrator) -> String {
        format!(
            "{sec:?} abba={:02x?} secure_exchange={}",
            orch.abba, orch.secure_exchange
        )
    }

    /// [`security_state_619`] of `orch` once it has sent one more uplink
    /// message under its current context, and changed nothing else: what a
    /// rejected Security Mode Command must leave behind, the SECURITY MODE
    /// REJECT having used one uplink COUNT (#619).
    fn after_one_uplink_619(orch: &MmOrchestrator) -> String {
        let mut sec = orch.security_context().clone();
        sec.increment_uplink_count().expect("COUNT");
        state_of_619(&sec, orch)
    }

    /// The security header type of an uplink `pdu` and the message it carries,
    /// opened with `sec` (a copy of the context it should be protected with) at
    /// that context's uplink COUNT (#619).
    fn opened_with_619(sec: &NasSecurityContext, pdu: &[u8]) -> (u8, Vec<u8>) {
        let count = *sec.uplink_count();
        let mac = compute_nas_mac(
            sec.integrity_algorithm(),
            sec.keys().knas_int().expect("KNASint"),
            &count,
            NasDirection::Uplink,
            count.sqn,
            &pdu[7..],
        );
        assert_eq!(
            &pdu[2..6],
            &mac,
            "the MAC verifies under the context: {pdu:02x?}"
        );
        assert_eq!(pdu[6], count.sqn, "the SQN is the context's uplink COUNT");
        let mut payload = pdu[7..].to_vec();
        if pdu[1] == u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered) {
            nas_cipher(
                sec.ciphering_algorithm(),
                sec.keys().knas_enc().expect("KNASenc"),
                &count,
                NAS_BEARER,
                NasDirection::Uplink,
                &mut payload,
            );
        }
        (pdu[1], payload)
    }

    /// A Security Mode Command about the context in use, selecting NEA2/NIA2
    /// and signalling `abba`, with its NAS-MAC computed under the KAMF that
    /// ABBA gives at the network's next downlink COUNT, or `bad_mac` (#619).
    /// It names the ngKSI in use: it named ngKSI 1, which the UE does not
    /// hold, and is rejected for that since #664.
    fn smc_with_abba_619(orch: &MmOrchestrator, abba: &[u8], bad_mac: Option<[u8; 4]>) -> Vec<u8> {
        let mut smc = SecurityModeCommand::new(
            IeNasSecurityAlgorithms::new(2, 2),
            orch.security_context().nas_ksi(),
            replayed_caps(orch),
        );
        smc.abba = Some(abba.to_vec());
        let mut inner = Vec::new();
        smc.encode(&mut inner);
        let kseaf = *orch.security_context().keys().kseaf().expect("KSEAF");
        let kamf = derive_kamf(&kseaf, orch.identity.supi.as_bytes(), abba);
        let knas_int = nextgsim_crypto::kdf::derive_knas_int(&kamf, 2);
        let count = next_downlink_count_663(orch);
        let mac = bad_mac.unwrap_or_else(|| {
            compute_nas_mac(
                IntegrityAlgorithm::Nia2,
                &knas_int,
                &count,
                NasDirection::Downlink,
                count.sqn,
                &inner,
            )
        });
        let mut pdu = vec![0x7E, 0x03];
        pdu.extend_from_slice(&mac);
        pdu.push(count.sqn);
        pdu.extend_from_slice(&inner);
        pdu
    }

    /// **#619**, TS 24.501 §5.4.2.5, TS 33.501 §6.7.2: a Security Mode Command
    /// whose NAS-MAC fails leaves the context in use exactly as it was, but for
    /// the uplink COUNT its SECURITY MODE REJECT uses. Here
    /// it selects NEA0, against a registered UE ciphering with NEA2. The
    /// SECURITY MODE REJECT and the next uplink are both protected under the
    /// old context (NEA2, the COUNTs carried on), so the uplink stays
    /// ciphered. Before, the keys, algorithms and COUNTs were replaced before
    /// the MAC check: the rejected command switched the UE to NEA0 (a
    /// plaintext payload under security header type 2) and reset its COUNTs.
    ///
    /// REVERT-VERIFIED: with the command applied to the context in use before
    /// the MAC check, this fails at "unchanged".
    #[test]
    fn a_security_mode_command_with_a_bad_mac_leaves_the_context_in_use_unchanged_619() {
        let mut orch = registered_ue_in(CmState::Connected);
        let expected = after_one_uplink_619(&orch);
        let old = orch.security_context().clone();
        assert_eq!(
            old.ciphering_algorithm(),
            CipheringAlgorithm::Nea2,
            "precondition"
        );
        assert_ne!(
            old.uplink_count().to_u32(),
            0,
            "precondition: COUNTs not at 0"
        );

        let smc = build_protected_smc(&orch, 0, 2, Some([0xDE, 0xAD, 0xBE, 0xEF]));
        let outs = orch.handle_downlink(&smc);
        assert_eq!(security_state_619(&orch), expected, "unchanged");

        let reject = first_sent_pdu(&outs).to_vec();
        let (sht, plain) = opened_with_619(&old, &reject);
        assert_eq!(
            sht,
            u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered)
        );
        assert_eq!(plain[2], u8::from(MmMessageType::SecurityModeReject));
        assert_ne!(&reject[7..], &plain[..], "the reject is ciphered (NEA2)");

        let mut old = old;
        old.increment_uplink_count().expect("COUNT");
        let mut status = Vec::new();
        FiveGMmStatus::new(MmCause::MessageTypeNonExistent).encode(&mut status);
        let pdu = orch.protect_if_active(status.clone());
        let (sht, plain) = opened_with_619(&old, &pdu);
        assert_eq!(
            sht,
            u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered)
        );
        assert_eq!(plain, status);
        assert_ne!(
            &pdu[7..],
            &status[..],
            "the next uplink is still ciphered (NEA2)"
        );
    }

    /// **#619**: the same with a command that signals a new ABBA. The ABBA and
    /// the KAMF it would re-derive stay as they were, with the rest of the
    /// context. Before, both were overwritten before the MAC check.
    ///
    /// REVERT-VERIFIED: with the ABBA and KAMF applied to the context in use
    /// before the MAC check, this fails at "unchanged".
    #[test]
    fn a_security_mode_command_with_a_new_abba_and_a_bad_mac_leaves_the_context_unchanged_619() {
        let mut orch = registered_ue_in(CmState::Connected);
        let expected = after_one_uplink_619(&orch);
        let kamf = *orch.security_context().keys().kamf().expect("KAMF");

        let smc = smc_with_abba_619(&orch, &[0x00, 0x01], Some([0xDE, 0xAD, 0xBE, 0xEF]));
        let outs = orch.handle_downlink(&smc);
        let reject = first_sent_pdu(&outs);
        assert_eq!(
            reject[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered)
        );
        assert_eq!(security_state_619(&orch), expected, "unchanged");
        assert_eq!(orch.security_context().keys().kamf(), Some(&kamf));
        assert_eq!(orch.abba, vec![0x00, 0x00]);
    }

    /// **#619**, the positive control: a Security Mode Command whose NAS-MAC
    /// verifies still takes effect on a UE with an active context, and all of
    /// it does: the new ABBA (in the orchestrator and in the context's keys)
    /// and the KAMF it gives. The command is about the context in use, so the
    /// ngKSI stays and the COUNTs carry on (#663): the SECURITY MODE COMPLETE
    /// goes out at the context's next uplink COUNT. (It named ngKSI 1, which
    /// the UE does not hold, and the UE took that ngKSI and reset the COUNTs,
    /// #664.)
    ///
    /// REVERT-VERIFIED: committing the staged context without its ABBA fails
    /// at "the new ABBA". Not committing the staged context at all fails every
    /// test that needs an accepted command, this one in its fixture.
    #[test]
    fn a_security_mode_command_that_verifies_commits_the_whole_staged_context_619() {
        let mut orch = registered_ue_in(CmState::Connected);
        let ul = *orch.security_context().uplink_count();
        let new_abba = vec![0x00, 0x01];
        let kseaf = *orch.security_context().keys().kseaf().expect("KSEAF");
        let kamf_new = derive_kamf(&kseaf, orch.identity.supi.as_bytes(), &new_abba);

        let smc = smc_with_abba_619(&orch, &new_abba, None);
        let outs = orch.handle_downlink(&smc);
        let complete = first_sent_pdu(&outs);
        assert_eq!(
            complete[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext)
        );
        assert_eq!(
            complete[6], ul.sqn,
            "the SECURITY MODE COMPLETE is sent at the context's next uplink COUNT"
        );
        let sec = orch.security_context();
        assert_eq!(sec.keys().kamf(), Some(&kamf_new), "the new KAMF");
        assert_eq!(orch.abba, new_abba, "the new ABBA");
        assert_eq!(sec.keys().abba, new_abba, "the new ABBA, in the keys");
        assert_eq!(sec.ng_ksi(), 0, "the ngKSI in use");
        assert_eq!(
            sec.uplink_count().to_u32(),
            ul.to_u32() + 1,
            "COUNTs carried on, then the COMPLETE"
        );
        assert!(sec.is_active());
    }

    /// The downlink COUNT the network protects its next message to `orch`
    /// with: one past the last one `orch` accepted (#663).
    fn next_downlink_count_663(orch: &MmOrchestrator) -> NasCount {
        let mut count = *orch.security_context().downlink_count();
        count.increment().expect("COUNT");
        count
    }

    /// A SECURITY MODE COMMAND about `orch`'s context in use, the way the
    /// network sends one to change its algorithms (TS 24.501 §5.4.2.1 a),
    /// §5.4.2.2): naming the ngKSI in use, selecting NEA`enc` / NIA`int`, under
    /// security header type 3, with its NAS-MAC computed under the KAMF in use
    /// at the network's next downlink COUNT, which is not reset (#663).
    fn smc_about_context_in_use_663(orch: &MmOrchestrator, enc: u8, int: u8) -> Vec<u8> {
        let sec = orch.security_context();
        let smc = SecurityModeCommand::new(
            IeNasSecurityAlgorithms::new(enc, int),
            sec.nas_ksi(),
            replayed_caps(orch),
        );
        let mut inner = Vec::new();
        smc.encode(&mut inner);
        let knas_int = nextgsim_crypto::kdf::derive_knas_int(sec.keys().kamf().expect("KAMF"), int);
        let count = next_downlink_count_663(orch);
        let mac = compute_nas_mac(
            IntegrityAlgorithm::try_from(int).expect("NIA"),
            &knas_int,
            &count,
            NasDirection::Downlink,
            count.sqn,
            &inner,
        );
        let mut pdu = vec![0x7E, 0x03];
        pdu.extend_from_slice(&mac);
        pdu.push(count.sqn);
        pdu.extend_from_slice(&inner);
        pdu
    }

    /// A registered UE in 5GMM-CONNECTED accepts IDENTITY REQUESTs after the
    /// REGISTRATION ACCEPT, each protected at the network's next downlink
    /// COUNT, until that next downlink COUNT is `target`. It then receives, at
    /// downlink COUNT `target`, a SECURITY MODE COMMAND about its context in
    /// use that moves it from NEA2/NIA2 to NEA1/NIA1. Checks the command is
    /// accepted at the context's own COUNTs, and that a replay of it is not
    /// (#663).
    fn security_mode_command_about_the_context_in_use_663(target: u32) {
        let mut orch = registered_ue_in(CmState::Connected);
        let first = next_downlink_count_663(&orch).to_u32();
        assert!(
            first <= target,
            "precondition: the network's next downlink COUNT {first} is at most {target}"
        );
        let mut req = Vec::new();
        IdentityRequest::new(nextgsim_nas::ies::ie1::IdentityType::Suci).encode(&mut req);
        for _ in first..target {
            let sqn = next_downlink_count_663(&orch).sqn;
            let outs = orch.handle_downlink(&protect_downlink(&orch, &req, sqn));
            assert_eq!(
                outs,
                vec![MmOutput::NotHandled(req.clone())],
                "precondition"
            );
        }
        let dl = next_downlink_count_663(&orch);
        let ul = *orch.security_context().uplink_count();
        assert_eq!(dl.to_u32(), target, "precondition: the downlink COUNT");
        assert_ne!(ul.to_u32(), 0, "precondition: the uplink COUNT");
        // The network's copy of the context, with the NAS keys for the new
        // algorithms: the KAMF and both COUNTs carried on.
        let mut network = orch.security_context().clone();
        network
            .derive_nas_keys(CipheringAlgorithm::Nea1, IntegrityAlgorithm::Nia1)
            .expect("keys");

        let smc = smc_about_context_in_use_663(&orch, 1, 1);
        let outs = orch.handle_downlink(&smc);
        let complete = first_sent_pdu(&outs).to_vec();
        assert_eq!(
            complete[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext),
            "at downlink COUNT {target}: the command is accepted at the context's own \
             downlink COUNT: {complete:02x?}"
        );
        let (_, plain) = opened_637(&network, &complete);
        assert_eq!(
            plain[2],
            u8::from(MmMessageType::SecurityModeComplete),
            "at downlink COUNT {target}: the SECURITY MODE COMPLETE goes out at the \
             context's uplink COUNT {}, under the new algorithms",
            ul.to_u32()
        );
        let sec = orch.security_context();
        assert_eq!(
            sec.downlink_count().to_u32(),
            dl.to_u32(),
            "at downlink COUNT {target}: the downlink COUNT is the command's"
        );
        assert_eq!(
            sec.uplink_count().to_u32(),
            ul.to_u32() + 1,
            "at downlink COUNT {target}: the uplink COUNT carries on past the COMPLETE"
        );
        assert_eq!(sec.integrity_algorithm(), IntegrityAlgorithm::Nia1);
        assert_eq!(sec.ciphering_algorithm(), CipheringAlgorithm::Nea1);

        network.increment_uplink_count().expect("COUNT");
        let outs = orch.handle_downlink(&smc);
        let reject = first_sent_pdu(&outs).to_vec();
        let (_, plain) = opened_637(&network, &reject);
        assert_eq!(
            plain[2],
            u8::from(MmMessageType::SecurityModeReject),
            "at downlink COUNT {target}: the replayed command is not accepted"
        );
        assert_eq!(
            orch.security_context().downlink_count().to_u32(),
            dl.to_u32(),
            "at downlink COUNT {target}: the replay leaves the downlink COUNT"
        );
    }

    /// **#663**, TS 24.501 §5.4.2.2, §5.4.2.3: a SECURITY MODE COMMAND about the
    /// context in use leaves both COUNTs running. The SECURITY MODE COMPLETE
    /// goes out at the context's next uplink COUNT, where the AMF expects it,
    /// and the downlink COUNT is the command's. A replay of the command is
    /// rejected (§4.4.3.2, §5.4.2.5). Before, both COUNTs were reset: the
    /// COMPLETE went out at uplink COUNT 0.
    ///
    /// REVERT-VERIFIED: with both COUNTs reset and the command checked at
    /// (0, SQN), as before, this fails at "the SECURITY MODE COMPLETE goes out
    /// at the context's uplink COUNT" (the MAC check of the COMPLETE); without
    /// the replay check, at "the replayed command is not accepted".
    #[test]
    fn a_security_mode_command_about_the_context_in_use_keeps_its_counts_663() {
        security_mode_command_about_the_context_in_use_663(2);
    }

    /// **#663**: the same above downlink COUNT 255. The command is checked at
    /// the downlink COUNT the UE estimates from its own (overflow 1), where the
    /// network computed its NAS-MAC. Before, it was checked at overflow 0, so
    /// its NAS-MAC failed and the command was rejected.
    ///
    /// REVERT-VERIFIED: with the command checked at (0, SQN), as before, this
    /// fails at "the command is accepted at the context's own downlink COUNT".
    #[test]
    fn a_security_mode_command_about_the_context_in_use_above_downlink_count_255_663() {
        security_mode_command_about_the_context_in_use_663(302);
    }

    /// **#663**, TS 24.501 §4.4.3.1: the same at the last downlink COUNT before
    /// the SQN wraps (overflow 0, SQN 255).
    ///
    /// REVERT-VERIFIED: with both COUNTs reset and the command checked at
    /// (0, SQN), as before, this fails at "the SECURITY MODE COMPLETE goes out
    /// at the context's uplink COUNT".
    #[test]
    fn a_security_mode_command_about_the_context_in_use_at_downlink_count_255_663() {
        security_mode_command_about_the_context_in_use_663(255);
    }

    /// **#663**, TS 24.501 §4.4.3.1: the same exactly at the SQN wrap: the
    /// command carries SQN 0 after the UE accepted COUNT 255, so the UE must
    /// estimate overflow 1 (COUNT 256) to verify its NAS-MAC.
    ///
    /// REVERT-VERIFIED: with the command checked at (0, SQN), as before, or at
    /// the overflow of the last accepted downlink COUNT (no wrap), this fails at
    /// "the command is accepted at the context's own downlink COUNT".
    #[test]
    fn a_security_mode_command_about_the_context_in_use_at_downlink_count_256_663() {
        security_mode_command_about_the_context_in_use_663(256);
    }

    /// **#663**: the same one past the wrap (overflow 1, SQN 1).
    ///
    /// REVERT-VERIFIED: with the command checked at (0, SQN), as before, this
    /// fails at "the command is accepted at the context's own downlink COUNT".
    #[test]
    fn a_security_mode_command_about_the_context_in_use_at_downlink_count_257_663() {
        security_mode_command_about_the_context_in_use_663(257);
    }

    /// **#663**: the same at the second SQN wrap (overflow 2, SQN 0).
    ///
    /// REVERT-VERIFIED: with the command checked at (0, SQN), as before, or at
    /// the overflow of the last accepted downlink COUNT (no wrap), this fails at
    /// "the command is accepted at the context's own downlink COUNT".
    #[test]
    fn a_security_mode_command_about_the_context_in_use_at_downlink_count_512_663() {
        security_mode_command_about_the_context_in_use_663(512);
    }

    /// **#663**, TS 24.501 §5.4.2.2 a), §5.4.2.3, §4.4.3.2: an emergency
    /// registration whose active context has ngKSI 0 and downlink COUNT > 0
    /// accepts a null-algorithm SECURITY MODE COMMAND (ngKSI "000", 5G-IA0 /
    /// 5G-EA0) at COUNT 0 and restarts both COUNTs (SECURITY MODE COMPLETE goes
    /// out at uplink COUNT 0). Before, `about_context_in_use` matched ngKSI 0,
    /// estimated a higher downlink COUNT, and rejected the command as a replay
    /// (cause #24).
    #[test]
    fn an_emergency_null_smc_with_ngksi_0_in_use_restarts_counts_663() {
        let mut orch = registered_ue_in(CmState::Connected);
        let mut req = Vec::new();
        IdentityRequest::new(nextgsim_nas::ies::ie1::IdentityType::Suci).encode(&mut req);
        let sqn = next_downlink_count_663(&orch).sqn;
        orch.handle_downlink(&protect_downlink(&orch, &req, sqn));
        assert_eq!(orch.security_context().nas_ksi().ksi, 0, "precondition");
        assert!(
            orch.security_context().downlink_count().to_u32() > 0,
            "precondition: active context has DL COUNT > 0"
        );
        assert!(
            orch.security_context().uplink_count().to_u32() > 0,
            "precondition: active context has UL COUNT > 0"
        );

        orch.start_registration(RegistrationType::EmergencyRegistration);
        let smc = build_protected_smc(&orch, 0, 0, None); // ngKSI 0, NEA0 / NIA0, COUNT 0
        let outs = orch.handle_downlink(&smc);
        let resp = first_sent_pdu(&outs);
        assert_eq!(
            resp[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext),
            "emergency null SMC must be accepted (SHT 4): {resp:02x?}"
        );
        // Under NEA0, inner plain PDU starts at byte 7; SQN is byte 6.
        assert_eq!(resp[6], 0, "SECURITY MODE COMPLETE must go out at UL SQN 0");
        assert_eq!(
            resp[9],
            u8::from(MmMessageType::SecurityModeComplete),
            "expected SecurityModeComplete, got {resp:02x?}"
        );
        assert_eq!(
            orch.security_context().downlink_count().to_u32(),
            0,
            "DL COUNT restarted to the emergency null SMC's 0"
        );
        assert_eq!(
            orch.security_context().uplink_count().to_u32(),
            1,
            "UL COUNT restarted at 0 for COMPLETE, now 1"
        );
    }

    /// A SECURITY MODE COMMAND naming native ngKSI `ksi`, selecting NEA2/NIA2,
    /// under security header type 3, with its NAS-MAC computed under `kamf` at
    /// downlink COUNT `count` (#664).
    fn smc_naming_664(orch: &MmOrchestrator, ksi: u8, kamf: &[u8; 32], count: NasCount) -> Vec<u8> {
        let smc = SecurityModeCommand::new(
            IeNasSecurityAlgorithms::new(2, 2),
            NasKeySetIdentifier::new(SecurityContextType::Native, ksi),
            replayed_caps(orch),
        );
        let mut inner = Vec::new();
        smc.encode(&mut inner);
        let knas_int = nextgsim_crypto::kdf::derive_knas_int(kamf, 2);
        let mac = compute_nas_mac(
            IntegrityAlgorithm::Nia2,
            &knas_int,
            &count,
            NasDirection::Downlink,
            count.sqn,
            &inner,
        );
        let mut pdu = vec![0x7E, 0x03];
        pdu.extend_from_slice(&mac);
        pdu.push(count.sqn);
        pdu.extend_from_slice(&inner);
        pdu
    }

    /// Asserts that `pdu` is a SECURITY MODE REJECT #24 protected under `sec`,
    /// the context in use: integrity protected and ciphered (#664).
    fn assert_security_mode_reject_664(sec: &NasSecurityContext, pdu: &[u8], what: &str) {
        assert_eq!(
            pdu[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered),
            "{what}: rejected under the context in use: {pdu:02x?}"
        );
        let (_, plain) = opened_637(sec, pdu);
        assert_eq!(
            plain[2],
            u8::from(MmMessageType::SecurityModeReject),
            "{what}: a SECURITY MODE REJECT"
        );
        assert_eq!(
            plain[3],
            MmCause::SecurityModeRejectedUnspecified as u8,
            "{what}: cause 24"
        );
    }

    /// **#664**, TS 33.501 §6.7.2 ("the K_AMF indicated by the ngKSI"), TS
    /// 24.501 §5.4.2.5: a SECURITY MODE COMMAND naming an ngKSI the UE holds
    /// neither in use nor as a partial native context is rejected, even with
    /// a NAS-MAC under the KAMF in use, and the context in use stays as it
    /// was, its ngKSI and COUNTs included. A partial context waiting beside
    /// it stays too, and a later command naming it still takes it into use.
    /// Before, the command was staged from the context in use, which took the
    /// ngKSI it named and reset its COUNTs.
    ///
    /// REVERT-VERIFIED: without the ngKSI check, this fails at "ngKSI 3, with
    /// ngKSI 0 in use: rejected under the context in use".
    #[test]
    fn a_security_mode_command_naming_an_ngksi_the_ue_does_not_hold_is_rejected_664() {
        let mut orch = registered_ue_in(CmState::Connected);
        let mut old = orch.security_context().clone();
        let kamf = *old.keys().kamf().expect("KAMF");
        let next = next_downlink_count_663(&orch);
        let outs = orch.handle_downlink(&smc_naming_664(&orch, 3, &kamf, next));
        let what = "ngKSI 3, with ngKSI 0 in use";
        assert_security_mode_reject_664(&old, first_sent_pdu(&outs), what);
        old.increment_uplink_count().expect("COUNT");
        let sec = orch.security_context();
        assert_eq!(sec.ng_ksi(), 0, "{what}: the ngKSI in use");
        assert_eq!(sec.keys().kamf(), Some(&kamf), "{what}: the KAMF in use");
        assert_eq!(
            sec.downlink_count().to_u32(),
            old.downlink_count().to_u32(),
            "{what}: the downlink COUNT"
        );
        assert_eq!(
            sec.uplink_count().to_u32(),
            old.uplink_count().to_u32(),
            "{what}: the uplink COUNT, past the reject"
        );

        let (mut orch, mut old, _) = reauthenticated_637();
        old.increment_uplink_count().expect("COUNT");
        let new = network_context_637(&orch, REAUTH_SQN_637, &REAUTH_ABBA_637);
        let kamf = *old.keys().kamf().expect("KAMF");
        let outs = orch.handle_downlink(&smc_naming_664(&orch, 2, &kamf, NasCount::new(0, 0)));
        let what = "ngKSI 2, with ngKSI 0 in use and ngKSI 1 partial";
        assert_security_mode_reject_664(&old, first_sent_pdu(&outs), what);
        old.increment_uplink_count().expect("COUNT");
        assert_old_context_in_use_637(&orch, &old, what);
        assert_eq!(
            orch.partial_native.as_ref().map(NasSecurityContext::ng_ksi),
            Some(1),
            "{what}: the partial context stays"
        );
        let outs = orch.handle_downlink(&smc_637(&orch, 1, &new, None, None));
        let complete = first_sent_pdu(&outs).to_vec();
        assert_eq!(
            complete[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext),
            "the partial context is still there to take into use: {complete:02x?}"
        );
        assert_eq!(orch.security_context().ng_ksi(), 1);
    }

    /// **#664**, TS 24.501 §5.4.2.2, §5.4.2.3: the exception. During an
    /// emergency registration, a SECURITY MODE COMMAND with ngKSI "000" and
    /// 5G-IA0 / 5G-EA0 is accepted, though the UE holds no context under
    /// ngKSI 0 (the authentication named ngKSI 2): for it the UE takes a
    /// context of its own into use.
    ///
    /// REVERT-VERIFIED: without the exception, this fails at "accepted".
    #[test]
    fn an_emergency_security_mode_command_with_ngksi_000_and_null_algorithms_is_accepted_664() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::EmergencyRegistration);
        let mut auth = Vec::new();
        AuthenticationRequest::for_5g_aka(
            NasKeySetIdentifier::new(SecurityContextType::Native, 2),
            Abba::new(vec![0x00, 0x00]),
            TEST_RAND,
            build_autn([0, 0, 0, 0, 0, 1], [0x80, 0x00]),
        )
        .encode(&mut auth);
        let outs = orch.handle_downlink(&auth);
        assert_eq!(
            first_sent_pdu(&outs)[2],
            u8::from(MmMessageType::AuthenticationResponse),
            "precondition"
        );
        assert_eq!(orch.security_context().ng_ksi(), 2, "precondition");

        let smc = build_protected_smc(&orch, 0, 0, None); // ngKSI 0, NEA0 / NIA0
        let outs = orch.handle_downlink(&smc);
        let resp = first_sent_pdu(&outs);
        assert_eq!(
            resp[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext),
            "accepted: {resp:02x?}"
        );
        assert!(orch.security_context().is_active());
    }

    // ------------------------------------------------------------------------
    // #637: a re-authentication creates a partial native 5G NAS security
    // context beside the one in use (TS 24.501 §4.4.2.1.1, §5.4.1.3, §5.4.2;
    // TS 33.501 §6.1.3, §6.7.2)
    // ------------------------------------------------------------------------

    /// The SQN of the re-authentication in the #637 tests: one past the SQN 1
    /// of the run [`registered_ue_in`] registered with.
    const REAUTH_SQN_637: [u8; 6] = [0, 0, 0, 0, 0, 2];
    /// The ABBA of the re-authentication in the #637 tests, unlike the 0000 of
    /// the context in use, so that whose ABBA the UE holds is visible.
    const REAUTH_ABBA_637: [u8; 2] = [0x00, 0x01];

    /// The network's copy of the 5G NAS security context that a 5G AKA run
    /// with the test credentials at `sqn` creates for `abba` (TS 33.501 Annex
    /// A.2, A.6, A.7, A.8), with NEA2/NIA2 keys and COUNTs at zero. Computed
    /// here from the Milenage outputs, the way the AUSF and AMF do, not read
    /// from the UE (#637).
    fn network_context_637(orch: &MmOrchestrator, sqn: [u8; 6], abba: &[u8]) -> NasSecurityContext {
        let m = Milenage::new(&TEST_K, &compute_opc(&TEST_K, &TEST_OP));
        let (ck, ik, ak) = (m.f3(&TEST_RAND), m.f4(&TEST_RAND), m.f5(&TEST_RAND));
        let mut sqn_xor_ak = [0u8; 6];
        for i in 0..6 {
            sqn_xor_ak[i] = sqn[i] ^ ak[i];
        }
        let sn_name = orch.identity.sn_name.as_bytes();
        let kausf = derive_kausf(&ck, &ik, sn_name, &sqn_xor_ak);
        let kseaf = derive_kseaf(&kausf, sn_name);
        context_with_keys_637(orch, &kausf, &kseaf, abba)
    }

    /// A context holding `kausf`, `kseaf` and the KAMF they give for `abba`,
    /// with NEA2/NIA2 NAS keys and COUNTs at zero (#637).
    fn context_with_keys_637(
        orch: &MmOrchestrator,
        kausf: &[u8; 32],
        kseaf: &[u8; 32],
        abba: &[u8],
    ) -> NasSecurityContext {
        let kamf = derive_kamf(kseaf, orch.identity.supi.as_bytes(), abba);
        let mut sec = NasSecurityContext::new_3gpp();
        sec.keys_mut().set_kausf(kausf);
        sec.keys_mut().set_kseaf(kseaf);
        sec.keys_mut().set_kamf(&kamf);
        sec.derive_nas_keys(CipheringAlgorithm::Nea2, IntegrityAlgorithm::Nia2)
            .expect("NAS keys");
        sec
    }

    /// A 5G AKA AUTHENTICATION REQUEST naming native ngKSI `ksi`, with `abba`
    /// and the AUTN for `sqn` and `amf`, its MAC corrupted with `bad_mac`
    /// (#637).
    fn auth_request_637(
        ksi: u8,
        abba: &[u8],
        sqn: [u8; 6],
        amf: [u8; 2],
        bad_mac: bool,
    ) -> Vec<u8> {
        let mut autn = build_autn(sqn, amf);
        if bad_mac {
            autn[15] ^= 0xFF;
        }
        let mut pdu = Vec::new();
        AuthenticationRequest::for_5g_aka(
            NasKeySetIdentifier::new(SecurityContextType::Native, ksi),
            Abba::new(abba.to_vec()),
            TEST_RAND,
            autn,
        )
        .encode(&mut pdu);
        pdu
    }

    /// `plain` protected the way the network protects a downlink under `sec`,
    /// its copy of a context, at sequence number `sqn`: ciphered, then the MAC
    /// over SQN || ciphered payload (security header type 2) (#637).
    fn protected_with_637(sec: &NasSecurityContext, plain: &[u8], sqn: u8) -> Vec<u8> {
        let count = sec.estimate_downlink_count(sqn);
        let mut payload = plain.to_vec();
        nas_cipher(
            sec.ciphering_algorithm(),
            sec.keys().knas_enc().expect("KNASenc"),
            &count,
            NAS_BEARER,
            NasDirection::Downlink,
            &mut payload,
        );
        let mac = compute_nas_mac(
            sec.integrity_algorithm(),
            sec.keys().knas_int().expect("KNASint"),
            &count,
            NasDirection::Downlink,
            sqn,
            &payload,
        );
        let mut out = vec![
            0x7E,
            u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered),
        ];
        out.extend_from_slice(&mac);
        out.push(sqn);
        out.extend_from_slice(&payload);
        out
    }

    /// The security header type of an uplink `pdu` and the message it carries,
    /// opened under `sec` at that context's uplink COUNT: the MAC checked, the
    /// payload deciphered when the header says it is ciphered, with the
    /// context in use (type 2) or with a new one (type 4) (#637).
    fn opened_637(sec: &NasSecurityContext, pdu: &[u8]) -> (u8, Vec<u8>) {
        let count = *sec.uplink_count();
        let mac = compute_nas_mac(
            sec.integrity_algorithm(),
            sec.keys().knas_int().expect("KNASint"),
            &count,
            NasDirection::Uplink,
            count.sqn,
            &pdu[7..],
        );
        assert_eq!(
            &pdu[2..6],
            &mac,
            "the MAC verifies under the context: {pdu:02x?}"
        );
        assert_eq!(pdu[6], count.sqn, "the SQN is the context's uplink COUNT");
        let mut payload = pdu[7..].to_vec();
        if pdu[1] == u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered)
            || pdu[1]
                == u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext)
        {
            nas_cipher(
                sec.ciphering_algorithm(),
                sec.keys().knas_enc().expect("KNASenc"),
                &count,
                NAS_BEARER,
                NasDirection::Uplink,
                &mut payload,
            );
        }
        (pdu[1], payload)
    }

    /// A SECURITY MODE COMMAND naming native ngKSI `ksi`, selecting NEA2/NIA2
    /// and, when given, signalling `abba`, under security header type 3 with
    /// its NAS-MAC computed under `sec`'s KNASint at downlink COUNT 0, as the
    /// network sends one taking a new context into use (§5.4.2.2 a)), or
    /// `bad_mac` (#637).
    fn smc_637(
        orch: &MmOrchestrator,
        ksi: u8,
        sec: &NasSecurityContext,
        abba: Option<&[u8]>,
        bad_mac: Option<[u8; 4]>,
    ) -> Vec<u8> {
        smc_at_637(orch, ksi, sec, 0, abba, bad_mac)
    }

    /// [`smc_637`] at downlink sequence number `sqn` (COUNT (0, `sqn`)): the
    /// network does not reset its downlink COUNT for a command about the
    /// context already in use (§5.4.2.2), so it sends one at its next COUNT
    /// (#637).
    fn smc_at_637(
        orch: &MmOrchestrator,
        ksi: u8,
        sec: &NasSecurityContext,
        sqn: u8,
        abba: Option<&[u8]>,
        bad_mac: Option<[u8; 4]>,
    ) -> Vec<u8> {
        let mut smc = SecurityModeCommand::new(
            IeNasSecurityAlgorithms::new(2, 2),
            NasKeySetIdentifier::new(SecurityContextType::Native, ksi),
            replayed_caps(orch),
        );
        smc.abba = abba.map(<[u8]>::to_vec);
        let mut inner = Vec::new();
        smc.encode(&mut inner);
        let knas_int = nextgsim_crypto::kdf::derive_knas_int(sec.keys().kamf().expect("KAMF"), 2);
        let mac = bad_mac.unwrap_or_else(|| {
            compute_nas_mac(
                IntegrityAlgorithm::Nia2,
                &knas_int,
                &NasCount::new(0, sqn),
                NasDirection::Downlink,
                sqn,
                &inner,
            )
        });
        let mut pdu = vec![0x7E, 0x03];
        pdu.extend_from_slice(&mac);
        pdu.push(sqn);
        pdu.extend_from_slice(&inner);
        pdu
    }

    /// Send `orch` an IDENTITY REQUEST protected under `sec` at downlink
    /// sequence number `sqn`, answer it the way `main.rs` does (an IDENTITY
    /// RESPONSE through [`MmOrchestrator::protect_if_active`]), and open the
    /// answer under `sec`, whose uplink COUNT is then moved on: `sec` protects
    /// both directions (#637).
    fn identity_exchange_637(orch: &mut MmOrchestrator, sec: &mut NasSecurityContext, sqn: u8) {
        let mut req = Vec::new();
        IdentityRequest::new(nextgsim_nas::ies::ie1::IdentityType::Suci).encode(&mut req);
        let outs = orch.handle_downlink(&protected_with_637(sec, &req, sqn));
        assert_eq!(
            outs,
            vec![MmOutput::NotHandled(req)],
            "the downlink verifies and deciphers under the context, and goes to the \
             identity handler in main.rs"
        );
        let mut answer = Vec::new();
        nextgsim_nas::messages::mm::IdentityResponse::new(Ie5gsMobileIdentity::new(
            MobileIdentityType::Suci,
            vec![
                0x01, 0x99, 0xF9, 0x07, 0xF0, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10,
            ],
        ))
        .encode(&mut answer);
        let resp = orch.protect_if_active(answer);
        let (sht, plain) = opened_637(sec, &resp);
        assert_eq!(
            sht,
            u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered),
            "the IDENTITY RESPONSE is protected"
        );
        assert_eq!(plain[2], u8::from(MmMessageType::IdentityResponse));
        assert_ne!(&resp[7..], &plain[..], "and ciphered (NEA2)");
        sec.increment_uplink_count().expect("COUNT");
    }

    /// A registered UE in 5GMM-CONNECTED, whose context in use (ngKSI 0, ABBA
    /// 0000, NEA2/NIA2) comes from the run at SQN 1, re-authenticated by an
    /// AUTHENTICATION REQUEST protected under that context at downlink SQN 2,
    /// naming ngKSI 1 and [`REAUTH_ABBA_637`] at [`REAUTH_SQN_637`]. Returns
    /// the UE, the network's copy of the context in use as the request left
    /// it, and the UE's answer (#637).
    fn reauthenticated_637() -> (MmOrchestrator, NasSecurityContext, Vec<u8>) {
        let mut orch = registered_ue_in(CmState::Connected);
        let old = orch.security_context().clone();
        let req = auth_request_637(1, &REAUTH_ABBA_637, REAUTH_SQN_637, [0x80, 0x00], false);
        let outs = orch.handle_downlink(&protected_with_637(&old, &req, 2));
        let resp = first_sent_pdu(&outs).to_vec();
        (orch, old, resp)
    }

    /// Asserts that `orch` still has `old` in use, the context of the run at
    /// SQN 1 with ABBA 0000: its ngKSI, KAMF, KAUSF, KSEAF, ABBA (#637).
    fn assert_old_context_in_use_637(orch: &MmOrchestrator, old: &NasSecurityContext, what: &str) {
        let sec = orch.security_context();
        assert!(sec.is_active(), "{what}: a context in use");
        assert_eq!(sec.ng_ksi(), 0, "{what}: the ngKSI in use");
        assert_eq!(
            sec.keys().kamf(),
            old.keys().kamf(),
            "{what}: the KAMF in use"
        );
        assert_eq!(
            sec.keys().kausf(),
            old.keys().kausf(),
            "{what}: the valid KAUSF (§5.4.1.3.1 NOTE 1)"
        );
        assert_eq!(
            sec.keys().kseaf(),
            old.keys().kseaf(),
            "{what}: the valid KSEAF"
        );
        assert_eq!(orch.abba, vec![0x00, 0x00], "{what}: the ABBA in use");
        assert!(orch.secure_exchange, "{what}: the secure exchange");
    }

    /// **#637**, TS 24.501 §4.4.2.1.1 a), §5.4.1.3.1 NOTE 1, §5.4.1.3.3; TS
    /// 33.501 §6.1.3.2 NOTE 6: a re-authentication on a secured connection
    /// creates a partial native context BESIDE the one in use, and the context
    /// in use goes on protecting everything. The AUTHENTICATION RESPONSE, then
    /// a downlink and the uplink answering it, all go under the old keys, and
    /// the ngKSI, KAMF, KAUSF, KSEAF and ABBA in use stay. Before, the new
    /// keys were written into the context in use and it was set back to
    /// "establishing": the response went out plain (security header type 0),
    /// and the UE was left with no context in use.
    ///
    /// REVERT-VERIFIED: with the new keys written into the context in use,
    /// this fails at "the AUTHENTICATION RESPONSE is protected with the context
    /// in use"; with the request's ABBA stored before the checks, at "after the
    /// re-authentication: the ABBA in use".
    #[test]
    fn a_reauthentication_keeps_the_context_in_use_637() {
        let (mut orch, mut old, resp) = reauthenticated_637();
        assert_eq!(
            resp[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered),
            "the AUTHENTICATION RESPONSE is protected with the context in use: {resp:02x?}"
        );
        let (_, plain) = opened_637(&old, &resp);
        assert_eq!(plain[2], u8::from(MmMessageType::AuthenticationResponse));
        assert_ne!(&resp[7..], &plain[..], "and ciphered under it (NEA2)");
        old.increment_uplink_count().expect("COUNT");

        assert_old_context_in_use_637(&orch, &old, "after the re-authentication");
        identity_exchange_637(&mut orch, &mut old, 3);
        assert_old_context_in_use_637(&orch, &old, "after the next downlink and uplink");
    }

    /// **#637**, TS 24.501 §5.4.2.2, §5.4.2.3, §4.4.2.1.1 b), §5.4.2.1 a), b);
    /// TS 33.501 §6.7.2: the SECURITY MODE COMMAND naming the new ngKSI
    /// verifies under the partial context's KAMF and takes that context into
    /// use. The SECURITY MODE COMPLETE goes out under the new keys at uplink
    /// COUNT 0 (security header type 4), and the new ngKSI, KAMF, KAUSF, KSEAF
    /// and ABBA are the ones in use. The previously current context is gone: a
    /// downlink protected with it is discarded.
    ///
    /// REVERT-VERIFIED: with every command staged from the context in use,
    /// this fails at "the SECURITY MODE COMPLETE"; with the partial context
    /// kept once taken into use, at "no partial context left".
    #[test]
    fn the_security_mode_command_naming_the_new_ngksi_takes_the_new_context_into_use_637() {
        let (mut orch, mut old, _) = reauthenticated_637();
        old.increment_uplink_count().expect("COUNT");
        let mut new = network_context_637(&orch, REAUTH_SQN_637, &REAUTH_ABBA_637);

        let outs = orch.handle_downlink(&smc_637(&orch, 1, &new, None, None));
        let complete = first_sent_pdu(&outs).to_vec();
        assert_eq!(
            complete[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext),
            "the SECURITY MODE COMPLETE: {complete:02x?}"
        );
        assert_eq!(complete[6], 0, "at uplink COUNT 0 (§5.4.2.3)");
        let (_, plain) = opened_637(&new, &complete);
        assert_eq!(plain[2], u8::from(MmMessageType::SecurityModeComplete));
        new.increment_uplink_count().expect("COUNT");

        let sec = orch.security_context();
        assert!(sec.is_active());
        assert_eq!(sec.ng_ksi(), 1, "the new ngKSI");
        assert_eq!(sec.keys().kamf(), new.keys().kamf(), "the new KAMF");
        assert_eq!(
            sec.keys().kausf(),
            new.keys().kausf(),
            "the new KAUSF is the valid one (§5.4.2.1 b))"
        );
        assert_eq!(sec.keys().kseaf(), new.keys().kseaf(), "and the new KSEAF");
        assert_eq!(orch.abba, REAUTH_ABBA_637.to_vec(), "the new ABBA");
        assert!(orch.partial_native.is_none(), "no partial context left");

        identity_exchange_637(&mut orch, &mut new, 1);

        let mut req = Vec::new();
        IdentityRequest::new(nextgsim_nas::ies::ie1::IdentityType::Suci).encode(&mut req);
        let outs = orch.handle_downlink(&protected_with_637(&old, &req, 3));
        assert!(
            outs.is_empty(),
            "a downlink under the previously current context is discarded: {outs:?}"
        );
    }

    /// **#637**, TS 24.501 §5.4.2.1, §5.4.2.2; TS 33.501 §6.7.2 ("the K_AMF
    /// indicated by the ngKSI"): after a re-authentication, a SECURITY MODE
    /// COMMAND naming the ngKSI in use is checked under THAT context's KAMF.
    /// With a MAC under the new KAMF it is rejected; with a MAC under the KAMF
    /// in use it is accepted (a command for the context in use, e.g. to change
    /// its algorithms), and the ngKSI, KAMF, KAUSF, KSEAF and ABBA in use
    /// stay. The partial context waits beside it: a later command naming its
    /// ngKSI still takes it into use. The commands about the context in use
    /// come at the network's next downlink COUNTs (3, 4), not reset (§5.4.2.2).
    ///
    /// REVERT-VERIFIED: with the new keys written into the context in use, and
    /// with every command staged from the partial context while there is one,
    /// this fails at "a command naming the ngKSI in use does not verify under
    /// the new KAMF"; with every command staged from the context in use, at
    /// "the partial context is still there to take into use".
    #[test]
    fn a_security_mode_command_naming_the_ngksi_in_use_leaves_that_context_in_use_637() {
        let (mut orch, mut old, _) = reauthenticated_637();
        old.increment_uplink_count().expect("COUNT");
        let new = network_context_637(&orch, REAUTH_SQN_637, &REAUTH_ABBA_637);

        let outs = orch.handle_downlink(&smc_at_637(&orch, 0, &new, 3, None, None));
        let pdu = first_sent_pdu(&outs).to_vec();
        assert_eq!(
            pdu[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered),
            "a command naming the ngKSI in use does not verify under the new KAMF: {pdu:02x?}"
        );
        let (_, plain) = opened_637(&old, &pdu);
        assert_eq!(plain[2], u8::from(MmMessageType::SecurityModeReject));
        old.increment_uplink_count().expect("COUNT");
        assert_old_context_in_use_637(&orch, &old, "after the rejected command");

        let outs = orch.handle_downlink(&smc_at_637(&orch, 0, &old, 4, None, None));
        let complete = first_sent_pdu(&outs).to_vec();
        assert_eq!(
            complete[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext),
            "the command naming the ngKSI in use, under its KAMF, is accepted: {complete:02x?}"
        );
        assert_old_context_in_use_637(&orch, &old, "after the accepted command");

        let outs = orch.handle_downlink(&smc_637(&orch, 1, &new, None, None));
        let complete = first_sent_pdu(&outs).to_vec();
        assert_eq!(
            complete[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext),
            "the partial context is still there to take into use: {complete:02x?}"
        );
        assert_eq!(orch.security_context().keys().kamf(), new.keys().kamf());
        assert_eq!(orch.security_context().ng_ksi(), 1);
    }

    /// **#637**, TS 24.501 §5.4.1.3.3 (the new context is created when the
    /// challenge is accepted), §5.4.1.3.6: an AUTHENTICATION REQUEST the UE
    /// does not accept (a MAC failure #20, a non-5G AUTN #26, a synch failure
    /// #21) creates no context. The AUTHENTICATION FAILURE goes under the
    /// context in use, and the context, its ABBA included, stays as it was.
    /// Before, the request's ABBA replaced the ABBA in use before any check,
    /// so a later SECURITY MODE COMMAND signalling an ABBA was compared with
    /// the ABBA of an authentication that never happened.
    ///
    /// REVERT-VERIFIED: with the ABBA stored before the checks, this fails at
    /// "MAC failure: the ABBA in use" (the first of the three).
    #[test]
    fn a_failed_reauthentication_leaves_the_context_in_use_as_it_was_637() {
        for (what, sqn, amf, bad_mac, cause) in [
            (
                "MAC failure",
                REAUTH_SQN_637,
                [0x80, 0x00],
                true,
                MmCause::MacFailure,
            ),
            (
                "non-5G AUTN",
                REAUTH_SQN_637,
                [0x00, 0x00],
                false,
                MmCause::Non5gAuthenticationUnacceptable,
            ),
            (
                "synch failure",
                [0, 0, 0, 0, 0, 1],
                [0x80, 0x00],
                false,
                MmCause::SynchFailure,
            ),
        ] {
            let mut orch = registered_ue_in(CmState::Connected);
            let mut old = orch.security_context().clone();
            let req = auth_request_637(1, &REAUTH_ABBA_637, sqn, amf, bad_mac);
            let outs = orch.handle_downlink(&protected_with_637(&old, &req, 2));
            let failure = first_sent_pdu(&outs).to_vec();
            assert_eq!(
                failure[1],
                u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered),
                "{what}: the AUTHENTICATION FAILURE is protected with the context in use"
            );
            let (_, plain) = opened_637(&old, &failure);
            let decoded = AuthenticationFailure::decode(&mut &plain[3..]).unwrap();
            assert_eq!(decoded.mm_cause.value, cause, "{what}");
            old.increment_uplink_count().expect("COUNT");

            assert_old_context_in_use_637(&orch, &old, what);
            identity_exchange_637(&mut orch, &mut old, 3);
        }
    }

    /// **#637** with **#619**, TS 24.501 §5.4.2.5; TS 33.501 §6.7.2: a
    /// SECURITY MODE COMMAND naming the new ngKSI whose NAS-MAC fails is
    /// rejected, the SECURITY MODE REJECT protected with the context in use
    /// before the command, the old one, and nothing changes: the old context
    /// keeps protecting both directions. #619 stages a command's changes on a
    /// copy; that copy now starts from the partial context the command names,
    /// which a rejected command leaves where it was. The retransmission,
    /// signalling a new ABBA, takes it into use with the KAMF re-derived from
    /// the partial context's KSEAF. Before, the re-authentication had left no
    /// context in use, and the REJECT went out plain.
    ///
    /// REVERT-VERIFIED: with the new keys written into the context in use, and
    /// with #619's staged context committed on a MAC failure, this fails at
    /// "the SECURITY MODE REJECT is protected with the context in use"; with
    /// every command staged from the context in use, at "the retransmission".
    #[test]
    fn a_bad_mac_security_mode_command_after_a_reauthentication_is_rejected_under_the_context_in_use_637(
    ) {
        let (mut orch, mut old, _) = reauthenticated_637();
        old.increment_uplink_count().expect("COUNT");
        let new = network_context_637(&orch, REAUTH_SQN_637, &REAUTH_ABBA_637);

        let bad = Some([0xDE, 0xAD, 0xBE, 0xEF]);
        let outs = orch.handle_downlink(&smc_637(&orch, 1, &new, None, bad));
        let reject = first_sent_pdu(&outs).to_vec();
        assert_eq!(
            reject[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered),
            "the SECURITY MODE REJECT is protected with the context in use: {reject:02x?}"
        );
        let (_, plain) = opened_637(&old, &reject);
        assert_eq!(plain[2], u8::from(MmMessageType::SecurityModeReject));
        assert_ne!(&reject[7..], &plain[..], "and ciphered under it (NEA2)");
        old.increment_uplink_count().expect("COUNT");
        assert_old_context_in_use_637(&orch, &old, "after the rejected command");
        identity_exchange_637(&mut orch, &mut old, 3);

        let abba = [0x00, 0x02];
        let new = context_with_keys_637(
            &orch,
            new.keys().kausf().expect("KAUSF"),
            new.keys().kseaf().expect("KSEAF"),
            &abba,
        );
        let outs = orch.handle_downlink(&smc_637(&orch, 1, &new, Some(&abba), None));
        let complete = first_sent_pdu(&outs).to_vec();
        assert_eq!(
            complete[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext),
            "the retransmission takes the partial context into use: {complete:02x?}"
        );
        let (_, plain) = opened_637(&new, &complete);
        assert_eq!(plain[2], u8::from(MmMessageType::SecurityModeComplete));
        let sec = orch.security_context();
        assert_eq!(
            sec.keys().kamf(),
            new.keys().kamf(),
            "the KAMF for the new ABBA"
        );
        assert_eq!(sec.keys().kausf(), new.keys().kausf());
        assert_eq!(orch.abba, abba.to_vec());
        assert_eq!(sec.ng_ksi(), 1);
    }

    /// **#637**, TS 24.501 §5.4.1.3.5, §5.6.1.5 #10: the partial native
    /// context goes when the UE deletes its ngKSI and context on an
    /// AUTHENTICATION REJECT, and with a SERVICE REJECT #10, which deletes "any
    /// mapped 5G NAS security context or partial native 5G NAS security
    /// context" and keeps the full native one. A SECURITY MODE COMMAND naming
    /// its ngKSI afterwards is not taken into use.
    ///
    /// REVERT-VERIFIED: without the partial context deleted with the
    /// registration context, this fails at "after an AUTHENTICATION REJECT";
    /// without it deleted on #10, at "after a SERVICE REJECT #10". With the
    /// new keys written into the context in use, the protected AUTHENTICATION
    /// REJECT is discarded (no context in use to check it with) and this fails
    /// at the `AuthenticationRejected` output.
    #[test]
    fn the_partial_context_goes_with_an_authentication_reject_and_a_service_reject_10_637() {
        let (mut orch, mut old, _) = reauthenticated_637();
        old.increment_uplink_count().expect("COUNT");
        let new = network_context_637(&orch, REAUTH_SQN_637, &REAUTH_ABBA_637);
        let mut rej = Vec::new();
        nextgsim_nas::messages::mm::AuthenticationReject::new().encode(&mut rej);
        let outs = orch.handle_downlink(&protected_with_637(&old, &rej, 3));
        assert!(outs.contains(&MmOutput::AuthenticationRejected), "{outs:?}");
        let outs = orch.handle_downlink(&smc_637(&orch, 1, &new, None, None));
        let pdu = first_sent_pdu(&outs);
        assert_ne!(
            pdu[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext),
            "after an AUTHENTICATION REJECT the command is not accepted: {pdu:02x?}"
        );
        assert!(!orch.security_context().is_active());

        let mut orch = connected_without_user_plane_with_sr_in_flight();
        let old = orch.security_context().clone();
        let req = auth_request_637(1, &REAUTH_ABBA_637, REAUTH_SQN_637, [0x80, 0x00], false);
        orch.handle_downlink(&protected_with_637(&old, &req, 2));
        reject_service_request(&mut orch, MmCause::ImplicitlyDeregistered, None, 3);
        assert!(
            orch.security_context().is_active(),
            "precondition: the full native context stays"
        );
        let outs = orch.handle_downlink(&smc_637(&orch, 1, &new, None, None));
        let pdu = first_sent_pdu(&outs);
        assert_ne!(
            pdu[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext),
            "after a SERVICE REJECT #10 the command is not accepted: {pdu:02x?}"
        );
        assert_eq!(
            orch.security_context().keys().kamf(),
            old.keys().kamf(),
            "the full native context stays in use"
        );
    }

    /// **#637**, TS 24.501 §5.4.1.2.2 (EAP-AKA' based primary authentication),
    /// NOTE 2 there: an EAP-AKA' re-authentication also creates the new
    /// context beside the one in use. The AUTHENTICATION RESPONSE carrying the
    /// EAP-Response/AKA'-Challenge goes under the context in use, which stays;
    /// the SECURITY MODE COMMAND naming the new ngKSI takes the EAP-AKA'
    /// context into use (KAUSF from the EMSK, RFC 9048 / TS 33.501 Annex F).
    ///
    /// REVERT-VERIFIED: with the new keys written into the context in use,
    /// this fails at "the AUTHENTICATION RESPONSE is protected with the context
    /// in use"; with every command staged from the context in use, at "the
    /// SECURITY MODE COMPLETE".
    #[test]
    fn an_eap_aka_prime_reauthentication_keeps_the_context_in_use_637() {
        use nextgsim_crypto::eap_aka_prime::run_eap_aka_prime;

        let mut orch = registered_ue_in(CmState::Connected);
        let mut old = orch.security_context().clone();
        let net_name = orch.identity.sn_name.clone();
        let mut req = Vec::new();
        AuthenticationRequest::for_eap_aka(
            NasKeySetIdentifier::new(SecurityContextType::Native, 1),
            Abba::new(REAUTH_ABBA_637.to_vec()),
            build_eap_aka_challenge(REAUTH_SQN_637, [0x80, 0x00], net_name.as_bytes()),
        )
        .encode(&mut req);
        let outs = orch.handle_downlink(&protected_with_637(&old, &req, 2));
        let resp = first_sent_pdu(&outs).to_vec();
        assert_eq!(
            resp[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered),
            "the AUTHENTICATION RESPONSE is protected with the context in use: {resp:02x?}"
        );
        let (_, plain) = opened_637(&old, &resp);
        let decoded = AuthenticationResponse::decode(&mut &plain[3..]).unwrap();
        assert!(
            decoded.eap_message.is_some(),
            "the EAP-Response/AKA'-Challenge"
        );
        old.increment_uplink_count().expect("COUNT");
        assert_old_context_in_use_637(&orch, &old, "after the EAP-AKA' re-authentication");
        identity_exchange_637(&mut orch, &mut old, 3);

        let m = Milenage::new(&TEST_K, &compute_opc(&TEST_K, &TEST_OP));
        let (ck, ik, ak) = (m.f3(&TEST_RAND), m.f4(&TEST_RAND), m.f5(&TEST_RAND));
        let mut sqn_xor_ak = [0u8; 6];
        for i in 0..6 {
            sqn_xor_ak[i] = REAUTH_SQN_637[i] ^ ak[i];
        }
        let (_, kausf) = run_eap_aka_prime(
            &ck,
            &ik,
            net_name.as_bytes(),
            &sqn_xor_ak,
            orch.identity.supi.as_bytes(),
        );
        let kseaf = derive_kseaf(&kausf, net_name.as_bytes());
        let new = context_with_keys_637(&orch, &kausf, &kseaf, &REAUTH_ABBA_637);
        let outs = orch.handle_downlink(&smc_637(&orch, 1, &new, None, None));
        let complete = first_sent_pdu(&outs).to_vec();
        assert_eq!(
            complete[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext),
            "the SECURITY MODE COMPLETE: {complete:02x?}"
        );
        assert_eq!(orch.security_context().keys().kamf(), new.keys().kamf());
        assert_eq!(orch.security_context().keys().kausf(), Some(&kausf));
    }

    /// An AUTHENTICATION RESULT naming native ngKSI `ksi`, with an EAP
    /// message of `code` (EAP-success or EAP-failure, RFC 3748 §4.2) and, when
    /// given, `abba` (#665).
    fn authentication_result_665(
        ksi: u8,
        code: nextgsim_nas::EapCode,
        abba: Option<&[u8]>,
    ) -> Vec<u8> {
        let eap = nextgsim_nas::encode_eap_to_vec(&nextgsim_nas::Eap::Simple { code, id: 42 });
        let mut msg = nextgsim_nas::messages::mm::AuthenticationResult::with_eap_data(
            NasKeySetIdentifier::new(SecurityContextType::Native, ksi),
            eap,
        );
        msg.abba = abba.map(|a| Abba::new(a.to_vec()));
        let mut pdu = Vec::new();
        msg.encode(&mut pdu);
        pdu
    }

    /// The KAUSF and KSEAF an EAP-AKA' challenge built with
    /// [`build_eap_aka_challenge`] at `sqn` gives `orch` (RFC 9048, TS 33.501
    /// Annex F) (#665).
    fn eap_aka_prime_keys_665(orch: &MmOrchestrator, sqn: [u8; 6]) -> ([u8; 32], [u8; 32]) {
        use nextgsim_crypto::eap_aka_prime::run_eap_aka_prime;
        let net_name = orch.identity.sn_name.clone();
        let m = Milenage::new(&TEST_K, &compute_opc(&TEST_K, &TEST_OP));
        let (ck, ik, ak) = (m.f3(&TEST_RAND), m.f4(&TEST_RAND), m.f5(&TEST_RAND));
        let mut sqn_xor_ak = [0u8; 6];
        for i in 0..6 {
            sqn_xor_ak[i] = sqn[i] ^ ak[i];
        }
        let (_, kausf) = run_eap_aka_prime(
            &ck,
            &ik,
            net_name.as_bytes(),
            &sqn_xor_ak,
            orch.identity.supi.as_bytes(),
        );
        let kseaf = derive_kseaf(&kausf, net_name.as_bytes());
        (kausf, kseaf)
    }

    /// An AUTHENTICATION REQUEST for EAP-AKA' naming native ngKSI `ksi` with
    /// `abba`, its EAP-Request/AKA'-Challenge at `sqn` (#665).
    fn eap_auth_request_665(orch: &MmOrchestrator, ksi: u8, abba: &[u8], sqn: [u8; 6]) -> Vec<u8> {
        let mut req = Vec::new();
        AuthenticationRequest::for_eap_aka(
            NasKeySetIdentifier::new(SecurityContextType::Native, ksi),
            Abba::new(abba.to_vec()),
            build_eap_aka_challenge(sqn, [0x80, 0x00], orch.identity.sn_name.as_bytes()),
        )
        .encode(&mut req);
        req
    }

    /// A registered UE in 5GMM-CONNECTED (ngKSI 0 in use) re-authenticated
    /// with EAP-AKA' (ngKSI 1, [`REAUTH_ABBA_637`]), the request protected
    /// under the context in use at downlink SQN 2. Returns the UE, the
    /// network's copy of the context in use past the AUTHENTICATION RESPONSE,
    /// the network's copy of the new context, and the new KAUSF and KSEAF
    /// (#665).
    fn eap_reauthenticated_665() -> (
        MmOrchestrator,
        NasSecurityContext,
        NasSecurityContext,
        [u8; 32],
        [u8; 32],
    ) {
        let mut orch = registered_ue_in(CmState::Connected);
        let mut old = orch.security_context().clone();
        let req = eap_auth_request_665(&orch, 1, &REAUTH_ABBA_637, REAUTH_SQN_637);
        let outs = orch.handle_downlink(&protected_with_637(&old, &req, 2));
        let (_, plain) = opened_637(&old, first_sent_pdu(&outs));
        assert_eq!(
            plain[2],
            u8::from(MmMessageType::AuthenticationResponse),
            "precondition"
        );
        old.increment_uplink_count().expect("COUNT");
        let (kausf, kseaf) = eap_aka_prime_keys_665(&orch, REAUTH_SQN_637);
        let new = context_with_keys_637(&orch, &kausf, &kseaf, &REAUTH_ABBA_637);
        (orch, old, new, kausf, kseaf)
    }

    /// **#665**, TS 24.501 §5.4.1.2.5, §5.4.1.2.2.8: an AUTHENTICATION RESULT
    /// with EAP-success, after an EAP-AKA' re-authentication on a secured
    /// connection, completes the authentication. It is handled here, not
    /// handed on. The new KAUSF and KSEAF become the valid ones (c)), while
    /// the KAMF and ngKSI in use stay, and the partial context waits for the
    /// SECURITY MODE COMMAND that takes it into use. One naming an ngKSI that
    /// names no partial context is ignored. Before, the message was handed on
    /// to `main.rs`, which did not handle it.
    ///
    /// REVERT-VERIFIED: without the handler, this fails at "ngKSI 5: handled
    /// here"; without making the new KAUSF and KSEAF the valid ones, at "the
    /// new KAUSF is the valid one".
    #[test]
    fn an_eap_success_in_an_authentication_result_completes_the_authentication_665() {
        use nextgsim_nas::EapCode;
        let (mut orch, old, new, kausf, kseaf) = eap_reauthenticated_665();

        let res = authentication_result_665(5, EapCode::Success, None);
        let outs = orch.handle_downlink(&protected_with_637(&old, &res, 3));
        assert!(outs.is_empty(), "ngKSI 5: handled here: {outs:?}");
        assert_eq!(
            orch.security_context().keys().kausf(),
            old.keys().kausf(),
            "ngKSI 5 names no partial context: ignored"
        );

        let res = authentication_result_665(1, EapCode::Success, None);
        let outs = orch.handle_downlink(&protected_with_637(&old, &res, 4));
        assert!(outs.is_empty(), "handled here: {outs:?}");
        let sec = orch.security_context();
        assert_eq!(
            sec.keys().kausf(),
            Some(&kausf),
            "the new KAUSF is the valid one"
        );
        assert_eq!(
            sec.keys().kseaf(),
            Some(&kseaf),
            "the new KSEAF is the valid one"
        );
        assert_eq!(sec.keys().kamf(), old.keys().kamf(), "the KAMF in use");
        assert_eq!(sec.ng_ksi(), 0, "the ngKSI in use");
        assert!(sec.is_active());
        assert_eq!(
            orch.partial_native.as_ref().map(NasSecurityContext::ng_ksi),
            Some(1),
            "the partial context waits for the SECURITY MODE COMMAND"
        );

        let outs = orch.handle_downlink(&smc_637(&orch, 1, &new, None, None));
        let complete = first_sent_pdu(&outs).to_vec();
        assert_eq!(
            complete[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext),
            "the SECURITY MODE COMMAND takes the new context into use: {complete:02x?}"
        );
        assert_eq!(orch.security_context().keys().kamf(), new.keys().kamf());
    }

    /// **#665**, TS 24.501 §5.4.1.2.5.2 ("the UE handles ... the ABBA if
    /// received"), TS 33.501 Annex A.7: after a first EAP-AKA' authentication
    /// (no context in use, ABBA 0000), an AUTHENTICATION RESULT with
    /// EAP-success and ABBA 0001 re-derives the new KAMF with it. The SECURITY
    /// MODE COMMAND protected under that KAMF is then accepted.
    ///
    /// REVERT-VERIFIED: without the handler, this fails at "handled here";
    /// with the ABBA ignored, at "the ABBA in use".
    #[test]
    fn an_eap_success_with_another_abba_rederives_the_new_kamf_665() {
        use nextgsim_nas::EapCode;
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        let req = eap_auth_request_665(&orch, 0, &[0x00, 0x00], [0, 0, 0, 0, 0, 1]);
        let outs = orch.handle_downlink(&req);
        assert_eq!(
            first_sent_pdu(&outs)[2],
            u8::from(MmMessageType::AuthenticationResponse),
            "precondition"
        );

        let abba = [0x00, 0x01];
        let res = authentication_result_665(0, EapCode::Success, Some(&abba));
        let outs = orch.handle_downlink(&res);
        assert!(outs.is_empty(), "handled here: {outs:?}");
        assert_eq!(orch.abba, abba.to_vec(), "the ABBA in use");

        let (kausf, kseaf) = eap_aka_prime_keys_665(&orch, [0, 0, 0, 0, 0, 1]);
        let new = context_with_keys_637(&orch, &kausf, &kseaf, &abba);
        let outs = orch.handle_downlink(&smc_637(&orch, 0, &new, None, None));
        let complete = first_sent_pdu(&outs).to_vec();
        assert_eq!(
            complete[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext),
            "the SECURITY MODE COMMAND under the KAMF of ABBA 0001 is accepted: {complete:02x?}"
        );
        assert_eq!(orch.security_context().keys().kamf(), new.keys().kamf());
    }

    /// **#665**, TS 24.501 §5.4.1.2.2.11: an AUTHENTICATION RESULT with
    /// EAP-failure deletes the partial native context, with the new KAUSF and
    /// KSEAF. After a re-authentication on a secured connection, the context
    /// in use stays as it was, and a SECURITY MODE COMMAND naming the deleted
    /// context's ngKSI is rejected (#664). After a first authentication, no
    /// context is left, and the command is rejected too.
    ///
    /// REVERT-VERIFIED: without the handler, this fails at "re-authentication:
    /// handled here"; with an EAP-failure that deletes nothing, at
    /// "re-authentication: the partial context is deleted".
    #[test]
    fn an_eap_failure_in_an_authentication_result_deletes_the_partial_context_665() {
        use nextgsim_nas::EapCode;
        let (mut orch, mut old, new, _, _) = eap_reauthenticated_665();
        let res = authentication_result_665(1, EapCode::Failure, None);
        let outs = orch.handle_downlink(&protected_with_637(&old, &res, 3));
        assert!(outs.is_empty(), "re-authentication: handled here: {outs:?}");
        assert!(
            orch.partial_native.is_none(),
            "re-authentication: the partial context is deleted"
        );
        assert_old_context_in_use_637(&orch, &old, "re-authentication, after the EAP-failure");
        let outs = orch.handle_downlink(&smc_637(&orch, 1, &new, None, None));
        assert_security_mode_reject_664(
            &old,
            first_sent_pdu(&outs),
            "re-authentication: the deleted context's ngKSI",
        );
        old.increment_uplink_count().expect("COUNT");
        assert_old_context_in_use_637(&orch, &old, "re-authentication, after the command");

        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        let req = eap_auth_request_665(&orch, 0, &[0x00, 0x00], [0, 0, 0, 0, 0, 1]);
        orch.handle_downlink(&req);
        let (kausf, kseaf) = eap_aka_prime_keys_665(&orch, [0, 0, 0, 0, 0, 1]);
        let new = context_with_keys_637(&orch, &kausf, &kseaf, &[0x00, 0x00]);
        assert_eq!(
            orch.security_context().keys().kamf(),
            new.keys().kamf(),
            "precondition: the new context, in `sec`"
        );
        let outs = orch.handle_downlink(&authentication_result_665(0, EapCode::Failure, None));
        assert!(
            outs.is_empty(),
            "first authentication: handled here: {outs:?}"
        );
        assert!(
            !orch.security_context().keys().has_kamf(),
            "first authentication: the new context is deleted"
        );
        let outs = orch.handle_downlink(&smc_637(&orch, 0, &new, None, None));
        let reject = first_sent_pdu(&outs);
        assert_eq!(
            reject[2],
            u8::from(MmMessageType::SecurityModeReject),
            "first authentication: the command is rejected: {reject:02x?}"
        );
        assert!(!orch.security_context().is_active());
    }

    /// **#637 review M1**, TS 24.501 §4.4.2.1.1 g): when the UE moves from
    /// 5GMM-REGISTERED to 5GMM-DEREGISTERED, "the UE and the AMF shall delete
    /// any mapped 5G NAS security context or partial native 5G NAS security
    /// context". After a re-authentication, the UE's own de-registration
    /// deletes the partial context, whether the DEREGISTRATION ACCEPT
    /// completes it or a release aborts it (§5.5.2.2.6 a)). The context in use
    /// stays for the next registration. There, a SECURITY MODE COMMAND naming
    /// the deleted context's ngKSI, under its keys, does not verify, and the
    /// SECURITY MODE REJECT goes under the context in use. Before the review,
    /// the command was taken into use with the stale keys.
    ///
    /// REVERT-VERIFIED: without the deletion in `end_deregistration`, this
    /// fails at "a completed de-registration deletes the partial context".
    #[test]
    fn a_deregistration_deletes_the_partial_context_637() {
        let (mut orch, old, _) = reauthenticated_637();
        assert!(
            orch.partial_native.is_some(),
            "precondition: a partial context"
        );
        let outs = orch.start_deregistration_for(DeregistrationCause::ExplicitDeregistration);
        assert!(matches!(outs[..], [MmOutput::SendNasPdu(_)]), "{outs:?}");
        let mut accept = Vec::new();
        nextgsim_nas::messages::mm::DeregistrationAcceptUeOriginating::new().encode(&mut accept);
        orch.handle_downlink(&protected_with_637(&old, &accept, 3));
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredNormalService,
            "precondition: the DEREGISTRATION ACCEPT completed it"
        );
        assert!(
            orch.partial_native.is_none(),
            "a completed de-registration deletes the partial context"
        );

        let stale = network_context_637(&orch, REAUTH_SQN_637, &REAUTH_ABBA_637);
        orch.start_registration(RegistrationType::InitialRegistration);
        let in_use = orch.security_context().clone();
        assert_eq!(
            in_use.keys().kamf(),
            old.keys().kamf(),
            "precondition: the context in use stays"
        );
        let outs = orch.handle_downlink(&smc_637(&orch, 1, &stale, None, None));
        let pdu = first_sent_pdu(&outs).to_vec();
        let (sht, plain) = opened_637(&in_use, &pdu);
        assert_eq!(
            plain[2],
            u8::from(MmMessageType::SecurityModeReject),
            "the deleted context is not taken into use (security header type {sht})"
        );
        assert_eq!(orch.security_context().ng_ksi(), 0, "the ngKSI in use");
        assert_eq!(orch.security_context().keys().kamf(), old.keys().kamf());

        let (mut orch, _, _) = reauthenticated_637();
        orch.start_deregistration_for(DeregistrationCause::ExplicitDeregistration);
        orch.on_nas_signalling_connection_released();
        assert_eq!(
            orch.state().mm_state(),
            crate::nas::mm::state::MmState::Deregistered,
            "precondition: the release aborted it"
        );
        assert!(
            orch.partial_native.is_none(),
            "an aborted de-registration deletes the partial context"
        );
    }

    /// **#637 review M1**, TS 24.501 §4.4.2.1.1 g): a switch-off
    /// de-registration, which leaves the UE in 5GMM-NULL as soon as the
    /// request is sent (§5.5.2.2.1), deletes the partial context too.
    ///
    /// REVERT-VERIFIED: without the deletion in `end_deregistration`, this
    /// fails at "a switch-off deletes the partial context".
    #[test]
    fn a_switch_off_deletes_the_partial_context_637() {
        let (mut orch, _, _) = reauthenticated_637();
        assert!(
            orch.partial_native.is_some(),
            "precondition: a partial context"
        );
        orch.start_deregistration(true);
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::Null,
            "precondition: 5GMM-NULL"
        );
        assert!(
            orch.partial_native.is_none(),
            "a switch-off deletes the partial context"
        );
    }

    /// **#637 review M1**, TS 24.501 §4.4.2.1.1 g), §5.5.2.3.2: a
    /// network-initiated de-registration deletes the partial context. Without
    /// re-registration required, only the partial context goes and the context
    /// in use stays. With it, the whole registration context goes, as before.
    ///
    /// REVERT-VERIFIED: without the deletion before the 5GMM-DEREGISTERED
    /// substate is entered, this fails at "NotRequired: the partial context is
    /// deleted".
    #[test]
    fn a_network_deregistration_deletes_the_partial_context_637() {
        use nextgsim_nas::ies::ie1::{DeRegistrationAccessType, ReRegistrationRequired};
        for rereg in [
            ReRegistrationRequired::NotRequired,
            ReRegistrationRequired::Required,
        ] {
            let (mut orch, old, _) = reauthenticated_637();
            assert!(
                orch.partial_native.is_some(),
                "precondition: a partial context"
            );
            let req = network_deregistration_610(DeRegistrationAccessType::ThreeGppAccess, rereg);
            orch.handle_downlink(&protected_with_637(&old, &req, 3));
            assert_eq!(
                orch.state().mm_state(),
                crate::nas::mm::state::MmState::Deregistered,
                "precondition: {rereg:?}: de-registered"
            );
            assert!(
                orch.partial_native.is_none(),
                "{rereg:?}: the partial context is deleted"
            );
            if rereg == ReRegistrationRequired::NotRequired {
                assert_eq!(
                    orch.security_context().keys().kamf(),
                    old.keys().kamf(),
                    "{rereg:?}: the context in use stays"
                );
            }
        }
    }

    /// **#637** (review m2), TS 24.501 §4.4.4.1, §4.4.6: a re-authentication
    /// from 5GMM-IDLE, as amfd runs one. The periodic registration update goes
    /// out as an initial NAS message (security header type 1). amfd answers
    /// with a plain AUTHENTICATION REQUEST, before any secure exchange on the
    /// new connection (#633). So the AUTHENTICATION RESPONSE goes under the
    /// context in use, integrity protected and not ciphered (security header
    /// type 1). That is the frame an AMF without the context has to read
    /// (nextgcore PR #2371). The SECURITY MODE COMMAND naming the new ngKSI
    /// then takes the partial context into use.
    ///
    /// REVERT-VERIFIED: with the new keys written into the context in use,
    /// this fails at "the AUTHENTICATION RESPONSE from 5GMM-IDLE".
    #[test]
    fn a_reauthentication_from_idle_answers_under_the_context_in_use_637() {
        let mut orch = registered_ue_after_release_603();
        let outs = orch.start_registration(RegistrationType::PeriodicRegistrationUpdating);
        assert_eq!(
            first_sent_pdu(&outs)[1],
            u8::from(SecurityHeaderType::IntegrityProtected),
            "precondition: the REGISTRATION REQUEST is an initial NAS message"
        );
        orch.state_mut().switch_cm_state(CmState::Connected);
        let old = orch.security_context().clone();
        let req = auth_request_637(1, &REAUTH_ABBA_637, REAUTH_SQN_637, [0x80, 0x00], false);
        let outs = orch.handle_downlink(&req);
        let resp = first_sent_pdu(&outs).to_vec();
        assert_eq!(
            resp[1],
            u8::from(SecurityHeaderType::IntegrityProtected),
            "the AUTHENTICATION RESPONSE from 5GMM-IDLE: {resp:02x?}"
        );
        let (_, plain) = opened_637(&old, &resp);
        assert_eq!(plain[2], u8::from(MmMessageType::AuthenticationResponse));
        assert_eq!(orch.security_context().ng_ksi(), 0, "the ngKSI in use");
        assert_eq!(
            orch.partial_native.as_ref().map(NasSecurityContext::ng_ksi),
            Some(1),
            "the partial context"
        );

        let new = network_context_637(&orch, REAUTH_SQN_637, &REAUTH_ABBA_637);
        let outs = orch.handle_downlink(&smc_637(&orch, 1, &new, None, None));
        let complete = first_sent_pdu(&outs).to_vec();
        assert_eq!(
            complete[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext),
            "the SECURITY MODE COMPLETE: {complete:02x?}"
        );
        let (_, plain) = opened_637(&new, &complete);
        assert_eq!(plain[2], u8::from(MmMessageType::SecurityModeComplete));
        assert_eq!(orch.security_context().ng_ksi(), 1, "the new ngKSI in use");
        assert!(orch.partial_native.is_none(), "no partial context left");
    }

    /// **#637** (review m3), TS 24.501 §4.4.2.1.1 a): a second
    /// re-authentication before any SECURITY MODE COMMAND replaces the first
    /// partial context. A command naming the first one's ngKSI, under its
    /// keys, is checked against the context in use and rejected under it. A
    /// command naming the second one's ngKSI takes the second into use.
    ///
    /// REVERT-VERIFIED: with the first partial context kept by the second
    /// authentication, this fails at "the partial context is the second one".
    #[test]
    fn a_second_reauthentication_replaces_the_partial_context_637() {
        const SECOND_SQN: [u8; 6] = [0, 0, 0, 0, 0, 3];
        const SECOND_ABBA: [u8; 2] = [0x00, 0x00];
        let (mut orch, mut old, _) = reauthenticated_637();
        old.increment_uplink_count().expect("COUNT");
        let req = auth_request_637(2, &SECOND_ABBA, SECOND_SQN, [0x80, 0x00], false);
        let outs = orch.handle_downlink(&protected_with_637(&old, &req, 3));
        let (_, plain) = opened_637(&old, first_sent_pdu(&outs));
        assert_eq!(plain[2], u8::from(MmMessageType::AuthenticationResponse));
        old.increment_uplink_count().expect("COUNT");
        assert_eq!(
            orch.partial_native.as_ref().map(NasSecurityContext::ng_ksi),
            Some(2),
            "the partial context is the second one"
        );
        assert_old_context_in_use_637(&orch, &old, "after the second re-authentication");

        let first = network_context_637(&orch, REAUTH_SQN_637, &REAUTH_ABBA_637);
        let outs = orch.handle_downlink(&smc_637(&orch, 1, &first, None, None));
        let pdu = first_sent_pdu(&outs).to_vec();
        assert_eq!(
            pdu[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered),
            "a command for the replaced context is answered under the context in use: {pdu:02x?}"
        );
        let (_, plain) = opened_637(&old, &pdu);
        assert_eq!(plain[2], u8::from(MmMessageType::SecurityModeReject));
        old.increment_uplink_count().expect("COUNT");
        assert_old_context_in_use_637(&orch, &old, "after the command for the replaced context");

        let second = network_context_637(&orch, SECOND_SQN, &SECOND_ABBA);
        let outs = orch.handle_downlink(&smc_637(&orch, 2, &second, None, None));
        let complete = first_sent_pdu(&outs).to_vec();
        assert_eq!(
            complete[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext),
            "the SECURITY MODE COMPLETE: {complete:02x?}"
        );
        let (_, plain) = opened_637(&second, &complete);
        assert_eq!(plain[2], u8::from(MmMessageType::SecurityModeComplete));
        assert_eq!(
            orch.security_context().ng_ksi(),
            2,
            "the second ngKSI in use"
        );
        assert_eq!(orch.security_context().keys().kamf(), second.keys().kamf());
    }

    // ========================================================================
    // Downlink protection / unprotection tests
    // ========================================================================

    #[test]
    fn test_protected_downlink_with_bad_mac_is_discarded() {
        let mut orch = establish_security_context();
        let plain_acc = build_registration_accept_pdu(true);
        let mut protected = protect_downlink(&orch, &plain_acc, 1);
        protected[2] ^= 0xFF; // corrupt the MAC

        let outs = orch.handle_downlink(&protected);
        assert!(outs.is_empty(), "tampered message must be discarded");
        assert!(orch.stored_guti().is_none());
        assert!(!orch.state().is_registered());
    }

    #[test]
    fn test_protected_message_without_context_is_discarded() {
        let mut orch = new_orch();
        let plain_acc = build_registration_accept_pdu(true);
        let mut pdu = vec![0x7E, 0x02, 0, 0, 0, 0, 0];
        pdu.extend_from_slice(&plain_acc);
        let outs = orch.handle_downlink(&pdu);
        assert!(outs.is_empty());
    }

    // ========================================================================
    // Mandatory-IE errors: 5GMM STATUS #96 (TS 24.501 §7.5.1, nextgcore #932)
    // ========================================================================

    /// The plain 5GMM message inside an uplink PDU the UE sent: as is when it
    /// went out unprotected, deciphered with the uplink COUNT it used otherwise.
    fn open_uplink(orch: &MmOrchestrator, pdu: &[u8]) -> Vec<u8> {
        if pdu[1] == 0x00 {
            return pdu.to_vec();
        }
        let sec = orch.security_context();
        let count = NasCount::new(0, sec.uplink_count().sqn.wrapping_sub(1));
        let mut payload = pdu[7..].to_vec();
        if pdu[1] == 0x02 {
            nas_cipher(
                sec.ciphering_algorithm(),
                sec.keys().knas_enc().unwrap(),
                &count,
                NAS_BEARER,
                NasDirection::Uplink,
                &mut payload,
            );
        }
        payload
    }

    /// The exact 5GMM STATUS #96 octets (TS 24.501 §8.2.29): EPD 0x7E, plain
    /// security header, message type 0x64, 5GMM cause 96.
    const STATUS_96: [u8; 4] = [0x7E, 0x00, 0x64, 96];

    /// Every UE-owned downlink 5GMM message whose mandatory part does not decode
    /// is answered with 5GMM STATUS #96, protected like any other uplink.
    #[test]
    fn a_protected_message_with_a_bad_mandatory_ie_is_answered_with_status_96() {
        let cases: &[(&str, Vec<u8>)] = &[
            // 5GS registration result (LV) missing.
            ("REGISTRATION ACCEPT", vec![0x7E, 0x00, 0x42]),
            // 5GMM cause missing.
            ("REGISTRATION REJECT", vec![0x7E, 0x00, 0x44]),
            ("SERVICE REJECT", vec![0x7E, 0x00, 0x4D]),
            // De-registration type + ngKSI octet missing.
            ("DEREGISTRATION REQUEST", vec![0x7E, 0x00, 0x47]),
            // ngKSI octet present, ABBA (LV) missing.
            ("AUTHENTICATION REQUEST", vec![0x7E, 0x00, 0x56, 0x00]),
            // 5GS identity type missing.
            ("IDENTITY REQUEST", vec![0x7E, 0x00, 0x5B]),
            // Payload container type present, payload container (LV-E) missing.
            ("DL NAS TRANSPORT", vec![0x7E, 0x00, 0x68, 0x01]),
        ];
        for (name, inner) in cases {
            let mut orch = establish_security_context();
            let protected = protect_downlink(&orch, inner, 1);
            let outs = orch.handle_downlink(&protected);
            assert_eq!(outs.len(), 1, "{name}: one uplink, nothing else: {outs:?}");
            let sent = first_sent_pdu(&outs).to_vec();
            assert_eq!(sent[1], 0x02, "{name}: the STATUS goes out protected");
            assert_eq!(open_uplink(&orch, &sent), STATUS_96, "{name}");
        }
    }

    /// Before security is established, a message on the TS 24.501 §4.4.4.2
    /// allow-list with a bad mandatory IE gets a plain STATUS #96.
    #[test]
    fn a_plain_allowed_message_with_a_bad_mandatory_ie_is_answered_with_status_96() {
        for inner in [
            vec![0x7E, 0x00, 0x56, 0x00],
            vec![0x7E, 0x00, 0x44],
            vec![0x7E, 0x00, 0x4D],
        ] {
            let mut orch = new_orch();
            orch.start_registration(RegistrationType::InitialRegistration);
            let outs = orch.handle_downlink(&inner);
            assert_eq!(first_sent_pdu(&outs), STATUS_96, "{inner:02x?}");
            // The procedure is otherwise untouched: T3510 still runs.
            assert!(orch.timers().t3510.is_running());
            assert_eq!(orch.state().mm_substate(), MmSubState::RegisteredInitiated);
        }
    }

    /// #384 review: an undecodable SECURITY MODE COMMAND (new-context header) is a
    /// §7.5.1 mandatory-IE error too, so it gets 5GMM STATUS #96, not SECURITY MODE
    /// REJECT. No context is active yet, so the STATUS goes out plain.
    #[test]
    fn an_undecodable_security_mode_command_is_answered_with_status_96() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        let auth = build_auth_request_pdu([0, 0, 0, 0, 0, 1], [0x80, 0x00]);
        let _ = orch.handle_downlink(&auth);
        // SHT 3 (integrity, new context), MAC, SQN 0, then an SMC that stops after
        // its message type: the selected NAS security algorithms are missing.
        let smc = [0x7E, 0x03, 0, 0, 0, 0, 0, 0x7E, 0x00, 0x5D];
        let outs = orch.handle_downlink(&smc);
        assert_eq!(outs.len(), 1, "{outs:?}");
        assert_eq!(first_sent_pdu(&outs), STATUS_96);
        assert!(!orch.security_context().is_active());
    }

    /// A well-formed DL NAS TRANSPORT still goes to the caller, not to STATUS.
    #[test]
    fn a_decodable_dl_nas_transport_is_not_answered_with_status() {
        let mut orch = establish_security_context();
        let inner = vec![0x7E, 0x00, 0x68, 0x01, 0x00, 0x01, 0xAA];
        let protected = protect_downlink(&orch, &inner, 1);
        assert_eq!(
            orch.handle_downlink(&protected),
            vec![MmOutput::NotHandled(inner)]
        );
    }

    #[test]
    fn test_unhandled_protected_message_is_deciphered_and_forwarded() {
        let mut orch = establish_security_context();
        // DL NAS Transport (0x68) is not owned by the orchestrator
        let inner = vec![0x7E, 0x00, 0x68, 0x01, 0x00, 0x01, 0xAA];
        let protected = protect_downlink(&orch, &inner, 1);
        let outs = orch.handle_downlink(&protected);
        assert_eq!(outs, vec![MmOutput::NotHandled(inner)]);
    }

    // ========================================================================
    // Service request / deregistration tests
    // ========================================================================

    /// #252: a paged UE's SERVICE REQUEST from 5GMM-IDLE, byte for byte.
    ///
    /// Hand-derived from TS 24.501: security header type 1 (§4.4.5 -- integrity
    /// protected, not ciphered, because it is an initial NAS message) around
    /// the plain message
    ///   7E          extended protocol discriminator (5GMM, 9.2)
    ///   00          security header type 0 + spare half octet
    ///   4C          SERVICE REQUEST (9.7)
    ///   ..          ngKSI 0 (native) and service type 2 = "mobile
    ///               terminated services" (9.11.3.50) -- nibble order below
    ///   00 07       5GS mobile identity length (LV-E, 9.11.3.4)
    ///   F4          1111 | even | type 100 = 5G-S-TMSI
    ///   00 40       AMF set ID (10 bits) + AMF pointer (6 bits) from the GUTI
    ///   DE AD BE EF 5G-TMSI
    /// with no NAS message container, since an MT request with no pending
    /// uplink data has no non-cleartext IE (§4.4.6 b) 3)).
    #[test]
    fn a_paged_service_request_matches_hand_derived_bytes() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Idle);

        let outs = orch.start_service_request(ServiceType::MobileTerminatedServices, None);
        let pdu = first_sent_pdu(&outs).to_vec();
        let (req, _) = open_initial_service_request(&orch, &pdu); // header type 1 + MAC
        assert_eq!(&pdu[7..10], &[0x7E, 0x00, 0x4C]);
        // Octet 4: ngKSI (native, 0) in bits 1-4 and service type "mobile
        // terminated services" (0010) in bits 5-8 -- TS 24.501 §8.1 b),
        // Table 8.2.16.1.1 (nextgsim #257 / nextgcore #537).
        assert_eq!(pdu[10], 0x20);
        assert_eq!(
            req.service_type.service_type,
            ServiceType::MobileTerminatedServices
        );
        assert_eq!(
            &pdu[11..],
            &[0x00, 0x07, 0xF4, 0x00, 0x40, 0xDE, 0xAD, 0xBE, 0xEF]
        );
    }

    /// nextgsim #258: a mobility registration update sent from 5GMM-IDLE with a
    /// valid context is an initial NAS message (TS 24.501 §4.4.6 b)): integrity
    /// protected but not ciphered, the cleartext IEs only outside, and the full
    /// request -- here carrying the non-cleartext Requested NSSAI and Last
    /// visited TAI -- inside the ciphered NAS message container.
    ///
    /// The outer octets are derived by hand from Table 8.2.6.1.1 and §8.1 b):
    /// `7E 00 41` (EPD, plain header, REGISTRATION REQUEST); `02` = 5GS
    /// registration type "mobility registration updating" (FOR 0) in bits 1-4,
    /// the first half-octet IE, and ngKSI native/0 in bits 5-8; the 5G-GUTI as
    /// LV-E `00 0B F2 99 F9 07 01 00 40 DE AD BE EF`; UE security capability
    /// `2E 02 F0 70`; then the NAS message container `71 LL LL ...`.
    #[test]
    fn an_idle_mode_registration_is_integrity_protected_with_a_ciphered_container() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Idle);

        let outs = orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
        let pdu = first_sent_pdu(&outs).to_vec();
        assert_eq!(
            pdu[1], 0x01,
            "header type 1: integrity protected, not ciphered"
        );
        let (outer, full) = open_registration_request(&orch, &pdu); // checks the MAC

        let head = [
            0x7E, 0x00, 0x41, 0x02, 0x00, 0x0B, 0xF2, 0x99, 0xF9, 0x07, 0x01, 0x00, 0x40, 0xDE,
            0xAD, 0xBE, 0xEF, 0x2E, 0x02, 0xF0, 0x70, 0x71,
        ];
        assert_eq!(&pdu[7..7 + head.len()], &head);
        assert!(
            outer.requested_nssai.is_none() && outer.last_visited_tai.is_none(),
            "non-cleartext IEs must not appear outside the container"
        );
        let container = outer.nas_message_container.as_ref().expect("container");
        let len = u16::from_be_bytes([pdu[7 + head.len()], pdu[8 + head.len()]]) as usize;
        assert_eq!(len, container.len());
        assert_eq!(
            pdu.len(),
            7 + head.len() + 2 + len,
            "the container is the last IE"
        );
        assert_eq!(
            full.registration_type.registration_type,
            RegistrationType::MobilityRegistrationUpdating
        );
        assert!(
            full.requested_nssai.is_some(),
            "the full request is in the container"
        );
        assert_eq!(full.mobile_identity.identity_type, MobileIdentityType::Guti);
        // The container is ciphered: the plaintext full request must not be
        // readable in the outer PDU.
        let mut plain_full = Vec::new();
        full.encode(&mut plain_full);
        assert_ne!(container, &plain_full);
    }

    /// #334, TS 24.501 §5.5.1.3.2: a mobility or periodic update from
    /// 5GMM-IDLE names the UE's PDU sessions in the PDU session status IE, in
    /// the ciphered container only (§4.4.6); a released session leaves it.
    #[test]
    fn an_idle_registration_update_carries_the_pdu_session_status() {
        for reg_type in [
            RegistrationType::MobilityRegistrationUpdating,
            RegistrationType::PeriodicRegistrationUpdating,
        ] {
            let mut orch = establish_security_context();
            let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
            orch.handle_downlink(&acc);
            orch.on_pdu_session_established(1);
            orch.on_pdu_session_established(5);
            orch.on_pdu_session_established(7);
            orch.on_pdu_session_released(7);
            orch.on_nas_signalling_connection_released();

            let outs = orch.start_registration(reg_type);
            let pdu = first_sent_pdu(&outs).to_vec();
            let (outer, full) = open_registration_request(&orch, &pdu);
            assert_eq!(
                outer.pdu_session_status, None,
                "{reg_type:?}: not in the clear"
            );
            assert_eq!(
                full.pdu_session_status,
                Some((1 << 1) | (1 << 5)),
                "{reg_type:?}: PSIs 1 and 5"
            );
        }
    }

    /// #334: with no PDU session the idle update says so (an all-zero status),
    /// and an initial registration or an update from 5GMM-CONNECTED carries no
    /// PDU session status IE.
    #[test]
    fn the_pdu_session_status_ie_is_only_for_idle_updates() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.on_nas_signalling_connection_released();
        let outs = orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
        let (_, full) = open_registration_request(&orch, first_sent_pdu(&outs));
        assert_eq!(full.pdu_session_status, Some(0));

        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.on_pdu_session_established(1);
        orch.state_mut().switch_cm_state(CmState::Connected);
        let outs = orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
        let (_, full) = open_registration_request(&orch, first_sent_pdu(&outs));
        assert_eq!(full.pdu_session_status, None, "from 5GMM-CONNECTED");

        // An initial registration from 5GMM-IDLE with a security context (so
        // the full request rides the container)
        let mut orch = establish_security_context();
        orch.on_pdu_session_established(1);
        orch.state_mut().switch_cm_state(CmState::Idle);
        let outs = orch.build_and_send_registration(RegistrationType::InitialRegistration);
        let (_, full) = open_registration_request(&orch, first_sent_pdu(&outs));
        assert!(full.requested_nssai.is_some(), "the full request");
        assert_eq!(full.pdu_session_status, None, "initial registration");
    }

    /// From 5GMM-CONNECTED a REGISTRATION REQUEST rides the existing NAS
    /// signalling connection, so it is ciphered as usual (TS 24.501 §4.4.5):
    /// only the idle case changed for #258.
    #[test]
    fn a_registration_from_connected_mode_is_ciphered() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Connected);
        let outs = orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
        let pdu = first_sent_pdu(&outs).to_vec();
        assert_eq!(pdu[1], 0x02);
        let (_, full) = open_registration_request(&orch, &pdu);
        assert!(full.requested_nssai.is_some());
    }

    /// From 5GMM-CONNECTED a SERVICE REQUEST rides an existing NAS signalling
    /// connection, so it is not an initial NAS message and is ciphered as
    /// usual (TS 24.501 §4.4.5): only the idle case changed for #252.
    #[test]
    fn a_service_request_from_connected_mode_is_ciphered() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Connected);
        let outs = orch.start_service_request(ServiceType::Data, uplink_data_status(&[1]));
        assert_eq!(first_sent_pdu(&outs)[1], 0x02);
    }

    #[test]
    fn test_service_request_uses_stored_tmsi() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        // Simulate CM-IDLE
        orch.state_mut().switch_cm_state(CmState::Idle);

        // PSI 3, so the expected IE value (0x0008) cannot coincide with the
        // 0x2000 (PSI 13) constant this path used to hardcode, nor with the
        // PSI-1 case the dedicated bitmap tests below cover.
        let outs = orch.start_service_request(ServiceType::Data, uplink_data_status(&[3]));
        let pdu = first_sent_pdu(&outs).to_vec();
        assert!(orch.timers().t3517.is_running());
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::ServiceRequestInitiated
        );

        // TS 24.501 §4.4.6 b) 1): the 5G-S-TMSI is a cleartext IE, readable
        // without the ciphering key, so the AMF can find the context; the
        // Uplink data status is not, so it rides only in the ciphered container.
        let (outer, inner) = open_initial_service_request(&orch, &pdu);
        // GUTI TMSI bytes were 0xDEADBEEF; the 5G-S-TMSI carries set/ptr + TMSI
        assert_eq!(&outer.tmsi.data[3..7], &[0xDE, 0xAD, 0xBE, 0xEF]);
        assert_eq!(
            outer.uplink_data_status, None,
            "a non-cleartext IE must not be sent in the clear"
        );
        let inner = inner.expect("non-cleartext IEs travel in the NAS message container");
        assert_eq!(&inner.tmsi.data[3..7], &[0xDE, 0xAD, 0xBE, 0xEF]);
        assert_eq!(inner.uplink_data_status, Some(0x0008), "PSI 3 is bit 3");
        assert_eq!(inner.nas_message_container, None);
    }

    // ========================================================================
    // Generic UE configuration update + slice-selection state (#19)
    // ========================================================================

    /// A configured requested NSSAI with TWO slices: SST 1 without an SD and
    /// SST 2 with SD AABBCC. Two entries so a filtering test can assert that the
    /// rejected one is dropped AND the other survives — a single-slice fixture
    /// passes against an implementation that drops everything.
    const TWO_SLICE_REQUESTED_NSSAI: [u8; 7] = [0x01, 0x01, 0x04, 0x02, 0xAA, 0xBB, 0xCC];

    /// A registered UE with a two-slice configured requested NSSAI and an active
    /// security context, so the network messages under test (REGISTRATION
    /// ACCEPT, REGISTRATION REJECT) can be integrity protected — an
    /// unprotected one is discarded per TS 24.501 §4.4.4.2, which would make
    /// every assertion below vacuous.
    fn orch_with_two_slices() -> MmOrchestrator {
        let mut identity = test_identity();
        identity.requested_nssai = Some(TWO_SLICE_REQUESTED_NSSAI.to_vec());
        establish_security_context_with(MmOrchestrator::new(identity))
    }

    /// The requested NSSAI the next REGISTRATION REQUEST carries.
    ///
    /// Read from the stashed FULL request rather than the emitted PDU: the
    /// requested NSSAI is not a cleartext IE (TS 24.501 §4.4.6), so the plain
    /// wire copy of an unprotected request omits it by design.
    fn requested_nssai_in_the_next_request(orch: &mut MmOrchestrator) -> Option<Vec<u8>> {
        orch.start_registration(RegistrationType::InitialRegistration);
        let full = orch
            .last_registration_request
            .as_ref()
            .expect("a registration request must have been built");
        RegistrationRequest::decode(&mut &full[3..])
            .unwrap()
            .requested_nssai
    }

    /// Runs the real procedure over a command, so the tests exercise the
    /// message → result mapping rather than a hand-built result.
    fn config_update_result(cmd: ConfigurationUpdateCommand) -> ConfigUpdateResult {
        ConfigUpdateProcedure::process_command(&cmd)
    }

    fn command_with_guti(guti_data: Vec<u8>) -> ConfigurationUpdateCommand {
        let mut cmd = ConfigurationUpdateCommand::new();
        cmd.guti = Some(Ie5gsMobileIdentity::new(
            MobileIdentityType::Guti,
            guti_data,
        ));
        cmd
    }

    /// The 5G-GUTI a Configuration Update Command reallocates, distinct from the
    /// Registration Accept fixture's GUTI in every octet that matters.
    const CONFIG_UPDATE_GUTI: [u8; 11] = [
        0xF2, 0x99, 0xF9, 0x07, 0x02, 0x00, 0x80, 0xC0, 0xFF, 0xEE, 0x01,
    ];

    #[test]
    fn a_config_update_guti_is_stored_and_used_by_the_next_registration_request() {
        let mut orch = new_orch();
        assert!(orch.stored_guti().is_none(), "precondition: no GUTI yet");

        orch.apply_config_update(&config_update_result(command_with_guti(
            CONFIG_UPDATE_GUTI.to_vec(),
        )));

        assert_eq!(
            orch.stored_guti().map(|g| g.data.clone()),
            Some(CONFIG_UPDATE_GUTI.to_vec()),
            "the reallocated 5G-GUTI must be stored, not logged and dropped"
        );
        let (identity_type, _, _) = registration_identity(&mut orch);
        assert_eq!(
            identity_type,
            MobileIdentityType::Guti,
            "the next Registration Request must identify the UE by the new GUTI"
        );
    }

    #[test]
    fn a_config_update_t3512_restarts_the_periodic_registration_timer() {
        let mut orch = new_orch();
        let mut cmd = ConfigurationUpdateCommand::new();
        // Unit 000 (10 minutes), value 3 → 1800 s. Not a value any default
        // could coincide with.
        cmd.t3512_value_secs = Some(decode_config_update_timer(0b000_00011));
        orch.apply_config_update(&config_update_result(cmd));

        assert!(orch.timers().t3512.is_running());
        assert_eq!(orch.timers().t3512.interval(), 1800);
    }

    #[test]
    fn a_config_update_deactivating_t3512_stops_the_timer() {
        let mut orch = new_orch();
        let mut start = ConfigurationUpdateCommand::new();
        start.t3512_value_secs = Some(1800);
        orch.apply_config_update(&config_update_result(start));
        assert!(orch.timers().t3512.is_running());

        let mut stop = ConfigurationUpdateCommand::new();
        stop.t3512_value_secs = Some(0); // unit 111: deactivated
        orch.apply_config_update(&config_update_result(stop));

        assert!(
            !orch.timers().t3512.is_running(),
            "a deactivated T3512 must stop the timer, not restart it at 0s"
        );
    }

    /// Same decoder the message path uses, so the fixture cannot drift from it.
    fn decode_config_update_timer(byte: u8) -> u32 {
        GprsTimer3::from_byte(byte).to_seconds()
    }

    #[test]
    fn a_config_update_tai_list_updates_the_registration_area() {
        let mut orch = new_orch();
        let mut cmd = ConfigurationUpdateCommand::new();
        // TAI list: type 00, one entry, PLMN 999/70, TAC 0x000007
        cmd.tai_list = Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x07]);
        orch.apply_config_update(&config_update_result(cmd));

        assert_eq!(
            orch.current_tai,
            Some([0x99, 0xF9, 0x07, 0x00, 0x00, 0x07]),
            "the new registration area must be recorded for the Last visited TAI"
        );
    }

    #[test]
    fn a_config_update_allowed_nssai_replaces_the_stored_one() {
        let mut orch = new_orch();
        let mut cmd = ConfigurationUpdateCommand::new();
        cmd.allowed_nssai = Some(vec![0x04, 0x02, 0xAA, 0xBB, 0xCC]);
        orch.apply_config_update(&config_update_result(cmd));

        assert_eq!(
            orch.allowed_nssai(),
            Some(&vec![0x04, 0x02, 0xAA, 0xBB, 0xCC][..])
        );
    }

    #[test]
    fn a_rejected_nssai_ie_parses_every_entry_with_its_cause() {
        // SST 1 rejected for the PLMN, SST 2/AABBCC for the registration area,
        // SST 3 for a failed NSSAA.
        let value = [0x10, 0x01, 0x41, 0x02, 0xAA, 0xBB, 0xCC, 0x12, 0x03];
        assert_eq!(
            parse_rejected_nssai(&value),
            vec![
                RejectedSNssai {
                    cause: RejectedSNssaiCause::NotAvailableInPlmn,
                    sst: 1,
                    sd: None,
                },
                RejectedSNssai {
                    cause: RejectedSNssaiCause::NotAvailableInRegistrationArea,
                    sst: 2,
                    sd: Some([0xAA, 0xBB, 0xCC]),
                },
                RejectedSNssai {
                    cause: RejectedSNssaiCause::NssaaFailedOrRevoked,
                    sst: 3,
                    sd: None,
                },
            ]
        );
    }

    /// A truncated trailing entry is DROPPED, not half-read: an S-NSSAI read
    /// short is a different slice, and excluding the wrong one would suppress a
    /// slice the network allows.
    #[test]
    fn a_truncated_rejected_nssai_entry_is_dropped_rather_than_half_read() {
        // First entry complete (SST 1); second claims an SD but supplies 2 of 3
        // octets.
        let value = [0x10, 0x01, 0x40, 0x02, 0xAA, 0xBB];
        assert_eq!(
            parse_rejected_nssai(&value),
            vec![RejectedSNssai {
                cause: RejectedSNssaiCause::NotAvailableInPlmn,
                sst: 1,
                sd: None,
            }]
        );
    }

    #[test]
    fn a_rejected_s_nssai_is_omitted_from_the_next_requested_nssai() {
        let mut orch = orch_with_two_slices();
        // Reject SST 1 (no SD) for the current PLMN: entry length 1, cause 0000.
        let acc = accept_with_rejected_nssai(&orch, &[0x10, 0x01]);
        orch.handle_downlink(&acc);

        assert_eq!(
            orch.rejected_nssai(),
            &[RejectedSNssai {
                cause: RejectedSNssaiCause::NotAvailableInPlmn,
                sst: 1,
                sd: None,
            }]
        );
        assert_eq!(
            requested_nssai_in_the_next_request(&mut orch),
            Some(vec![0x04, 0x02, 0xAA, 0xBB, 0xCC]),
            "the rejected SST 1 must be gone and the other slice must remain"
        );
    }

    /// An S-NSSAI with an SD is a DIFFERENT slice from the same SST without one,
    /// so rejecting one must not exclude the other.
    #[test]
    fn a_rejection_matches_on_the_whole_s_nssai_not_just_the_sst() {
        let mut orch = orch_with_two_slices();
        // Reject SST 2 with a DIFFERENT SD (112233), not the configured AABBCC.
        let acc = accept_with_rejected_nssai(&orch, &[0x40, 0x02, 0x11, 0x22, 0x33]);
        orch.handle_downlink(&acc);

        assert_eq!(
            requested_nssai_in_the_next_request(&mut orch),
            Some(TWO_SLICE_REQUESTED_NSSAI.to_vec()),
            "a rejection for another SD must leave both configured slices requested"
        );
    }

    #[test]
    fn every_configured_slice_rejected_omits_the_requested_nssai_ie() {
        let mut orch = orch_with_two_slices();
        let acc = accept_with_rejected_nssai(&orch, &[0x10, 0x01, 0x40, 0x02, 0xAA, 0xBB, 0xCC]);
        orch.handle_downlink(&acc);

        assert_eq!(
            requested_nssai_in_the_next_request(&mut orch),
            None,
            "an empty requested NSSAI would ask for the slice set just refused"
        );
    }

    /// TS 24.501 §4.6.2.2 a) 3): a slice the network now allows is no longer
    /// rejected. Without this a stale rejection suppresses the slice forever.
    #[test]
    fn a_newly_allowed_s_nssai_leaves_the_rejected_set() {
        let mut orch = orch_with_two_slices();
        let acc = accept_with_rejected_nssai(&orch, &[0x10, 0x01]);
        orch.handle_downlink(&acc);
        assert_eq!(orch.rejected_nssai().len(), 1);

        // A later Accept allows SST 1 again.
        let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
            SmsOverNasAllowed::NotAllowed,
            RegistrationResultValue::ThreeGppAccess,
        ));
        acc.allowed_nssai = Some(vec![0x01, 0x01]);
        let mut plain = Vec::new();
        acc.encode(&mut plain);
        let pdu = protect_downlink(&orch, &plain, 2);
        orch.handle_downlink(&pdu);

        assert!(
            orch.rejected_nssai().is_empty(),
            "the allowed NSSAI must clear the matching rejection"
        );
        assert_eq!(
            requested_nssai_in_the_next_request(&mut orch),
            Some(TWO_SLICE_REQUESTED_NSSAI.to_vec())
        );
    }

    /// Registration-area rejections are scoped to the area (§4.6.2.2); PLMN ones
    /// are not. A move must drop exactly the first kind.
    #[test]
    fn a_registration_area_change_drops_only_the_area_scoped_rejections() {
        let mut orch = orch_with_two_slices();
        // SST 1 rejected for the registration area (cause 0001), SST 2/AABBCC
        // rejected for the PLMN (cause 0000).
        let acc = accept_with_rejected_nssai(&orch, &[0x11, 0x01, 0x40, 0x02, 0xAA, 0xBB, 0xCC]);
        orch.handle_downlink(&acc);
        assert_eq!(orch.rejected_nssai().len(), 2);

        // A second Accept with a different TAI list: the UE moved.
        let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
            SmsOverNasAllowed::NotAllowed,
            RegistrationResultValue::ThreeGppAccess,
        ));
        acc.tai_list = Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x09]);
        let mut plain = Vec::new();
        acc.encode(&mut plain);
        let pdu = protect_downlink(&orch, &plain, 2);
        orch.handle_downlink(&pdu);

        assert_eq!(
            orch.rejected_nssai(),
            &[RejectedSNssai {
                cause: RejectedSNssaiCause::NotAvailableInPlmn,
                sst: 2,
                sd: Some([0xAA, 0xBB, 0xCC]),
            }],
            "the PLMN-scoped rejection survives a move; the area-scoped one does not"
        );
    }

    #[test]
    fn a_rejected_nssai_in_a_registration_reject_is_stored() {
        let mut orch = orch_with_two_slices();
        let mut rej = RegistrationReject::new(Ie5gMmCause::new(MmCause::Congestion));
        rej.rejected_nssai = Some(vec![0x10, 0x01]);
        let mut plain = Vec::new();
        rej.encode(&mut plain);
        let pdu = protect_downlink(&orch, &plain, 1);
        orch.handle_downlink(&pdu);

        assert_eq!(
            orch.rejected_nssai().len(),
            1,
            "the registration that failed is the one whose NSSAI must not be repeated"
        );
    }

    #[test]
    fn a_pending_nssai_is_stored_from_a_registration_accept() {
        let mut orch = establish_security_context();
        let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
            SmsOverNasAllowed::NotAllowed,
            RegistrationResultValue::ThreeGppAccess,
        ));
        acc.pending_nssai = Some(vec![0x01, 0x03]);
        let mut plain = Vec::new();
        acc.encode(&mut plain);
        let pdu = protect_downlink(&orch, &plain, 1);
        orch.handle_downlink(&pdu);

        assert_eq!(orch.pending_nssai(), Some(&[0x01, 0x03][..]));
    }

    /// An integrity-protected REGISTRATION ACCEPT carrying a rejected NSSAI.
    /// Protected because an unprotected Accept is discarded by TS 24.501
    /// §4.4.4.2, which would make every assertion that follows vacuous.
    fn accept_with_rejected_nssai(orch: &MmOrchestrator, rejected: &[u8]) -> Vec<u8> {
        let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
            SmsOverNasAllowed::NotAllowed,
            RegistrationResultValue::ThreeGppAccess,
        ));
        acc.rejected_nssai = Some(rejected.to_vec());
        let mut plain = Vec::new();
        acc.encode(&mut plain);
        protect_downlink(orch, &plain, 1)
    }

    // ---- RACS ------------------------------------------------------------

    fn config_with_racs(store: bool) -> UeConfig {
        UeConfig {
            racs_store_assigned_id: store,
            ..UeConfig::default()
        }
    }

    fn command_with_racs_id(id: &str, octets: Vec<u8>) -> ConfigurationUpdateCommand {
        let mut cmd = ConfigurationUpdateCommand::new();
        let _ = octets;
        cmd.ue_radio_capability_id = Some(id.to_string());
        cmd
    }

    #[test]
    fn an_assigned_ue_radio_capability_id_is_kept_when_configured() {
        let mut orch = MmOrchestrator::from_config(test_identity(), &config_with_racs(true));
        orch.apply_config_update(&config_update_result(command_with_racs_id(
            "123456",
            vec![],
        )));
        assert_eq!(orch.racs_id(), Some("123456"));
    }

    /// Kept by default since #101: the ID has a consumer now, so the shipped
    /// default stores it.
    #[test]
    fn an_assigned_ue_radio_capability_id_is_kept_by_default() {
        let mut orch = MmOrchestrator::from_config(test_identity(), &UeConfig::default());
        orch.apply_config_update(&config_update_result(command_with_racs_id(
            "123456",
            vec![],
        )));
        assert_eq!(
            orch.racs_id(),
            Some("123456"),
            "racs_store_assigned_id defaults to true"
        );
    }

    /// With the switch off the ID is decoded (so the command is still processed
    /// and acknowledged) and discarded.
    #[test]
    fn an_assigned_ue_radio_capability_id_is_discarded_when_the_switch_is_off() {
        let mut orch = MmOrchestrator::from_config(test_identity(), &config_with_racs(false));
        let result = config_update_result(command_with_racs_id("123456", vec![]));
        orch.apply_config_update(&result);
        assert_eq!(orch.racs_id(), None);
        assert_eq!(
            result.new_racs_id.as_deref(),
            Some("123456"),
            "the IE is still decoded and reported to the caller"
        );
    }

    /// The point of #101: a stored ID is presented back to the network in the UE
    /// radio capability ID IE, with the low-nibble-first packing of TS 24.501
    /// §9.11.3.68 asserted **on the wire octets**.
    ///
    /// "123456" packs as 0x21 0x43 0x65: digit 1 in the low nibble of the first
    /// octet, digit 2 in its high nibble, and so on.
    #[test]
    fn a_stored_ue_radio_capability_id_is_signalled_in_the_registration_request() {
        let mut orch = MmOrchestrator::from_config(test_identity(), &UeConfig::default());
        orch.apply_config_update(&config_update_result(command_with_racs_id(
            "123456",
            vec![],
        )));
        assert_eq!(orch.racs_id(), Some("123456"));

        orch.start_registration(RegistrationType::InitialRegistration);
        let full = orch
            .last_registration_request
            .as_ref()
            .expect("a registration request must have been built");

        // The IE on the wire: IEI 0x67, length 3, then the packed digits.
        let ie = [0x67u8, 0x03, 0x21, 0x43, 0x65];
        assert!(
            full.windows(ie.len()).any(|w| w == ie),
            "the full request must carry the UE radio capability ID IE as \
             {ie:02X?}; got {full:02X?}"
        );

        // And it decodes back to the same identifier.
        assert_eq!(
            RegistrationRequest::decode(&mut &full[3..])
                .expect("decode")
                .ue_radio_capability_id
                .as_deref(),
            Some("123456")
        );
    }

    /// TS 24.501 §9.11.3.1: the full request carries a 5GMM capability IE with
    /// the RACS bit (octet 4, bit 8) -- `10 02 00 80` -- and the plain cleartext
    /// request does not (§4.4.6), and a UE with RACS switched off sets no bit.
    #[test]
    fn the_registration_request_advertises_racs_in_the_5gmm_capability() {
        let mut orch = MmOrchestrator::from_config(test_identity(), &UeConfig::default());
        let outputs = orch.start_registration(RegistrationType::InitialRegistration);
        let full = orch
            .last_registration_request
            .clone()
            .expect("full request");
        let ie = [0x10u8, 0x02, 0x00, 0x80];
        assert!(full.windows(4).any(|w| w == ie), "got {full:02X?}");
        let plain = first_sent_pdu(&outputs);
        assert!(
            !plain.windows(4).any(|w| w == ie),
            "non-cleartext IE leaked: {plain:02X?}"
        );

        let mut off = MmOrchestrator::from_config(test_identity(), &config_with_racs(false));
        off.start_registration(RegistrationType::InitialRegistration);
        let full = off.last_registration_request.clone().expect("full request");
        assert_eq!(
            RegistrationRequest::decode(&mut &full[3..])
                .unwrap()
                .five_gmm_capability,
            None
        );
    }

    fn racs_accept(id: Option<&str>, deletion: Option<u8>) -> RegistrationAccept {
        let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
            SmsOverNasAllowed::NotAllowed,
            RegistrationResultValue::ThreeGppAccess,
        ));
        acc.tai_list = Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x01]);
        acc.allowed_nssai = Some(vec![0x01, 0x01]);
        acc.ue_radio_capability_id = id.map(str::to_string);
        acc.ue_radio_capability_id_deletion = deletion;
        acc
    }

    /// The two RACS IEs on the wire (Table 8.2.7.1.1): `67 03 21 43 65` and the
    /// Type 1 `E1`, and back.
    #[test]
    fn the_registration_accept_racs_ies_round_trip() {
        let mut plain = Vec::new();
        racs_accept(Some("123456"), Some(1)).encode(&mut plain);
        assert!(plain
            .windows(5)
            .any(|w| w == [0x67, 0x03, 0x21, 0x43, 0x65]));
        assert!(plain.contains(&0xE1));
        let decoded = RegistrationAccept::decode(&mut &plain[3..]).unwrap();
        assert_eq!(decoded.ue_radio_capability_id.as_deref(), Some("123456"));
        assert_eq!(decoded.ue_radio_capability_id_deletion, Some(1));
    }

    /// §5.5.1.2.4 b) and the T3550 rule: an assigned ID is stored and acknowledged
    /// with REGISTRATION COMPLETE even with no new 5G-GUTI.
    #[test]
    fn a_registration_accept_assigning_an_id_stores_it_and_completes() {
        let mut orch = establish_security_context();
        orch.racs_store_assigned_id = true;
        let mut plain = Vec::new();
        racs_accept(Some("abcde1"), None).encode(&mut plain);
        let outs = orch.handle_downlink(&protect_downlink(&orch, &plain, 1));
        assert_eq!(orch.racs_id(), Some("abcde1"));
        assert!(
            outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))),
            "the ID must be acknowledged with Registration Complete"
        );
    }

    /// §5.5.1.2.4 a): the deletion indication deletes the network-assigned ID,
    /// is acknowledged, and is followed by a mobility registration update.
    #[test]
    fn a_registration_accept_deleting_the_id_completes_then_re_registers() {
        let mut orch = establish_security_context();
        orch.racs_store_assigned_id = true;
        orch.racs_id = Some("123456".to_string());
        let mut plain = Vec::new();
        racs_accept(None, Some(1)).encode(&mut plain);
        let outs = orch.handle_downlink(&protect_downlink(&orch, &plain, 1));
        assert_eq!(orch.racs_id(), None);
        let sent = outs
            .iter()
            .filter(|o| matches!(o, MmOutput::SendNasPdu(_)))
            .count();
        assert!(
            sent >= 2,
            "Registration Complete and a new Registration Request: {outs:?}"
        );
        let req = orch
            .last_registration_request
            .clone()
            .expect("re-registration");
        let decoded = RegistrationRequest::decode(&mut &req[3..]).unwrap();
        assert_eq!(
            decoded.registration_type.registration_type,
            RegistrationType::MobilityRegistrationUpdating
        );
        assert_eq!(
            decoded.ue_radio_capability_id, None,
            "the deleted ID is not presented"
        );
    }

    /// §4.4.6: the ID is a NON-cleartext IE, so it must be absent from the plain
    /// unprotected initial REGISTRATION REQUEST and present in the full request
    /// replayed inside the SECURITY MODE COMPLETE container. Both halves asserted,
    /// because either alone passes against a wrong implementation.
    #[test]
    fn the_ue_radio_capability_id_is_not_a_cleartext_ie() {
        let mut orch = MmOrchestrator::from_config(test_identity(), &UeConfig::default());
        orch.apply_config_update(&config_update_result(command_with_racs_id(
            "123456",
            vec![],
        )));

        let outputs = orch.start_registration(RegistrationType::InitialRegistration);

        // The emitted PDU is the cleartext-only request (no security context).
        let wire = outputs
            .iter()
            .find_map(|out| match out {
                MmOutput::SendNasPdu(pdu) => Some(pdu.clone()),
                _ => None,
            })
            .expect("a NAS PDU is emitted");
        assert!(
            RegistrationRequest::decode(&mut &wire[3..])
                .expect("decode")
                .ue_radio_capability_id
                .is_none(),
            "the UE radio capability ID must not travel in the clear"
        );
        assert!(
            !wire.contains(&0x67u8) || {
                // Belt and braces: the IEI byte may occur inside another IE's
                // value, so also check no 0x67 starts a well-formed RACS IE.
                !wire.windows(5).any(|w| w == [0x67, 0x03, 0x21, 0x43, 0x65])
            },
            "no RACS IE may appear in the cleartext request"
        );

        // The stashed FULL request does carry it.
        let full = orch
            .last_registration_request
            .as_ref()
            .expect("the full request is stashed for the SMC container");
        assert_eq!(
            RegistrationRequest::decode(&mut &full[3..])
                .expect("decode")
                .ue_radio_capability_id
                .as_deref(),
            Some("123456"),
            "the full request replayed in SECURITY MODE COMPLETE carries it"
        );
    }

    /// With no ID stored, no IE is emitted — a UE that has never been assigned one
    /// must not present an empty or placeholder identifier.
    #[test]
    fn no_stored_id_means_no_ue_radio_capability_id_ie() {
        let mut orch = MmOrchestrator::from_config(test_identity(), &UeConfig::default());
        assert_eq!(orch.racs_id(), None);

        orch.start_registration(RegistrationType::InitialRegistration);
        let full = orch.last_registration_request.as_ref().expect("built");

        assert!(RegistrationRequest::decode(&mut &full[3..])
            .expect("decode")
            .ue_radio_capability_id
            .is_none());
    }

    /// With the switch off nothing is stored, so nothing is signalled either —
    /// the pre-#101 wire, byte for byte.
    #[test]
    fn the_switch_off_signals_no_ue_radio_capability_id() {
        let mut orch = MmOrchestrator::from_config(test_identity(), &config_with_racs(false));
        orch.apply_config_update(&config_update_result(command_with_racs_id(
            "123456",
            vec![],
        )));

        orch.start_registration(RegistrationType::InitialRegistration);
        let full = orch.last_registration_request.as_ref().expect("built");

        assert!(RegistrationRequest::decode(&mut &full[3..])
            .expect("decode")
            .ue_radio_capability_id
            .is_none());
    }

    /// A deletion indication stops the ID being signalled, not just stored.
    ///
    /// Two orchestrators rather than one registering twice: the second
    /// `start_registration` on one orchestrator is a no-op while T3510 runs, so
    /// the stashed request would be the first one and the test would pass or fail
    /// for the wrong reason. Both are driven from the same assignment so the only
    /// difference is the deletion.
    #[test]
    fn a_deleted_ue_radio_capability_id_is_no_longer_signalled() {
        let signalled_id = |delete: bool| {
            let mut orch = MmOrchestrator::from_config(test_identity(), &UeConfig::default());
            orch.apply_config_update(&config_update_result(command_with_racs_id(
                "123456",
                vec![],
            )));
            if delete {
                let mut deletion = ConfigurationUpdateCommand::new();
                deletion.ue_radio_capability_id_deletion =
                    Some(RacsDeletionRequest::NetworkAssigned);
                orch.apply_config_update(&config_update_result(deletion));
                assert_eq!(orch.racs_id(), None, "the deletion took effect");
            }
            orch.start_registration(RegistrationType::InitialRegistration);
            RegistrationRequest::decode(
                &mut &orch.last_registration_request.as_ref().expect("built")[3..],
            )
            .expect("decode")
            .ue_radio_capability_id
        };

        assert_eq!(
            signalled_id(false).as_deref(),
            Some("123456"),
            "without the deletion the ID is presented"
        );
        assert!(
            signalled_id(true).is_none(),
            "a deleted ID must not keep being presented"
        );
    }

    #[test]
    fn a_deletion_indication_removes_the_stored_ue_radio_capability_id() {
        let mut orch = MmOrchestrator::from_config(test_identity(), &config_with_racs(true));
        orch.apply_config_update(&config_update_result(command_with_racs_id(
            "123456",
            vec![],
        )));
        assert_eq!(orch.racs_id(), Some("123456"));

        let mut cmd = ConfigurationUpdateCommand::new();
        cmd.ue_radio_capability_id_deletion = Some(RacsDeletionRequest::NetworkAssigned);
        orch.apply_config_update(&config_update_result(cmd));

        assert_eq!(orch.racs_id(), None);
    }

    /// A command that deletes and reassigns in one message ends with the NEW ID:
    /// applying the deletion after the assignment would leave the UE with none.
    #[test]
    fn a_command_that_deletes_and_reassigns_keeps_the_new_id() {
        let mut orch = MmOrchestrator::from_config(test_identity(), &config_with_racs(true));
        orch.apply_config_update(&config_update_result(command_with_racs_id(
            "aaaaaa",
            vec![],
        )));

        let mut cmd = ConfigurationUpdateCommand::new();
        cmd.ue_radio_capability_id_deletion = Some(RacsDeletionRequest::NetworkAssigned);
        cmd.ue_radio_capability_id = Some("bbbbbb".to_string());
        orch.apply_config_update(&config_update_result(cmd));

        assert_eq!(orch.racs_id(), Some("bbbbbb"));
    }

    // ========================================================================
    // Paging identity handed to the AS (#35, TS 38.331 §5.3.2.3)
    // ========================================================================

    /// The 5G-S-TMSI of the fixture GUTI: AMF set/pointer octets 0x0040 then
    /// the 5G-TMSI 0xDEADBEEF (`build_registration_accept_pdu`).
    const FIXTURE_PAGING_IDENTITY: [u8; FIVE_G_S_TMSI_OCTETS] =
        [0x00, 0x40, 0xDE, 0xAD, 0xBE, 0xEF];

    #[test]
    fn a_ue_without_a_5g_guti_has_no_paging_identity_to_signal() {
        let mut orch = new_orch();
        assert_eq!(orch.paging_identity(), None);
        assert_eq!(
            orch.take_paging_identity_update(),
            None,
            "nothing to signal: the AS starts with no identity either"
        );
    }

    #[test]
    fn a_registration_accept_assigning_a_guti_signals_the_paging_identity_once() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);

        assert_eq!(
            orch.paging_identity(),
            Some(FIXTURE_PAGING_IDENTITY),
            "the 5G-S-TMSI is the GUTI's AMF set/pointer octets plus the 5G-TMSI"
        );
        assert_eq!(
            orch.take_paging_identity_update(),
            Some(Some(FIXTURE_PAGING_IDENTITY)),
            "the assignment must be reported to the caller for the AS"
        );
        assert_eq!(
            orch.take_paging_identity_update(),
            None,
            "an unchanged identity must not be re-signalled on every output batch"
        );
    }

    /// A UE the network deregisters no longer owns its 5G-GUTI, so the AS must
    /// be told to delete the paging identity — otherwise the UE keeps answering
    /// paging for an identity it has given up.
    #[test]
    fn a_network_deregistration_signals_the_paging_identity_deletion() {
        use nextgsim_nas::ies::ie1::{
            DeRegistrationAccessType, IeDeRegistrationType, ReRegistrationRequired, SwitchOff,
        };

        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        assert_eq!(
            orch.take_paging_identity_update(),
            Some(Some(FIXTURE_PAGING_IDENTITY))
        );

        let dereg_type = IeDeRegistrationType::new(
            DeRegistrationAccessType::ThreeGppAccess,
            ReRegistrationRequired::NotRequired,
            SwitchOff::NormalDeRegistration,
        );
        let mut req = Vec::new();
        nextgsim_nas::messages::mm::DeregistrationRequestUeTerminated::new(dereg_type)
            .encode(&mut req);
        let protected = protect_downlink(&orch, &req, 2);
        orch.handle_downlink(&protected);

        assert_eq!(orch.paging_identity(), None, "the GUTI is gone");
        assert_eq!(
            orch.take_paging_identity_update(),
            Some(None),
            "the deletion must be signalled, not merely the assignment"
        );
    }

    /// TS 24.501 §5.6.1.1: paging in 5GMM-IDLE starts a service request with
    /// the mobile-terminated service type — the message the paging pipeline
    /// exists to produce.
    #[test]
    fn a_paged_ue_sends_a_service_request_with_the_mt_service_type() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Idle);
        assert!(orch.state().is_registered() && orch.state().is_idle());

        let outs = orch.start_service_request(ServiceType::MobileTerminatedServices, None);
        let pdu = first_sent_pdu(&outs).to_vec();

        // No non-cleartext IE to send, so no container (§4.4.6 b) 3)).
        let (req, inner) = open_initial_service_request(&orch, &pdu);
        assert!(
            inner.is_none(),
            "an MT request with nothing non-cleartext carries no container"
        );

        assert_eq!(
            req.service_type.service_type,
            ServiceType::MobileTerminatedServices,
            "an MT service request must not be sent as mo-data"
        );
        assert_eq!(
            &req.tmsi.data[3..7],
            &[0xDE, 0xAD, 0xBE, 0xEF],
            "the request identifies the UE by the 5G-S-TMSI it was paged with"
        );
        assert!(orch.timers().t3517.is_running());
    }

    /// #51: PSI *n* maps to bit *n* of the Uplink data status IE
    /// (TS 24.501 §9.11.3.44).
    ///
    /// Asserted over the whole domain rather than on one value, because the
    /// defect being fixed was a CONSTANT: any single-value test passes against a
    /// function that ignores its argument.
    #[test]
    fn uplink_data_status_maps_psi_n_to_bit_n() {
        assert_eq!(uplink_data_status_bit(1), 0x0002);
        assert_eq!(uplink_data_status_bit(3), 0x0008);
        assert_eq!(uplink_data_status_bit(8), 0x0100);
        assert_eq!(uplink_data_status_bit(13), 0x2000);
        assert_eq!(uplink_data_status_bit(15), 0x8000);
        // PSI 0 is spare and 16+ do not exist (TS 24.501 §9.4). Both must yield
        // nothing rather than a wrapped shift -- `1u16 << 16` panics in debug.
        assert_eq!(uplink_data_status_bit(0), 0);
        assert_eq!(uplink_data_status_bit(16), 0);
        assert_eq!(uplink_data_status_bit(u8::MAX), 0);

        // The IE is omitted, not zeroed, when nothing has pending data: an
        // all-zero bitmap would tell the network no session needs reactivating
        // while asking it to reactivate one.
        assert_eq!(uplink_data_status(&[]), None);
        assert_eq!(uplink_data_status(&[0]), None);
        assert_eq!(uplink_data_status(&[1]), Some(0x0002));
        assert_eq!(uplink_data_status(&[1, 3]), Some(0x000A));
    }

    /// #51: a data-triggered SERVICE REQUEST for PSI 1 puts bit 1 on the wire.
    ///
    /// Decoded from the ciphered PDU rather than read back off the struct, so it
    /// pins what the network actually receives.
    #[test]
    fn a_service_request_for_psi_1_advertises_bit_1_on_the_wire() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Idle);

        let outs = orch.start_service_request(ServiceType::Data, uplink_data_status(&[1]));
        let pdu = first_sent_pdu(&outs).to_vec();

        let (_outer, inner) = open_initial_service_request(&orch, &pdu);
        let req = inner.expect("the Uplink data status rides in the NAS message container");
        assert_eq!(
            req.uplink_data_status,
            Some(0x0002),
            "PSI 1 is bit 1; 0x2000 was bit 13, a PSI no session ever allocates"
        );
    }

    /// Issue #267: the user plane is not ready from the moment uplink data
    /// triggers a SERVICE REQUEST from CM-IDLE -- through the RRC connection
    /// coming up -- until the Service Accept; then it is.
    #[test]
    fn the_uplink_user_plane_is_ready_only_once_the_service_request_completes() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Connected);
        assert!(orch.uplink_user_plane_ready(), "registered and connected");

        orch.state_mut().switch_cm_state(CmState::Idle);
        assert!(!orch.uplink_user_plane_ready(), "CM-IDLE: no user plane");

        orch.start_service_request(ServiceType::Data, uplink_data_status(&[1]));
        // The RRC connection the request rides on is up; the N3 tunnel is not.
        orch.state_mut().switch_cm_state(CmState::Connected);
        assert!(!orch.uplink_user_plane_ready(), "service request in flight");

        let mut plain = Vec::new();
        ServiceAccept::new().encode(&mut plain);
        orch.handle_downlink(&protect_downlink(&orch, &plain, 2));
        assert!(
            orch.uplink_user_plane_ready(),
            "Service Accept: user plane back"
        );
    }

    /// nextgsim #288: a UE that lost its connection (RLF on a gNB that
    /// restarted) and is CM-CONNECTED again after a mobility registration on
    /// the new gNB has NO user plane. Uplink must be held and a Service Request
    /// sent; the user plane counts as up only after Service Accept. Before,
    /// CM-CONNECTED alone read as "user plane up" and uplink went to a DRB the
    /// new gNB never set up.
    #[test]
    fn after_a_lost_connection_cm_connected_alone_is_not_a_user_plane() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        // A PDU session, whose user plane goes with the connection (#601).
        orch.on_pdu_session_established(1);
        orch.state_mut().switch_cm_state(CmState::Connected);
        assert!(orch.uplink_user_plane_ready());
        assert!(!orch.user_plane_reactivation_needed());

        // Radio link failure, then a new connection on the new gNB.
        orch.on_nas_signalling_connection_released();
        orch.state_mut().switch_cm_state(CmState::Connected);
        assert!(
            !orch.uplink_user_plane_ready(),
            "connected, but the user plane went with the old connection"
        );
        assert!(orch.user_plane_reactivation_needed());

        let outs = orch.start_service_request(ServiceType::Data, uplink_data_status(&[1]));
        assert!(
            !outs.is_empty(),
            "a Service Request is sent from CM-CONNECTED"
        );
        assert!(
            !orch.user_plane_reactivation_needed(),
            "one request in flight, not one per packet"
        );

        let mut plain = Vec::new();
        ServiceAccept::new().encode(&mut plain);
        orch.handle_downlink(&protect_downlink(&orch, &plain, 2));
        assert!(
            orch.uplink_user_plane_ready(),
            "Service Accept: user plane back"
        );
        assert!(!orch.user_plane_reactivation_needed());
    }

    /// A registered UE that lost its connection and is CM-CONNECTED again with no
    /// user plane, with a data Service Request for PSI 1 in flight (#313).
    fn connected_without_user_plane_with_sr_in_flight() -> MmOrchestrator {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        // A PDU session, whose user plane goes with the connection (#601).
        orch.on_pdu_session_established(1);
        orch.on_nas_signalling_connection_released();
        orch.state_mut().switch_cm_state(CmState::Connected);
        assert!(orch.user_plane_reactivation_needed());
        let outs = orch.start_service_request(ServiceType::Data, uplink_data_status(&[1]));
        assert!(!outs.is_empty());
        orch
    }

    /// Deliver a protected SERVICE REJECT with `cause` and an optional T3346 value.
    fn reject_service_request(
        orch: &mut MmOrchestrator,
        cause: MmCause,
        t3346: Option<u8>,
        dl_count: u8,
    ) -> Vec<MmOutput> {
        let mut rej = ServiceReject::new(cause);
        rej.t3346_value = t3346;
        let mut plain = Vec::new();
        rej.encode(&mut plain);
        let protected = protect_downlink(orch, &plain, dl_count);
        orch.handle_downlink(&protected)
    }

    /// #313, TS 24.501 §5.6.1.5 #22: a congestion reject with T3346 does NOT bring
    /// the user plane back, so uplink stays held and no new data Service Request
    /// goes out while T3346 runs; once it stops, the next uplink asks again. Before,
    /// any reject cleared the flag: uplink was released onto a DRB that did not
    /// exist and the UE never asked again.
    #[test]
    fn a_congestion_reject_keeps_the_user_plane_down_until_t3346_expires() {
        let mut orch = connected_without_user_plane_with_sr_in_flight();
        // 0x05: GPRS timer 2, unit 2 s, value 5 -> 10 s.
        reject_service_request(&mut orch, MmCause::Congestion, Some(0x05), 2);
        assert!(orch.timers().t3346.is_running());
        assert!(!orch.timers().t3517.is_running());
        assert!(
            !orch.uplink_user_plane_ready(),
            "the reject brought no user plane back"
        );
        assert!(
            !orch.user_plane_reactivation_needed(),
            "no new data Service Request while T3346 runs"
        );
        assert!(
            orch.start_service_request(ServiceType::Data, uplink_data_status(&[1]))
                .is_empty(),
            "a data Service Request is barred under T3346"
        );
        assert!(
            !orch
                .start_service_request(ServiceType::MobileTerminatedServices, None)
                .is_empty(),
            "answering a page is exempt from T3346"
        );
        // Back to the state before the page, with T3346 over.
        orch.timers.stop(TIMER_T3517, true);
        orch.state_mut()
            .switch_mm_state(MmSubState::RegisteredNormalService);
        orch.timers.stop(TIMER_T3346, true);
        assert!(
            orch.user_plane_reactivation_needed(),
            "T3346 over: the next uplink re-asks"
        );
        let outs = orch.start_service_request(ServiceType::Data, uplink_data_status(&[1]));
        assert!(!outs.is_empty(), "a new Service Request is sent");
    }

    /// #313 review, §5.6.1.5 #22: "The service request procedure is started, if
    /// still necessary, when timer T3346 expires". Held uplink gets its Service
    /// Request on the expiry itself, with no new packet to trigger it, and with
    /// the PSI the rejected request named.
    #[test]
    fn t3346_expiry_starts_the_service_request_for_held_uplink() {
        for idle in [false, true] {
            let mut orch = connected_without_user_plane_with_sr_in_flight();
            reject_service_request(&mut orch, MmCause::Congestion, Some(0x05), 2);
            if idle {
                orch.on_nas_signalling_connection_released();
            }
            assert!(orch.held_uplink_data_status.is_some());
            orch.timers.stop(TIMER_T3346, true);
            let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3346, true, 1));
            assert!(
                outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))),
                "idle={idle}: a Service Request on expiry: {outs:?}"
            );
            assert!(orch.timers().t3517.is_running(), "idle={idle}");
            assert_eq!(orch.pending_service_type, Some(ServiceType::Data));
            assert_eq!(
                orch.held_uplink_data_status,
                uplink_data_status(&[1]),
                "the PSI the rejected request named"
            );
        }
    }

    /// A registered UE in 5GMM-IDLE (#323).
    fn registered_idle() -> MmOrchestrator {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        // A PDU session, whose user plane goes with the connection (#601).
        orch.on_pdu_session_established(1);
        orch.on_nas_signalling_connection_released();
        assert!(orch.state().is_idle());
        orch
    }

    /// Send a SERVICE REQUEST from 5GMM-IDLE (the RRC connection then comes up,
    /// as in the NAS task) and let T3517 run out unanswered.
    fn unanswered_service_request_from_idle(
        orch: &mut MmOrchestrator,
        service_type: ServiceType,
    ) -> Vec<MmOutput> {
        assert!(orch.state().is_idle());
        let outs = orch.start_service_request(service_type, None);
        assert!(
            outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))),
            "{service_type:?}: a SERVICE REQUEST: {outs:?}"
        );
        orch.state_mut().switch_cm_state(CmState::Connected);
        orch.timers.stop(TIMER_T3517, true);
        orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3517, true, 1))
    }

    /// #323, TS 24.501 §5.6.1.7 a): T3517 expiry on a request from 5GMM-IDLE
    /// counts the attempt and releases the connection locally; the fifth starts
    /// T3525, which bars new requests except the exempt ones.
    #[test]
    fn t3517_expiry_from_idle_counts_releases_and_starts_t3525_at_five() {
        let mut orch = registered_idle();
        for n in 1..=SR_ATTEMPT_LIMIT {
            let outs = unanswered_service_request_from_idle(&mut orch, ServiceType::Data);
            assert_eq!(
                outs,
                vec![MmOutput::ReleaseConnectionLocally],
                "attempt {n}"
            );
            assert!(orch.state().is_idle(), "attempt {n}: released locally");
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::RegisteredNormalService
            );
            assert_eq!(orch.service_request_attempt_counter(), n);
            assert_eq!(
                orch.timers().t3525.is_running(),
                n == SR_ATTEMPT_LIMIT,
                "attempt {n}"
            );
        }
        assert!(
            orch.start_service_request(ServiceType::Data, None)
                .is_empty(),
            "barred while T3525 runs"
        );
        assert!(orch
            .start_service_request(ServiceType::Signalling, None)
            .is_empty());
        assert!(
            !orch
                .start_service_request(ServiceType::MobileTerminatedServices, None)
                .is_empty(),
            "a paging response is exempt"
        );
    }

    /// #323: a request sent in 5GMM-CONNECTED is aborted, the UE stays
    /// connected and nothing is counted.
    #[test]
    fn t3517_expiry_in_connected_aborts_and_stays_connected() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Connected);
        assert!(!orch
            .start_service_request(ServiceType::Data, None)
            .is_empty());
        orch.timers.stop(TIMER_T3517, true);
        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3517, true, 1));
        assert!(outs.is_empty(), "{outs:?}");
        assert!(orch.state().is_connected());
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredNormalService
        );
        assert_eq!(orch.service_request_attempt_counter(), 0);
    }

    /// #323: a paging response, an emergency request and emergency services
    /// fallback are not counted; each is still released locally.
    #[test]
    fn exempt_service_requests_are_not_counted() {
        for service_type in [
            ServiceType::MobileTerminatedServices,
            ServiceType::EmergencyServices,
            ServiceType::EmergencyServicesFallback,
        ] {
            let mut orch = registered_idle();
            let outs = unanswered_service_request_from_idle(&mut orch, service_type);
            assert_eq!(
                outs,
                vec![MmOutput::ReleaseConnectionLocally],
                "{service_type:?}"
            );
            assert_eq!(
                orch.service_request_attempt_counter(),
                0,
                "{service_type:?}"
            );
        }
    }

    /// #323: a UE configured for high priority access is not counted.
    #[test]
    fn a_high_priority_ue_is_not_counted() {
        let mut identity = test_identity();
        identity.high_priority_access = true;
        let mut orch = establish_security_context_with(MmOrchestrator::new(identity));
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.on_nas_signalling_connection_released();
        unanswered_service_request_from_idle(&mut orch, ServiceType::Data);
        assert_eq!(orch.service_request_attempt_counter(), 0);
    }

    /// #323, §5.6.1.1: a SERVICE REJECT and a SERVICE ACCEPT reset the
    /// counter. Table 10.2.1: only user-plane resources being established (the
    /// accepted paging response) stops T3525; a reject leaves it running.
    #[test]
    fn a_service_reject_or_accept_resets_the_attempt_counter() {
        for accept in [false, true] {
            let mut orch = registered_idle();
            for _ in 0..SR_ATTEMPT_LIMIT {
                unanswered_service_request_from_idle(&mut orch, ServiceType::Data);
            }
            assert!(orch.timers().t3525.is_running());
            // The network answers a paging-response request
            orch.start_service_request(ServiceType::MobileTerminatedServices, None);
            orch.state_mut().switch_cm_state(CmState::Connected);
            if accept {
                let mut plain = Vec::new();
                ServiceAccept::new().encode(&mut plain);
                orch.handle_downlink(&protect_downlink(&orch, &plain, 2));
            } else {
                reject_service_request(&mut orch, MmCause::ProtocolErrorUnspecified, None, 2);
            }
            assert_eq!(orch.service_request_attempt_counter(), 0, "accept={accept}");
            assert_eq!(
                orch.timers().t3525.is_running(),
                !accept,
                "accept={accept}: T3525 stops only with the user plane"
            );
        }
    }

    /// #323, Table 10.2.1: a SERVICE ACCEPT for a signalling request brings
    /// no user plane, so T3525 keeps running.
    #[test]
    fn a_signalling_service_accept_leaves_t3525_running() {
        let mut orch = registered_idle();
        for _ in 0..SR_ATTEMPT_LIMIT {
            unanswered_service_request_from_idle(&mut orch, ServiceType::Data);
        }
        // A UE configured for high priority access is exempt from T3525
        orch.high_priority_access = true;
        assert!(!orch
            .start_service_request(ServiceType::Signalling, None)
            .is_empty());
        orch.state_mut().switch_cm_state(CmState::Connected);
        let mut plain = Vec::new();
        ServiceAccept::new().encode(&mut plain);
        orch.handle_downlink(&protect_downlink(&orch, &plain, 2));
        assert_eq!(orch.service_request_attempt_counter(), 0);
        assert!(orch.timers().t3525.is_running());
    }

    /// #323, Table 10.2.1: the tick stops T3525 when the UE enters a state
    /// other than NORMAL-SERVICE or NON-ALLOWED-SERVICE. A request in flight
    /// (SERVICE-REQUEST-INITIATED, an exempt one) and NON-ALLOWED-SERVICE
    /// leave it running.
    #[test]
    fn t3525_stops_on_leaving_normal_service() {
        let mut orch = registered_idle();
        for _ in 0..SR_ATTEMPT_LIMIT {
            unanswered_service_request_from_idle(&mut orch, ServiceType::Data);
        }
        for keep in [
            MmSubState::ServiceRequestInitiated,
            MmSubState::RegisteredNonAllowedService,
            MmSubState::RegisteredNormalService,
        ] {
            orch.state_mut().switch_mm_state(keep);
            orch.tick();
            assert!(orch.timers().t3525.is_running(), "{keep:?}: kept");
        }
        orch.state_mut()
            .switch_mm_state(MmSubState::RegisteredLimitedService);
        orch.tick();
        assert!(
            !orch.timers().t3525.is_running(),
            "LIMITED-SERVICE: stopped"
        );
    }

    /// #323, §5.6.1.1: a completed registration resets the counter. With no
    /// user plane brought back, T3525 keeps running (Table 10.2.1).
    #[test]
    fn a_registration_accept_resets_the_attempt_counter() {
        let mut orch = registered_idle();
        for _ in 0..SR_ATTEMPT_LIMIT {
            unanswered_service_request_from_idle(&mut orch, ServiceType::Data);
        }
        assert!(orch.timers().t3525.is_running());
        orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 2);
        orch.handle_downlink(&acc);
        assert_eq!(orch.service_request_attempt_counter(), 0);
        assert!(orch.timers().t3525.is_running());
    }

    /// #323, Table 10.2.1: a Registration Accept that re-establishes the user
    /// plane the update asked for stops T3525; one that does not leaves it.
    #[test]
    fn a_registration_accept_restoring_the_user_plane_stops_t3525() {
        for (failed, stopped) in [(Some(0x0000), true), (Some(0x0002), false)] {
            let mut orch = idle_with_held_uplink();
            orch.timers.start(TIMER_T3525, true);
            orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
            assert_eq!(
                orch.registration_uplink_data_status,
                uplink_data_status(&[1])
            );
            let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
                SmsOverNasAllowed::NotAllowed,
                RegistrationResultValue::ThreeGppAccess,
            ));
            acc.tai_list = Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x01]);
            acc.pdu_session_reactivation_result = failed;
            let mut plain = Vec::new();
            acc.encode(&mut plain);
            orch.state_mut().switch_cm_state(CmState::Connected);
            orch.handle_downlink(&protect_downlink(&orch, &plain, 3));
            assert_eq!(
                !orch.timers().t3525.is_running(),
                stopped,
                "failed={failed:?}"
            );
        }
    }

    /// #323: T3525 expiry lets held uplink ask again.
    #[test]
    fn t3525_expiry_retries_held_uplink() {
        let mut orch = registered_idle();
        for _ in 0..SR_ATTEMPT_LIMIT {
            unanswered_service_request_from_idle(&mut orch, ServiceType::Data);
        }
        assert!(orch
            .start_service_request(ServiceType::Data, uplink_data_status(&[1]))
            .is_empty());
        orch.timers.stop(TIMER_T3525, true);
        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3525, true, 1));
        assert!(
            outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))),
            "{outs:?}"
        );
        assert_eq!(orch.pending_service_type, Some(ServiceType::Data));
    }

    /// #323, §5.6.1.1 / Table 10.2.1: 5GMM-DEREGISTERED resets the counter and
    /// stops T3525, noticed on the tick.
    #[test]
    fn deregistration_resets_the_attempt_counter() {
        let mut orch = registered_idle();
        for _ in 0..SR_ATTEMPT_LIMIT {
            unanswered_service_request_from_idle(&mut orch, ServiceType::Data);
        }
        assert_eq!(orch.service_request_attempt_counter(), SR_ATTEMPT_LIMIT);
        orch.state_mut()
            .switch_mm_state(MmSubState::DeregisteredNormalService);
        assert!(orch.state().is_deregistered());
        orch.tick();
        assert_eq!(orch.service_request_attempt_counter(), 0);
        assert!(!orch.timers().t3525.is_running());
    }

    /// A configured PDU session rejected #26 with no back-off, its UE wait
    /// over: a re-attempt is due (#379).
    fn sm_with_due_retry() -> crate::nas::sm::SmOrchestrator {
        use crate::nas::sm::{SmOrchestrator, SmOutput, SmSessionParams};
        use nextgsim_nas::ies::ie1::PayloadContainerType;
        use nextgsim_nas::messages::mm::DlNasTransport;
        use nextgsim_nas::messages::sm::{
            PduSessionEstablishmentReject, PduSessionTypeValue, SmCause, SscModeValue,
        };
        let mut sm = SmOrchestrator::new();
        let outs = sm.establish_default_sessions(&[SmSessionParams {
            session_type: PduSessionTypeValue::Ipv4,
            ssc_mode: SscModeValue::SscMode1,
            dnn: Some("internet".to_string()),
            s_nssai: Some(vec![0x01]),
            emergency: false,
            requested_5qi: None,
            subscription_index: 0,
        }]);
        let Some(SmOutput::SendNasPdu(ul)) = outs.first() else {
            panic!("an establishment request: {outs:?}");
        };
        let t = nextgsim_nas::messages::mm::UlNasTransport::decode(&mut &ul[3..]).unwrap();
        let (psi, pti) = (t.payload_container[1], t.payload_container[2]);
        let mut rej = Vec::new();
        PduSessionEstablishmentReject::new(psi, pti, SmCause::InsufficientResources)
            .encode(&mut rej);
        let mut dl = DlNasTransport::new(PayloadContainerType::N1SmInformation, rej);
        dl.pdu_session_id = Some(psi);
        sm.handle_dl_nas_transport(&dl);
        sm.end_retry_waits_for_test();
        assert!(sm.has_due_retry());
        sm
    }

    /// Whether `outs` carries a PDU SESSION ESTABLISHMENT REQUEST.
    fn carries_establishment_request(outs: &[crate::nas::sm::SmOutput]) -> bool {
        outs.iter().any(|o| match o {
            crate::nas::sm::SmOutput::SendNasPdu(ul) => {
                nextgsim_nas::messages::mm::UlNasTransport::decode(&mut &ul[3..])
                    .is_ok_and(|t| t.payload_container.get(3) == Some(&0xC1))
            }
            _ => false,
        })
    }

    /// #379: a due re-attempt goes out at once on a NAS signalling connection;
    /// from 5GMM-IDLE the UE first sends a SERVICE REQUEST for signalling
    /// (TS 24.501 §5.6.1.2) and asks once the Service Accept brings it up.
    #[test]
    fn a_due_session_re_attempt_rides_a_signalling_connection() {
        use crate::nas::drive_session_retries;

        // Connected: straight out
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Connected);
        let mut sm = sm_with_due_retry();
        let (mm_outs, sm_outs) = drive_session_retries(&mut orch, &mut sm);
        assert!(mm_outs.is_empty(), "{mm_outs:?}");
        assert!(carries_establishment_request(&sm_outs), "{sm_outs:?}");
        assert!(!sm.has_pending_retry());

        // Idle: a signalling Service Request first, once
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.on_nas_signalling_connection_released();
        let mut sm = sm_with_due_retry();
        let (mm_outs, sm_outs) = drive_session_retries(&mut orch, &mut sm);
        assert!(sm_outs.is_empty(), "{sm_outs:?}");
        assert!(mm_outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))));
        assert_eq!(orch.pending_service_type, Some(ServiceType::Signalling));
        let (mm_outs, sm_outs) = drive_session_retries(&mut orch, &mut sm);
        assert!(
            mm_outs.is_empty() && sm_outs.is_empty(),
            "one request in flight"
        );

        // Service Accept: the session request goes out
        orch.state_mut().switch_cm_state(CmState::Connected);
        let mut plain = Vec::new();
        ServiceAccept::new().encode(&mut plain);
        orch.handle_downlink(&protect_downlink(&orch, &plain, 2));
        let (mm_outs, sm_outs) = drive_session_retries(&mut orch, &mut sm);
        assert!(mm_outs.is_empty(), "{mm_outs:?}");
        assert!(carries_establishment_request(&sm_outs), "{sm_outs:?}");
    }

    /// #608, the nextgcore #2309 / #601 live path: a protected SERVICE ACCEPT
    /// whose PDU session status IE marks the configured session inactive. The
    /// UE releases it locally (TS 24.501 §5.6.1.4.1) and, after its own short
    /// wait, asks for it again on the connection the Service Accept completed.
    /// Before #608 it stayed registered with no PDU session.
    #[test]
    fn a_service_accept_marking_a_configured_session_inactive_re_establishes_it_608() {
        use crate::nas::drive_session_retries;
        use crate::nas::sm::{SmOrchestrator, SmOutput, SmSessionParams};
        use nextgsim_nas::messages::sm::{PduSessionTypeValue, SscModeValue};

        let mut sm = SmOrchestrator::new();
        sm.establish_default_sessions(&[SmSessionParams {
            session_type: PduSessionTypeValue::Ipv4,
            ssc_mode: SscModeValue::SscMode1,
            dnn: Some("internet".to_string()),
            s_nssai: Some(vec![0x01]),
            emergency: false,
            requested_5qi: None,
            subscription_index: 0,
        }]);
        assert_eq!(sm.activate_pending_sessions_for_test(), vec![1]);

        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.on_nas_signalling_connection_released();
        orch.start_service_request(ServiceType::Data, uplink_data_status(&[1]));
        let mut accept = ServiceAccept::new();
        accept.pdu_session_status = Some(0x0000);
        let mut plain = Vec::new();
        accept.encode(&mut plain);
        let outs = orch.handle_downlink(&protect_downlink(&orch, &plain, 2));
        let (status, message) = outs
            .iter()
            .find_map(|o| match o {
                MmOutput::NetworkPduSessionStatus { status, message } => Some((*status, *message)),
                _ => None,
            })
            .expect("the PDU session status IE");
        assert_eq!(message, PduSessionStatusMessage::ServiceAccept);
        assert_eq!(
            sm.reconcile_pdu_session_status(status, message),
            vec![SmOutput::SessionReleased { psi: 1 }]
        );

        // Not at once ...
        let (mm_outs, sm_outs) = drive_session_retries(&mut orch, &mut sm);
        assert!(
            mm_outs.is_empty() && sm_outs.is_empty(),
            "{mm_outs:?} {sm_outs:?}"
        );
        // ... but after the UE's own wait, on the connection
        sm.end_retry_waits_for_test();
        let (mm_outs, sm_outs) = drive_session_retries(&mut orch, &mut sm);
        assert!(mm_outs.is_empty(), "{mm_outs:?}");
        assert!(carries_establishment_request(&sm_outs), "{sm_outs:?}");
        assert!(!sm.has_pending_retry());
    }

    /// #629 at the handler: a protected REGISTRATION ACCEPT (mobility
    /// registration update), SERVICE ACCEPT and SERVICE REJECT, each with a PDU
    /// session status IE that omits a session in every 5GSM state the UE holds
    /// one in (TS 24.501 §5.5.1.3.4 a), §5.6.1.4.1 a), §5.6.1.5 a)). PDU SESSION
    /// ACTIVE, MODIFICATION PENDING and INACTIVE PENDING are released locally;
    /// ACTIVE PENDING is kept, its establishment still in flight.
    #[test]
    fn a_status_ie_omitting_a_session_in_each_5gsm_state_keeps_the_pending_one_629() {
        use crate::nas::sm::{PsState, SmOrchestrator, SmOutput, SmSessionParams};
        use nextgsim_nas::messages::sm::{PduSessionTypeValue, SscModeValue};

        // PSI 5 is listed and has no session on the UE, so the bitmap is not
        // empty; PSIs 1-4 are omitted.
        const STATUS: u16 = 1 << 5;
        // (the message, a fn that delivers it and returns the outputs)
        type Delivery = (PduSessionStatusMessage, fn() -> Vec<MmOutput>);
        let deliveries: [Delivery; 3] = [
            (PduSessionStatusMessage::RegistrationAccept, || {
                let mut orch = establish_security_context();
                let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
                orch.handle_downlink(&acc);
                orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
                orch.state_mut().switch_cm_state(CmState::Connected);
                let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
                    SmsOverNasAllowed::NotAllowed,
                    RegistrationResultValue::ThreeGppAccess,
                ));
                acc.tai_list = Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x01]);
                acc.pdu_session_status = Some(STATUS);
                let mut plain = Vec::new();
                acc.encode(&mut plain);
                orch.handle_downlink(&protect_downlink(&orch, &plain, 2))
            }),
            (PduSessionStatusMessage::ServiceAccept, || {
                let mut orch = establish_security_context();
                let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
                orch.handle_downlink(&acc);
                orch.on_nas_signalling_connection_released();
                orch.start_service_request(ServiceType::Data, uplink_data_status(&[1]));
                let mut accept = ServiceAccept::new();
                accept.pdu_session_status = Some(STATUS);
                let mut plain = Vec::new();
                accept.encode(&mut plain);
                orch.handle_downlink(&protect_downlink(&orch, &plain, 2))
            }),
            (PduSessionStatusMessage::ServiceReject, || {
                let mut orch = connected_without_user_plane_with_sr_in_flight();
                reject_service_request_with(&mut orch, MmCause::ProtocolErrorUnspecified, 2, |r| {
                    r.pdu_session_status = Some(STATUS);
                })
            }),
        ];

        for (message, deliver) in deliveries {
            let params = SmSessionParams {
                session_type: PduSessionTypeValue::Ipv4,
                ssc_mode: SscModeValue::SscMode1,
                dnn: Some("internet".to_string()),
                s_nssai: Some(vec![0x01]),
                emergency: false,
                requested_5qi: None,
                subscription_index: 0,
            };
            let mut sm = SmOrchestrator::new();
            for _ in 0..3 {
                assert!(!sm.start_establishment(params.clone()).is_empty());
            }
            assert_eq!(sm.activate_pending_sessions_for_test(), vec![1, 2, 3]);
            assert!(!sm.start_modification(2).is_empty());
            assert!(!sm.start_release(3).is_empty());
            assert!(!sm.start_establishment(params).is_empty());
            let states =
                |sm: &SmOrchestrator| [1, 2, 3, 4].map(|psi| sm.session(psi).map(|s| s.state));
            assert_eq!(
                states(&sm),
                [
                    Some(PsState::Active),
                    Some(PsState::ModificationPending),
                    Some(PsState::InactivePending),
                    Some(PsState::ActivePending),
                ],
                "precondition"
            );

            let outs = deliver();
            assert!(
                outs.contains(&MmOutput::NetworkPduSessionStatus {
                    status: STATUS,
                    message
                }),
                "{message}: {outs:?}"
            );

            assert_eq!(
                sm.reconcile_pdu_session_status(STATUS, message),
                vec![
                    SmOutput::SessionReleased { psi: 1 },
                    SmOutput::SessionReleased { psi: 2 },
                    SmOutput::SessionReleased { psi: 3 },
                ],
                "{message}"
            );
            assert_eq!(
                states(&sm),
                [None, None, None, Some(PsState::ActivePending)],
                "{message}"
            );
        }
    }

    /// #426 review: during a registration or deregistration procedure
    /// (5GMM-REGISTERED-INITIATED / -DEREGISTERED-INITIATED) a 5GSM
    /// retransmission is held, though connected; once 5GMM-REGISTERED it goes.
    #[test]
    fn a_5gsm_retransmission_waits_out_a_registration_procedure() {
        use crate::nas::drive_sm_timers;
        use crate::nas::sm::{SmOrchestrator, SmOutput, SmSessionParams};
        use nextgsim_nas::messages::sm::{PduSessionTypeValue, SscModeValue};

        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Connected);
        let mut sm = SmOrchestrator::new();
        let outs = sm.start_establishment(SmSessionParams {
            session_type: PduSessionTypeValue::Ipv4,
            ssc_mode: SscModeValue::SscMode1,
            dnn: Some("internet".to_string()),
            s_nssai: None,
            emergency: false,
            requested_5qi: None,
            subscription_index: 0,
        });
        let Some(SmOutput::SendNasPdu(request)) = outs.first().cloned() else {
            panic!("an establishment request: {outs:?}");
        };
        for during in [
            MmSubState::RegisteredInitiated,
            MmSubState::DeregisteredInitiated,
        ] {
            orch.state_mut().switch_mm_state(during);
            sm.expire_procedure_timers_for_test();
            let (_, sm_outs) = drive_sm_timers(&mut orch, &mut sm);
            assert!(sm_outs.is_empty(), "{during:?}: held");
            orch.state_mut()
                .switch_mm_state(MmSubState::RegisteredNormalService);
            assert_eq!(
                crate::nas::flush_held_sm(&orch, &mut sm),
                vec![SmOutput::SendNasPdu(request.clone())],
                "after {during:?}"
            );
        }
    }

    /// #424 review: an emergency PDU session's retransmission in
    /// 5GMM-REGISTERED.LIMITED-SERVICE goes on the connection; in 5GMM-IDLE
    /// it is held and the UE asks for emergency services (§5.6.1.1).
    #[test]
    fn a_5gsm_retransmission_in_limited_service_is_not_held() {
        use crate::nas::drive_sm_timers;
        use crate::nas::sm::{SmOrchestrator, SmOutput, SmSessionParams};
        use nextgsim_nas::messages::sm::{PduSessionTypeValue, SscModeValue};

        // #424 review: connected in 5GMM-REGISTERED.LIMITED-SERVICE the
        // retransmission goes; only the lack of a connection holds it
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Connected);
        orch.state_mut()
            .switch_mm_state(MmSubState::RegisteredLimitedService);
        let mut sm = SmOrchestrator::new();
        sm.start_establishment(SmSessionParams {
            session_type: PduSessionTypeValue::Ipv4,
            ssc_mode: SscModeValue::SscMode1,
            dnn: None,
            s_nssai: None,
            emergency: true,
            requested_5qi: None,
            subscription_index: 0,
        });
        // A modification of the emergency session (an emergency
        // establishment's T3580 does not retransmit, §6.4.1.6 a))
        let psi = sm.activate_pending_sessions_for_test()[0];
        let outs = sm.start_modification(psi);
        let Some(SmOutput::SendNasPdu(request)) = outs.first().cloned() else {
            panic!("an emergency session's modification request: {outs:?}");
        };
        sm.expire_procedure_timers_for_test();
        let (mm_outs, sm_outs) = drive_sm_timers(&mut orch, &mut sm);
        assert!(mm_outs.is_empty());
        assert_eq!(sm_outs, vec![SmOutput::SendNasPdu(request)]);
        // Nor is another session's: only the lack of a connection holds it
        let mut other = SmOrchestrator::new();
        let outs = other.start_establishment(SmSessionParams {
            session_type: PduSessionTypeValue::Ipv4,
            ssc_mode: SscModeValue::SscMode1,
            dnn: Some("internet".to_string()),
            s_nssai: None,
            emergency: false,
            requested_5qi: None,
            subscription_index: 0,
        });
        let Some(SmOutput::SendNasPdu(other_request)) = outs.first().cloned() else {
            panic!("an establishment request: {outs:?}");
        };
        other.expire_procedure_timers_for_test();
        let (_, sm_outs) = drive_sm_timers(&mut orch, &mut other);
        assert_eq!(sm_outs, vec![SmOutput::SendNasPdu(other_request)]);

        // In 5GMM-IDLE it is held, and the UE asks for a connection for
        // emergency services, which LIMITED-SERVICE still allows (§5.6.1.1)
        orch.on_nas_signalling_connection_released();
        orch.state_mut()
            .switch_mm_state(MmSubState::RegisteredLimitedService);
        sm.expire_procedure_timers_for_test();
        let (mm_outs, sm_outs) = drive_sm_timers(&mut orch, &mut sm);
        assert!(sm_outs.is_empty(), "{sm_outs:?}");
        assert!(
            mm_outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))),
            "{mm_outs:?}"
        );
        assert_eq!(
            orch.pending_service_type,
            Some(ServiceType::EmergencyServices)
        );
    }

    /// #409 follow-up, TS 24.501 §5.6.1.1: a T3580 retransmission in
    /// 5GMM-IDLE is held, and the UE sends a SERVICE REQUEST for signalling
    /// for it (once); after the Service Accept the retransmission goes.
    #[test]
    fn a_5gsm_retransmission_from_idle_rides_a_signalling_connection() {
        use crate::nas::drive_sm_timers;
        use crate::nas::sm::{SmOrchestrator, SmOutput, SmSessionParams};
        use nextgsim_nas::messages::sm::{PduSessionTypeValue, SscModeValue};

        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Connected);
        let mut sm = SmOrchestrator::new();
        let outs = sm.establish_default_sessions(&[SmSessionParams {
            session_type: PduSessionTypeValue::Ipv4,
            ssc_mode: SscModeValue::SscMode1,
            dnn: Some("internet".to_string()),
            s_nssai: Some(vec![0x01]),
            emergency: false,
            requested_5qi: None,
            subscription_index: 0,
        }]);
        let Some(SmOutput::SendNasPdu(request)) = outs.first().cloned() else {
            panic!("an establishment request: {outs:?}");
        };

        // The connection goes before the answer; T3580 expires in 5GMM-IDLE
        orch.on_nas_signalling_connection_released();
        sm.expire_procedure_timers_for_test();
        let (mm_outs, sm_outs) = drive_sm_timers(&mut orch, &mut sm);
        assert!(
            sm_outs.is_empty(),
            "no UL NAS TRANSPORT from 5GMM-IDLE: {sm_outs:?}"
        );
        assert!(mm_outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))));
        assert_eq!(orch.pending_service_type, Some(ServiceType::Signalling));
        let (mm_outs, sm_outs) = drive_sm_timers(&mut orch, &mut sm);
        assert!(
            mm_outs.is_empty() && sm_outs.is_empty(),
            "one request in flight"
        );

        // RRC is up, but the Service Request is unanswered: not yet
        orch.state_mut().switch_cm_state(CmState::Connected);
        assert!(crate::nas::flush_held_sm(&orch, &mut sm).is_empty());
        let (_, sm_outs) = drive_sm_timers(&mut orch, &mut sm);
        assert!(
            sm_outs.is_empty(),
            "not before the Service Accept: {sm_outs:?}"
        );
        // The Service Accept: out at once, not on the next tick
        let mut plain = Vec::new();
        ServiceAccept::new().encode(&mut plain);
        orch.handle_downlink(&protect_downlink(&orch, &plain, 2));
        assert_eq!(
            crate::nas::flush_held_sm(&orch, &mut sm),
            vec![SmOutput::SendNasPdu(request)],
            "the retransmission, on the Service Accept"
        );
        let (mm_outs, sm_outs) = drive_sm_timers(&mut orch, &mut sm);
        assert!(mm_outs.is_empty() && sm_outs.is_empty(), "once");
    }

    /// #379, TS 24.501 §5.6.1.5 #22 / §5.6.1.7: a SERVICE REJECT #22 with T3346
    /// holds the re-attempt's signalling Service Request back until T3346
    /// expires; then the UE asks again.
    #[test]
    fn t3346_holds_a_session_re_attempt_until_it_expires() {
        use crate::nas::drive_session_retries;

        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.on_nas_signalling_connection_released();
        let mut sm = sm_with_due_retry();
        let (mm_outs, _) = drive_session_retries(&mut orch, &mut sm);
        assert!(!mm_outs.is_empty());
        reject_service_request(&mut orch, MmCause::Congestion, Some(0x05), 2);
        orch.on_nas_signalling_connection_released();
        assert!(orch.timers().t3346.is_running());
        for _ in 0..3 {
            let (mm_outs, sm_outs) = drive_session_retries(&mut orch, &mut sm);
            assert!(
                mm_outs.is_empty() && sm_outs.is_empty(),
                "barred under T3346"
            );
        }

        orch.timers.stop(TIMER_T3346, true);
        orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3346, true, 1));
        let (mm_outs, _) = drive_session_retries(&mut orch, &mut sm);
        assert!(
            mm_outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))),
            "T3346 over: the Service Request goes out: {mm_outs:?}"
        );
        assert_eq!(orch.pending_service_type, Some(ServiceType::Signalling));
    }

    /// #379: nothing is re-attempted while the UE is not in
    /// 5GMM-REGISTERED.NORMAL-SERVICE: deregistered, or connected with a
    /// registration update in progress.
    #[test]
    fn no_session_re_attempt_outside_normal_service() {
        let mut orch = new_orch();
        let mut sm = sm_with_due_retry();
        let (mm_outs, sm_outs) = crate::nas::drive_session_retries(&mut orch, &mut sm);
        assert!(mm_outs.is_empty() && sm_outs.is_empty());

        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Connected);
        orch.state_mut()
            .switch_mm_state(MmSubState::RegisteredInitiated);
        let (mm_outs, sm_outs) = crate::nas::drive_session_retries(&mut orch, &mut sm);
        assert!(mm_outs.is_empty() && sm_outs.is_empty(), "{sm_outs:?}");
        assert!(sm.has_due_retry(), "still due for later");
    }

    /// The complement: with no uplink held (the rejected request was signalling),
    /// T3346 expiry starts nothing.
    #[test]
    fn t3346_expiry_without_held_uplink_starts_nothing() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.on_nas_signalling_connection_released();
        assert!(!orch
            .start_service_request(ServiceType::Signalling, None)
            .is_empty());
        reject_service_request(&mut orch, MmCause::Congestion, Some(0x05), 2);
        orch.timers.stop(TIMER_T3346, true);
        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3346, true, 1));
        assert!(outs.is_empty(), "{outs:?}");
        assert!(!orch.timers().t3517.is_running());
    }

    /// #313 review: the end of the local backoff is noticed by the 1 s tick, once,
    /// and held uplink asks again then; a Service Accept ends the holding.
    #[test]
    fn the_end_of_the_backoff_starts_the_service_request_for_held_uplink() {
        let mut orch = connected_without_user_plane_with_sr_in_flight();
        reject_service_request(&mut orch, MmCause::ProtocolErrorUnspecified, None, 2);
        assert!(
            !orch
                .tick()
                .iter()
                .any(|o| matches!(o, MmOutput::SendNasPdu(_))),
            "not inside the backoff"
        );
        orch.sr_backoff_until = Some(std::time::Instant::now());
        let outs = orch.tick();
        assert!(
            outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))),
            "{outs:?}"
        );
        assert!(orch.sr_backoff_until.is_none(), "noticed once");
        assert_eq!(orch.sr_reject_count, 1, "the next backoff still doubles");

        let mut plain = Vec::new();
        ServiceAccept::new().encode(&mut plain);
        orch.handle_downlink(&protect_downlink(&orch, &plain, 3));
        assert!(orch.held_uplink_data_status.is_none());
    }

    /// A registered UE in 5GMM-IDLE that sent a data SERVICE REQUEST for
    /// held uplink on PSI 1 (#344).
    fn idle_with_data_service_request_in_flight() -> MmOrchestrator {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        // A PDU session, whose user plane goes with the connection (#601).
        orch.on_pdu_session_established(1);
        orch.on_nas_signalling_connection_released();
        let outs = orch.start_service_request(ServiceType::Data, uplink_data_status(&[1]));
        assert!(outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))));
        orch
    }

    fn sends_data_service_request(orch: &MmOrchestrator, outs: &[MmOutput]) -> bool {
        outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_)))
            && orch.pending_service_type == Some(ServiceType::Data)
            && orch.timers().t3517.is_running()
    }

    /// #344, §5.6.1.7 l): a data SERVICE REQUEST aborted by a release or by
    /// an RRC establishment failure is retried for the held uplink once the
    /// wait is over, with no new packet.
    #[test]
    fn an_aborted_data_service_request_is_retried_for_held_uplink() {
        for rrc_failure in [false, true] {
            let mut orch = idle_with_data_service_request_in_flight();
            if rrc_failure {
                orch.on_rrc_establishment_failure();
            } else {
                orch.state_mut().switch_cm_state(CmState::Connected);
                orch.on_nas_signalling_connection_released();
            }
            assert!(
                !orch.service_request_in_progress(),
                "rrc_failure={rrc_failure}"
            );
            let at = orch.sr_abort_retry_at.expect("a retry is scheduled");
            let wait = at.saturating_duration_since(std::time::Instant::now());
            assert!(wait <= SR_ABORT_RETRY_BASE, "{wait:?}");
            let early = orch.tick();
            assert!(
                !early.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))),
                "rrc_failure={rrc_failure}: not before the wait"
            );
            orch.sr_abort_retry_at = Some(std::time::Instant::now());
            let outs = orch.tick();
            assert!(
                sends_data_service_request(&orch, &outs),
                "rrc_failure={rrc_failure}: {outs:?}"
            );
            assert_eq!(orch.held_uplink_data_status, uplink_data_status(&[1]));
        }
    }

    /// #344: the retries are bounded and their wait doubles; a SERVICE ACCEPT
    /// starts the count again.
    #[test]
    fn aborted_service_request_retries_are_bounded() {
        let mut orch = idle_with_data_service_request_in_flight();
        for n in 0..SR_ABORT_RETRY_MAX {
            orch.on_rrc_establishment_failure();
            let at = orch.sr_abort_retry_at.expect("scheduled");
            let wait = at.saturating_duration_since(std::time::Instant::now());
            let expected = SR_ABORT_RETRY_BASE * (1 << n);
            assert!(
                wait <= expected && wait + std::time::Duration::from_millis(500) > expected,
                "retry {n}: {wait:?}"
            );
            orch.sr_abort_retry_at = Some(std::time::Instant::now());
            let outs = orch.tick();
            assert!(sends_data_service_request(&orch, &outs), "retry {n}");
        }
        orch.on_rrc_establishment_failure();
        assert!(
            orch.sr_abort_retry_at.is_none(),
            "bounded at {SR_ABORT_RETRY_MAX}"
        );

        // A new packet asks again; this time the network answers
        assert!(!orch
            .start_service_request(ServiceType::Data, uplink_data_status(&[1]))
            .is_empty());
        orch.state_mut().switch_cm_state(CmState::Connected);
        let mut plain = Vec::new();
        ServiceAccept::new().encode(&mut plain);
        orch.handle_downlink(&protect_downlink(&orch, &plain, 2));
        assert_eq!(orch.sr_abort_retries, 0);
    }

    /// #388 review: a Registration Accept that brings the held uplink's user
    /// plane back ends the abort retries; one that does not leaves them.
    #[test]
    fn a_registration_accept_restoring_the_user_plane_ends_the_abort_retries() {
        for (failed, ended) in [(Some(0x0000), true), (Some(0x0002), false)] {
            let mut orch = idle_with_data_service_request_in_flight();
            orch.on_rrc_establishment_failure();
            assert_eq!(orch.sr_abort_retries, 1);
            assert!(orch.sr_abort_retry_at.is_some());
            orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
            assert_eq!(
                orch.registration_uplink_data_status,
                uplink_data_status(&[1])
            );
            let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
                SmsOverNasAllowed::NotAllowed,
                RegistrationResultValue::ThreeGppAccess,
            ));
            acc.tai_list = Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x01]);
            acc.pdu_session_reactivation_result = failed;
            let mut plain = Vec::new();
            acc.encode(&mut plain);
            orch.state_mut().switch_cm_state(CmState::Connected);
            orch.handle_downlink(&protect_downlink(&orch, &plain, 2));
            assert_eq!(orch.sr_abort_retries == 0, ended, "failed={failed:?}");
            assert_eq!(orch.sr_abort_retry_at.is_none(), ended, "failed={failed:?}");
        }
    }

    /// #344: nothing is retried for a signalling request (no uplink held), or
    /// when the abort was a registration starting (its REGISTRATION REQUEST
    /// carries the Uplink data status itself, §5.5.1.3.2).
    #[test]
    fn no_abort_retry_without_held_uplink_or_for_a_registration() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.on_nas_signalling_connection_released();
        assert!(!orch
            .start_service_request(ServiceType::Signalling, None)
            .is_empty());
        orch.on_rrc_establishment_failure();
        assert!(orch.sr_abort_retry_at.is_none(), "signalling");

        let mut orch = idle_with_data_service_request_in_flight();
        orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
        assert!(!orch.service_request_in_progress());
        assert!(orch.sr_abort_retry_at.is_none(), "registration");
    }

    /// #313, §5.6.1.5 #28: restricted service area. The UE enters
    /// 5GMM-REGISTERED.NON-ALLOWED-SERVICE with 5U1 UPDATED; its sessions stay but
    /// their user plane cannot be activated, so uplink is held and only exempt
    /// requests (a paging response) may go out.
    #[test]
    fn a_restricted_service_area_reject_enters_non_allowed_service() {
        let mut orch = connected_without_user_plane_with_sr_in_flight();
        let outs = reject_service_request(&mut orch, MmCause::RestrictedServiceArea, None, 2);
        assert!(
            !outs.contains(&MmOutput::ReleasePduSessionsLocally),
            "#28 keeps the PDU sessions"
        );
        assert!(
            outs.is_empty(),
            "the registration waits for the release: {outs:?}"
        );
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredNonAllowedService
        );
        assert!(!orch.uplink_user_plane_ready());
        assert!(!orch.user_plane_reactivation_needed());
        assert!(orch
            .start_service_request(ServiceType::Data, uplink_data_status(&[1]))
            .is_empty());

        // §5.6.1.5 #28: once the N1 NAS signalling connection is released, a
        // registration for mobility and periodic update.
        let outs = orch.on_nas_signalling_connection_released();
        let pdu = first_sent_pdu(&outs);
        let (_outer, full) = open_registration_request(&orch, pdu);
        assert_eq!(
            full.registration_type.registration_type,
            RegistrationType::MobilityRegistrationUpdating
        );
        // §5.5.1.3.2 (#313 re-review): in a non-allowed area the UE "shall not
        // include the Uplink data status IE except for emergency services or
        // for high priority access".
        assert_eq!(full.uplink_data_status, None);
        assert_eq!(
            full.registration_type.follow_on_request_pending,
            FollowOnRequest::NoPending
        );
    }

    /// #313 re-review: a UE configured for high priority access does name its
    /// held uplink in the #28 update.
    #[test]
    fn a_high_priority_ue_names_held_uplink_in_the_update_after_28() {
        let mut orch = connected_without_user_plane_with_sr_in_flight();
        orch.high_priority_access = true;
        reject_service_request(&mut orch, MmCause::RestrictedServiceArea, None, 2);
        let outs = orch.on_nas_signalling_connection_released();
        let (_outer, full) = open_registration_request(&orch, first_sent_pdu(&outs));
        assert_eq!(full.uplink_data_status, uplink_data_status(&[1]));
        assert_eq!(
            full.registration_type.follow_on_request_pending,
            FollowOnRequest::Pending
        );
    }

    /// The UE held after another reject, now idle.
    fn idle_with_held_uplink() -> MmOrchestrator {
        let mut orch = connected_without_user_plane_with_sr_in_flight();
        reject_service_request(&mut orch, MmCause::ProtocolErrorUnspecified, None, 2);
        orch.on_nas_signalling_connection_released();
        assert_eq!(orch.held_uplink_data_status, uplink_data_status(&[1]));
        orch
    }

    /// #313 re-review, §5.5.1.3.2: a mobility update names the held session; a
    /// periodic one (case b, T3512 expiry in 5GMM-IDLE) never does.
    #[test]
    fn only_a_mobility_update_names_held_uplink() {
        for (reg_type, named) in [
            (RegistrationType::MobilityRegistrationUpdating, true),
            (RegistrationType::PeriodicRegistrationUpdating, false),
        ] {
            let mut orch = idle_with_held_uplink();
            let outs = orch.start_registration(reg_type);
            let (_outer, full) = open_registration_request(&orch, first_sent_pdu(&outs));
            assert_eq!(
                full.uplink_data_status.is_some(),
                named,
                "{reg_type:?}: {:?}",
                full.uplink_data_status
            );
        }
    }

    /// #313 re-review: a released session leaves the held status, and losing
    /// the registration clears it.
    #[test]
    fn held_uplink_is_cleared_by_release_and_deregistration() {
        let mut orch = idle_with_held_uplink();
        orch.on_pdu_session_released(1);
        assert_eq!(orch.held_uplink_data_status, None);
        let mut orch = idle_with_held_uplink();
        orch.delete_registration_context();
        assert_eq!(orch.held_uplink_data_status, None);
    }

    /// An Accept to an update that named held uplink but carries NO PDU session
    /// reactivation result re-established nothing (§5.5.1.3.4: the AMF includes
    /// the IE "to indicate the user-plane resources re-establishment result").
    /// The uplink stays held and, connected, the UE asks with a Service Request.
    #[test]
    fn an_accept_without_a_reactivation_result_restores_nothing() {
        let mut orch = idle_with_held_uplink();
        orch.sr_backoff_until = None;
        orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
        assert_eq!(
            orch.registration_uplink_data_status,
            uplink_data_status(&[1])
        );
        let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
            SmsOverNasAllowed::NotAllowed,
            RegistrationResultValue::ThreeGppAccess,
        ));
        acc.tai_list = Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x01]);
        let mut plain = Vec::new();
        acc.encode(&mut plain);
        orch.state_mut().switch_cm_state(CmState::Connected);
        let outs = orch.handle_downlink(&protect_downlink(&orch, &plain, 3));
        assert_eq!(
            orch.up_down,
            uplink_data_status_bit(1),
            "the user plane is still down"
        );
        assert_eq!(orch.held_uplink_data_status, uplink_data_status(&[1]));
        assert!(
            orch.timers().t3517.is_running(),
            "a Service Request asks for it: {outs:?}"
        );
    }

    /// #313 review, §5.5.1.3.4: the Registration Accept to an update that named
    /// held uplink brings its user plane back, unless the PDU session
    /// reactivation result marks the session as failed (bit set = failed).
    #[test]
    fn a_registration_accept_restores_the_user_plane_the_update_asked_for() {
        for (failed, restored) in [(Some(0x0000), true), (Some(0x0002), false)] {
            let mut orch = idle_with_held_uplink();
            orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
            assert_eq!(
                orch.registration_uplink_data_status,
                uplink_data_status(&[1])
            );
            let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
                SmsOverNasAllowed::NotAllowed,
                RegistrationResultValue::ThreeGppAccess,
            ));
            acc.tai_list = Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x01]);
            acc.pdu_session_reactivation_result = failed;
            let mut plain = Vec::new();
            acc.encode(&mut plain);
            orch.state_mut().switch_cm_state(CmState::Connected);
            orch.handle_downlink(&protect_downlink(&orch, &plain, 3));
            assert_eq!(orch.up_down == 0, restored, "failed={failed:?}");
            assert_eq!(
                orch.held_uplink_data_status,
                failed.filter(|f| *f != 0),
                "what failed is still held for a Service Request"
            );
        }
    }

    /// #331 review, §5.6.1.5 #22 / §5.6.1.7 c): "The service request procedure
    /// is started, if still necessary, when timer T3346 expires or is stopped."
    /// A Registration Accept stops T3346, and uplink still held then gets its
    /// Service Request. With nothing held, nothing is asked.
    #[test]
    fn a_registration_accept_that_stops_t3346_retries_held_uplink() {
        for held in [true, false] {
            let mut orch = connected_without_user_plane_with_sr_in_flight();
            reject_service_request(&mut orch, MmCause::Congestion, Some(0x05), 2);
            orch.on_nas_signalling_connection_released();
            assert!(orch.timers().t3346.is_running());
            if !held {
                orch.held_uplink_data_status = None;
            }
            let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
                SmsOverNasAllowed::NotAllowed,
                RegistrationResultValue::ThreeGppAccess,
            ));
            acc.tai_list = Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x01]);
            let mut plain = Vec::new();
            acc.encode(&mut plain);
            orch.state_mut().switch_cm_state(CmState::Connected);
            let outs = orch.handle_downlink(&protect_downlink(&orch, &plain, 3));
            assert!(!orch.timers().t3346.is_running(), "the Accept stops T3346");
            assert_eq!(
                orch.timers().t3517.is_running(),
                held,
                "held={held}: a Service Request after the Accept: {outs:?}"
            );
            if held {
                assert_eq!(orch.pending_service_type, Some(ServiceType::Data));
            }
        }
    }

    /// #313 review, §5.6.1.7 c) 4): the T3346 exemption belongs to a UE
    /// CONFIGURED for high priority access, whatever the request's service type.
    #[test]
    fn the_high_priority_exemption_follows_the_configuration() {
        for configured in [false, true] {
            let mut orch = connected_without_user_plane_with_sr_in_flight();
            orch.high_priority_access = configured;
            reject_service_request(&mut orch, MmCause::Congestion, Some(0x05), 2);
            assert!(orch.timers().t3346.is_running());
            let sent = !orch
                .start_service_request(ServiceType::Data, uplink_data_status(&[1]))
                .is_empty();
            assert_eq!(sent, configured, "configured={configured}");
        }
        let mut orch = connected_without_user_plane_with_sr_in_flight();
        reject_service_request(&mut orch, MmCause::Congestion, Some(0x05), 2);
        assert!(
            orch.start_service_request(ServiceType::HighPriorityAccess, None)
                .is_empty(),
            "the service type alone exempts nothing"
        );
    }

    /// #313, §5.6.1.5 #22: an UNPROTECTED congestion reject's T3346 value is not
    /// used; T3346 runs for a random 15-30 minutes (TS 24.008 default range).
    #[test]
    fn an_unprotected_congestion_reject_uses_the_default_t3346_range() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.on_nas_signalling_connection_released();
        assert!(!orch
            .start_service_request(ServiceType::Data, uplink_data_status(&[1]))
            .is_empty());
        let mut rej = ServiceReject::new(MmCause::Congestion);
        rej.t3346_value = Some(0x05); // 10 s, which must NOT be used
        let mut plain = Vec::new();
        rej.encode(&mut plain);
        orch.handle_downlink(&plain);
        assert!(orch.timers().t3346.is_running());
        let left = orch.timers().t3346.remaining();
        assert!((15 * 60 - 1..=30 * 60).contains(&left), "T3346 {left}s");
    }

    /// #313, §5.3.5: in NON-ALLOWED-SERVICE a paging response is still allowed.
    #[test]
    fn non_allowed_service_still_answers_paging() {
        let mut orch = connected_without_user_plane_with_sr_in_flight();
        reject_service_request(&mut orch, MmCause::RestrictedServiceArea, None, 2);
        assert!(!orch
            .start_service_request(ServiceType::MobileTerminatedServices, None)
            .is_empty());
    }

    /// #313: any other non-terminal reject (here #111) also leaves the user plane
    /// down. The UE does not re-ask on the very next packet -- that would loop the
    /// AMF through reject after reject -- but after a backoff that doubles per
    /// consecutive reject, and a Service Accept resets it.
    #[test]
    fn another_reject_keeps_the_user_plane_down_and_backs_off() {
        let mut orch = connected_without_user_plane_with_sr_in_flight();
        reject_service_request(&mut orch, MmCause::ProtocolErrorUnspecified, None, 2);
        assert!(orch.state().is_registered());
        assert!(!orch.uplink_user_plane_ready());
        assert!(!orch.user_plane_reactivation_needed(), "inside the backoff");
        let until = orch.sr_backoff_until.expect("a backoff");
        let first = until.saturating_duration_since(std::time::Instant::now());
        assert!(first <= SERVICE_REJECT_BACKOFF_BASE && first > SERVICE_REJECT_BACKOFF_BASE / 2);

        // Backoff over: the next uplink re-asks, and a second reject doubles it.
        orch.sr_backoff_until = Some(std::time::Instant::now());
        assert!(orch.user_plane_reactivation_needed());
        assert!(!orch
            .start_service_request(ServiceType::Data, uplink_data_status(&[1]))
            .is_empty());
        reject_service_request(&mut orch, MmCause::ProtocolErrorUnspecified, None, 3);
        let second = orch
            .sr_backoff_until
            .unwrap()
            .saturating_duration_since(std::time::Instant::now());
        assert!(second > SERVICE_REJECT_BACKOFF_BASE, "doubled: {second:?}");

        // A Service Accept ends the backoff and the user-plane gap.
        orch.sr_backoff_until = Some(std::time::Instant::now());
        orch.start_service_request(ServiceType::Data, uplink_data_status(&[1]));
        let mut plain = Vec::new();
        ServiceAccept::new().encode(&mut plain);
        orch.handle_downlink(&protect_downlink(&orch, &plain, 4));
        assert!(orch.uplink_user_plane_ready());
        assert_eq!(orch.sr_reject_count, 0);
        assert!(orch.sr_backoff_until.is_none());
    }

    /// #313: the causes that release the PDU sessions DO end the user-plane gap --
    /// there is nothing left to reactivate.
    #[test]
    fn a_reject_that_releases_the_sessions_clears_the_reactivation() {
        for cause in [MmCause::IllegalUe, MmCause::UeIdentityCannotBeDerived] {
            let mut orch = connected_without_user_plane_with_sr_in_flight();
            let outs = reject_service_request(&mut orch, cause, None, 2);
            assert!(
                outs.contains(&MmOutput::ReleasePduSessionsLocally),
                "{cause:?}: {outs:?}"
            );
            assert_eq!(orch.up_down, 0, "{cause:?}");
        }
    }

    // ---- #322: SERVICE REJECT cause by cause (TS 24.501 §5.6.1.5) ----

    /// The fixture's registration-area TAI: PLMN 999/70, TAC 1.
    const FIXTURE_TAI: [u8; 6] = [0x99, 0xF9, 0x07, 0x00, 0x00, 0x01];

    /// Deliver a protected SERVICE REJECT built by `build`.
    fn reject_service_request_with(
        orch: &mut MmOrchestrator,
        cause: MmCause,
        dl_count: u8,
        build: impl FnOnce(&mut ServiceReject),
    ) -> Vec<MmOutput> {
        let mut rej = ServiceReject::new(cause);
        build(&mut rej);
        let mut plain = Vec::new();
        rej.encode(&mut plain);
        let protected = protect_downlink(orch, &plain, dl_count);
        orch.handle_downlink(&protected)
    }

    /// #11 and #73: 5U3, the registration context and the equivalent PLMNs go,
    /// the PLMN is forbidden, 5GMM-DEREGISTERED.PLMN-SEARCH, PLMN selection, and
    /// the PDU sessions are released (DEREGISTERED holds none).
    #[test]
    fn a_plmn_not_allowed_service_reject_leaves_the_plmn() {
        for cause in [
            MmCause::PlmnNotAllowed,
            MmCause::ServingNetworkNotAuthorized,
        ] {
            let mut orch = connected_without_user_plane_with_sr_in_flight();
            orch.equivalent_plmns = vec![[0x00, 0xF1, 0x10]];
            let outs = reject_service_request(&mut orch, cause, None, 2);
            for want in [
                MmOutput::ReleasePduSessionsLocally,
                MmOutput::PlmnSearchNeeded,
                MmOutput::RegistrationFailed(cause),
            ] {
                assert!(
                    outs.contains(&want),
                    "{cause:?}: {want:?} missing from {outs:?}"
                );
            }
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::DeregisteredPlmnSearch,
                "{cause:?}"
            );
            assert_eq!(
                orch.state().update_status(),
                UpdateStatus::RoamingNotAllowed
            );
            assert!(orch.stored_guti().is_none() && orch.tai_list().is_none());
            assert!(orch.equivalent_plmns().is_empty(), "{cause:?}");
            assert_eq!(orch.forbidden_plmns(), &[orch.identity.plmn_bcd]);
            assert_eq!(orch.up_down, 0);
        }
    }

    /// §5.6.1.5: #11/#73 from an SNPN cell, and #74/#75 from a non-SNPN cell,
    /// are abnormal (§5.6.1.7 i): the UE stays registered.
    #[test]
    fn snpn_mismatched_causes_are_abnormal() {
        for (cause, snpn) in [
            (MmCause::PlmnNotAllowed, true),
            (MmCause::ServingNetworkNotAuthorized, true),
            (MmCause::TemporarilyNotAuthorizedForSnpn, false),
            (MmCause::PermanentlyNotAuthorizedForSnpn, false),
        ] {
            let mut orch = connected_without_user_plane_with_sr_in_flight();
            orch.identity.snpn_nid = snpn.then(|| "000000000001".to_string());
            let outs = reject_service_request(&mut orch, cause, None, 2);
            assert!(outs.is_empty(), "{cause:?}: {outs:?}");
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::RegisteredNormalService,
                "{cause:?}"
            );
            assert!(orch.stored_guti().is_some(), "{cause:?}");
            assert!(orch.forbidden_plmns().is_empty(), "{cause:?}");
            assert!(orch.sr_backoff_until.is_some(), "{cause:?}");
        }
    }

    /// #74/#75 from an SNPN cell: the SNPN is forbidden, DEREGISTERED.PLMN-SEARCH.
    #[test]
    fn an_snpn_not_authorized_service_reject_leaves_the_snpn() {
        for cause in [
            MmCause::TemporarilyNotAuthorizedForSnpn,
            MmCause::PermanentlyNotAuthorizedForSnpn,
        ] {
            let mut orch = connected_without_user_plane_with_sr_in_flight();
            orch.identity.snpn_nid = Some("000000000001".to_string());
            let outs = reject_service_request(&mut orch, cause, None, 2);
            assert!(outs.contains(&MmOutput::PlmnSearchNeeded), "{outs:?}");
            assert!(outs.contains(&MmOutput::ReleasePduSessionsLocally));
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::DeregisteredPlmnSearch
            );
            assert_eq!(
                (
                    orch.snpn_temporarily_forbidden,
                    orch.snpn_permanently_forbidden
                ),
                (
                    cause == MmCause::TemporarilyNotAuthorizedForSnpn,
                    cause == MmCause::PermanentlyNotAuthorizedForSnpn
                )
            );
            assert!(orch.stored_guti().is_none());
        }
    }

    /// #12: the current TAI goes on the "regional provision of service" list,
    /// the registration context goes, 5GMM-DEREGISTERED.LIMITED-SERVICE, and
    /// RRC is told the new list.
    #[test]
    fn a_tracking_area_not_allowed_service_reject_forbids_the_ta_and_deregisters() {
        let mut orch = connected_without_user_plane_with_sr_in_flight();
        let outs = reject_service_request(&mut orch, MmCause::TrackingAreaNotAllowed, None, 2);
        assert_eq!(orch.forbidden_tais_service(), &[FIXTURE_TAI]);
        assert!(orch.forbidden_tais_roaming().is_empty());
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredLimitedService
        );
        assert_eq!(
            orch.state().update_status(),
            UpdateStatus::RoamingNotAllowed
        );
        assert!(orch.stored_guti().is_none() && orch.tai_list().is_none());
        assert!(outs.contains(&MmOutput::ReleasePduSessionsLocally));
        assert!(outs.contains(&MmOutput::ForbiddenTaisChanged {
            roaming: vec![],
            service: vec![FIXTURE_TAI],
        }));
    }

    /// #13: REGISTERED.PLMN-SEARCH, the current TAI on the "roaming" list and out
    /// of the TAI list, PLMN selection. The 5G-GUTI and the PDU sessions stay;
    /// no normal Service Request goes out.
    #[test]
    fn a_roaming_not_allowed_in_ta_service_reject_keeps_the_registration() {
        let mut orch = connected_without_user_plane_with_sr_in_flight();
        let outs = reject_service_request(&mut orch, MmCause::RoamingNotAllowedInTa, None, 2);
        assert_eq!(orch.state().mm_substate(), MmSubState::RegisteredPlmnSearch);
        assert_eq!(
            orch.state().update_status(),
            UpdateStatus::RoamingNotAllowed
        );
        assert_eq!(orch.forbidden_tais_roaming(), &[FIXTURE_TAI]);
        assert!(orch.serving_tai_forbidden() || orch.serving_tai.is_none());
        assert!(orch.tai_list().is_none(), "its only TAI was removed");
        assert!(orch.stored_guti().is_some());
        assert!(outs.contains(&MmOutput::PlmnSearchNeeded), "{outs:?}");
        assert!(!outs.contains(&MmOutput::ReleasePduSessionsLocally));
        assert!(outs.contains(&MmOutput::ForbiddenTaisChanged {
            roaming: vec![FIXTURE_TAI],
            service: vec![],
        }));
        assert!(orch
            .start_service_request(ServiceType::Data, uplink_data_status(&[1]))
            .is_empty());
        assert!(orch
            .start_service_request(ServiceType::MobileTerminatedServices, None)
            .is_empty());
    }

    /// #13 removes only the current TAI: the rest of the registration area stays.
    #[test]
    fn a_roaming_not_allowed_in_ta_reject_removes_only_the_current_tai() {
        let mut orch = connected_without_user_plane_with_sr_in_flight();
        // Type 00, two TACs (1 and 2) of 999/70; camped in TAC 2.
        orch.tai_list = Some(vec![0x01, 0x99, 0xF9, 0x07, 0, 0, 1, 0, 0, 2]);
        let tac2 = [0x99, 0xF9, 0x07, 0, 0, 2];
        orch.set_serving_tai(tac2);
        reject_service_request(&mut orch, MmCause::RoamingNotAllowedInTa, None, 2);
        let list = orch.tai_list().expect("TAC 1 is left");
        assert_eq!(tai_list_entries(list), vec![FIXTURE_TAI]);
        assert_eq!(orch.forbidden_tais_roaming(), &[tac2]);
    }

    /// #15: REGISTERED.LIMITED-SERVICE, the current TAI on the "roaming" list.
    #[test]
    fn a_no_suitable_cells_service_reject_enters_limited_service() {
        let mut orch = connected_without_user_plane_with_sr_in_flight();
        let outs = reject_service_request(&mut orch, MmCause::NoSuitableCellsInTa, None, 2);
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredLimitedService
        );
        assert_eq!(orch.forbidden_tais_roaming(), &[FIXTURE_TAI]);
        assert!(orch.tai_list().is_none());
        assert!(orch.stored_guti().is_some());
        assert!(!outs.contains(&MmOutput::ReleasePduSessionsLocally));
        assert!(outs
            .iter()
            .any(|o| matches!(o, MmOutput::ForbiddenTaisChanged { .. })));
        assert!(orch
            .start_service_request(ServiceType::Data, uplink_data_status(&[1]))
            .is_empty());
    }

    /// #15 (Rel-19): the current TAI is NOT stored when the reject names the
    /// forbidden TAIs itself, or carries an integrity-protected access
    /// technology utilization control IE. The named TAIs are stored instead.
    #[test]
    fn a_no_suitable_cells_reject_naming_tais_does_not_forbid_the_current_one() {
        let other = [0x99, 0xF9, 0x07, 0x00, 0x00, 0x09];
        let mut orch = connected_without_user_plane_with_sr_in_flight();
        reject_service_request_with(&mut orch, MmCause::NoSuitableCellsInTa, 2, |r| {
            r.forbidden_tais_roaming = encode_tai_list(&[other]);
        });
        assert_eq!(orch.forbidden_tais_roaming(), &[other]);
        assert!(
            orch.tai_list().is_some(),
            "the current TAI stays in the list"
        );

        let mut orch = connected_without_user_plane_with_sr_in_flight();
        reject_service_request_with(&mut orch, MmCause::NoSuitableCellsInTa, 2, |r| {
            r.access_tech_utilization_control = Some(vec![0x01]);
        });
        assert!(orch.forbidden_tais_roaming().is_empty());
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredLimitedService
        );
    }

    /// §5.6.1.5, regardless of the cause: the forbidden-TAI IEs are stored, but
    /// only TAIs of the serving or an equivalent PLMN; the rest are ignored.
    /// Stored once, however often they are repeated.
    #[test]
    fn forbidden_tai_ies_are_stored_for_the_serving_and_equivalent_plmns_only() {
        let ours = [0x99, 0xF9, 0x07, 0x00, 0x00, 0x05];
        let equivalent = [0x00, 0xF1, 0x10, 0x00, 0x00, 0x05];
        let foreign = [0x21, 0xF3, 0x54, 0x00, 0x00, 0x05];
        let mut orch = connected_without_user_plane_with_sr_in_flight();
        orch.equivalent_plmns = vec![[0x00, 0xF1, 0x10]];
        let outs =
            reject_service_request_with(&mut orch, MmCause::ProtocolErrorUnspecified, 2, |r| {
                r.forbidden_tais_roaming = encode_tai_list(&[ours, foreign, ours]);
                r.forbidden_tais_service = encode_tai_list(&[equivalent]);
            });
        assert_eq!(orch.forbidden_tais_roaming(), &[ours]);
        assert_eq!(orch.forbidden_tais_service(), &[equivalent]);
        assert!(outs.contains(&MmOutput::ForbiddenTaisChanged {
            roaming: vec![ours],
            service: vec![equivalent],
        }));
        // The cause is still handled: #111 is abnormal.
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredNormalService
        );
    }

    /// #361 review, §5.6.1.5: the roaming list takes the IE's TAIs only when "the
    /// Access technology utilization control IE is not included in the SERVICE
    /// REJECT message"; the regional-provision list takes its TAIs regardless.
    #[test]
    fn an_atuc_ie_keeps_the_roaming_tais_out_of_the_list() {
        let ours = [0x99, 0xF9, 0x07, 0x00, 0x00, 0x05];
        let mut orch = connected_without_user_plane_with_sr_in_flight();
        reject_service_request_with(&mut orch, MmCause::ProtocolErrorUnspecified, 2, |r| {
            r.forbidden_tais_roaming = encode_tai_list(&[ours]);
            r.forbidden_tais_service = encode_tai_list(&[ours]);
            r.access_tech_utilization_control = Some(vec![0x01]);
        });
        assert!(orch.forbidden_tais_roaming().is_empty());
        assert_eq!(orch.forbidden_tais_service(), &[ours]);
    }

    /// #361 review, §5.6.1.5 #3/#6/#7: "shall enter the state
    /// 5GMM-DEREGISTERED.NO-SUPI".
    #[test]
    fn an_illegal_ue_service_reject_enters_no_supi() {
        for cause in [
            MmCause::IllegalUe,
            MmCause::IllegalMe,
            MmCause::FiveGsServicesNotAllowed,
        ] {
            let mut orch = connected_without_user_plane_with_sr_in_flight();
            reject_service_request(&mut orch, cause, None, 2);
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::DeregisteredNoSupi,
                "{cause:?}"
            );
        }
    }

    /// #361 review, §5.6.1.5 #10: only a mapped or partial native context is
    /// deleted. The 5G-GUTI and the full native context stay, so the new initial
    /// registration is GUTI-based and integrity protected.
    #[test]
    fn an_implicitly_deregistered_service_reject_keeps_the_guti() {
        let mut orch = connected_without_user_plane_with_sr_in_flight();
        let guti = orch.stored_guti.clone().expect("registered with a GUTI");
        let outs = reject_service_request(&mut orch, MmCause::ImplicitlyDeregistered, None, 2);
        assert_eq!(orch.stored_guti, Some(guti), "the 5G-GUTI stays");
        assert!(orch.sec.is_active(), "the full native context stays");
        let (_outer, full) = open_registration_request(&orch, first_sent_pdu(&outs));
        assert_eq!(
            full.registration_type.registration_type,
            RegistrationType::InitialRegistration
        );
        assert_eq!(
            full.mobile_identity.identity_type,
            MobileIdentityType::Guti,
            "a GUTI-based initial registration"
        );
    }

    /// #27: 5U3, REGISTERED.LIMITED-SERVICE, N1 mode disabled: no Service
    /// Request, no registration.
    #[test]
    fn an_n1_mode_not_allowed_service_reject_disables_n1_mode() {
        let mut orch = connected_without_user_plane_with_sr_in_flight();
        reject_service_request(&mut orch, MmCause::N1ModeNotAllowed, None, 2);
        assert!(orch.n1_mode_disabled);
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredLimitedService
        );
        assert_eq!(
            orch.state().update_status(),
            UpdateStatus::RoamingNotAllowed
        );
        assert!(orch
            .start_service_request(ServiceType::Data, uplink_data_status(&[1]))
            .is_empty());
        assert!(orch
            .start_registration(RegistrationType::MobilityRegistrationUpdating)
            .is_empty());
    }

    /// The causes §5.6.1.5 makes abnormal for this UE -- #31 (no CIoT support
    /// indicated), #72 (3GPP access), #76 (no CAG support), #77 (not wireline)
    /// -- and #62, which §5.6.1.5 does not list: 5GMM-REGISTERED, the
    /// registration kept, the local backoff.
    #[test]
    fn causes_that_are_abnormal_here_keep_the_ue_registered() {
        for cause in [
            MmCause::RedirectionToEpcRequired,
            MmCause::Non3gppAccessTo5gcnNotAllowed,
            MmCause::NotAuthorizedForCag,
            MmCause::WirelineAccessAreaNotAllowed,
            MmCause::NoNetworkSlicesAvailable,
        ] {
            let mut orch = connected_without_user_plane_with_sr_in_flight();
            let outs = reject_service_request(&mut orch, cause, None, 2);
            assert!(outs.is_empty(), "{cause:?}: {outs:?}");
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::RegisteredNormalService,
                "{cause:?}"
            );
            assert_eq!(
                orch.state().update_status(),
                UpdateStatus::Updated,
                "{cause:?}"
            );
            assert!(orch.stored_guti().is_some(), "{cause:?}");
            assert!(!orch.n1_mode_disabled, "{cause:?}");
            assert!(!orch.timers().t3517.is_running(), "{cause:?}");
            assert!(orch.sr_backoff_until.is_some(), "{cause:?}");
        }
    }

    /// §5.6.1.5: a SERVICE REJECT with #76 or #78 that is not integrity
    /// protected is discarded: T3517 keeps running, nothing changes.
    #[test]
    fn an_unprotected_service_reject_76_or_78_is_discarded() {
        for raw in [76u8, 78] {
            let mut orch = establish_security_context();
            let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
            orch.handle_downlink(&acc);
            orch.on_nas_signalling_connection_released();
            assert!(!orch
                .start_service_request(ServiceType::Data, uplink_data_status(&[1]))
                .is_empty());
            let mut plain = Vec::new();
            ServiceReject::new(MmCause::NotAuthorizedForCag).encode(&mut plain);
            plain[3] = raw;
            let outs = orch.handle_downlink(&plain);
            assert!(outs.is_empty(), "#{raw}: {outs:?}");
            assert!(orch.timers().t3517.is_running(), "#{raw}: not processed");
            assert!(orch.sr_backoff_until.is_none(), "#{raw}");
        }
    }

    /// The control: an unprotected reject with another cause on a new
    /// connection IS processed (§4.4.4.2), so the test above isolates #76/#78.
    #[test]
    fn an_unprotected_service_reject_with_another_cause_is_processed() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.on_nas_signalling_connection_released();
        orch.start_service_request(ServiceType::Data, uplink_data_status(&[1]));
        let mut plain = Vec::new();
        ServiceReject::new(MmCause::ProtocolErrorUnspecified).encode(&mut plain);
        orch.handle_downlink(&plain);
        assert!(!orch.timers().t3517.is_running());
    }

    /// §5.6.1.5: the PDU session status IE of an integrity-protected reject
    /// reaches the SM reconciliation; from an unprotected reject it is ignored.
    #[test]
    fn a_service_reject_pdu_session_status_is_used_only_when_protected() {
        let mut orch = connected_without_user_plane_with_sr_in_flight();
        let outs =
            reject_service_request_with(&mut orch, MmCause::ProtocolErrorUnspecified, 2, |r| {
                r.pdu_session_status = Some(0x0002);
            });
        assert!(
            outs.contains(&MmOutput::NetworkPduSessionStatus {
                status: 0x0002,
                message: PduSessionStatusMessage::ServiceReject,
            }),
            "{outs:?}"
        );

        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.on_nas_signalling_connection_released();
        orch.start_service_request(ServiceType::Data, uplink_data_status(&[1]));
        let mut rej = ServiceReject::new(MmCause::ProtocolErrorUnspecified);
        rej.pdu_session_status = Some(0x0000);
        let mut plain = Vec::new();
        rej.encode(&mut plain);
        let outs = orch.handle_downlink(&plain);
        assert!(
            !outs
                .iter()
                .any(|o| matches!(o, MmOutput::NetworkPduSessionStatus { .. })),
            "{outs:?}"
        );
    }

    /// #9 sets 5U2 NOT UPDATED (§5.6.1.5).
    #[test]
    fn a_ue_identity_cannot_be_derived_service_reject_sets_5u2() {
        let mut orch = connected_without_user_plane_with_sr_in_flight();
        reject_service_request(&mut orch, MmCause::UeIdentityCannotBeDerived, None, 2);
        assert_eq!(orch.state().update_status(), UpdateStatus::NotUpdated);
    }

    /// A registration reject's #12/#13/#15 also reach RRC cell selection, and a
    /// repeated reject does not duplicate the TAI.
    #[test]
    fn a_registration_reject_forbidding_a_ta_tells_rrc_once() {
        for already_stored in [false, true] {
            let mut orch = registered_orch();
            orch.current_tai = Some(FIXTURE_TAI);
            if already_stored {
                orch.forbidden_tais_roaming = vec![FIXTURE_TAI];
            }
            // A new connection, so the unprotected reject is accepted (§4.4.4.2).
            orch.on_nas_signalling_connection_released();
            orch.start_registration(RegistrationType::InitialRegistration);
            let outs = orch.handle_downlink(&build_registration_reject_pdu(
                MmCause::NoSuitableCellsInTa,
                None,
            ));
            assert_eq!(orch.forbidden_tais_roaming(), &[FIXTURE_TAI]);
            assert!(outs.contains(&MmOutput::ForbiddenTaisChanged {
                roaming: vec![FIXTURE_TAI],
                service: vec![],
            }));
        }
    }

    /// §9.11.3.9: every partial-list type expands to its TAIs, and the type-10
    /// re-encoding reads back the same.
    #[test]
    fn tai_list_entries_expand_every_partial_list_type() {
        let list = [
            // 00: 999/70, TACs 1 and 2
            0x01, 0x99, 0xF9, 0x07, 0, 0, 1, 0, 0, 2, //
            // 01: 001/01, three consecutive TACs from 0x10
            0x22, 0x00, 0xF1, 0x10, 0, 0, 0x10, //
            // 10: one PLMN+TAC pair
            0x40, 0x21, 0xF3, 0x54, 0, 1, 0,
        ];
        let entries = tai_list_entries(&list);
        assert_eq!(entries.len(), 6);
        assert_eq!(entries[1], [0x99, 0xF9, 0x07, 0, 0, 2]);
        assert_eq!(entries[4], [0x00, 0xF1, 0x10, 0, 0, 0x12]);
        assert_eq!(entries[5], [0x21, 0xF3, 0x54, 0, 1, 0]);
        let encoded = encode_tai_list(&entries).unwrap();
        assert_eq!(tai_list_entries(&encoded), entries);
        for t in &entries {
            assert!(tai_list_contains(&encoded, t));
        }
        assert_eq!(encode_tai_list(&[]), None);
        // 17 TAIs need two partial lists of at most 16.
        let many: Vec<[u8; 6]> = (0..17u8).map(|i| [0x99, 0xF9, 0x07, 0, 0, i]).collect();
        let encoded = encode_tai_list(&many).unwrap();
        assert_eq!(encoded[0], 0x4F);
        assert_eq!(tai_list_entries(&encoded), many);
        // A truncated list yields what parsed, and never panics.
        assert_eq!(tai_list_entries(&list[..12]).len(), 2);
        // A type-01 run cannot pass the 24-bit TAC space.
        assert_eq!(
            tai_list_entries(&[0x3F, 0x00, 0xF1, 0x10, 0xFF, 0xFF, 0xFE]).len(),
            2
        );
    }

    /// #51: a SERVICE ACCEPT carrying a PDU session status IE surfaces it, so the
    /// caller can locally release the sessions the network reports inactive
    /// (TS 24.501 §5.6.1.4.1 a)).
    ///
    /// Before this the handler took no message bytes at all, so the decoded IE
    /// was unreachable — which is why the assertion is on the emitted output and
    /// not on a flag: the output is the only thing that can reach the SM
    /// orchestrator.
    #[test]
    fn a_service_accept_surfaces_the_network_pdu_session_status() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Idle);
        orch.start_service_request(ServiceType::Data, uplink_data_status(&[1]));

        // PSI 1 active, PSI 3 NOT: a UE holding both must release 3.
        let mut accept = ServiceAccept::new();
        accept.pdu_session_status = Some(0x0002);
        let mut plain = Vec::new();
        accept.encode(&mut plain);
        let outs = orch.handle_downlink(&protect_downlink(&orch, &plain, 2));

        assert!(
            outs.contains(&MmOutput::NetworkPduSessionStatus {
                status: 0x0002,
                message: PduSessionStatusMessage::ServiceAccept,
            }),
            "the PDU session status IE must reach the caller, got {outs:?}"
        );
        // The procedure itself still completed.
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredNormalService
        );
        assert!(!orch.timers().t3517.is_running(), "T3517 must be stopped");
    }

    /// #51: a SERVICE ACCEPT with no PDU session status IE reconciles nothing.
    ///
    /// The negative case matters here: emitting a zero bitmap for an absent IE
    /// would read as "the network says every session is inactive" and release
    /// every session the UE holds.
    #[test]
    fn a_service_accept_without_the_ie_reconciles_nothing() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Idle);
        orch.start_service_request(ServiceType::Data, None);

        let mut plain = Vec::new();
        ServiceAccept::new().encode(&mut plain);
        let outs = orch.handle_downlink(&protect_downlink(&orch, &plain, 2));

        assert!(
            !outs
                .iter()
                .any(|o| matches!(o, MmOutput::NetworkPduSessionStatus { .. })),
            "an absent IE must produce no reconciliation, got {outs:?}"
        );
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredNormalService,
            "the Service Accept is still accepted"
        );
    }

    /// #51: a REGISTRATION ACCEPT carrying a PDU session status IE surfaces it
    /// too (TS 24.501 §5.5.1.3.4), and does so BEFORE `RegistrationSucceeded`.
    ///
    /// The ordering is load-bearing, not stylistic: the caller's
    /// `RegistrationSucceeded` arm establishes the configured default sessions
    /// only when `active_sessions()` is empty, so a reconciliation arriving after
    /// it would leave the stale sessions counted, and the UE would neither
    /// release them nor establish anything.
    #[test]
    fn a_registration_accept_surfaces_the_status_before_success() {
        let mut orch = establish_security_context();
        let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
            SmsOverNasAllowed::NotAllowed,
            RegistrationResultValue::ThreeGppAccess,
        ));
        acc.tai_list = Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x01]);
        acc.pdu_session_status = Some(0x0002);
        let mut plain = Vec::new();
        acc.encode(&mut plain);

        let outs = orch.handle_downlink(&protect_downlink(&orch, &plain, 1));

        let status_at = outs
            .iter()
            .position(|o| {
                matches!(
                    o,
                    MmOutput::NetworkPduSessionStatus {
                        status: 0x0002,
                        message: PduSessionStatusMessage::RegistrationAccept,
                    }
                )
            })
            .expect("the PDU session status IE must reach the caller");
        let success_at = outs
            .iter()
            .position(|o| matches!(o, MmOutput::RegistrationSucceeded))
            .expect("registration must still succeed");
        assert!(
            status_at < success_at,
            "reconciliation must precede RegistrationSucceeded, got {outs:?}"
        );
    }

    /// #317, TS 24.501 §5.6.1.2: a second trigger while a service request is in
    /// progress (T3517 running, SERVICE-REQUEST-INITIATED) sends nothing -- one
    /// SERVICE REQUEST PDU, one UL NAS COUNT, T3517 not restarted.
    #[test]
    fn two_triggers_send_one_service_request() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Idle);

        let first = orch.start_service_request(ServiceType::Data, uplink_data_status(&[1]));
        assert_eq!(first.len(), 1, "{first:?}");
        let count_after_first = orch.sec.uplink_count().to_u32();
        assert!(orch.service_request_in_progress());

        for _ in 0..10 {
            let again = orch.start_service_request(ServiceType::Data, uplink_data_status(&[1]));
            assert!(again.is_empty(), "no duplicate SERVICE REQUEST: {again:?}");
        }
        assert_eq!(
            orch.sec.uplink_count().to_u32(),
            count_after_first,
            "no UL NAS COUNT spent on duplicates"
        );
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::ServiceRequestInitiated
        );
    }

    /// #316, TS 24.501 §5.6.1.7: a lower-layer release before the Service Accept
    /// aborts the procedure -- T3517 stopped, 5GMM-REGISTERED -- so after the UE
    /// reconnects (here: an RLF and a mobility registration elsewhere) it can ask
    /// for its user plane at once instead of waiting out T3517.
    #[test]
    fn a_release_during_a_service_request_stops_t3517() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        // A PDU session, whose user plane goes with the connection (#601).
        orch.on_pdu_session_established(1);
        orch.state_mut().switch_cm_state(CmState::Idle);
        assert!(!orch
            .start_service_request(ServiceType::Data, uplink_data_status(&[1]))
            .is_empty());
        assert!(orch.timers().t3517.is_running());

        orch.on_nas_signalling_connection_released();

        assert!(!orch.timers().t3517.is_running(), "T3517 stopped");
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredNormalService
        );
        assert!(!orch.service_request_in_progress());
        // Reconnected without a user plane: a new Service Request may go out now.
        orch.state_mut().switch_cm_state(CmState::Connected);
        assert!(orch.user_plane_reactivation_needed());
        assert!(!orch
            .start_service_request(ServiceType::Data, uplink_data_status(&[1]))
            .is_empty());
    }

    /// #316, §5.6.1.7 l): an RRC establishment failure (the SERVICE REQUEST from
    /// CM-IDLE never got a connection) aborts the procedure too.
    #[test]
    fn an_rrc_establishment_failure_aborts_the_service_request() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Idle);
        assert!(!orch
            .start_service_request(ServiceType::Data, uplink_data_status(&[1]))
            .is_empty());
        orch.on_rrc_establishment_failure();
        assert!(!orch.timers().t3517.is_running());
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredNormalService
        );
        assert!(
            !orch
                .start_service_request(ServiceType::Data, uplink_data_status(&[1]))
                .is_empty(),
            "the next uplink may try again"
        );
    }

    /// #316, TS 24.501 §5.6.1.7: a mobility registration triggered while a service
    /// request is in progress aborts it and stops T3517; the registration runs
    /// under T3510.
    #[test]
    fn a_mobility_registration_stops_t3517() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Connected);
        assert!(!orch
            .start_service_request(ServiceType::Data, uplink_data_status(&[1]))
            .is_empty());
        assert!(orch.timers().t3517.is_running());

        let outs = orch.start_registration(RegistrationType::MobilityRegistrationUpdating);

        assert!(!outs.is_empty(), "the registration request is sent");
        assert!(!orch.timers().t3517.is_running(), "T3517 stopped");
        assert!(orch.timers().t3510.is_running());
        assert_eq!(orch.state().mm_substate(), MmSubState::RegisteredInitiated);
    }

    #[test]
    fn test_service_request_without_guti_refused() {
        let mut orch = establish_security_context();
        // Registered but no GUTI stored
        orch.state_mut()
            .switch_mm_state(MmSubState::RegisteredNormalService);
        let outs = orch.start_service_request(ServiceType::Data, None);
        assert!(outs.is_empty());
    }

    #[test]
    fn test_service_reject_implicit_dereg_triggers_reregistration() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.start_service_request(ServiceType::Data, None);

        let mut rej_pdu = Vec::new();
        ServiceReject::new(MmCause::ImplicitlyDeregistered).encode(&mut rej_pdu);
        let protected = protect_downlink(&orch, &rej_pdu, 2);
        let outs = orch.handle_downlink(&protected);
        // A new initial registration is initiated (§5.6.1.5 #10). The 5G-GUTI
        // and the full native security context stay (#361 review), so the
        // request is GUTI-based and integrity protected.
        let (_outer, full) = open_registration_request(&orch, first_sent_pdu(&outs));
        assert_eq!(
            full.registration_type.registration_type,
            RegistrationType::InitialRegistration
        );
        assert!(!orch.timers().t3517.is_running());
        assert!(orch.stored_guti().is_some());
    }

    /// nextgsim #286: an AMF that restarted knows nothing of the UE. The UE,
    /// CM-IDLE with a stored security context, sends a Service Request on a NEW
    /// NAS signalling connection; the AMF can only answer with an UNPROTECTED
    /// SERVICE REJECT #9. No secure exchange exists on this connection yet, so
    /// §4.4.4.2's allow-list applies, the reject is processed, and the UE
    /// re-registers from scratch (§5.6.1.5). The UE used to discard it and sit
    /// out T3517, never recovering.
    #[test]
    fn an_unprotected_service_reject_9_on_a_new_connection_triggers_reregistration() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        assert!(orch.stored_guti().is_some());
        orch.on_nas_signalling_connection_released();

        orch.start_service_request(ServiceType::Data, None);
        let mut rej_pdu = Vec::new();
        ServiceReject::new(MmCause::UeIdentityCannotBeDerived).encode(&mut rej_pdu);
        assert_eq!(rej_pdu[1] & 0x0F, 0, "sent in the clear");
        let outs = orch.handle_downlink(&rej_pdu);

        let pdu = first_sent_pdu(&outs);
        assert_eq!(pdu[2], u8::from(MmMessageType::RegistrationRequest));
        assert!(!orch.timers().t3517.is_running());
        assert!(orch.stored_guti().is_none());
        // 5GMM-DEREGISTERED holds no PDU sessions (§5.6.1.5): they are released
        // locally BEFORE the new registration, so the defaults come back after
        // its accept instead of lingering without an SM context at the new AMF.
        let release = outs
            .iter()
            .position(|o| *o == MmOutput::ReleasePduSessionsLocally);
        let send = outs
            .iter()
            .position(|o| matches!(o, MmOutput::SendNasPdu(_)));
        assert!(
            matches!((release, send), (Some(r), Some(s)) if r < s),
            "sessions released locally before the registration: {outs:?}"
        );
    }

    /// TS 24.501 §5.5.1.3.5: a MOBILITY registration rejected #9 (an AMF that
    /// restarted and lost the UE) deletes the 5G-GUTI, releases the PDU
    /// sessions locally and starts an initial registration with the SUCI. It
    /// used to be an abnormal failure: the same GUTI was retried five times,
    /// then T3502.
    #[test]
    fn a_mobility_registration_rejected_9_re_registers_from_scratch() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.on_nas_signalling_connection_released();
        orch.start_registration(RegistrationType::MobilityRegistrationUpdating);

        let rej = build_registration_reject_pdu(MmCause::UeIdentityCannotBeDerived, None);
        let outs = orch.handle_downlink(&rej);

        assert_eq!(
            outs.first(),
            Some(&MmOutput::ReleasePduSessionsLocally),
            "{outs:?}"
        );
        let pdu = first_sent_pdu(&outs);
        assert_eq!(pdu[2], u8::from(MmMessageType::RegistrationRequest));
        assert!(orch.stored_guti().is_none());
        assert!(
            !orch.timers().t3511.is_running(),
            "not the abnormal-case retry"
        );
    }

    /// The complement: on the connection where the secure exchange WAS
    /// established, the same unprotected reject is still discarded (§4.4.4.2).
    #[test]
    fn an_unprotected_service_reject_on_a_secured_connection_is_discarded() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        let mut rej_pdu = Vec::new();
        ServiceReject::new(MmCause::UeIdentityCannotBeDerived).encode(&mut rej_pdu);
        assert!(orch.handle_downlink(&rej_pdu).is_empty());
        assert!(orch.stored_guti().is_some());
    }

    #[test]
    fn test_deregistration_t3521_retransmission_and_exhaustion() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);

        let outs = orch.start_deregistration(false);
        assert_eq!(outs.len(), 1);
        assert!(orch.timers().t3521.is_running());

        // Retransmissions up to the limit
        for i in 1..MAX_DEREGISTRATION_ATTEMPTS {
            let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3521, true, i));
            assert_eq!(outs.len(), 1, "retransmission {i} expected");
        }
        // Exhaustion: local deregistration
        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(
            TIMER_T3521,
            true,
            MAX_DEREGISTRATION_ATTEMPTS,
        ));
        assert!(outs.is_empty());
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredNormalService
        );
    }

    #[test]
    fn test_deregistration_accept_stops_t3521() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.start_deregistration(false);
        assert!(orch.timers().t3521.is_running());

        let mut accept = Vec::new();
        nextgsim_nas::messages::mm::DeregistrationAcceptUeOriginating::new().encode(&mut accept);
        let protected = protect_downlink(&orch, &accept, 2);
        orch.handle_downlink(&protected);
        assert!(!orch.timers().t3521.is_running());
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredNormalService
        );
    }

    /// Issue #266: a switch-off de-registration gets no DEREGISTRATION ACCEPT
    /// (TS 24.501 §5.5.2.2.2), so the UE must not wait in
    /// 5GMM-DEREGISTERED-INITIATED -- and still REGISTERED -- for one.
    #[test]
    fn a_switch_off_deregistration_leaves_the_ue_deregistered_without_an_accept() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        assert!(orch.state().is_registered());

        let outs = orch.start_deregistration(true);
        assert_eq!(outs.len(), 1);
        assert!(matches!(outs[0], MmOutput::SendNasPdu(_)));
        assert!(!orch.timers().t3521.is_running(), "no answer is awaited");
        assert!(
            !orch.timers().t3512.is_running(),
            "no periodic registration update from a switched-off UE"
        );
        assert_eq!(orch.state().mm_substate(), MmSubState::Null);
        assert!(orch.state().is_deregistered());
    }

    /// The plain DEREGISTRATION REQUEST (UE originating) header: EPD, plain
    /// security header, message type 0x45.
    const DEREG_REQUEST_HEADER: [u8; 3] = [0x7E, 0x00, 0x45];

    /// Check `pdu`'s MAC under `orch`'s context at uplink NAS COUNT `count`, and
    /// return its security header type and its payload deciphered (as is when the
    /// header says it is not ciphered).
    fn opened_uplink(orch: &MmOrchestrator, pdu: &[u8], count: NasCount) -> (u8, Vec<u8>) {
        opened_uplink_under(orch.security_context(), pdu, count)
    }

    /// [`opened_uplink`] under `sec`: the context a request went out under,
    /// which a USIM removal then deletes (#686).
    fn opened_uplink_under(sec: &NasSecurityContext, pdu: &[u8], count: NasCount) -> (u8, Vec<u8>) {
        let mac = compute_nas_mac(
            sec.integrity_algorithm(),
            sec.keys().knas_int().expect("KNASint"),
            &count,
            NasDirection::Uplink,
            count.sqn,
            &pdu[7..],
        );
        assert_eq!(&pdu[2..6], &mac, "the uplink MAC verifies: {pdu:02x?}");
        assert_eq!(pdu[6], count.sqn, "the SQN is the uplink NAS COUNT's");
        let mut payload = pdu[7..].to_vec();
        if pdu[1] == u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered) {
            nas_cipher(
                sec.ciphering_algorithm(),
                sec.keys().knas_enc().expect("KNASenc"),
                &count,
                NAS_BEARER,
                NasDirection::Uplink,
                &mut payload,
            );
        }
        (pdu[1], payload)
    }

    /// A registered UE with an active NAS security context (NIA2/NEA2), in
    /// `cm` state.
    fn registered_ue_in(cm: CmState) -> MmOrchestrator {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        assert!(orch.state().is_registered());
        orch.state_mut().switch_cm_state(cm);
        orch
    }

    /// **#600**, TS 24.501 §4.4.6, TS 33.501 §6.4.6. From 5GMM-IDLE the
    /// DEREGISTRATION REQUEST is an initial NAS message. With a valid context it
    /// goes integrity protected but NOT ciphered (security header type 1), the
    /// whole message in clear: all its IEs are cleartext IEs, so there is no NAS
    /// message container. The AMF reads its 5GS mobile identity to find the UE.
    /// Sent ciphered (type 2), it was dropped as "Unhandled NAS message type
    /// 0xa3". Switch-off from 5GMM-IDLE is an initial NAS message too.
    ///
    /// REVERT-VERIFIED: with `protect_if_active`, this fails at "security header
    /// type 1".
    #[test]
    fn a_deregistration_request_from_5gmm_idle_is_integrity_protected_not_ciphered_600() {
        for switch_off in [false, true] {
            let mut orch = registered_ue_in(CmState::Idle);
            let count = *orch.security_context().uplink_count();
            let outs = orch.start_deregistration(switch_off);
            let pdu = first_sent_pdu(&outs);
            assert_eq!(
                pdu[1],
                u8::from(SecurityHeaderType::IntegrityProtected),
                "security header type 1 (switch_off={switch_off}): {pdu:02x?}"
            );
            let (_, plain) = opened_uplink(&orch, pdu, count);
            assert_eq!(
                &pdu[7..10],
                &DEREG_REQUEST_HEADER,
                "the message is in clear"
            );
            DeregistrationRequestUeOriginating::decode(&mut &plain[3..])
                .expect("a DEREGISTRATION REQUEST");
        }
    }

    /// **#600**, the other half. On an established NAS signalling connection
    /// (CM-CONNECTED) the DEREGISTRATION REQUEST is ciphered like any uplink
    /// message: security header type 2. It passed in the #1346 run, and must stay.
    ///
    /// REVERT-VERIFIED: protecting it with type 1 whatever the CM state fails at
    /// "security header type 2".
    #[test]
    fn a_deregistration_request_on_a_connection_is_ciphered_600() {
        let mut orch = registered_ue_in(CmState::Connected);
        let count = *orch.security_context().uplink_count();
        let outs = orch.start_deregistration(false);
        let pdu = first_sent_pdu(&outs);
        assert_eq!(
            pdu[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered),
            "security header type 2: {pdu:02x?}"
        );
        let (_, plain) = opened_uplink(&orch, pdu, count);
        assert_ne!(
            &pdu[7..10],
            &DEREG_REQUEST_HEADER,
            "the message is ciphered"
        );
        assert_eq!(&plain[..3], &DEREG_REQUEST_HEADER);
    }

    /// **#600**, TS 24.501 §4.4.4.3 f) and NOTE 2: with no valid 5G NAS security
    /// context the DEREGISTRATION REQUEST from 5GMM-IDLE goes plain (security
    /// header type 0), which the AMF may process.
    ///
    /// REVERT-VERIFIED: with type 1 whenever the UE is in 5GMM-IDLE, this fails
    /// at "security header type 0".
    #[test]
    fn a_deregistration_request_without_a_security_context_goes_plain_600() {
        let mut orch = registered_ue_in(CmState::Idle);
        orch.sec.reset();
        assert!(!orch.sec.is_active(), "precondition: no context");
        let outs = orch.start_deregistration(false);
        let pdu = first_sent_pdu(&outs);
        assert_eq!(
            pdu[1],
            u8::from(SecurityHeaderType::NotProtected),
            "security header type 0: {pdu:02x?}"
        );
        assert_eq!(&pdu[..3], &DEREG_REQUEST_HEADER);
        DeregistrationRequestUeOriginating::decode(&mut &pdu[3..])
            .expect("a DEREGISTRATION REQUEST");
    }

    /// **#600**: a T3521 retransmission is protected for the CM state it goes out
    /// in. From 5GMM-IDLE (T3521 expired before any connection came up) it is an
    /// initial NAS message again (type 1); on the connection, it is ciphered. The
    /// test sets the CM state directly: a release before the DEREGISTRATION
    /// ACCEPT aborts the procedure instead (TS 24.501 §5.5.2.2.6 a), #606;
    /// `a_lower_layer_release_before_the_accept_aborts_the_deregistration_606`).
    ///
    /// REVERT-VERIFIED: with `protect_if_active` in the T3521 arm, this fails at
    /// "the retransmission from 5GMM-IDLE".
    #[test]
    fn a_t3521_retransmission_is_protected_for_its_cm_state_600() {
        let mut orch = registered_ue_in(CmState::Connected);
        orch.start_deregistration(false);

        orch.state_mut().switch_cm_state(CmState::Idle);
        let count = *orch.security_context().uplink_count();
        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3521, true, 1));
        let pdu = first_sent_pdu(&outs);
        assert_eq!(
            pdu[1],
            u8::from(SecurityHeaderType::IntegrityProtected),
            "the retransmission from 5GMM-IDLE: {pdu:02x?}"
        );
        opened_uplink(&orch, pdu, count);

        orch.state_mut().switch_cm_state(CmState::Connected);
        let count = *orch.security_context().uplink_count();
        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3521, true, 2));
        let pdu = first_sent_pdu(&outs);
        assert_eq!(
            pdu[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered),
            "the retransmission on the connection: {pdu:02x?}"
        );
        let (_, plain) = opened_uplink(&orch, pdu, count);
        assert_eq!(&plain[..3], &DEREG_REQUEST_HEADER);
    }

    /// A registered UE with an active context whose NAS signalling connection was
    /// released, so the secure exchange of the old connection is gone (#603).
    fn registered_ue_after_release_603() -> MmOrchestrator {
        let mut orch = registered_ue_in(CmState::Connected);
        orch.on_nas_signalling_connection_released();
        assert!(orch.state().is_idle());
        assert!(orch.security_context().is_active(), "the context survives");
        orch
    }

    /// A 5GMM STATUS from the network, protected under `orch`'s context with
    /// downlink SQN `sqn`: ciphered (security header type 2) when `ciphered`,
    /// otherwise integrity protected only (type 1). The orchestrator hands it on
    /// as not handled, so it only shows what the security header does.
    fn network_status_603(orch: &MmOrchestrator, sqn: u8, ciphered: bool) -> Vec<u8> {
        let mut plain = Vec::new();
        FiveGMmStatus::new(MmCause::MessageTypeNonExistent).encode(&mut plain);
        if ciphered {
            return protect_downlink(orch, &plain, sqn);
        }
        let sec = orch.security_context();
        let count = sec.estimate_downlink_count(sqn);
        let mac = compute_nas_mac(
            sec.integrity_algorithm(),
            sec.keys().knas_int().unwrap(),
            &count,
            NasDirection::Downlink,
            sqn,
            &plain,
        );
        let mut out = vec![0x7E, u8::from(SecurityHeaderType::IntegrityProtected)];
        out.extend_from_slice(&mac);
        out.push(sqn);
        out.extend_from_slice(&plain);
        out
    }

    /// The next T3521 retransmission (expiry `n`): its security header type and
    /// its payload, deciphered when the header says it is ciphered.
    fn t3521_retransmission_603(orch: &mut MmOrchestrator, n: u32) -> (u8, Vec<u8>) {
        let count = *orch.security_context().uplink_count();
        let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3521, true, n));
        let pdu = first_sent_pdu(&outs).to_vec();
        opened_uplink(orch, &pdu, count)
    }

    /// **#603**, TS 24.501 §4.4.5: "The UE shall start the ciphering and
    /// deciphering of NAS messages when the secure exchange of NAS messages has
    /// been established for an N1 NAS signalling connection". The
    /// DEREGISTRATION REQUEST from 5GMM-IDLE opens a new connection (type 1,
    /// #600). T3521 expires before the AMF has sent anything on it, so the
    /// retransmission on that connection is integrity protected and NOT
    /// ciphered. Once a ciphered downlink message passes its integrity check
    /// (§4.4.2.5 a)), the next retransmission is ciphered.
    ///
    /// REVERT-VERIFIED: with `protect_if_active` ciphering whenever a context is
    /// active, this fails at "before the secure exchange".
    #[test]
    fn a_retransmission_before_the_secure_exchange_is_not_ciphered_603() {
        let mut orch = registered_ue_after_release_603();
        let pdu = first_sent_pdu(&orch.start_deregistration(false)).to_vec();
        assert_eq!(
            pdu[1],
            u8::from(SecurityHeaderType::IntegrityProtected),
            "the initial DEREGISTRATION REQUEST (#600)"
        );
        // The RRC connection the request opened is up (main.rs, RrcConnectionSetup).
        orch.state_mut().switch_cm_state(CmState::Connected);

        let (sht, plain) = t3521_retransmission_603(&mut orch, 1);
        assert_eq!(
            sht,
            u8::from(SecurityHeaderType::IntegrityProtected),
            "before the secure exchange: integrity protected, not ciphered"
        );
        assert_eq!(
            &plain[..3],
            &DEREG_REQUEST_HEADER,
            "the message is in clear"
        );

        let status = network_status_603(&orch, 2, true);
        assert!(matches!(
            orch.handle_downlink(&status)[..],
            [MmOutput::NotHandled(_)]
        ));
        let (sht, plain) = t3521_retransmission_603(&mut orch, 2);
        assert_eq!(
            sht,
            u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered),
            "after a ciphered downlink: ciphered"
        );
        assert_eq!(
            &plain[..3],
            &DEREG_REQUEST_HEADER,
            "deciphers to the request"
        );
    }

    /// **#603**, TS 24.501 §4.4.2.5 a): from 5GMM-IDLE the AMF re-establishes
    /// the secure exchange "by replying with a NAS message that is integrity
    /// protected and ciphered". A downlink message that is integrity protected
    /// but not ciphered does not establish it, so the uplink stays unciphered
    /// until one that is ciphered arrives. (Whether the UE processes such a
    /// message before the exchange is §4.4.4.2's question, #633: only if it is
    /// on the allow-list, which a 5GMM STATUS is not. This test does not assert
    /// it.)
    ///
    /// REVERT-VERIFIED: with every integrity-checked downlink establishing the
    /// exchange, this fails at "after an integrity-only downlink".
    #[test]
    fn an_integrity_only_downlink_does_not_start_ciphering_603() {
        let mut orch = registered_ue_after_release_603();
        orch.start_deregistration(false);
        orch.state_mut().switch_cm_state(CmState::Connected);

        let status = network_status_603(&orch, 2, false);
        orch.handle_downlink(&status);
        let (sht, _) = t3521_retransmission_603(&mut orch, 1);
        assert_eq!(
            sht,
            u8::from(SecurityHeaderType::IntegrityProtected),
            "after an integrity-only downlink: not ciphered"
        );

        let status = network_status_603(&orch, 3, true);
        orch.handle_downlink(&status);
        let (sht, plain) = t3521_retransmission_603(&mut orch, 2);
        assert_eq!(
            sht,
            u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered),
            "after a ciphered downlink: ciphered"
        );
        assert_eq!(&plain[..3], &DEREG_REQUEST_HEADER);
    }

    /// **#603**, TS 24.501 §4.4.2.5 b): a security mode control procedure on
    /// the new connection establishes the secure exchange too, so what the UE
    /// sends after the SECURITY MODE COMPLETE is ciphered under the new context.
    ///
    /// REVERT-VERIFIED: without `secure_exchange = true` on an accepted SECURITY
    /// MODE COMMAND, this fails at "after the security mode control procedure".
    #[test]
    fn a_security_mode_command_on_the_connection_starts_ciphering_603() {
        let mut orch = registered_ue_after_release_603();
        let pdu = first_sent_pdu(
            &orch.start_registration(RegistrationType::MobilityRegistrationUpdating),
        )
        .to_vec();
        assert_eq!(pdu[1], u8::from(SecurityHeaderType::IntegrityProtected));
        orch.state_mut().switch_cm_state(CmState::Connected);

        // A command about the context in use, at the network's next downlink
        // COUNT (#663). It was built at downlink COUNT 0, which the UE accepted
        // only because it reset the COUNTs for every command.
        let smc = smc_about_context_in_use_663(&orch, 2, 2);
        let complete = first_sent_pdu(&orch.handle_downlink(&smc)).to_vec();
        assert_eq!(complete[1], 0x04, "SECURITY MODE COMPLETE, new context");

        let mut status = Vec::new();
        FiveGMmStatus::new(MmCause::MessageTypeNonExistent).encode(&mut status);
        let count = *orch.security_context().uplink_count();
        let pdu = orch.protect_if_active(status.clone());
        let (sht, plain) = opened_uplink(&orch, &pdu, count);
        assert_eq!(
            sht,
            u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered),
            "after the security mode control procedure: ciphered"
        );
        assert_eq!(plain, status);
    }

    /// `plain` protected under `orch`'s context at downlink SQN `sqn` the way
    /// the network protects a message it does not cipher: integrity
    /// protected only, security header type 1 (#662).
    fn integrity_protected_662(orch: &MmOrchestrator, plain: &[u8], sqn: u8) -> Vec<u8> {
        let sec = orch.security_context();
        let count = sec.estimate_downlink_count(sqn);
        let mac = compute_nas_mac(
            sec.integrity_algorithm(),
            sec.keys().knas_int().expect("KNASint"),
            &count,
            NasDirection::Downlink,
            sqn,
            plain,
        );
        let mut out = vec![0x7E, u8::from(SecurityHeaderType::IntegrityProtected)];
        out.extend_from_slice(&mac);
        out.push(sqn);
        out.extend_from_slice(plain);
        out
    }

    /// **#662**, TS 24.501 §4.4.5: "Once the encryption of NAS messages has
    /// been started between the AMF and the UE, the receiver shall discard the
    /// unciphered NAS messages which shall have been ciphered". After the
    /// secure exchange, a downlink that is integrity protected but not
    /// ciphered (security header type 1) is discarded, and leaves the downlink
    /// COUNT. A 5GMM STATUS is not handed on, and a REGISTRATION ACCEPT does
    /// not complete a mobility registration update; the same messages ciphered
    /// are processed. Before the secure exchange of a new connection, type 1
    /// is still processed (§4.4.2.5 a)): an IDENTITY REQUEST for the SUCI,
    /// which is on the §4.4.4.2 list. Before, type 1 was processed after the
    /// exchange too.
    ///
    /// REVERT-VERIFIED: without the discard, this fails at "after the secure
    /// exchange: a type 1 5GMM STATUS is discarded".
    #[test]
    fn an_unciphered_downlink_after_the_secure_exchange_is_discarded_662() {
        let mut orch = registered_ue_in(CmState::Connected);
        assert!(orch.secure_exchange, "precondition: the secure exchange");
        let mut status = Vec::new();
        FiveGMmStatus::new(MmCause::MessageTypeNonExistent).encode(&mut status);
        let dl = *orch.security_context().downlink_count();
        let sqn = next_downlink_count_663(&orch).sqn;
        let outs = orch.handle_downlink(&integrity_protected_662(&orch, &status, sqn));
        assert!(
            outs.is_empty(),
            "after the secure exchange: a type 1 5GMM STATUS is discarded: {outs:?}"
        );
        assert_eq!(
            orch.security_context().downlink_count().to_u32(),
            dl.to_u32(),
            "after the secure exchange: the downlink COUNT is left"
        );
        let outs = orch.handle_downlink(&protect_downlink(&orch, &status, sqn));
        assert_eq!(
            outs,
            vec![MmOutput::NotHandled(status.clone())],
            "after the secure exchange: the same 5GMM STATUS, ciphered, is handed on"
        );

        let outs = orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
        assert!(!outs.is_empty(), "precondition: a REGISTRATION REQUEST");
        assert_eq!(
            orch.state().mm_state(),
            crate::nas::mm::state::MmState::RegisteredInitiated,
            "precondition"
        );
        let accept = build_registration_accept_pdu(true);
        let sqn = next_downlink_count_663(&orch).sqn;
        let outs = orch.handle_downlink(&integrity_protected_662(&orch, &accept, sqn));
        assert!(
            outs.is_empty(),
            "after the secure exchange: a type 1 REGISTRATION ACCEPT is discarded: {outs:?}"
        );
        assert_eq!(
            orch.state().mm_state(),
            crate::nas::mm::state::MmState::RegisteredInitiated,
            "after the secure exchange: a type 1 REGISTRATION ACCEPT completes nothing"
        );
        orch.handle_downlink(&protect_downlink(&orch, &accept, sqn));
        assert_eq!(
            orch.state().mm_state(),
            crate::nas::mm::state::MmState::Registered,
            "after the secure exchange: the same REGISTRATION ACCEPT, ciphered, completes it"
        );

        let mut orch = registered_ue_after_release_603();
        orch.state_mut().switch_cm_state(CmState::Connected);
        assert!(!orch.secure_exchange, "precondition: a new connection");
        let mut req = Vec::new();
        IdentityRequest::new(nextgsim_nas::ies::ie1::IdentityType::Suci).encode(&mut req);
        let sqn = next_downlink_count_663(&orch).sqn;
        let outs = orch.handle_downlink(&integrity_protected_662(&orch, &req, sqn));
        assert_eq!(
            outs,
            vec![MmOutput::NotHandled(req)],
            "before the secure exchange: a type 1 IDENTITY REQUEST is handed on"
        );
    }

    /// **#662**, TS 24.501 §4.4.3.3, §4.4.5: the security header type is
    /// outside the NAS-MAC, which covers the sequence number and the message
    /// (octets 7 to n). A ciphered downlink (type 2) rewritten on the way to
    /// type 1 still verifies. After the secure exchange it is discarded
    /// before its COUNT is taken, so the genuine message, which comes next
    /// at the same COUNT, is processed. Before, the rewritten message used up
    /// the COUNT and its ciphertext was read as a 5GMM message, and the
    /// genuine message was then discarded as a replay.
    ///
    /// REVERT-VERIFIED: without the discard, and with the discard after the
    /// COUNT is taken, this fails at "the rewritten message leaves the
    /// downlink COUNT".
    #[test]
    fn a_ciphered_downlink_rewritten_to_type_1_does_not_use_up_its_count_662() {
        let mut orch = registered_ue_in(CmState::Connected);
        let mut status = Vec::new();
        FiveGMmStatus::new(MmCause::MessageTypeNonExistent).encode(&mut status);
        let dl = *orch.security_context().downlink_count();
        let sqn = next_downlink_count_663(&orch).sqn;
        let genuine = protect_downlink(&orch, &status, sqn);
        let mut rewritten = genuine.clone();
        rewritten[1] = u8::from(SecurityHeaderType::IntegrityProtected);

        let outs = orch.handle_downlink(&rewritten);
        assert!(
            outs.is_empty(),
            "the rewritten message is discarded: {outs:?}"
        );
        assert_eq!(
            orch.security_context().downlink_count().to_u32(),
            dl.to_u32(),
            "the rewritten message leaves the downlink COUNT"
        );
        let outs = orch.handle_downlink(&genuine);
        assert_eq!(
            outs,
            vec![MmOutput::NotHandled(status)],
            "the genuine message is then processed"
        );
    }

    /// **#603** (review m2), TS 24.501 §4.4.2.5 a), §4.4.4.2: only a ciphered
    /// downlink that passes its integrity check AND is not a replay establishes
    /// the secure exchange. One with a corrupted MAC, and one replayed from the
    /// earlier connection, leave the T3521 retransmission unciphered; a fresh
    /// one then ciphers it, so the test is not vacuous.
    ///
    /// REVERT-VERIFIED: with the exchange set before the MAC and COUNT checks,
    /// this fails at "a bad MAC".
    #[test]
    fn a_forged_or_replayed_ciphered_downlink_does_not_start_ciphering_603() {
        let mut orch = registered_ue_in(CmState::Connected);
        // A ciphered downlink on the first connection, kept for the replay.
        let old = network_status_603(&orch, 2, true);
        orch.handle_downlink(&old);
        orch.on_nas_signalling_connection_released();
        orch.start_deregistration(false);
        orch.state_mut().switch_cm_state(CmState::Connected);

        let mut forged = network_status_603(&orch, 3, true);
        forged[2] ^= 0xFF;
        orch.handle_downlink(&forged);
        let (sht, _) = t3521_retransmission_603(&mut orch, 1);
        assert_eq!(
            sht,
            u8::from(SecurityHeaderType::IntegrityProtected),
            "a bad MAC does not establish the exchange"
        );

        orch.handle_downlink(&old);
        let (sht, _) = t3521_retransmission_603(&mut orch, 2);
        assert_eq!(
            sht,
            u8::from(SecurityHeaderType::IntegrityProtected),
            "a replay does not establish the exchange"
        );

        let fresh = network_status_603(&orch, 3, true);
        orch.handle_downlink(&fresh);
        let (sht, plain) = t3521_retransmission_603(&mut orch, 3);
        assert_eq!(
            sht,
            u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered),
            "a fresh ciphered downlink does"
        );
        assert_eq!(&plain[..3], &DEREG_REQUEST_HEADER);
    }

    /// The security header type of a 5GMM STATUS `orch` would send now, and
    /// the message it deciphers to (#603).
    fn status_uplink_603(orch: &mut MmOrchestrator) -> (u8, Vec<u8>) {
        let mut status = Vec::new();
        FiveGMmStatus::new(MmCause::MessageTypeNonExistent).encode(&mut status);
        let count = *orch.security_context().uplink_count();
        let pdu = orch.protect_if_active(status.clone());
        let (sht, plain) = opened_uplink(orch, &pdu, count);
        assert_eq!(plain, status, "the uplink carries the 5GMM STATUS");
        (sht, plain)
    }

    /// **#603** (review M1), TS 24.501 §5.3.1.4, §4.4.5: an RRC suspend does
    /// not end the N1 NAS signalling connection, so after the resume the UE
    /// still ciphers: a 5GMM STATUS and a REGISTRATION REQUEST from CM-CONNECTED
    /// go out with security header type 2, as before the suspend. Also after a
    /// second suspend before any downlink (an RNA update answered with another
    /// suspend). Before, the suspend cleared the exchange like a release did,
    /// and the uplink after the resume went out unciphered.
    ///
    /// REVERT-VERIFIED: with the suspend handled as a release (the exchange
    /// cleared), this fails at "after the resume"; without the second-suspend
    /// carry-over, at "after a second suspend".
    #[test]
    fn the_uplink_stays_ciphered_across_an_rrc_suspend_and_resume_603() {
        let ciphered = u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered);
        let mut orch = registered_ue_in(CmState::Connected);
        assert_eq!(status_uplink_603(&mut orch).0, ciphered, "precondition");

        orch.on_rrc_connection_suspended();
        assert!(orch.state().is_idle(), "the suspend is handled as before");
        orch.on_rrc_connection_resumed();
        assert!(!orch.state().is_idle());
        assert_eq!(status_uplink_603(&mut orch).0, ciphered, "after the resume");

        let count = *orch.security_context().uplink_count();
        let outs = orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
        let (sht, _) = opened_uplink(&orch, first_sent_pdu(&outs), count);
        assert_eq!(sht, ciphered, "the REGISTRATION REQUEST from CM-CONNECTED");

        let mut orch = registered_ue_in(CmState::Connected);
        orch.on_rrc_connection_suspended();
        orch.on_rrc_connection_suspended();
        orch.on_rrc_connection_resumed();
        assert_eq!(
            status_uplink_603(&mut orch).0,
            ciphered,
            "after a second suspend"
        );
    }

    /// **#603** (review M1): the exchange kept for a suspended connection goes
    /// with that connection. A release, a radio link failure, a failed resume
    /// or a new RRC connection (the resume fell back to a setup) all leave the
    /// next connection unciphered until the AMF re-establishes the exchange
    /// (§4.4.2.5). The positive control: an RRC re-establishment, which keeps
    /// the connection, keeps it ciphered.
    ///
    /// REVERT-VERIFIED: with the kept exchange outliving the suspended
    /// connection, this fails at each ending.
    #[test]
    fn a_suspended_exchange_does_not_outlive_its_connection_603() {
        let ciphered = u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered);
        let integrity = u8::from(SecurityHeaderType::IntegrityProtected);
        type Ending = fn(&mut MmOrchestrator);
        let endings: [(&str, Ending); 4] = [
            ("a release", |o| {
                o.on_nas_signalling_connection_released();
            }),
            ("a radio link failure", |o| {
                o.on_radio_link_failure();
            }),
            ("a failed resume", |o| o.on_rrc_establishment_failure()),
            ("a resume that fell back to a setup", |o| {
                o.on_rrc_connection_setup()
            }),
        ];
        for (ending, end) in endings {
            let mut orch = registered_ue_in(CmState::Connected);
            orch.on_rrc_connection_suspended();
            end(&mut orch);
            // Not even a resume indication brings it back now: it went with its
            // connection.
            orch.on_rrc_connection_resumed();
            assert_eq!(status_uplink_603(&mut orch).0, integrity, "{ending}");
            // Nor does the next connection have it.
            orch.on_rrc_connection_setup();
            assert_eq!(
                status_uplink_603(&mut orch).0,
                integrity,
                "{ending}, then a setup"
            );
        }

        let mut orch = registered_ue_in(CmState::Connected);
        orch.on_rrc_connection_setup();
        assert_eq!(
            status_uplink_603(&mut orch).0,
            ciphered,
            "an RRC re-establishment keeps the connection and its exchange"
        );
    }

    // ========================================================================
    // Integrity protected downlinks before the secure exchange (#633)
    // ========================================================================

    /// A registered UE with a context in use that has opened a new NAS
    /// signalling connection with a mobility registration update (an initial
    /// NAS message: security header type 1). The AMF has not established the
    /// secure exchange on it yet (§4.4.2.5) (#633).
    fn ue_on_an_unsecured_connection_633() -> MmOrchestrator {
        let mut orch = registered_ue_after_release_603();
        let outs = orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
        assert_eq!(
            first_sent_pdu(&outs)[1],
            u8::from(SecurityHeaderType::IntegrityProtected),
            "precondition: the REGISTRATION REQUEST is an initial NAS message"
        );
        orch.state_mut().switch_cm_state(CmState::Connected);
        assert!(!orch.secure_exchange, "precondition: no secure exchange");
        orch
    }

    /// `plain` as an AMF sends it integrity protected and not ciphered
    /// (security header type 1) under `orch`'s context in use at downlink SQN
    /// `sqn`, with its NAS-MAC corrupted when `bad_mac` (#633).
    fn integrity_only_downlink_633(
        orch: &MmOrchestrator,
        plain: &[u8],
        sqn: u8,
        bad_mac: bool,
    ) -> Vec<u8> {
        let sec = orch.security_context();
        let mut mac = compute_nas_mac(
            sec.integrity_algorithm(),
            sec.keys().knas_int().expect("KNASint"),
            &sec.estimate_downlink_count(sqn),
            NasDirection::Downlink,
            sqn,
            plain,
        );
        if bad_mac {
            mac[0] ^= 0xFF;
        }
        let mut out = vec![0x7E, u8::from(SecurityHeaderType::IntegrityProtected)];
        out.extend_from_slice(&mac);
        out.push(sqn);
        out.extend_from_slice(plain);
        out
    }

    /// IDENTITY REQUEST for `identity` (TS 24.501 §8.2.21). It is on the
    /// §4.4.4.2 allow-list for the SUCI only (a)).
    fn identity_request_633(identity: nextgsim_nas::ies::ie1::IdentityType) -> Vec<u8> {
        let mut pdu = Vec::new();
        IdentityRequest::new(identity).encode(&mut pdu);
        pdu
    }

    /// A DL NAS TRANSPORT carrying a PDU SESSION RELEASE COMMAND (#36) for
    /// PDU session 1: a message the UE forwards to the 5GSM entity, and not on
    /// the §4.4.4.2 allow-list.
    fn dl_nas_transport_633() -> Vec<u8> {
        let mut sm = Vec::new();
        nextgsim_nas::messages::sm::PduSessionReleaseCommand::new(
            1,
            0,
            nextgsim_nas::ies::ie3::SmCause::RegularDeactivation,
        )
        .encode(&mut sm);
        let mut dl = DlNasTransport::new(
            nextgsim_nas::ies::ie1::PayloadContainerType::N1SmInformation,
            sm,
        );
        dl.pdu_session_id = Some(1);
        let mut pdu = Vec::new();
        dl.encode(&mut pdu);
        pdu
    }

    /// **#633**, TS 24.501 §4.4.4.2: "Except the messages listed below, no NAS
    /// signalling messages shall be processed by the receiving 5GMM entity in
    /// the UE or forwarded to the 5GSM entity, unless the network has
    /// established secure exchange of 5GS NAS messages for the NAS signalling
    /// connection". A message that is integrity protected and not ciphered
    /// passes its check but does not establish the exchange (§4.4.2.5 a)), so
    /// it is held to the list like a plain one. An IDENTITY REQUEST for the
    /// SUCI (a)) is handed on to be answered; an IDENTITY REQUEST for the IMEI
    /// and a DL NAS TRANSPORT carrying a 5GSM message are discarded. Each of
    /// those is processed when it comes ciphered, which establishes the
    /// exchange, so the test is not vacuous. Before, every integrity protected
    /// message that passed its check was processed.
    ///
    /// REVERT-VERIFIED: with the allow-list applied to plain messages only,
    /// this fails at "IDENTITY REQUEST (IMEI): discarded".
    #[test]
    fn an_integrity_protected_message_off_the_allow_list_waits_for_the_secure_exchange_633() {
        use nextgsim_nas::ies::ie1::IdentityType;
        let cases = [
            (
                "IDENTITY REQUEST (SUCI)",
                identity_request_633(IdentityType::Suci),
                true,
            ),
            (
                "IDENTITY REQUEST (IMEI)",
                identity_request_633(IdentityType::Imei),
                false,
            ),
            ("DL NAS TRANSPORT", dl_nas_transport_633(), false),
        ];
        for (name, plain, allowed) in cases {
            let mut orch = ue_on_an_unsecured_connection_633();
            let pdu = integrity_only_downlink_633(&orch, &plain, 2, false);
            let outs = orch.handle_downlink(&pdu);
            if allowed {
                assert_eq!(
                    outs,
                    vec![MmOutput::NotHandled(plain.clone())],
                    "{name}: processed"
                );
                assert!(!orch.secure_exchange, "{name}: no exchange from it");
                continue;
            }
            assert!(outs.is_empty(), "{name}: discarded: {outs:?}");
            assert!(!orch.secure_exchange, "{name}: no exchange from it");
            let ciphered = protect_downlink(&orch, &plain, 3);
            assert_eq!(
                orch.handle_downlink(&ciphered),
                vec![MmOutput::NotHandled(plain.clone())],
                "{name}: processed once ciphered"
            );
            assert!(orch.secure_exchange, "{name}: ciphered, it established it");
        }
    }

    /// **#633**, with a bad MAC. Before the secure exchange §4.4.4.2 lets the
    /// UE process the listed messages "without integrity protection", and says
    /// nothing of an integrity protected one whose check fails. The AMF side
    /// (§4.4.4.3) has a paragraph processing its listed messages "even if the
    /// MAC included in the message fails the integrity check"; the UE side has
    /// none. So the UE goes on discarding a message whose MAC fails, listed or
    /// not, and its downlink COUNT does not move: the same IDENTITY REQUEST
    /// with the right MAC at the same SQN is then processed.
    ///
    /// REVERT-VERIFIED: with a message whose MAC fails handed to the allow-list
    /// like a plain one, this fails at "IDENTITY REQUEST (SUCI), bad MAC".
    #[test]
    fn an_integrity_protected_message_with_a_bad_mac_is_discarded_before_the_secure_exchange_633() {
        use nextgsim_nas::ies::ie1::IdentityType;
        for (name, plain) in [
            (
                "IDENTITY REQUEST (SUCI)",
                identity_request_633(IdentityType::Suci),
            ),
            ("DL NAS TRANSPORT", dl_nas_transport_633()),
        ] {
            let mut orch = ue_on_an_unsecured_connection_633();
            let forged = integrity_only_downlink_633(&orch, &plain, 2, true);
            let outs = orch.handle_downlink(&forged);
            assert!(outs.is_empty(), "{name}, bad MAC: {outs:?}");
            assert!(!orch.secure_exchange, "{name}, bad MAC");
        }

        let mut orch = ue_on_an_unsecured_connection_633();
        let plain = identity_request_633(IdentityType::Suci);
        let forged = integrity_only_downlink_633(&orch, &plain, 2, true);
        orch.handle_downlink(&forged);
        let good = integrity_only_downlink_633(&orch, &plain, 2, false);
        assert_eq!(
            orch.handle_downlink(&good),
            vec![MmOutput::NotHandled(plain)],
            "the right MAC at the same SQN"
        );
    }

    /// **#633**, the REGISTRATION ACCEPT of a mobility registration update from
    /// 5GMM-IDLE. The AMF re-establishes the secure exchange "by replying with
    /// a NAS message that is integrity protected and ciphered" (§4.4.2.5 a)).
    /// An accept that is integrity protected only does not, and REGISTRATION
    /// ACCEPT is not on the §4.4.4.2 list: it is discarded, nothing is sent and
    /// T3510 runs on. The same accept ciphered completes the update. Before,
    /// the integrity protected accept completed it on a connection the AMF had
    /// not secured.
    ///
    /// REVERT-VERIFIED: with the allow-list applied to plain messages only,
    /// this fails at "an integrity protected accept".
    #[test]
    fn an_integrity_protected_registration_accept_waits_for_the_secure_exchange_633() {
        let mut orch = ue_on_an_unsecured_connection_633();
        let accept = build_registration_accept_pdu(true);
        let substate = orch.state().mm_substate();

        let pdu = integrity_only_downlink_633(&orch, &accept, 2, false);
        let outs = orch.handle_downlink(&pdu);
        assert!(outs.is_empty(), "an integrity protected accept: {outs:?}");
        assert!(orch.timers().t3510.is_running(), "the update still waits");
        assert_eq!(orch.state().mm_substate(), substate);

        let outs = orch.handle_downlink(&protect_downlink(&orch, &accept, 3));
        assert!(!orch.timers().t3510.is_running(), "the ciphered accept");
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredNormalService
        );
        let complete = first_sent_pdu(&outs);
        assert_eq!(
            complete[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCiphered),
            "the REGISTRATION COMPLETE goes ciphered: {complete:02x?}"
        );
    }

    /// **#633** with **#619**: a SECURITY MODE COMMAND whose MAC fails on such
    /// a connection is rejected (§5.4.2.5) and establishes nothing. The
    /// SECURITY MODE REJECT goes integrity protected under the context in use
    /// and not ciphered (§4.4.5), and the allow-list stays in force: a DL NAS
    /// TRANSPORT under the context in use is discarded, an IDENTITY REQUEST for
    /// the SUCI is processed.
    ///
    /// REVERT-VERIFIED: with the allow-list applied to plain messages only,
    /// this fails at "the DL NAS TRANSPORT after the reject"; with the secure
    /// exchange set before the command's MAC check, at "the SECURITY MODE
    /// REJECT".
    #[test]
    fn a_rejected_security_mode_command_leaves_the_allow_list_in_force_633() {
        let mut orch = ue_on_an_unsecured_connection_633();
        let smc = build_protected_smc(&orch, 2, 2, Some([0xDE, 0xAD, 0xBE, 0xEF]));
        let outs = orch.handle_downlink(&smc);
        let reject = first_sent_pdu(&outs);
        assert_eq!(
            reject[1],
            u8::from(SecurityHeaderType::IntegrityProtected),
            "the SECURITY MODE REJECT: {reject:02x?}"
        );
        assert_eq!(
            reject[9],
            u8::from(MmMessageType::SecurityModeReject),
            "in clear"
        );
        assert!(!orch.secure_exchange);

        let dl = dl_nas_transport_633();
        let pdu = integrity_only_downlink_633(&orch, &dl, 2, false);
        let outs = orch.handle_downlink(&pdu);
        assert!(
            outs.is_empty(),
            "the DL NAS TRANSPORT after the reject: {outs:?}"
        );
        let id = identity_request_633(nextgsim_nas::ies::ie1::IdentityType::Suci);
        let pdu = integrity_only_downlink_633(&orch, &id, 3, false);
        assert_eq!(
            orch.handle_downlink(&pdu),
            vec![MmOutput::NotHandled(id)],
            "the IDENTITY REQUEST after the reject"
        );
    }

    /// A registered UE in `cm` that started a normal de-registration for `cause`
    /// and waits for the DEREGISTRATION ACCEPT (#606). The next downlink COUNT
    /// is 2.
    fn deregistering_ue_606(cm: CmState, cause: DeregistrationCause) -> MmOrchestrator {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(cm);
        let outs = orch.start_deregistration_for(cause);
        assert!(matches!(outs[..], [MmOutput::SendNasPdu(_)]), "{outs:?}");
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredInitiated
        );
        assert!(orch.timers().t3521.is_running());
        orch
    }

    fn t3521_expiry_606(orch: &mut MmOrchestrator, count: u32) -> Vec<MmOutput> {
        orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3521, true, count))
    }

    fn deregistration_accept_606(orch: &mut MmOrchestrator, dl_count: u8) -> Vec<MmOutput> {
        let mut accept = Vec::new();
        nextgsim_nas::messages::mm::DeregistrationAcceptUeOriginating::new().encode(&mut accept);
        let protected = protect_downlink(orch, &accept, dl_count);
        orch.handle_downlink(&protected)
    }

    /// **#606**, TS 24.501 §5.5.2.2.6 a) 2): a release of the N1 NAS signalling
    /// connection, a radio link failure, or a failure to establish the RRC
    /// connection, before the DEREGISTRATION ACCEPT, aborts a normal
    /// de-registration. T3521 stops and the UE enters 5GMM-DEREGISTERED, and
    /// no T3521 expiry retransmits the request. Before, the UE stayed in
    /// 5GMM-DEREGISTERED-INITIATED and retransmitted it.
    ///
    /// REVERT-VERIFIED: without the abort on a release, this fails at "aborted"
    /// for the release (and, with the abort after the radio link failure's
    /// recovery flag, at "arms no recovery update"); without it on an RRC
    /// establishment failure, at "aborted" for that case.
    #[test]
    fn a_lower_layer_release_before_the_accept_aborts_the_deregistration_606() {
        type Event = fn(&mut MmOrchestrator);
        let cases: [(&str, CmState, Event); 3] = [
            ("release", CmState::Connected, |o| {
                o.on_nas_signalling_connection_released();
            }),
            ("radio link failure", CmState::Connected, |o| {
                o.on_radio_link_failure();
            }),
            ("RRC establishment failure", CmState::Idle, |o| {
                o.on_rrc_establishment_failure()
            }),
        ];
        for (what, cm, event) in cases {
            let mut orch = deregistering_ue_606(cm, DeregistrationCause::ExplicitDeregistration);
            event(&mut orch);
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::DeregisteredNormalService,
                "{what}: aborted into 5GMM-DEREGISTERED"
            );
            assert!(orch.state().is_deregistered(), "{what}");
            assert!(!orch.timers().t3521.is_running(), "{what}: T3521 stopped");
            assert!(!orch.timers().t3512.is_running(), "{what}: T3512 stopped");
            assert!(
                !orch.connection_recovery_pending,
                "{what}: a de-registered UE arms no recovery update"
            );
            for count in 1..=MAX_DEREGISTRATION_ATTEMPTS {
                assert!(
                    t3521_expiry_606(&mut orch, count).is_empty(),
                    "{what}: no retransmission after the abort (expiry {count})"
                );
            }
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::DeregisteredNormalService,
                "{what}"
            );
        }
    }

    /// **#606**, TS 24.501 §5.5.2.2.6 a) 1): a de-registration for disabling
    /// 5GS services that a release aborts ends in 5GMM-NULL. A late
    /// DEREGISTRATION ACCEPT, or a stale T3521 expiry, then changes nothing.
    ///
    /// REVERT-VERIFIED: without the abort on a release, this fails at "aborted
    /// into 5GMM-NULL"; with every end in 5GMM-DEREGISTERED, at the same
    /// place; with the Accept acting with no de-registration in progress, at
    /// "a late Accept"; with T3521's fifth expiry acting with no
    /// de-registration in progress, at "a stale T3521 expiry".
    #[test]
    fn a_release_aborts_a_deregistration_disabling_5gs_into_5gmm_null_606() {
        let mut orch = deregistering_ue_606(CmState::Connected, DeregistrationCause::Disable5g);
        orch.on_nas_signalling_connection_released();
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::Null,
            "aborted into 5GMM-NULL"
        );
        assert!(!orch.timers().t3521.is_running(), "T3521 stopped");

        deregistration_accept_606(&mut orch, 2);
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::Null,
            "a late Accept"
        );
        assert!(t3521_expiry_606(&mut orch, MAX_DEREGISTRATION_ATTEMPTS).is_empty());
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::Null,
            "a stale T3521 expiry"
        );
    }

    /// **#606**, TS 24.501 §5.5.2.2.3 a): a de-registration for disabling 5GS
    /// services that completes also ends in 5GMM-NULL; a normal one in
    /// 5GMM-DEREGISTERED.
    #[test]
    fn a_completed_deregistration_disabling_5gs_enters_5gmm_null_606() {
        for (cause, end) in [
            (DeregistrationCause::Disable5g, MmSubState::Null),
            (
                DeregistrationCause::ExplicitDeregistration,
                MmSubState::DeregisteredNormalService,
            ),
        ] {
            let mut orch = deregistering_ue_606(CmState::Connected, cause);
            deregistration_accept_606(&mut orch, 2);
            assert_eq!(orch.state().mm_substate(), end, "{cause}");
            assert!(!orch.timers().t3521.is_running(), "{cause}");
        }
    }

    /// **#606**, TS 24.501 §5.5.2.2.6 c): with no release and no lower-layer
    /// failure, the procedure is still live. Here no connection came up, so
    /// each of the first four T3521 expiries retransmits the request, and the
    /// fifth aborts it: 5GMM-DEREGISTERED, or 5GMM-NULL when disabling 5GS
    /// services.
    #[test]
    fn t3521_expiry_with_no_connection_still_retransmits_606() {
        for (cause, end) in [
            (
                DeregistrationCause::ExplicitDeregistration,
                MmSubState::DeregisteredNormalService,
            ),
            (DeregistrationCause::Disable5g, MmSubState::Null),
        ] {
            let mut orch = deregistering_ue_606(CmState::Idle, cause);
            for count in 1..MAX_DEREGISTRATION_ATTEMPTS {
                let outs = t3521_expiry_606(&mut orch, count);
                assert!(
                    matches!(outs[..], [MmOutput::SendNasPdu(_)]),
                    "{cause}: expiry {count} retransmits: {outs:?}"
                );
                assert_eq!(
                    orch.state().mm_substate(),
                    MmSubState::DeregisteredInitiated
                );
            }
            assert!(t3521_expiry_606(&mut orch, MAX_DEREGISTRATION_ATTEMPTS).is_empty());
            assert_eq!(orch.state().mm_substate(), end, "{cause}: fifth expiry");
            assert!(!orch.timers().t3521.is_running(), "{cause}");
        }
    }

    /// **#606**: a switch-off has already left the UE in 5GMM-NULL, waiting for
    /// nothing (#266). A release, or a DEREGISTRATION ACCEPT the AMF should not
    /// send, does not move it to 5GMM-DEREGISTERED.
    ///
    /// REVERT-VERIFIED: with the Accept acting with no de-registration in
    /// progress, this fails at "an Accept".
    #[test]
    fn a_switch_off_is_not_undone_by_a_release_or_an_accept_606() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Connected);
        orch.start_deregistration(true);
        assert_eq!(orch.state().mm_substate(), MmSubState::Null);
        orch.on_nas_signalling_connection_released();
        assert_eq!(orch.state().mm_substate(), MmSubState::Null, "a release");
        deregistration_accept_606(&mut orch, 2);
        assert_eq!(orch.state().mm_substate(), MmSubState::Null, "an Accept");
    }

    /// A CONFIGURATION UPDATE COMMAND with "acknowledgement requested" and
    /// "registration requested" set (#610).
    const CONFIGURATION_UPDATE_COMMAND_610: [u8; 4] = [0x7E, 0x00, 0x54, 0xD3];
    /// An IDENTITY REQUEST for the SUCI (#610).
    const IDENTITY_REQUEST_610: [u8; 4] = [0x7E, 0x00, 0x5B, 0x01];

    /// A network-initiated DEREGISTRATION REQUEST, not "switch off" (#610).
    fn network_deregistration_610(
        access: nextgsim_nas::ies::ie1::DeRegistrationAccessType,
        rereg: nextgsim_nas::ies::ie1::ReRegistrationRequired,
    ) -> Vec<u8> {
        use nextgsim_nas::ies::ie1::{IeDeRegistrationType, SwitchOff};
        let mut req = Vec::new();
        nextgsim_nas::messages::mm::DeregistrationRequestUeTerminated::new(
            IeDeRegistrationType::new(access, rereg, SwitchOff::NormalDeRegistration),
        )
        .encode(&mut req);
        req
    }

    /// **#687**, TS 24.501 §5.5.2.2.1: a DEREGISTRATION REQUEST from a UE
    /// without a valid 5G-GUTI carries, decoded off the PDU sent:
    /// - a) T3519 not running, not a USIM removal: a fresh SUCI, stored, with
    ///   T3519 started;
    /// - b) T3519 running: the stored SUCI, for a USIM removal too, with
    ///   T3519 not restarted and the stored SUCI kept;
    /// - a USIM removal with T3519 not running, or a UE without a valid USIM:
    ///   the PEI, with no SUCI stored and T3519 not started.
    ///
    /// Before, every case sent `identity.suci`, stored it and restarted T3519.
    ///
    /// REVERT-VERIFIED: with the stored SUCI not reused this fails at
    /// "ExplicitDeregistration, T3519 running: the identity"; reused but with
    /// T3519 restarted, at "ExplicitDeregistration, T3519 running: T3519 not
    /// restarted"; with the PEI
    /// fallback off, at "UsimRemoval, T3519 not running: the identity"; with a
    /// fresh SUCI for a USIM removal, at the same; with `usim_invalid` not
    /// checked, at "ExplicitDeregistration, no valid USIM: the identity".
    #[test]
    fn a_deregistration_without_a_guti_follows_the_t3519_suci_rules_687() {
        use DeregistrationCause::{ExplicitDeregistration, SwitchOff, UsimRemoval};
        const STORED: [u8; 12] = [
            0x01, 0x09, 0xF9, 0x07, 0x00, 0xF0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x99,
        ];
        // DEFAULT_IMEISV "4370816125816151": type IMEISV (0b101), even.
        const PEI: [u8; 9] = [0x45, 0x73, 0x80, 0x61, 0x21, 0x85, 0x61, 0x51, 0xF1];
        let suci = test_identity().suci;
        // (cause, T3519 running with STORED, USIM valid, identity, stored after)
        type Case<'a> = (
            DeregistrationCause,
            bool,
            bool,
            MobileIdentityType,
            Option<&'a [u8]>,
        );
        let cases: [Case; 7] = [
            (
                ExplicitDeregistration,
                false,
                true,
                MobileIdentityType::Suci,
                Some(&suci),
            ),
            (
                SwitchOff,
                false,
                true,
                MobileIdentityType::Suci,
                Some(&suci),
            ),
            (
                ExplicitDeregistration,
                true,
                true,
                MobileIdentityType::Suci,
                Some(&STORED),
            ),
            (UsimRemoval, true, true, MobileIdentityType::Suci, None),
            (UsimRemoval, false, true, MobileIdentityType::ImeiSv, None),
            (
                ExplicitDeregistration,
                false,
                false,
                MobileIdentityType::ImeiSv,
                None,
            ),
            (
                ExplicitDeregistration,
                true,
                false,
                MobileIdentityType::Suci,
                Some(&STORED),
            ),
        ];
        for (cause, t3519, usim, identity_type, stored_after) in cases {
            let what = format!(
                "{cause:?}, {}",
                match (t3519, usim) {
                    (false, false) => "no valid USIM",
                    (true, false) => "no valid USIM, T3519 running",
                    (true, true) => "T3519 running",
                    (false, true) => "T3519 not running",
                }
            );
            let mut orch = establish_security_context();
            let acc = protect_downlink(&orch, &build_registration_accept_pdu(false), 1);
            orch.handle_downlink(&acc);
            assert!(
                orch.stored_guti().is_none(),
                "{what}: precondition: no 5G-GUTI"
            );
            orch.timers.stop(TIMER_T3519, true);
            orch.stored_suci = None;
            if t3519 {
                orch.store_suci_and_arm_t3519(STORED.to_vec());
                // Its interval spent: a restart would show in `remaining`.
                orch.timers.t3519.run_out_for_test();
            }
            orch.usim_invalid = !usim;
            let count = *orch.security_context().uplink_count();
            let sec = orch.security_context().clone();

            let outs = orch.start_deregistration_for(cause);

            let (_, plain) = opened_uplink_under(&sec, first_sent_pdu(&outs), count);
            let req = DeregistrationRequestUeOriginating::decode(&mut &plain[3..])
                .expect("a DEREGISTRATION REQUEST");
            let expected: &[u8] = match identity_type {
                MobileIdentityType::ImeiSv => &PEI,
                _ if t3519 => &STORED,
                _ => &suci,
            };
            assert_eq!(
                (
                    req.mobile_identity.identity_type,
                    req.mobile_identity.data.as_slice()
                ),
                (identity_type, expected),
                "{what}: the identity"
            );
            assert_eq!(
                orch.stored_suci.as_deref(),
                stored_after,
                "{what}: the stored SUCI"
            );
            if t3519 && cause != UsimRemoval {
                assert_eq!(
                    orch.timers.t3519.remaining(),
                    0,
                    "{what}: T3519 not restarted"
                );
            }
            if !t3519 && identity_type == MobileIdentityType::ImeiSv {
                assert!(!orch.timers.t3519.is_running(), "{what}: T3519 not started");
            }
        }
    }

    /// #686 self-review: with no registration to end and none in progress, a
    /// de-registration sends nothing and applies its cause locally:
    /// `disable-5g` and a switch-off enter 5GMM-NULL, `remove-sim` NO-SUPI and
    /// drops the USIM's 5GMM data, a normal one does nothing. 5GMM-NULL stays
    /// 5GMM-NULL. The CLI accepts `disable-5g` and `remove-sim` from
    /// 5GMM-DEREGISTERED; before, a DEREGISTRATION REQUEST went out from any
    /// state.
    ///
    /// REVERT-VERIFIED: without the local path this fails at "Disable5g: nothing
    /// sent"; without keeping 5GMM-NULL, at "in 5GMM-NULL: still NULL".
    #[test]
    fn a_deregistration_with_no_registration_applies_its_cause_locally_686() {
        use DeregistrationCause::{Disable5g, ExplicitDeregistration, SwitchOff, UsimRemoval};
        for (cause, end) in [
            (Disable5g, MmSubState::Null),
            (SwitchOff, MmSubState::Null),
            (UsimRemoval, MmSubState::DeregisteredNoSupi),
            (
                ExplicitDeregistration,
                MmSubState::DeregisteredNormalService,
            ),
        ] {
            // De-registered, but still holding the 5G-GUTI and the context
            // a normal de-registration leaves.
            let mut orch = registered_idle_updated();
            orch.state_mut()
                .switch_mm_state(MmSubState::DeregisteredNormalService);
            let outs = orch.start_deregistration_for(cause);
            assert!(
                !outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))),
                "{cause:?}: nothing sent: {outs:?}"
            );
            assert_eq!(orch.state().mm_substate(), end, "{cause:?}");
            assert!(!orch.timers().t3521.is_running(), "{cause:?}: no T3521");
            assert_eq!(orch.is_usim_invalid(), cause == UsimRemoval, "{cause:?}");
            assert_eq!(
                orch.stored_guti().is_none(),
                cause == UsimRemoval,
                "{cause:?}: the 5G-GUTI goes with the USIM only"
            );
        }

        let mut orch = registered_idle_updated();
        orch.start_deregistration_for(SwitchOff);
        assert_eq!(orch.state().mm_substate(), MmSubState::Null);
        let outs = orch.start_deregistration_for(UsimRemoval);
        assert!(!outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))));
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::Null,
            "in 5GMM-NULL: still NULL"
        );
        assert!(orch.is_usim_invalid() && orch.stored_guti().is_none());
        orch.enable_5gs_services();
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredNoSupi,
            "enabled without a USIM: NO-SUPI"
        );
    }

    /// TS 24.501 §5.5.1.2.2 (the registration sibling of #687): a REGISTRATION
    /// REQUEST from a UE without a valid 5G-GUTI carries the stored SUCI while
    /// T3519 runs, leaving the SUCI and T3519 as they are; with T3519 not
    /// running, a fresh SUCI, stored, with T3519 started.
    ///
    /// REVERT-VERIFIED: with the stored SUCI not reused this fails at "T3519
    /// running: the stored SUCI".
    #[test]
    fn a_registration_without_a_guti_reuses_the_suci_while_t3519_runs_687() {
        const STORED: [u8; 12] = [
            0x01, 0x09, 0xF9, 0x07, 0x00, 0xF0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x99,
        ];
        let mut orch = new_orch();
        orch.store_suci_and_arm_t3519(STORED.to_vec());
        orch.timers.t3519.run_out_for_test();
        let outs = orch.start_registration(RegistrationType::InitialRegistration);
        let pdu = first_sent_pdu(&outs).to_vec();
        let (_, req) = open_registration_request(&orch, &pdu);
        assert_eq!(
            (
                req.mobile_identity.identity_type,
                req.mobile_identity.data.as_slice()
            ),
            (MobileIdentityType::Suci, STORED.as_slice()),
            "T3519 running: the stored SUCI"
        );
        assert_eq!(orch.stored_suci.as_deref(), Some(STORED.as_slice()));
        assert_eq!(orch.timers.t3519.remaining(), 0, "T3519 not restarted");

        let mut orch = new_orch();
        let outs = orch.start_registration(RegistrationType::InitialRegistration);
        let pdu = first_sent_pdu(&outs).to_vec();
        let (_, req) = open_registration_request(&orch, &pdu);
        let suci = test_identity().suci;
        assert_eq!(
            req.mobile_identity.data, suci,
            "T3519 not running: a fresh SUCI"
        );
        assert_eq!(orch.stored_suci.as_deref(), Some(suci.as_slice()), "stored");
        assert!(orch.timers.t3519.remaining() > 0, "T3519 started");
    }

    /// **#610**, TS 24.501 §5.5.2.2.2: on the DEREGISTRATION ACCEPT the UE stops
    /// T3519 and deletes the SUCI it stored for a request sent with no valid
    /// 5G-GUTI. Before, both outlived the de-registration.
    ///
    /// REVERT-VERIFIED: without the T3519 stop on the Accept, this fails at
    /// "T3519 stopped"; without the SUCI deletion, at "the stored SUCI deleted".
    #[test]
    fn a_deregistration_accept_stops_t3519_and_deletes_the_suci_610() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(false), 1);
        orch.handle_downlink(&acc);
        assert!(orch.stored_guti().is_none(), "precondition: no 5G-GUTI");
        orch.state_mut().switch_cm_state(CmState::Connected);
        orch.start_deregistration(false);
        assert_eq!(
            orch.timers().is_running(TIMER_T3519),
            Some(true),
            "the request went with the SUCI"
        );
        assert!(orch.stored_suci.is_some());

        deregistration_accept_606(&mut orch, 2);
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredNormalService,
            "completed"
        );
        assert_eq!(
            orch.timers().is_running(TIMER_T3519),
            Some(false),
            "T3519 stopped"
        );
        assert!(orch.stored_suci.is_none(), "the stored SUCI deleted");
    }

    /// **#610**, TS 24.501 §5.5.2.2.6 d), normal de-registration: a network
    /// DEREGISTRATION REQUEST before the Accept is handled as §5.5.2.3.2 says,
    /// and it ends the UE's own procedure: T3521 stops. With "re-registration
    /// required", for the access the UE named (3GPP) or for both, the UE starts
    /// no initial registration, at once or on the release. One for non-3GPP
    /// access only leaves the UE's own de-registration running. The UE's own
    /// cause still decides where a Disable5g one ends (5GMM-NULL,
    /// §5.1.3.2.1.2.1), whatever substate the network's request gives (#610
    /// review m2). A USIM removal cannot collide: it sends "switch off" and is
    /// over once sent (#624), so the network's request finds the UE
    /// RM-DEREGISTERED and is ignored, as d) asks for a "switch off" one. The
    /// UE stays in NO-SUPI with the USIM unavailable and registers nothing
    /// (#647 n4: before #624 this row checked the substate only).
    ///
    /// REVERT-VERIFIED: without the T3521 stop, this fails at "T3521 stopped";
    /// without the collision check on re-registration, at "need not
    /// re-register"; with `dereg_pdu` cleared for every request again, at "and
    /// the Accept ends it"; without the UE's own end state on a collision, at
    /// "the UE's own cause decides"; with the network's request processed in
    /// RM-DEREGISTERED, at "USIM removal: the network's request ignored";
    /// without the USIM marked unavailable, at "USIM removal: the USIM stays
    /// unavailable".
    #[test]
    fn a_network_deregistration_during_the_ues_own_ends_it_610() {
        use nextgsim_nas::ies::ie1::{DeRegistrationAccessType as Access, ReRegistrationRequired};
        use DeregistrationCause::{Disable5g, ExplicitDeregistration};
        for (cause, rereg, access, end) in [
            (
                ExplicitDeregistration,
                ReRegistrationRequired::NotRequired,
                Access::ThreeGppAccess,
                None,
            ),
            (
                ExplicitDeregistration,
                ReRegistrationRequired::Required,
                Access::ThreeGppAccess,
                None,
            ),
            (
                ExplicitDeregistration,
                ReRegistrationRequired::Required,
                Access::ThreeGppAndNonThreeGppAccess,
                None,
            ),
            (
                Disable5g,
                ReRegistrationRequired::NotRequired,
                Access::ThreeGppAccess,
                Some(MmSubState::Null),
            ),
            (
                Disable5g,
                ReRegistrationRequired::Required,
                Access::ThreeGppAccess,
                Some(MmSubState::Null),
            ),
        ] {
            let what = format!("{cause}, {rereg:?}, {access:?}");
            let mut orch = deregistering_ue_606(CmState::Connected, cause);
            let req = protect_downlink(&orch, &network_deregistration_610(access, rereg), 2);
            let outs = orch.handle_downlink(&req);
            assert!(
                matches!(
                    outs[..],
                    [MmOutput::SendNasPdu(_), MmOutput::ReleasePduSessionsLocally]
                ),
                "{what}: the Deregistration Accept: {outs:?}"
            );
            assert!(orch.state().is_deregistered(), "{what}");
            if let Some(end) = end {
                assert_eq!(
                    orch.state().mm_substate(),
                    end,
                    "{what}: the UE's own cause decides"
                );
            } else {
                assert_ne!(orch.state().mm_substate(), MmSubState::Null, "{what}");
            }
            assert!(!orch.timers().t3521.is_running(), "{what}: T3521 stopped");
            assert!(
                orch.on_nas_signalling_connection_released().is_empty(),
                "{what}: need not re-register"
            );
            assert!(!orch.timers().t3510.is_running(), "{what}");
            if let Some(end) = end {
                assert_eq!(
                    orch.state().mm_substate(),
                    end,
                    "{what}: still, after the release"
                );
            }
        }

        let mut orch = deregistering_ue_606(
            CmState::Connected,
            DeregistrationCause::ExplicitDeregistration,
        );
        let req = protect_downlink(
            &orch,
            &network_deregistration_610(
                Access::NonThreeGppAccess,
                ReRegistrationRequired::NotRequired,
            ),
            2,
        );
        orch.handle_downlink(&req);
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredInitiated,
            "non-3GPP access only: the UE's own continues"
        );
        assert!(orch.timers().t3521.is_running());
        deregistration_accept_606(&mut orch, 3);
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredNormalService,
            "non-3GPP access only: and the Accept ends it"
        );

        let mut orch = registered_ue_in(CmState::Connected);
        // The network still holds the context a USIM removal deletes (#686).
        let sec = orch.security_context().clone();
        orch.start_deregistration_for(DeregistrationCause::UsimRemoval);
        let req = protect_downlink_under(
            &sec,
            &network_deregistration_610(Access::ThreeGppAccess, ReRegistrationRequired::Required),
            2,
        );
        let outs = orch.handle_downlink(&req);
        assert!(
            outs.is_empty(),
            "USIM removal: the network's request ignored: {outs:?}"
        );
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredNoSupi,
            "USIM removal"
        );
        assert!(
            orch.is_usim_invalid(),
            "USIM removal: the USIM stays unavailable"
        );
        assert!(
            orch.on_nas_signalling_connection_released().is_empty(),
            "USIM removal: need not re-register"
        );
        assert!(
            orch.start_registration(RegistrationType::InitialRegistration)
                .is_empty(),
            "USIM removal: no REGISTRATION REQUEST"
        );
    }

    /// One entry of a "Multiple payloads" payload container (TS 24.501
    /// §9.11.3.39, figures 9.11.3.39.3 and 9.11.3.39.4): its length, the
    /// number of optional IEs with the entry's payload container type, the
    /// optional IEs (type, length, value) and the entry contents.
    fn payload_container_entry_621(
        kind: nextgsim_nas::ies::ie1::PayloadContainerType,
        options: &[(u8, &[u8])],
        contents: &[u8],
    ) -> Vec<u8> {
        let mut entry = vec![((options.len() as u8) << 4) | u8::from(kind)];
        for (iei, value) in options {
            entry.push(*iei);
            entry.push(value.len() as u8);
            entry.extend_from_slice(value);
        }
        entry.extend_from_slice(contents);
        let mut out = (entry.len() as u16).to_be_bytes().to_vec();
        out.extend(entry);
        out
    }

    /// **#621**, TS 24.501 §5.5.2.2.6 e) with §5.4.5.3.3 n): a DL NAS
    /// TRANSPORT with payload container type "Multiple payloads" is handled
    /// entry by entry, each like a single container (n) 3)). e) therefore
    /// applies per entry: during a normal de-registration a Service-level-AA
    /// entry is ignored and the others are handled. The message is not
    /// ignored as a whole, and the de-registration continues to its Accept.
    /// Here it carries a Service-level-AA entry (a UUAA result the UE would
    /// apply on its own) and an N1 SM information entry with its PDU session
    /// ID: only the N1 SM one is handed on, as the single DL NAS TRANSPORT it
    /// stands for (#688).
    ///
    /// REVERT-VERIFIED: with the Service-level-AA arm ignoring a "Multiple
    /// payloads" message as a whole, this fails at "handed on"; with the
    /// Service-level-AA entry not ignored per entry, at the same place.
    #[test]
    fn a_multiple_payloads_dl_nas_transport_during_deregistration_is_handed_on_621() {
        use nextgsim_nas::ies::ie1::PayloadContainerType;
        let slaa = ServiceLevelAaContainer {
            response: Some(ServiceLevelAaResponse {
                slar: ServiceLevelAaResult::Successful,
                c2ar: ServiceLevelAaResult::Successful,
            }),
            ..Default::default()
        }
        .encode();
        // 5GSM STATUS for PSI 5, PTI 0, cause #111 "protocol error, unspecified".
        let status = [0x2E, 0x05, 0x00, 0xD6, 0x6F];
        // Figure 9.11.3.39.2: the number of entries, then the entries.
        let container = [
            vec![2],
            payload_container_entry_621(PayloadContainerType::ServiceLevelAa, &[], &slaa),
            payload_container_entry_621(
                PayloadContainerType::N1SmInformation,
                &[(0x12, &[0x05])],
                &status,
            ),
        ]
        .concat();
        let mut plain = Vec::new();
        DlNasTransport::new(PayloadContainerType::MultiplePayloads, container.clone())
            .encode(&mut plain);

        let mut orch = deregistering_ue_606(
            CmState::Connected,
            DeregistrationCause::ExplicitDeregistration,
        );
        let uuaa = orch.uuaa_state();
        let outs = orch.handle_downlink(&protect_downlink(&orch, &plain, 2));
        let [MmOutput::NotHandled(handed)] = &outs[..] else {
            panic!("handed on: {outs:?}");
        };
        let dl = DlNasTransport::decode(&mut &handed[3..]).expect("a DL NAS TRANSPORT");
        assert_eq!(
            (
                dl.payload_container_type,
                dl.pdu_session_id,
                dl.payload_container
            ),
            (
                PayloadContainerType::N1SmInformation,
                Some(5),
                status.to_vec()
            ),
            "the N1 SM entry, handed on alone"
        );
        assert_eq!(orch.uuaa_state(), uuaa, "no UUAA result applied here");
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredInitiated,
            "the de-registration continues"
        );
        assert!(orch.timers().t3521.is_running());
        deregistration_accept_606(&mut orch, 3);
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredNormalService,
            "and the Accept ends it"
        );
    }

    /// **#610**, TS 24.501 §5.5.2.2.6 d) and e), switch-off: the network's
    /// DEREGISTRATION REQUEST and every 5GMM common procedure message are
    /// ignored. A switch-off leaves the UE in 5GMM-NULL as soon as it is sent,
    /// and no 5GMM function runs there (§5.1.3.2.1.2.1). Before, an
    /// AUTHENTICATION REQUEST was answered, and a CONFIGURATION UPDATE COMMAND
    /// or an IDENTITY REQUEST handed on to be acted on. (The DEREGISTRATION
    /// REQUEST was already dropped, as the UE is not RM-REGISTERED.)
    ///
    /// REVERT-VERIFIED: without the 5GMM-NULL check, this fails at
    /// "AUTHENTICATION REQUEST ignored".
    #[test]
    fn a_switched_off_ue_ignores_the_network_610() {
        use nextgsim_nas::ies::ie1::{DeRegistrationAccessType, ReRegistrationRequired};
        let mut orch = registered_ue_in(CmState::Connected);
        orch.start_deregistration(true);
        assert_eq!(orch.state().mm_substate(), MmSubState::Null);
        let messages = [
            (
                "DEREGISTRATION REQUEST",
                network_deregistration_610(
                    DeRegistrationAccessType::ThreeGppAccess,
                    ReRegistrationRequired::Required,
                ),
            ),
            (
                "AUTHENTICATION REQUEST",
                build_auth_request_pdu([0, 0, 0, 0, 0, 2], [0x80, 0x00]),
            ),
            (
                "CONFIGURATION UPDATE COMMAND",
                CONFIGURATION_UPDATE_COMMAND_610.to_vec(),
            ),
            ("IDENTITY REQUEST", IDENTITY_REQUEST_610.to_vec()),
        ];
        for (sqn, (what, plain)) in (2u8..).zip(messages) {
            let pdu = protect_downlink(&orch, &plain, sqn);
            let outs = orch.handle_downlink(&pdu);
            assert!(outs.is_empty(), "{what} ignored: {outs:?}");
            assert_eq!(orch.state().mm_substate(), MmSubState::Null, "{what}");
        }
    }

    /// **#610**, TS 24.501 §5.5.2.2.6 e), normal de-registration: a
    /// CONFIGURATION UPDATE COMMAND, or a DL NAS TRANSPORT with a
    /// Service-level-AA container, is ignored and the de-registration
    /// continues. Another common procedure (an IDENTITY REQUEST) still runs.
    /// Before, the command was handed on and applied, and its "registration
    /// requested" started a registration for mobility.
    ///
    /// REVERT-VERIFIED: without the CONFIGURATION UPDATE COMMAND arm, this
    /// fails at "the command ignored"; without the Service-level-AA arm, at
    /// "the Service-level-AA container ignored". Without the de-registration
    /// check on either arm, at "registered: the command handed on" or
    /// "registered: the Service-level-AA container handed on" (#610 review m3).
    #[test]
    fn a_configuration_update_command_during_deregistration_is_ignored_610() {
        use nextgsim_nas::ies::ie1::PayloadContainerType;
        let mut orch = deregistering_ue_606(
            CmState::Connected,
            DeregistrationCause::ExplicitDeregistration,
        );
        let cuc = protect_downlink(&orch, &CONFIGURATION_UPDATE_COMMAND_610, 2);
        let outs = orch.handle_downlink(&cuc);
        assert!(outs.is_empty(), "the command ignored: {outs:?}");

        let mut slaa = Vec::new();
        DlNasTransport::new(PayloadContainerType::ServiceLevelAa, vec![0x01, 0x00, 0x00])
            .encode(&mut slaa);
        let slaa = protect_downlink(&orch, &slaa, 3);
        let outs = orch.handle_downlink(&slaa);
        assert!(
            outs.is_empty(),
            "the Service-level-AA container ignored: {outs:?}"
        );

        let id = protect_downlink(&orch, &IDENTITY_REQUEST_610, 4);
        let outs = orch.handle_downlink(&id);
        assert!(
            matches!(outs[..], [MmOutput::NotHandled(_)]),
            "an IDENTITY REQUEST still runs: {outs:?}"
        );
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredInitiated,
            "the de-registration continues"
        );
        assert!(orch.timers().t3521.is_running());
        deregistration_accept_606(&mut orch, 5);
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredNormalService
        );

        // Outside a de-registration both are handed on, as before.
        let mut orch = registered_ue_in(CmState::Connected);
        let cuc = protect_downlink(&orch, &CONFIGURATION_UPDATE_COMMAND_610, 2);
        let outs = orch.handle_downlink(&cuc);
        assert!(
            matches!(outs[..], [MmOutput::NotHandled(_)]),
            "registered: the command handed on: {outs:?}"
        );
        let mut slaa = Vec::new();
        DlNasTransport::new(PayloadContainerType::ServiceLevelAa, vec![0x01, 0x00, 0x00])
            .encode(&mut slaa);
        let slaa = protect_downlink(&orch, &slaa, 3);
        let outs = orch.handle_downlink(&slaa);
        assert!(
            matches!(outs[..], [MmOutput::NotHandled(_)]),
            "registered: the Service-level-AA container handed on: {outs:?}"
        );
    }

    /// **#610**, TS 24.501 §5.5.2.2.6 f): a TAI outside the TAI list before the
    /// Accept aborts a normal de-registration, and T3521 stops. For a cause
    /// other than USIM removal the cell change starts a registration for
    /// mobility, and the de-registration is re-initiated, for the same cause,
    /// when that registration completes, with no `RegistrationSucceeded` to set
    /// up PDU sessions. For a USIM removal the UE de-registers locally. A cell
    /// change inside the list starts nothing, even in 5U2 NOT UPDATED: one
    /// UE-initiated 5GMM specific procedure at a time (§5.1.2 b)). Before, the
    /// update started and the de-registration was dropped.
    ///
    /// REVERT-VERIFIED: without the abort on the TAI change, this fails at
    /// "aborted, T3521 stopped"; without the re-initiation on the Accept, at
    /// "re-initiated"; without the de-registration check in
    /// `registration_update_on_cell_change`, at "inside the TAI list". Item f)
    /// 2), a USIM removal, has nothing to abort since #624 (see
    /// `a_usim_removal_leaves_the_ue_without_a_supi_and_registers_nothing_610`).
    #[test]
    fn a_tai_change_during_deregistration_reinitiates_it_after_the_update_610() {
        for (cause, end) in [
            (
                DeregistrationCause::ExplicitDeregistration,
                MmSubState::DeregisteredNormalService,
            ),
            (DeregistrationCause::Disable5g, MmSubState::Null),
        ] {
            let mut orch = registered_idle_updated();
            orch.set_serving_tai(TAI_IN_LIST);
            orch.start_deregistration_for(cause);

            orch.state_mut()
                .switch_update_status(UpdateStatus::NotUpdated);
            orch.set_serving_tai(TAI_IN_LIST);
            assert!(
                !orch.registration_update_on_cell_change(),
                "{cause}: inside the TAI list, no update"
            );
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::DeregisteredInitiated,
                "{cause}: the de-registration continues"
            );
            orch.state_mut().switch_update_status(UpdateStatus::Updated);

            orch.set_serving_tai(TAI_NOT_IN_LIST);
            assert!(
                !orch.timers().t3521.is_running(),
                "{cause}: aborted, T3521 stopped"
            );
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::RegisteredNormalService,
                "{cause}: back in 5GMM-REGISTERED"
            );
            assert!(
                orch.registration_update_on_cell_change(),
                "{cause}: a new TA starts an update"
            );
            let outs = orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
            assert!(!outs.is_empty(), "{cause}");

            let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 2);
            let outs = orch.handle_downlink(&acc);
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::DeregisteredInitiated,
                "{cause}: re-initiated: {outs:?}"
            );
            assert!(orch.timers().t3521.is_running(), "{cause}");
            assert!(
                !outs.contains(&MmOutput::RegistrationSucceeded),
                "{cause}: no PDU sessions set up: {outs:?}"
            );
            let last = outs
                .iter()
                .rev()
                .find_map(|o| match o {
                    MmOutput::SendNasPdu(p) => Some(p),
                    _ => None,
                })
                .expect("a request sent");
            let count = NasCount::new(
                0,
                orch.security_context().uplink_count().sqn.wrapping_sub(1),
            );
            let (_, plain) = opened_uplink(&orch, last, count);
            assert_eq!(&plain[..3], &DEREG_REQUEST_HEADER, "{cause}");

            deregistration_accept_606(&mut orch, 3);
            assert_eq!(
                orch.state().mm_substate(),
                end,
                "{cause}: for the same cause"
            );
        }
    }

    /// main.rs's `ActiveCellChanged` handler after `set_serving_tai`: a
    /// registration for mobility when [`MmOrchestrator::registration_update_on_cell_change`]
    /// says so, else an initial registration when
    /// [`main_starts_initial_registration_620`] does (#610 review, #620;
    /// main.rs's 1 s sleep and cell-category check left out).
    fn main_cell_change_610(orch: &mut MmOrchestrator, tai: [u8; 6]) -> Vec<MmOutput> {
        orch.set_serving_tai(tai);
        if orch.registration_update_on_cell_change() {
            orch.start_registration(RegistrationType::MobilityRegistrationUpdating)
        } else if main_starts_initial_registration_620(orch) {
            orch.start_registration(RegistrationType::InitialRegistration)
        } else {
            Vec::new()
        }
    }

    /// main.rs's decision, on a cell change that starts no update, to start an
    /// initial registration: [`MmOrchestrator::initial_registration_on_cell_change`]
    /// (#620).
    fn main_starts_initial_registration_620(orch: &MmOrchestrator) -> bool {
        orch.initial_registration_on_cell_change()
    }

    /// **#610 review m1**, TS 24.501 §5.1.3.2.1.3.6 and §5.2.2.3.5: a
    /// de-registration for USIM removal leaves the UE in
    /// 5GMM-DEREGISTERED.NO-SUPI with the USIM marked unavailable, so no normal
    /// REGISTRATION REQUEST follows: not on a cell change through main.rs's
    /// path, to a TAI outside the list or inside it, and not on a release.
    /// Before #610 it left NORMAL-SERVICE, and the cell change sent a
    /// REGISTRATION REQUEST about 1 s later. Since #624 it is over once the
    /// request is sent ("switch off", §5.5.2.1), so §5.5.2.2.6 a) and f) 2) (a
    /// release or a TAI change before the Accept) have nothing left to abort;
    /// a stray DEREGISTRATION ACCEPT changes nothing.
    ///
    /// REVERT-VERIFIED: with a USIM removal ending in NORMAL-SERVICE again, this
    /// fails at "at once"; in NO-SUPI but with the USIM not marked unavailable
    /// (#647 n4), at "no REGISTRATION REQUEST".
    #[test]
    fn a_usim_removal_leaves_the_ue_without_a_supi_and_registers_nothing_610() {
        for (cm, tai) in [
            (CmState::Idle, TAI_NOT_IN_LIST),
            (CmState::Idle, TAI_IN_LIST),
            (CmState::Connected, TAI_NOT_IN_LIST),
        ] {
            let what = format!("{cm:?}, TAI {tai:02x?}");
            let mut orch = registered_idle_updated();
            orch.set_serving_tai(TAI_IN_LIST);
            orch.state_mut().switch_cm_state(cm);
            // The network still holds the context a USIM removal deletes (#686).
            let sec = orch.security_context().clone();
            orch.start_deregistration_for(DeregistrationCause::UsimRemoval);
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::DeregisteredNoSupi,
                "{what}: at once"
            );
            assert!(
                orch.on_nas_signalling_connection_released().is_empty(),
                "{what}: a release"
            );
            let mut accept = Vec::new();
            nextgsim_nas::messages::mm::DeregistrationAcceptUeOriginating::new()
                .encode(&mut accept);
            let outs = orch.handle_downlink(&protect_downlink_under(&sec, &accept, 2));
            assert!(outs.is_empty(), "{what}: a stray Accept: {outs:?}");
            let outs = main_cell_change_610(&mut orch, tai);
            assert!(
                !outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))),
                "{what}: no REGISTRATION REQUEST: {outs:?}, now {}",
                orch.state().mm_substate()
            );
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::DeregisteredNoSupi,
                "{what}"
            );
            assert!(orch.is_usim_invalid(), "{what}: the USIM is unavailable");
        }
    }

    /// The emergency REGISTRATION REQUEST `outs` carries, sent without any
    /// NAS security (security header type 0), decoded (#625).
    fn unprotected_emergency_request_625(outs: &[MmOutput], what: &str) -> RegistrationRequest {
        let sent: Vec<&Vec<u8>> = outs
            .iter()
            .filter_map(|o| match o {
                MmOutput::SendNasPdu(p) => Some(p),
                _ => None,
            })
            .collect();
        assert_eq!(
            sent.len(),
            1,
            "{what}: one REGISTRATION REQUEST sent: {outs:?}"
        );
        let pdu = sent[0];
        assert_eq!(&pdu[..3], &[0x7E, 0x00, 0x41], "{what}: unprotected");
        let req = RegistrationRequest::decode(&mut &pdu[3..]).expect("a REGISTRATION REQUEST");
        assert_eq!(
            req.registration_type.registration_type,
            RegistrationType::EmergencyRegistration,
            "{what}"
        );
        req
    }

    /// **#625**, TS 24.501 §5.2.2.3.5: in 5GMM-DEREGISTERED.NO-SUPI "the UE may
    /// initiate the registration procedure for initial registration for
    /// emergency services". The USIM unavailable three ways: removed (#610,
    /// #624), after an AUTHENTICATION REJECT (§5.4.1.3.5), after a REGISTRATION
    /// REJECT cause 3 (§5.5.1.2.5). In each, a normal initial registration is
    /// still refused, and an emergency one is sent: with the PEI as identity
    /// (§5.5.1.2.2 f), the IMEISV, TS 23.003 §6.4), ngKSI "no key is
    /// available", and unprotected, since the 5G-GUTI and 5G NAS security
    /// context are the USIM's (Annex C.1). A USIM removal deletes both since
    /// #686; a UE that still holds them with the USIM unavailable uses
    /// neither. T3510 runs, no SUCI is stored, and the uplink NAS COUNT is not
    /// used. Before, every registration type was refused without a valid USIM.
    ///
    /// REVERT-VERIFIED: refusing every type again fails at "USIM removal, Idle:
    /// one REGISTRATION REQUEST sent"; with the USIM's identity, ngKSI and
    /// protection all used again (`no_usim` false), at "USIM removal, Idle:
    /// the PEI"; with only the ngKSI in use kept, at "USIM unavailable, 5G-GUTI
    /// held, Idle: the whole request: no ngKSI, the PEI".
    #[test]
    fn an_emergency_registration_without_a_valid_usim_carries_the_pei_625() {
        // DEFAULT_IMEISV "4370816125816151": type IMEISV (0b101), even.
        const PEI: [u8; 9] = [0x45, 0x73, 0x80, 0x61, 0x21, 0x85, 0x61, 0x51, 0xF1];
        let mut cases: Vec<(String, MmOrchestrator)> = Vec::new();
        for cm in [CmState::Idle, CmState::Connected] {
            let mut orch = registered_ue_in(cm);
            orch.start_deregistration_for(DeregistrationCause::UsimRemoval);
            // Deleted with the USIM since #686.
            assert!(orch.stored_guti.is_none() && !orch.security_context().is_active());
            cases.push((format!("USIM removal, {cm:?}"), orch));
            // The #625 guard, kept as defence in depth: a USIM marked
            // unavailable while its 5G-GUTI and context are still held.
            let mut orch = registered_ue_in(cm);
            orch.usim_invalid = true;
            orch.state_mut()
                .switch_mm_state(MmSubState::DeregisteredNoSupi);
            assert!(orch.stored_guti.is_some() && orch.security_context().is_active());
            cases.push((format!("USIM unavailable, 5G-GUTI held, {cm:?}"), orch));
        }
        let mut orch = new_orch();
        // The §5.3.20.2 event counter at its maximum: a reject without
        // integrity protection is handled as a protected one.
        orch.usim_invalid_events = USIM_INVALID_EVENTS_MAX;
        orch.start_registration(RegistrationType::InitialRegistration);
        orch.handle_downlink(&build_auth_request_pdu([0, 0, 0, 0, 0, 1], [0x80, 0x00]));
        let mut reject = Vec::new();
        nextgsim_nas::messages::mm::AuthenticationReject::new().encode(&mut reject);
        orch.handle_downlink(&reject);
        cases.push(("AUTHENTICATION REJECT".to_string(), orch));
        let mut orch = new_orch();
        // The §5.3.20.2 event counter at its maximum: a reject without
        // integrity protection is handled as a protected one.
        orch.usim_invalid_events = USIM_INVALID_EVENTS_MAX;
        orch.start_registration(RegistrationType::InitialRegistration);
        orch.handle_downlink(&build_registration_reject_pdu(MmCause::IllegalUe, None));
        cases.push(("REGISTRATION REJECT cause 3".to_string(), orch));

        for (what, mut orch) in cases {
            assert!(orch.is_usim_invalid(), "{what}: precondition");
            orch.timers.stop(TIMER_T3510, true);
            orch.timers.stop(TIMER_T3519, true);
            orch.stored_suci = None;
            let count = *orch.security_context().uplink_count();
            assert!(
                orch.start_registration(RegistrationType::InitialRegistration)
                    .is_empty(),
                "{what}: a normal registration is still refused"
            );

            let outs = orch.start_registration(RegistrationType::EmergencyRegistration);
            let req = unprotected_emergency_request_625(&outs, &what);
            assert_eq!(
                (
                    req.mobile_identity.identity_type,
                    req.mobile_identity.data.as_slice()
                ),
                (MobileIdentityType::ImeiSv, PEI.as_slice()),
                "{what}: the PEI"
            );
            assert!(req.ng_ksi.is_no_key(), "{what}: no ngKSI");
            // The whole request, kept for the SECURITY MODE COMPLETE's NAS
            // message container (§4.4.6), names the same.
            let full = orch
                .last_registration_request
                .as_ref()
                .map(|p| RegistrationRequest::decode(&mut &p[3..]).expect("decodes"))
                .expect("the whole request kept");
            assert_eq!(
                (full.ng_ksi.is_no_key(), &full.mobile_identity),
                (true, &req.mobile_identity),
                "{what}: the whole request: no ngKSI, the PEI"
            );
            assert!(orch.timers().t3510.is_running(), "{what}: T3510");
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::RegisteredInitiated,
                "{what}"
            );
            assert!(
                orch.stored_suci.is_none() && !orch.timers().t3519.is_running(),
                "{what}: no SUCI sent"
            );
            assert_eq!(
                *orch.security_context().uplink_count(),
                count,
                "{what}: the uplink NAS COUNT is not used"
            );
        }
    }

    /// **#625**, the control: with a valid USIM an emergency registration
    /// still identifies the UE as before (§5.5.1.2.2): with the SUCI and no
    /// ngKSI when it holds neither a 5G-GUTI nor a context, and with its
    /// 5G-GUTI and ngKSI, protected, after a normal de-registration (an
    /// initial NAS message from 5GMM-IDLE, type 1, §4.4.6).
    ///
    /// REVERT-VERIFIED: with the PEI for every emergency registration, this
    /// fails at "no 5G-GUTI: the SUCI".
    #[test]
    fn an_emergency_registration_with_a_valid_usim_keeps_its_identity_625() {
        let mut orch = new_orch();
        let outs = orch.start_registration(RegistrationType::EmergencyRegistration);
        let req = unprotected_emergency_request_625(&outs, "no 5G-GUTI");
        assert_eq!(
            req.mobile_identity,
            Ie5gsMobileIdentity::new(MobileIdentityType::Suci, orch.identity.suci.clone()),
            "no 5G-GUTI: the SUCI"
        );
        assert!(req.ng_ksi.is_no_key());

        let mut orch = registered_ue_in(CmState::Idle);
        let guti = orch.stored_guti.clone().expect("a 5G-GUTI");
        orch.start_deregistration_for(DeregistrationCause::ExplicitDeregistration);
        deregistration_accept_606(&mut orch, 2);
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredNormalService
        );
        let outs = orch.start_registration(RegistrationType::EmergencyRegistration);
        let pdu = first_sent_pdu(&outs);
        assert_eq!(pdu[1], 0x01, "with a 5G-GUTI: integrity protected");
        let (outer, full) = open_registration_request(&orch, pdu);
        assert_eq!(
            full.registration_type.registration_type,
            RegistrationType::EmergencyRegistration
        );
        assert_eq!(outer.mobile_identity, guti, "with a 5G-GUTI: the 5G-GUTI");
        assert_eq!(outer.ng_ksi, orch.security_context().nas_ksi());
    }

    /// **#620**, TS 24.501 §5.1.3.2.1.2.1: "5GS services are disabled in the
    /// UE. No 5GS mobility management function shall be performed" in
    /// 5GMM-NULL. A switch-off (#624) and disabling 5GS services (#606) leave
    /// the UE there; a USIM removal leaves it in 5GMM-DEREGISTERED.NO-SUPI
    /// (§5.1.3.2.1.3.6), where only an emergency registration may follow
    /// (§5.2.2.3.5). After each, from 5GMM-IDLE or 5GMM-CONNECTED, a cell
    /// change through main.rs's path, to a TAI outside the TAI list or in it,
    /// starts no registration: main.rs does not try one, nothing is sent, and
    /// the state stays. Before, main.rs started an initial registration for
    /// any RM-DEREGISTERED UE, and from 5GMM-NULL the REGISTRATION REQUEST went
    /// out. The control, a normal de-registration completed by its
    /// DEREGISTRATION ACCEPT, still registers again on the cell change.
    ///
    /// REVERT-VERIFIED: with main.rs's old conditions and no 5GMM-NULL check
    /// in `start_registration`, this fails at "SwitchOff, Idle, TAI [99, f9,
    /// 07, 00, 00, 02]: main.rs starts no registration"; with the conditions
    /// but without the 5GMM-NULL term, at the same place; without the USIM
    /// term, at "UsimRemoval, Idle, TAI [99, f9, 07, 00, 00, 02]: main.rs
    /// starts no registration".
    #[test]
    fn a_cell_change_after_switch_off_disable_5gs_or_usim_removal_registers_nothing_620() {
        use DeregistrationCause::{Disable5g, ExplicitDeregistration, SwitchOff, UsimRemoval};
        for cm in [CmState::Idle, CmState::Connected] {
            for (cause, end) in [
                (SwitchOff, MmSubState::Null),
                (Disable5g, MmSubState::Null),
                (UsimRemoval, MmSubState::DeregisteredNoSupi),
                (
                    ExplicitDeregistration,
                    MmSubState::DeregisteredNormalService,
                ),
            ] {
                for tai in [TAI_NOT_IN_LIST, TAI_IN_LIST] {
                    let what = format!("{cause:?}, {cm:?}, TAI {tai:02x?}");
                    let mut orch = registered_ue_in(cm);
                    orch.set_serving_tai(TAI_IN_LIST);
                    orch.start_deregistration_for(cause);
                    if orch.state().mm_substate() == MmSubState::DeregisteredInitiated {
                        // A normal de-registration waits for its Accept.
                        deregistration_accept_606(&mut orch, 2);
                    }
                    assert_eq!(orch.state().mm_substate(), end, "{what}: de-registered");

                    let registers = cause == ExplicitDeregistration;
                    orch.set_serving_tai(tai);
                    assert_eq!(
                        main_starts_initial_registration_620(&orch),
                        registers,
                        "{what}: main.rs starts no registration (true for the control)"
                    );
                    let outs = main_cell_change_610(&mut orch, tai);
                    let sent: Vec<&Vec<u8>> = outs
                        .iter()
                        .filter_map(|o| match o {
                            MmOutput::SendNasPdu(p) => Some(p),
                            _ => None,
                        })
                        .collect();
                    if registers {
                        assert_eq!(sent.len(), 1, "{what}: one PDU: {outs:?}");
                        let (_, req) = open_registration_request(&orch, sent[0]);
                        assert_eq!(
                            req.registration_type.registration_type,
                            RegistrationType::InitialRegistration,
                            "{what}: the control registers again"
                        );
                        assert_eq!(
                            orch.state().mm_substate(),
                            MmSubState::RegisteredInitiated,
                            "{what}"
                        );
                    } else {
                        assert!(sent.is_empty(), "{what}: nothing sent: {outs:?}");
                        assert_eq!(orch.state().mm_substate(), end, "{what}: the state stays");
                    }
                }
            }
        }
    }

    /// **#620**, TS 24.501 §5.1.3.2.1.2.1: in 5GMM-NULL no registration is
    /// started by any other trigger either. With T3346 running from a SERVICE
    /// REJECT #22 (§5.6.1.5) when the UE is switched off or disables 5GS
    /// services:
    /// - `start_registration`, of every type, sends nothing and leaves the UE
    ///   in 5GMM-NULL. Before, with T3346 running, it deferred a normal one and
    ///   moved the UE to 5GMM-DEREGISTERED.ATTEMPTING-REGISTRATION, out of
    ///   5GMM-NULL, and it sent an emergency one;
    /// - T3346 keeps running, and its expiry sends no REGISTRATION REQUEST.
    ///   Before, it retried the registration of an RM-DEREGISTERED UE.
    ///
    /// REVERT-VERIFIED: without the 5GMM-NULL check in `start_registration`,
    /// this fails at "SwitchOff: InitialRegistration: still in 5GMM-NULL";
    /// without the one in `build_and_send_registration`, at "SwitchOff: T3346
    /// expiry: nothing sent".
    #[test]
    fn no_registration_starts_in_5gmm_null_620() {
        for cause in [
            DeregistrationCause::SwitchOff,
            DeregistrationCause::Disable5g,
        ] {
            let mut orch = connected_without_user_plane_with_sr_in_flight();
            reject_service_request(&mut orch, MmCause::Congestion, Some(0x05), 2);
            assert!(orch.state().is_registered(), "{cause:?}: precondition");
            assert!(orch.timers().t3346.is_running(), "{cause:?}: precondition");
            orch.start_deregistration_for(cause);
            if orch.state().mm_substate() == MmSubState::DeregisteredInitiated {
                deregistration_accept_606(&mut orch, 3);
            }
            assert_eq!(orch.state().mm_substate(), MmSubState::Null, "{cause:?}");
            assert!(orch.timers().t3346.is_running(), "{cause:?}: T3346 runs on");

            for reg_type in [
                RegistrationType::InitialRegistration,
                RegistrationType::EmergencyRegistration,
                RegistrationType::MobilityRegistrationUpdating,
                RegistrationType::PeriodicRegistrationUpdating,
            ] {
                let outs = orch.start_registration(reg_type);
                assert_eq!(
                    (outs, orch.state().mm_substate()),
                    (Vec::new(), MmSubState::Null),
                    "{cause:?}: {reg_type:?}: still in 5GMM-NULL, nothing sent"
                );
            }

            orch.timers.stop(TIMER_T3346, true);
            let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3346, true, 1));
            assert!(
                !outs.iter().any(|o| matches!(o, MmOutput::SendNasPdu(_))),
                "{cause:?}: T3346 expiry: nothing sent: {outs:?}"
            );
            assert_eq!(orch.state().mm_substate(), MmSubState::Null, "{cause:?}");
        }
    }

    /// **#624**, TS 24.501 §5.5.2.1: "If the de-registration procedure is
    /// triggered due to USIM removal, the UE shall indicate "switch off" in the
    /// De-registration type IE". The DEREGISTRATION REQUEST is decoded from the
    /// PDU the UE sends, from 5GMM-IDLE (integrity protected) and on a
    /// connection (ciphered). A "switch off" one starts no T3521 (§5.5.2.2.1)
    /// and expects no DEREGISTRATION ACCEPT (§5.5.2.2.2), so it is over once
    /// sent: a switch-off in 5GMM-NULL, a USIM removal in
    /// 5GMM-DEREGISTERED.NO-SUPI with the USIM unavailable. Before, a USIM
    /// removal went as "normal de-registration", started T3521 and waited in
    /// 5GMM-DEREGISTERED-INITIATED for an Accept, retransmitting the request.
    /// The other causes still send a normal de-registration and wait.
    ///
    /// REVERT-VERIFIED: with "switch off" for `SwitchOff` only, this fails at
    /// "UsimRemoval, Idle: the de-registration type"; with the type fixed but
    /// the procedure left waiting, at "UsimRemoval, Idle: over once sent".
    #[test]
    fn a_usim_removal_deregistration_indicates_switch_off_624() {
        use nextgsim_nas::ies::ie1::SwitchOff as NasSwitchOff;
        use DeregistrationCause::{Disable5g, ExplicitDeregistration, SwitchOff, UsimRemoval};
        for cm in [CmState::Idle, CmState::Connected] {
            for (cause, switch_off, end) in [
                (SwitchOff, NasSwitchOff::SwitchOff, MmSubState::Null),
                (
                    UsimRemoval,
                    NasSwitchOff::SwitchOff,
                    MmSubState::DeregisteredNoSupi,
                ),
                (
                    ExplicitDeregistration,
                    NasSwitchOff::NormalDeRegistration,
                    MmSubState::DeregisteredInitiated,
                ),
                (
                    Disable5g,
                    NasSwitchOff::NormalDeRegistration,
                    MmSubState::DeregisteredInitiated,
                ),
            ] {
                let what = format!("{cause:?}, {cm:?}");
                let mut orch = registered_ue_in(cm);
                let count = *orch.security_context().uplink_count();
                // A USIM removal deletes the context after sending (#686).
                let sec = orch.security_context().clone();
                let outs = orch.start_deregistration_for(cause);
                let (_, plain) = opened_uplink_under(&sec, first_sent_pdu(&outs), count);
                assert_eq!(&plain[..3], &DEREG_REQUEST_HEADER, "{what}");
                let req = DeregistrationRequestUeOriginating::decode(&mut &plain[3..])
                    .expect("a DEREGISTRATION REQUEST");
                assert_eq!(
                    req.deregistration_type.switch_off, switch_off,
                    "{what}: the de-registration type"
                );
                let waits = switch_off == NasSwitchOff::NormalDeRegistration;
                assert_eq!(
                    (orch.timers().t3521.is_running(), orch.state().mm_substate()),
                    (waits, end),
                    "{what}: over once sent, unless it waits for the Accept"
                );
                assert_eq!(
                    orch.is_usim_invalid(),
                    cause == UsimRemoval,
                    "{what}: the USIM"
                );
            }
        }
    }

    /// **#610 review m4**, TS 24.501 §5.5.2.2.6 f) 1): the aborted
    /// de-registration is re-initiated after a registration *for mobility*
    /// only. Another registration completing in its place (here a periodic
    /// one) drops it, with a warning, and the Accept is a plain
    /// `RegistrationSucceeded`. A later registration for mobility re-initiates
    /// nothing.
    ///
    /// REVERT-VERIFIED: re-initiating after any completed registration fails
    /// at "a periodic one drops it".
    #[test]
    fn a_registration_not_for_mobility_drops_the_aborted_deregistration_610() {
        let mut orch = registered_idle_updated();
        orch.set_serving_tai(TAI_IN_LIST);
        orch.start_deregistration_for(DeregistrationCause::ExplicitDeregistration);
        orch.set_serving_tai(TAI_NOT_IN_LIST);
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredNormalService
        );

        let outs = orch.start_registration(RegistrationType::PeriodicRegistrationUpdating);
        assert!(!outs.is_empty(), "the periodic update starts");
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 2);
        let outs = orch.handle_downlink(&acc);
        assert!(
            outs.contains(&MmOutput::RegistrationSucceeded),
            "a periodic one drops it: {outs:?}"
        );
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredNormalService,
            "a periodic one drops it"
        );
        assert!(!orch.timers().t3521.is_running());

        let outs = orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
        assert!(!outs.is_empty());
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 3);
        let outs = orch.handle_downlink(&acc);
        assert!(
            outs.contains(&MmOutput::RegistrationSucceeded),
            "dropped for good: {outs:?}"
        );
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredNormalService
        );
    }

    /// The NAS PDUs `outs` sends (#695).
    fn sent_pdus_695(outs: &[MmOutput]) -> Vec<&Vec<u8>> {
        outs.iter()
            .filter_map(|o| match o {
                MmOutput::SendNasPdu(p) => Some(p),
                _ => None,
            })
            .collect()
    }

    /// **#695**, TS 24.501 §5.5.1.2.7 f), §5.5.1.3.7 l): a switch-off or a USIM
    /// removal aborts a registration in progress, initial or update: T3510
    /// stops, and no T3510 expiry moves the UE out of 5GMM-NULL or NO-SUPI or
    /// schedules a retry. Before, T3510 ran on, and its expiry moved the UE to
    /// DEREGISTERED.ATTEMPTING-REGISTRATION, or for an update to
    /// 5GMM-REGISTERED, with T3511 running.
    ///
    /// REVERT-VERIFIED: without the abort in `start_deregistration_for`, or
    /// without only its T3510 stop, this fails at "T3510 stopped"; without the
    /// guard on a T3510 expiry outside 5GMM-REGISTERED-INITIATED, at "a stale
    /// T3510 expiry".
    #[test]
    fn a_switch_off_or_usim_removal_aborts_the_registration_in_progress_695() {
        for reg_type in [
            RegistrationType::InitialRegistration,
            RegistrationType::MobilityRegistrationUpdating,
            RegistrationType::PeriodicRegistrationUpdating,
        ] {
            for (cause, end) in [
                (DeregistrationCause::SwitchOff, MmSubState::Null),
                (
                    DeregistrationCause::UsimRemoval,
                    MmSubState::DeregisteredNoSupi,
                ),
            ] {
                let what = format!("{reg_type:?}, {cause}");
                let mut orch = if reg_type == RegistrationType::InitialRegistration {
                    establish_security_context()
                } else {
                    registered_with_update_in_flight(reg_type, TAI_NOT_IN_LIST)
                };
                assert!(orch.timers().t3510.is_running(), "{what}: precondition");
                let outs = orch.start_deregistration_for(cause);
                assert_eq!(
                    sent_pdus_695(&outs).len(),
                    1,
                    "{what}: the DEREGISTRATION REQUEST goes out: {outs:?}"
                );
                assert_eq!(orch.state().mm_substate(), end, "{what}");
                assert!(!orch.timers().t3510.is_running(), "{what}: T3510 stopped");

                let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3510, true, 1));
                assert!(outs.is_empty(), "{what}: a stale T3510 expiry: {outs:?}");
                assert_eq!(orch.state().mm_substate(), end, "{what}: still in");
                assert!(
                    !orch.timers().t3511.is_running(),
                    "{what}: no retry scheduled"
                );
            }
        }
    }

    /// **#695**, TS 24.501 §5.5.1.2.7 f): a normal de-registration aborts an
    /// initial registration in progress and is performed: T3510 stops, the UE
    /// waits in 5GMM-DEREGISTERED-INITIATED, and the DEREGISTRATION ACCEPT
    /// completes it. Before, T3510 expiry moved the UE to
    /// DEREGISTERED.ATTEMPTING-REGISTRATION, so the Accept was ignored, T3521
    /// expiries too, and T3511 registered the UE again.
    ///
    /// REVERT-VERIFIED: without the abort in `start_deregistration_for`, this
    /// fails at "T3510 stopped"; without the guard on a T3510 expiry outside
    /// 5GMM-REGISTERED-INITIATED, at "still waiting for the Accept".
    #[test]
    fn a_normal_deregistration_aborts_an_initial_registration_in_progress_695() {
        let mut orch = establish_security_context();
        assert!(orch.timers().t3510.is_running(), "precondition");
        let outs = orch.start_deregistration_for(DeregistrationCause::ExplicitDeregistration);
        assert_eq!(sent_pdus_695(&outs).len(), 1, "{outs:?}");
        assert!(!orch.timers().t3510.is_running(), "T3510 stopped");
        assert!(orch.timers().t3521.is_running());

        orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3510, true, 1));
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredInitiated,
            "still waiting for the Accept"
        );
        deregistration_accept_606(&mut orch, 1);
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredNormalService
        );
        assert!(!orch.timers().t3511.is_running());
    }

    /// **#695**, TS 24.501 §5.5.1.3.7 l), "Otherwise": a normal de-registration
    /// started during a mobility or periodic update waits for it, and "shall be
    /// initiated after successful completion" of the update: nothing is sent
    /// at once, the update's REGISTRATION ACCEPT sends the DEREGISTRATION
    /// REQUEST in place of `RegistrationSucceeded`, and its Accept ends it.
    /// Before, the request went out at once with T3510 running, and T3510
    /// expiry moved the UE back to 5GMM-REGISTERED.
    ///
    /// REVERT-VERIFIED: without the deferral, this fails at "nothing sent
    /// yet"; re-initiating only after a registration for mobility (as #610's
    /// TAI change does), at "after the update" for the periodic one.
    #[test]
    fn a_normal_deregistration_during_an_update_follows_it_695() {
        for reg_type in [
            RegistrationType::MobilityRegistrationUpdating,
            RegistrationType::PeriodicRegistrationUpdating,
        ] {
            let mut orch = registered_with_update_in_flight(reg_type, TAI_NOT_IN_LIST);
            let outs = orch.start_deregistration_for(DeregistrationCause::ExplicitDeregistration);
            assert!(outs.is_empty(), "{reg_type:?}: nothing sent yet: {outs:?}");
            assert!(orch.timers().t3510.is_running(), "{reg_type:?}");
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::RegisteredInitiated,
                "{reg_type:?}: the update goes on"
            );

            let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 2);
            let outs = orch.handle_downlink(&acc);
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::DeregisteredInitiated,
                "{reg_type:?}: after the update: {outs:?}"
            );
            assert!(
                !outs.contains(&MmOutput::RegistrationSucceeded),
                "{reg_type:?}: {outs:?}"
            );
            let last = *sent_pdus_695(&outs).last().expect("a request sent");
            let count = NasCount::new(
                0,
                orch.security_context().uplink_count().sqn.wrapping_sub(1),
            );
            let (_, plain) = opened_uplink(&orch, last, count);
            assert_eq!(&plain[..3], &DEREG_REQUEST_HEADER, "{reg_type:?}");

            deregistration_accept_606(&mut orch, 3);
            assert_eq!(
                orch.state().mm_substate(),
                MmSubState::DeregisteredNormalService,
                "{reg_type:?}"
            );
        }
    }

    /// **#695**, TS 24.501 Table 10.2.1: a registration is retried on T3511 or
    /// T3502 expiry, and started on T3346 expiry, only "if still required". A
    /// UE-initiated de-registration ends that: it stops T3511 and T3502, and
    /// T3346, which runs on (§5.3.9), registers on expiry only in the state
    /// that waited for it. Here a
    /// failed initial registration (T3511, then T3502) and a mobility update
    /// rejected with #22 (T3346) are followed by a switch-off and a normal
    /// de-registration. Before, each expiry sent a REGISTRATION REQUEST (only
    /// 5GMM-NULL refused it, since #620).
    ///
    /// REVERT-VERIFIED: without stopping T3511 and T3502 in
    /// `end_deregistration`, this fails at "stopped"; without the T3346 state
    /// check, at "no REGISTRATION REQUEST" for T3346 after the normal
    /// de-registration.
    #[test]
    fn a_deregistration_ends_the_registration_retries_695() {
        for cause in [
            DeregistrationCause::SwitchOff,
            DeregistrationCause::ExplicitDeregistration,
        ] {
            for timer in [TIMER_T3511, TIMER_T3502, TIMER_T3346] {
                let what = format!("{cause}, timer {timer}");
                let mut orch = if timer == TIMER_T3346 {
                    let mut orch = registered_with_update_in_flight(
                        RegistrationType::MobilityRegistrationUpdating,
                        TAI_NOT_IN_LIST,
                    );
                    let rej = protect_downlink(
                        &orch,
                        &build_registration_reject_pdu(MmCause::Congestion, Some(0x22)),
                        2,
                    );
                    orch.handle_downlink(&rej);
                    assert!(orch.timers().t3346.is_running(), "{what}: precondition");
                    orch
                } else {
                    let mut orch = establish_security_context();
                    orch.handle_timer_expiry(TimerExpiryEvent::new(TIMER_T3510, true, 1));
                    assert!(orch.timers().t3511.is_running(), "{what}: precondition");
                    if timer == TIMER_T3502 {
                        orch.timers.stop(TIMER_T3511, true);
                        orch.timers.start(TIMER_T3502, true);
                    }
                    orch
                };
                orch.start_deregistration_for(cause);
                if cause == DeregistrationCause::ExplicitDeregistration {
                    let dl = if timer == TIMER_T3346 { 3 } else { 1 };
                    deregistration_accept_606(&mut orch, dl);
                }
                let end = orch.state().mm_substate();
                assert!(
                    matches!(
                        end,
                        MmSubState::Null | MmSubState::DeregisteredNormalService
                    ),
                    "{what}: de-registered: {end}"
                );
                assert!(
                    !orch.timers().t3511.is_running() && !orch.timers().t3502.is_running(),
                    "{what}: T3511 and T3502 stopped"
                );
                if timer != TIMER_T3346 {
                    // Stopped, they do not expire.
                    continue;
                }

                assert!(orch.timers().t3346.is_running(), "{what}: T3346 runs on");
                let outs = orch.handle_timer_expiry(TimerExpiryEvent::new(timer, true, 1));
                assert!(
                    sent_pdus_695(&outs).is_empty(),
                    "{what}: no REGISTRATION REQUEST: {outs:?}"
                );
                assert_eq!(orch.state().mm_substate(), end, "{what}");
            }
        }
    }

    // TS 24.501 §5.4.3.3: the UE reuses a stored SUCI while T3519 runs and only
    // regenerates once the timer has expired.
    #[test]
    fn test_suci_reuse_while_t3519_running() {
        use crate::timer::{TimerExpiryEvent, TIMER_T3519};
        let mut orch = new_orch();

        // T3519 is not running initially, so there is nothing to reuse.
        assert_eq!(orch.timers().is_running(TIMER_T3519), Some(false));
        assert!(orch.stored_suci_while_t3519_running().is_none());

        // First SUCI: store it and arm T3519.
        let first = vec![0x01u8, 0x02, 0x03, 0x04];
        orch.store_suci_and_arm_t3519(first.clone());
        assert_eq!(orch.timers().is_running(TIMER_T3519), Some(true));

        // While T3519 runs the stored SUCI is reused byte-for-byte.
        assert_eq!(orch.stored_suci_while_t3519_running(), Some(first.clone()));
        assert_eq!(orch.stored_suci_while_t3519_running(), Some(first));

        // On T3519 expiry the stored SUCI is cleared -> caller regenerates.
        let out = orch.handle_timer_expiry(TimerExpiryEvent {
            timer_code: TIMER_T3519,
            is_mm: true,
            expiry_count: 1,
        });
        assert!(out.is_empty());
        assert!(orch.stored_suci_while_t3519_running().is_none());
    }

    // TS 24.501 §5.5.2.3.2: a network-initiated (non switch-off) DEREGISTRATION
    // REQUEST drives a DEREGISTRATION ACCEPT and moves the UE to
    // 5GMM-DEREGISTERED. Driven through the MM dispatch entry point.
    #[test]
    fn test_network_deregistration_sends_accept_and_deregisters() {
        use nextgsim_nas::ies::ie1::{
            DeRegistrationAccessType, IeDeRegistrationType, ReRegistrationRequired, SwitchOff,
        };
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        assert!(orch.state().is_registered());

        let dereg_type = IeDeRegistrationType::new(
            DeRegistrationAccessType::ThreeGppAccess,
            ReRegistrationRequired::NotRequired,
            SwitchOff::NormalDeRegistration,
        );
        let mut req = Vec::new();
        nextgsim_nas::messages::mm::DeregistrationRequestUeTerminated::new(dereg_type)
            .encode(&mut req);
        let protected = protect_downlink(&orch, &req, 2);
        let outs = orch.handle_downlink(&protected);

        // Exactly one DEREGISTRATION ACCEPT is emitted.
        let sent: Vec<&Vec<u8>> = outs
            .iter()
            .filter_map(|o| match o {
                MmOutput::SendNasPdu(p) => Some(p),
                _ => None,
            })
            .collect();
        assert_eq!(sent.len(), 1, "expected exactly one Deregistration Accept");
        // Issue #272 (TS 24.501 §5.5.2.1): de-registered over 3GPP access, the UE
        // releases its PDU sessions locally, after the accept.
        assert!(
            matches!(
                outs.as_slice(),
                [MmOutput::SendNasPdu(_), MmOutput::ReleasePduSessionsLocally]
            ),
            "{outs:?}"
        );

        // Decipher the (protected) accept and confirm its message type.
        let sec = orch.security_context();
        let count = NasCount::new(0, sec.uplink_count().sqn.wrapping_sub(1));
        let mut payload = sent[0][7..].to_vec();
        nas_cipher(
            sec.ciphering_algorithm(),
            sec.keys().knas_enc().unwrap(),
            &count,
            NAS_BEARER,
            NasDirection::Uplink,
            &mut payload,
        );
        assert_eq!(
            payload[2],
            u8::from(MmMessageType::DeregistrationAcceptUeTerminated)
        );
        // Entered 5GMM-DEREGISTERED. A request with no 5GMM cause is the
        // §5.5.2.3.4 item b) abnormal case, which lands in PLMN-SEARCH.
        assert!(!orch.state().is_registered());
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredPlmnSearch
        );
    }

    /// Issue #272: a de-registration for non-3GPP access only leaves the 3GPP
    /// sessions alone.
    #[test]
    fn a_non_3gpp_network_deregistration_keeps_the_pdu_sessions() {
        use nextgsim_nas::ies::ie1::{
            DeRegistrationAccessType, IeDeRegistrationType, ReRegistrationRequired, SwitchOff,
        };
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        let mut req = Vec::new();
        nextgsim_nas::messages::mm::DeregistrationRequestUeTerminated::new(
            IeDeRegistrationType::new(
                DeRegistrationAccessType::NonThreeGppAccess,
                ReRegistrationRequired::NotRequired,
                SwitchOff::NormalDeRegistration,
            ),
        )
        .encode(&mut req);
        let protected = protect_downlink(&orch, &req, 2);
        let outs = orch.handle_downlink(&protected);
        assert!(
            !outs.contains(&MmOutput::ReleasePduSessionsLocally),
            "{outs:?}"
        );
    }

    // TS 24.501 §5.5.2.3.2: when re-registration is required the UE releases its
    // context and initiates a fresh registration in addition to the accept.
    #[test]
    fn test_network_deregistration_re_registration_required() {
        use nextgsim_nas::ies::ie1::{
            DeRegistrationAccessType, IeDeRegistrationType, ReRegistrationRequired, SwitchOff,
        };
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);

        let dereg_type = IeDeRegistrationType::new(
            DeRegistrationAccessType::ThreeGppAccess,
            ReRegistrationRequired::Required,
            SwitchOff::NormalDeRegistration,
        );
        let mut req = Vec::new();
        nextgsim_nas::messages::mm::DeregistrationRequestUeTerminated::new(dereg_type)
            .encode(&mut req);
        // The request arrives on a NAS signalling connection.
        orch.state_mut().switch_cm_state(CmState::Connected);
        let protected = protect_downlink(&orch, &req, 2);
        let outs = orch.handle_downlink(&protected);

        let is_registration_request = |o: &MmOutput| match o {
            MmOutput::SendNasPdu(p) => {
                p.len() >= 3 && p[1] == 0x00 && p[2] == u8::from(MmMessageType::RegistrationRequest)
            }
            _ => false,
        };
        // Issue #265: only the DEREGISTRATION ACCEPT goes out on the connection
        // the AMF is about to release; a REGISTRATION REQUEST sent on it was
        // lost and the UE waited out T3510.
        assert_eq!(outs.len(), 2, "only the accept is sent now: {outs:?}");
        // Issue #272: the sessions are released locally with the de-registration.
        assert_eq!(outs[1], MmOutput::ReleasePduSessionsLocally);
        assert!(!outs.iter().any(is_registration_request));
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::DeregisteredNormalService
        );
        assert!(!orch.timers().t3510.is_running());

        // The release of that connection starts the initial registration, with
        // the context reset first, so it goes out unprotected.
        let outs = orch.on_nas_signalling_connection_released();
        assert!(
            outs.iter().any(is_registration_request),
            "re-registration must be initiated"
        );
        assert_eq!(orch.state().mm_substate(), MmSubState::RegisteredInitiated);
        assert!(orch.state().is_idle());

        // Once only: a later release starts nothing.
        assert!(orch.on_nas_signalling_connection_released().is_empty());
    }

    /// A release with no deferred re-registration pending only enters CM-IDLE.
    #[test]
    fn a_plain_connection_release_starts_no_registration() {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Connected);
        assert!(orch.on_nas_signalling_connection_released().is_empty());
        assert!(orch.state().is_idle());
        assert!(orch.state().is_registered());
    }

    // ========================================================================
    // Helper tests
    // ========================================================================

    #[test]
    fn test_gprs_timer2_decoding() {
        assert_eq!(gprs_timer2_seconds(0x02), 4); // 2 * 2s
        assert_eq!(gprs_timer2_seconds(0x22), 120); // 2 * 1min
        assert_eq!(gprs_timer2_seconds(0x42), 2 * 6 * 60); // 2 decihours
        assert_eq!(gprs_timer2_seconds(0xE5), 0); // deactivated
    }

    #[test]
    fn test_encode_plmn_bcd() {
        // MCC 999 / MNC 70 (2-digit): 99 F9 07
        assert_eq!(encode_plmn_bcd(999, 70, false), [0x99, 0xF9, 0x07]);
        // MCC 001 / MNC 001 (3-digit): 00 11 00
        // (octet 2 = MNC digit 3 << 4 | MCC digit 3 = 1 << 4 | 1)
        assert_eq!(encode_plmn_bcd(1, 1, true), [0x00, 0x11, 0x00]);
    }

    #[test]
    fn test_build_imeisv_identity() {
        let id = build_imeisv_identity(DEFAULT_IMEISV);
        assert_eq!(id.identity_type, MobileIdentityType::ImeiSv);
        // 16 digits -> 1 + 8 octets (last high nibble is the 16th digit)
        assert_eq!(id.data.len(), 9);
        assert_eq!(id.data[0] & 0x07, MobileIdentityType::ImeiSv as u8);
        assert_eq!(id.data[0] & 0x08, 0, "even digit count -> odd bit clear");
        assert_eq!(id.data[0] >> 4, 4, "first IMEISV digit");
    }

    #[test]
    fn test_sqn_helpers() {
        assert_eq!(sqn_to_u64(&[0, 0, 0, 0, 0, 5]), 5);
        assert_eq!(sqn_to_u64(&[0, 0, 0, 1, 0, 0]), 0x10000);
        let orch = new_orch();
        assert!(orch.sqn_in_range(&[0, 0, 0, 0, 0, 1]));
        assert!(!orch.sqn_in_range(&[0, 0, 0, 0, 0, 0]));
    }

    #[test]
    fn test_alg_in_capability() {
        // ea_cap 0xF0 -> EA0..EA3
        assert!(alg_in_capability(0xF0, 0));
        assert!(alg_in_capability(0xF0, 3));
        assert!(!alg_in_capability(0xF0, 4));
        // ia_cap 0x70 -> IA1..IA3, no IA0
        assert!(!alg_in_capability(0x70, 0));
        assert!(alg_in_capability(0x70, 2));
    }

    // ========================================================================
    // EAP-AKA' authentication tests
    // ========================================================================

    /// Build an EAP-Request/AKA'-Challenge using the TS 35.207 Test Set 1
    /// credentials. The AUTN is computed so it passes the f1 MAC check.
    fn build_eap_aka_challenge(sqn: [u8; 6], amf: [u8; 2], net_name: &[u8]) -> Vec<u8> {
        use nextgsim_nas::{
            encode_eap_to_vec, Eap, EapAkaPrime, EapAkaSubType, EapAttributeType, EapCode,
        };

        let autn_v = build_autn(sqn, amf);
        let mut ch = EapAkaPrime::new(EapCode::Request, 42, EapAkaSubType::AkaChallenge);

        // AT_RAND: 2 reserved bytes + 16 RAND bytes (RFC 4187 §10.6)
        let mut rand_attr = vec![0u8, 0u8];
        rand_attr.extend_from_slice(&TEST_RAND);
        ch.attributes
            .put_raw_attribute(EapAttributeType::AtRand, rand_attr);

        // AT_AUTN: 2 reserved bytes + 16 AUTN bytes (RFC 4187 §10.7)
        let mut autn_attr = vec![0u8, 0u8];
        autn_attr.extend_from_slice(&autn_v);
        ch.attributes
            .put_raw_attribute(EapAttributeType::AtAutn, autn_attr);

        // AT_KDF_INPUT: 2-byte big-endian length + network name bytes (RFC 9048 §6.3.1)
        let name_len = (net_name.len() as u16).to_be_bytes();
        let mut kdf_input = vec![name_len[0], name_len[1]];
        kdf_input.extend_from_slice(net_name);
        ch.attributes
            .put_raw_attribute(EapAttributeType::AtKdfInput, kdf_input);

        // AT_KDF = 1 (RFC 9048 §3.3 key derivation function)
        ch.attributes.put_kdf(1);

        // AT_MAC: zero placeholder (UE implementation does not verify challenge AT_MAC)
        ch.attributes.put_mac(&[0u8; 16]);

        encode_eap_to_vec(&Eap::AkaPrime(ch))
    }

    #[test]
    fn test_eap_aka_prime_challenge_success() {
        use nextgsim_crypto::eap_aka_prime::run_eap_aka_prime;
        use nextgsim_crypto::kdf::hmac_sha256;
        use nextgsim_nas::{
            decode_eap, encode_eap_to_vec, Eap, EapAkaPrime, EapAkaSubType, EapAttributeType,
            EapCode,
        };

        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);

        let sqn: [u8; 6] = [0, 0, 0, 0, 0, 1];
        let amf: [u8; 2] = [0x80, 0x00]; // separation bit must be set
        let net_name = b"5G:mnc070.mcc999.3gppnetwork.org";
        let eap_challenge = build_eap_aka_challenge(sqn, amf, net_name);

        let req = AuthenticationRequest::for_eap_aka(
            NasKeySetIdentifier::new(nextgsim_nas::security::SecurityContextType::Native, 0),
            Abba::new(vec![0x00, 0x00]),
            eap_challenge,
        );
        let mut pdu = Vec::new();
        req.encode(&mut pdu);

        let outs = orch.handle_downlink(&pdu);
        let resp_bytes = first_sent_pdu(&outs);

        // Response must be an AuthenticationResponse
        assert_eq!(
            resp_bytes[2],
            u8::from(MmMessageType::AuthenticationResponse),
            "expected AuthenticationResponse message type"
        );

        let decoded_resp = AuthenticationResponse::decode(&mut &resp_bytes[3..]).unwrap();
        let eap_resp_data = decoded_resp
            .eap_message
            .expect("EAP message missing in response")
            .data;

        // Decode the EAP-Response/AKA'-Challenge
        let resp_eap = decode_eap(&mut &eap_resp_data[..]).unwrap();
        let Eap::AkaPrime(resp_aka) = resp_eap else {
            panic!("expected EAP AKA' response");
        };
        assert_eq!(
            resp_aka.code,
            EapCode::Response,
            "EAP code must be Response"
        );
        assert_eq!(
            resp_aka.sub_type,
            EapAkaSubType::AkaChallenge,
            "EAP subtype must be AKA-Challenge"
        );

        // Derive expected values independently from TS 35.207 Test Set 1
        let m = Milenage::new(&TEST_K, &compute_opc(&TEST_K, &TEST_OP));
        let expected_res = m.f2(&TEST_RAND);
        let ck = m.f3(&TEST_RAND);
        let ik = m.f4(&TEST_RAND);
        let ak = m.f5(&TEST_RAND);
        let mut sqn_xor_ak = [0u8; 6];
        for i in 0..6 {
            sqn_xor_ak[i] = sqn[i] ^ ak[i];
        }
        let supi = "999700000000001";
        let (keys, _kausf) = run_eap_aka_prime(&ck, &ik, net_name, &sqn_xor_ak, supi.as_bytes());

        // AT_RES: put_res stores 2-byte bit-length prefix then the RES bytes
        let (_, res_raw) = resp_aka
            .attributes
            .iter_ordered()
            .find(|(k, _)| *k == EapAttributeType::AtRes)
            .expect("AT_RES missing in EAP response");
        assert_eq!(
            &res_raw[2..],
            &expected_res[..],
            "AT_RES must equal Milenage f2(RAND)"
        );

        // AT_MAC: rebuild the response with MAC zeroed (same attribute order as impl)
        // and recompute HMAC-SHA-256, truncated to 128 bits (RFC 9048 §6.3)
        let mut verify_msg =
            EapAkaPrime::new(EapCode::Response, resp_aka.id, EapAkaSubType::AkaChallenge);
        verify_msg.attributes.put_res(&expected_res);
        verify_msg.attributes.put_mac(&[0u8; 16]);
        let zeroed_bytes = encode_eap_to_vec(&Eap::AkaPrime(verify_msg));
        let computed_mac = hmac_sha256(&keys.k_aut, &zeroed_bytes);

        // get_mac() strips the 2-byte reserved prefix and returns the 16-byte MAC
        let received_mac = resp_aka
            .attributes
            .get_mac()
            .expect("AT_MAC missing in EAP response");
        assert_eq!(
            received_mac,
            &computed_mac[..16],
            "AT_MAC must be HMAC-SHA-256(K_aut, zeroed_packet)[..16]"
        );

        // Key hierarchy must be derived after EAP-AKA'
        assert!(
            orch.security_context().keys().has_kamf(),
            "KAMF must be derived after EAP-AKA' challenge"
        );
    }

    // ------------------------------------------------------------------------
    // UE policy delivery service (UPDP) — Wave-6 E8
    // ------------------------------------------------------------------------

    /// E1 vector (f): complete MANAGE UE POLICY COMMAND content, re-cited
    /// verbatim from the hand-derived E1 golden vectors in
    /// nextgcore/src/libs/nextgcore-nas/tests/ue_policy_golden_vectors/data.rs.
    /// These bytes are the exact output of the INDEPENDENT nextgcore encoder,
    /// so decoding them here is the cross-stack strict-peer oracle: the two
    /// codecs must agree byte-for-byte. (PTI 0x80; one PLMN 001/01 sublist; one
    /// UPSC-1 instruction; one URSP part = catch-all rule → internet.)
    const E1_VEC_F_COMMAND: &[u8] = &[
        0x80, 0x01, 0x00, 0x2B, 0x00, 0x29, 0x00, 0xF1, 0x10, 0x00, 0x24, 0x00, 0x01, 0x00, 0x20,
        0x01, 0x00, 0x1D, 0xFF, 0x00, 0x01, 0x01, 0x00, 0x17, 0x00, 0x15, 0xFF, 0x00, 0x12, 0x01,
        0x01, 0x02, 0x01, 0x01, 0x04, 0x09, 0x08, 0x69, 0x6E, 0x74, 0x65, 0x72, 0x6E, 0x65, 0x74,
        0x08, 0x03,
    ];

    fn plmn_001_01() -> PlmnId {
        PlmnId {
            mcc: [0, 0, 1],
            mnc: [0, 1, 0],
            mnc_len: 2,
        }
    }

    #[test]
    fn test_ue_policy_command_stores_and_completes() {
        use nextgsim_nas::messages::mm::ue_policy::TrafficDescriptorComponent;
        let mut orch = new_orch();
        let reaction = orch.handle_ue_policy_command(E1_VEC_F_COMMAND);
        // COMPLETE echoes the command PTI (0x80) + message type 0x02.
        assert_eq!(reaction, UePolicyReaction::Reply(vec![0x80, 0x02]));
        // Exactly one section stored, at (PLMN 001/01, UPSC 1).
        assert_eq!(orch.ue_policy_section_count(), 1);
        let section = orch
            .ue_policy_section(plmn_001_01(), 1)
            .expect("section (001/01, UPSC 1) must be stored");
        let rules = section.ursp_rules().expect("URSP rules present");
        assert_eq!(rules.len(), 1);
        assert_eq!(rules[0].precedence, 255);
        assert_eq!(
            rules[0].traffic_descriptor,
            vec![TrafficDescriptorComponent::MatchAll]
        );
    }

    // ========================================================================
    // UE STATE INDICATION in REGISTRATION REQUEST (TS 24.501 §5.5.1.2.2) — #48
    // ========================================================================

    /// The Payload container on the WIRE Registration Request, if any.
    ///
    /// Deciphers when the request is security protected, which is the case that
    /// matters here: the Payload container is NOT a cleartext IE (TS 24.501
    /// §4.4.6), so it only reaches the wire once a security context is active.
    fn registration_payload_container(
        orch: &mut MmOrchestrator,
    ) -> (Option<PayloadContainerType>, Option<Vec<u8>>) {
        let outs = orch.start_registration(RegistrationType::InitialRegistration);
        let pdu = first_sent_pdu(&outs).to_vec();
        let (_, req) = open_registration_request(orch, &pdu);
        (req.payload_container_type, req.payload_container)
    }

    /// The Payload container on the FULL request stashed for replay inside the
    /// SECURITY MODE COMPLETE NAS message container (TS 24.501 §4.4.6 a) 1)).
    fn stashed_payload_container(orch: &MmOrchestrator) -> Option<Vec<u8>> {
        let full = orch
            .last_registration_request
            .as_ref()
            .expect("the full request is stashed for the SMC container");
        RegistrationRequest::decode(&mut &full[3..])
            .expect("decodes")
            .payload_container
    }

    /// An orchestrator with an ACTIVE security context, ready to start a fresh
    /// registration -- which is what a RE-registration is, and the only case in
    /// which the Payload container reaches the wire (§4.4.6).
    ///
    /// `establish_security_context` leaves the state machine mid-procedure, so it
    /// is returned to DEREGISTERED; otherwise `start_registration` short-circuits
    /// on its "already in progress" guard and emits nothing.
    fn registered_orch() -> MmOrchestrator {
        let mut orch = establish_security_context();
        orch.state_mut().switch_mm_state(MmSubState::Deregistered);
        orch
    }

    /// Store a UE policy section for THIS UE's PLMN (999/70), so §5.5.1.2.2's
    /// "HPLMN or selected PLMN" condition is satisfied.
    ///
    /// The shipped E1 fixture stores at PLMN 001/01, which is deliberately NOT
    /// this UE's PLMN — see `a_section_for_another_plmn_is_not_reported`.
    fn store_section_for_own_plmn(orch: &mut MmOrchestrator, upsc: u16) {
        let mut cmd = E1_VEC_F_COMMAND.to_vec();
        // The command's sublist PLMN sits after PTI, type, list length (2) and
        // sublist length (2): octets 6..9.
        let own = encode_plmn_bcd(999, 70, false);
        cmd[6..9].copy_from_slice(&own);
        // ... and the instruction's UPSC after the PLMN: octets 11..13
        // (instruction length is at 9..11).
        cmd[11..13].copy_from_slice(&upsc.to_be_bytes());
        let reaction = orch.handle_ue_policy_command(&cmd);
        assert!(
            matches!(reaction, UePolicyReaction::Reply(_)),
            "the fixture must be accepted, got {reaction:?}"
        );
    }

    /// #48: a REGISTRATION REQUEST from a UE holding a policy section for its own
    /// PLMN carries the UE STATE INDICATION in the Payload container, with the
    /// Payload container type set to "UE policy container" (§5.5.1.2.2).
    #[test]
    fn a_stored_policy_section_is_reported_in_the_registration_request() {
        let mut orch = registered_orch();
        store_section_for_own_plmn(&mut orch, 4);
        assert_eq!(orch.ue_policy_section_count(), 1, "precondition");

        let (container_type, container) = registration_payload_container(&mut orch);
        assert_eq!(
            container_type,
            Some(PayloadContainerType::UePolicyContainer),
            "§8.2.6.17A NOTE: the only value this IE takes in a REGISTRATION REQUEST"
        );
        let container = container.expect("the Payload container must be present");

        // Decoded rather than byte-compared, so the assertion is about WHAT is
        // reported; the byte layout is pinned in nextgsim-nas's own tests.
        let indication =
            UeStateIndication::decode(&container).expect("a valid UE STATE INDICATION");
        assert!(
            (ue_policy::UE_PTI_MIN..=ue_policy::UE_PTI_MAX).contains(&indication.pti),
            "PTI {} must be in the UE-initiated range 01H-77H (D.1.2); 0 is not a PTI",
            indication.pti
        );
        assert_eq!(indication.upsi_list.len(), 1);
        assert_eq!(
            indication.upsi_list[0].plmn_id,
            PlmnId::from_bcd(encode_plmn_bcd(999, 70, false)).unwrap()
        );
        assert_eq!(
            indication.upsi_list[0].upscs,
            vec![4],
            "the UPSC the PCF assigned must be the one reported"
        );
        assert!(
            indication.classmark.andsp,
            "the UPDP codec stores an ANDSP part, so ANDSP is claimed"
        );
        assert!(
            !indication.classmark.ursp_in_eps
                && !indication.classmark.vps_ursp
                && !indication.classmark.report_ursp_rule_enforcement,
            "capabilities this tree does not have must not be claimed"
        );
    }

    /// #48: a clean first attach carries NO Payload container.
    ///
    /// This is the default path and the one that must not regress: §5.5.1.2.2's
    /// obligation is conditional on holding a stored section, and a container
    /// sent unconditionally would make every registration carry an IE with
    /// nothing to report.
    #[test]
    fn a_clean_first_attach_carries_no_payload_container() {
        let mut orch = registered_orch();
        assert_eq!(orch.ue_policy_section_count(), 0, "precondition");
        let (container_type, container) = registration_payload_container(&mut orch);
        assert_eq!(container, None, "no stored section, no container");
        assert_eq!(
            container_type, None,
            "§8.2.6.17A: the type IE exists only to describe a container"
        );
    }

    /// #48: a section stored for a DIFFERENT PLMN is not reported.
    ///
    /// §5.5.1.2.2 scopes the report to sections whose UPSI names the HPLMN or the
    /// selected PLMN. Reporting a foreign PLMN's UPSC would tell this PCF the UE
    /// holds a section it did not issue — and the shipped E1 fixture stores at
    /// 001/01 while this UE is on 999/70, so an unfiltered implementation passes
    /// the positive test above and fails here.
    #[test]
    fn a_section_for_another_plmn_is_not_reported() {
        let mut orch = registered_orch();
        orch.handle_ue_policy_command(E1_VEC_F_COMMAND);
        assert_eq!(
            orch.ue_policy_section_count(),
            1,
            "precondition: a section IS stored, just not for this PLMN"
        );
        assert!(
            orch.ue_policy_section(plmn_001_01(), 1).is_some(),
            "precondition: stored at 001/01"
        );

        let (_, container) = registration_payload_container(&mut orch);
        assert_eq!(
            container, None,
            "only HPLMN / selected-PLMN sections are reportable (§5.5.1.2.2)"
        );
    }

    /// #48: two sections for this PLMN are reported as two UPSCs in one sublist,
    /// in a deterministic order.
    ///
    /// The store is a `HashMap`, so without an explicit sort the encoded bytes
    /// would vary run to run — which would make any byte-level assertion, here or
    /// at a peer, flaky rather than wrong.
    #[test]
    fn multiple_sections_are_reported_in_a_stable_order() {
        let mut orch = registered_orch();
        // FOUR sections, stored in DESCENDING order. Two would make this guard a
        // coin flip -- an unsorted HashMap walk yields ascending order half the
        // time -- so it is four, where the odds of accidentally passing are 1/24.
        for upsc in [9u16, 7, 4, 2] {
            store_section_for_own_plmn(&mut orch, upsc);
        }
        assert_eq!(orch.ue_policy_section_count(), 4, "precondition");

        let (_, container) = registration_payload_container(&mut orch);
        let indication =
            UeStateIndication::decode(&container.expect("container")).expect("valid indication");
        assert_eq!(indication.upsi_list.len(), 1, "one PLMN, one sublist");
        assert_eq!(
            indication.upsi_list[0].upscs,
            vec![2, 4, 7, 9],
            "ascending UPSC: the encoded bytes must be a function of the stored state, not \
             of HashMap iteration order"
        );
    }

    /// #48: with NO security context the indication is NOT on the wire, but IS in
    /// the full request stashed for the SECURITY MODE COMPLETE container.
    ///
    /// This is where §5.5.1.2.2 and §4.4.6 meet, and the answer is not obvious.
    /// §5.5.1.2.2 says the *initial* REGISTRATION REQUEST shall carry the UE
    /// STATE INDICATION; §4.4.6 enumerates the cleartext IEs of a REGISTRATION
    /// REQUEST and **the Payload container is not among them**, so a UE with no
    /// valid 5G NAS security context may not send it in the clear. §4.4.6 a) 1)
    /// resolves it: the entire request, non-cleartext IEs included, is replayed
    /// inside the NAS message container of SECURITY MODE COMPLETE.
    ///
    /// So the obligation is met without ever putting a UPSI list — which names
    /// what policy this subscriber holds — on an unprotected radio link.
    #[test]
    fn without_security_the_indication_travels_in_the_smc_container_not_in_the_clear() {
        let mut orch = new_orch();
        store_section_for_own_plmn(&mut orch, 4);
        assert!(
            !orch.security_context().is_active(),
            "precondition: no security context"
        );

        let (container_type, container) = registration_payload_container(&mut orch);
        assert_eq!(
            container, None,
            "the Payload container is not a cleartext IE (§4.4.6): it must not be sent \
             unprotected"
        );
        assert_eq!(container_type, None);

        let stashed = stashed_payload_container(&orch)
            .expect("the full request must carry it for the SMC container (§4.4.6 a) 1))");
        let indication = UeStateIndication::decode(&stashed).expect("a valid indication");
        assert_eq!(indication.upsi_list[0].upscs, vec![4]);
    }

    /// #48: successive registrations use DIFFERENT PTIs (D.2.2.2 a): "allocate a
    /// PTI value currently not used").
    #[test]
    fn successive_indications_use_different_ptis() {
        let mut orch = registered_orch();
        store_section_for_own_plmn(&mut orch, 1);

        let first =
            UeStateIndication::decode(&registration_payload_container(&mut orch).1.unwrap())
                .unwrap()
                .pti;
        // Return to a state from which another registration can be started
        // (the same "already in progress" guard as in `registered_orch`).
        orch.state_mut().switch_mm_state(MmSubState::Deregistered);
        let second =
            UeStateIndication::decode(&registration_payload_container(&mut orch).1.unwrap())
                .unwrap()
                .pti;
        assert_ne!(first, second, "a reused PTI is not 'currently not used'");
        for pti in [first, second] {
            assert!((ue_policy::UE_PTI_MIN..=ue_policy::UE_PTI_MAX).contains(&pti));
        }
    }

    #[test]
    fn test_ue_policy_complete_pti_is_echoed() {
        // A different PCF PTI must be echoed verbatim in the COMPLETE.
        let mut cmd = E1_VEC_F_COMMAND.to_vec();
        cmd[0] = 0xC7;
        let mut orch = new_orch();
        assert_eq!(
            orch.handle_ue_policy_command(&cmd),
            UePolicyReaction::Reply(vec![0xC7, 0x02])
        );
    }

    #[test]
    fn test_ue_policy_malformed_command_rejects_not_crash() {
        let mut orch = new_orch();
        // Truncate the command anywhere past its PTI/type/length header: the
        // declared list length no longer matches the bytes present, so the UE
        // must answer a REJECT (never panic) and must NOT store anything.
        for cut in 4..E1_VEC_F_COMMAND.len() {
            match orch.handle_ue_policy_command(&E1_VEC_F_COMMAND[..cut]) {
                UePolicyReaction::Reply(bytes) => {
                    assert_eq!(bytes[0], 0x80, "REJECT must echo the PTI");
                    assert_eq!(bytes[1], 0x03, "message type must be COMMAND REJECT");
                }
                UePolicyReaction::Ignore => {}
            }
        }
        assert_eq!(
            orch.ue_policy_section_count(),
            0,
            "a rejected command stores nothing (fail-closed)"
        );
    }

    #[test]
    fn test_ue_policy_delete_section() {
        let mut orch = new_orch();
        assert_eq!(
            orch.handle_ue_policy_command(E1_VEC_F_COMMAND),
            UePolicyReaction::Reply(vec![0x80, 0x02])
        );
        assert_eq!(orch.ue_policy_section_count(), 1);
        // A command with a single instruction carrying UPSC 1 and NO parts
        // deletes the section (TS 24.501 D.2.1.3).
        let delete_cmd = [
            0x80u8, 0x01, 0x00, 0x09, 0x00, 0x07, 0x00, 0xF1, 0x10, 0x00, 0x02, 0x00, 0x01,
        ];
        assert_eq!(
            orch.handle_ue_policy_command(&delete_cmd),
            UePolicyReaction::Reply(vec![0x80, 0x02])
        );
        assert_eq!(
            orch.ue_policy_section_count(),
            0,
            "an empty-parts instruction deletes the section"
        );
    }

    #[test]
    fn test_ue_policy_too_short_is_ignored() {
        let mut orch = new_orch();
        // < 2 octets: no PTI can be recovered → dropped (no reply, no crash).
        assert_eq!(
            orch.handle_ue_policy_command(&[0x80]),
            UePolicyReaction::Ignore
        );
        assert_eq!(orch.handle_ue_policy_command(&[]), UePolicyReaction::Ignore);
        assert_eq!(orch.ue_policy_section_count(), 0);
    }

    // ------------------------------------------------------------------------
    // Wave-6 I5 — NAS-plane KgNB derivation for AS security
    // ------------------------------------------------------------------------

    #[test]
    fn test_derive_kgnb_for_as_security() {
        use nextgsim_crypto::kdf::derive_kgnb;
        let mut orch = new_orch();
        // No KAMF yet → None (NAS security not established).
        assert!(orch.derive_kgnb_for_as_security(0).is_none());

        // Seed a KAMF; KgNB must equal derive_kgnb(KAMF, the COUNT handed in,
        // 3GPP-access) — the same value the AMF sends the gNB as SecurityKey
        // (TS 33.501 Annex A.9).
        let kamf = [0x22u8; 32];
        orch.sec.keys_mut().set_kamf(&kamf);
        assert_eq!(
            orch.derive_kgnb_for_as_security(0),
            Some(derive_kgnb(&kamf, 0, 0x01))
        );
        // And the COUNT is genuinely load-bearing: a different one yields a
        // different key, which is the whole reason issue #203's off-by-one was
        // fatal to the resumeMAC-I.
        assert_ne!(
            orch.derive_kgnb_for_as_security(0),
            orch.derive_kgnb_for_as_security(1)
        );
    }

    /// **Issue #203.** The KgNB the NAS plane hands RRC must be derived from the
    /// uplink NAS COUNT the Security Mode Complete was SENT under — not the
    /// post-increment value left behind once `protect_uplink` has consumed it.
    ///
    /// TS 33.501 §6.8.1.1.2.3: "The NAS SMC complete message shall include the
    /// start value of the uplink NAS COUNT that is used as freshness parameter in
    /// the KgNB derivation". The AMF derives from the COUNT it accepts off that
    /// message's own header (its `ul_count` is committed to the verified candidate),
    /// so the UE must use the same one.
    ///
    /// Asserted through the real `handle_downlink` SMC path, and positively: the
    /// handed-out key is compared against `derive_kgnb` at the COUNT actually
    /// carried in the emitted SMComplete's sequence-number octet, which is read off
    /// the PDU rather than assumed. Before the fix the key matched COUNT 1 while the
    /// PDU carried SQN 0.
    #[test]
    fn the_kgnb_uses_the_count_the_security_mode_complete_was_sent_under() {
        use nextgsim_crypto::kdf::derive_kgnb;

        let mut orch = MmOrchestrator::new(test_identity());
        let outs = orch.start_registration(RegistrationType::InitialRegistration);
        assert_eq!(outs.len(), 1);
        let auth_pdu = build_auth_request_pdu([0, 0, 0, 0, 0, 1], [0x80, 0x00]);
        let _ = orch.handle_downlink(&auth_pdu);

        let smc_pdu = build_protected_smc(&orch, 2, 2, None);
        let outs = orch.handle_downlink(&smc_pdu);

        // The SMComplete as it goes on the wire. Octet 6 is the sequence number
        // (TS 24.501 §9.1.1: EPD, SHT, 4-octet MAC, SQN), i.e. the low 8 bits of the
        // uplink NAS COUNT this message was protected with.
        let complete = first_sent_pdu(&outs);
        assert_eq!(
            complete[1], 0x04,
            "the SMComplete must use SHT 0x04 (new security context)"
        );
        let wire_sqn = complete[6];

        let handed = outs
            .iter()
            .find_map(|o| match o {
                MmOutput::AsSecurityKgnb(k) => Some(*k),
                _ => None,
            })
            .expect(
                "the SMComplete must hand the RRC plane a KgNB; without one the resume \
                 path has no K_RRCint at all (issue #201)",
            );

        let kamf = *orch.security_context().keys().kamf().expect("kamf");
        assert_eq!(
            handed,
            derive_kgnb(&kamf, u32::from(wire_sqn), 0x01),
            "the KgNB must be derived from the uplink NAS COUNT the SMComplete went out \
             under (SQN {wire_sqn} on the wire), per TS 33.501 §6.8.1.1.2.3. Matching \
             COUNT {} instead is issue #203's off-by-one: protect_uplink had already \
             incremented, so every AS key differed from the AMF's and the resumeMAC-I \
             of TS 38.331 §5.3.13.3 could never verify",
            u32::from(wire_sqn) + 1
        );

        // The post-send COUNT really is different, so the assertion above is not
        // vacuously satisfied by the two values happening to coincide.
        assert_ne!(
            orch.security_context().uplink_count().to_u32(),
            u32::from(wire_sqn),
            "protect_uplink must advance the COUNT, or there would be no off-by-one to \
             get wrong and this test would prove nothing"
        );
    }

    // ------------------------------------------------------------------------
    // UUAA-MM (#58, TS 23.256 §5.2.2 / TS 24.501 §9.11.2.10)
    // ------------------------------------------------------------------------

    /// A UE configured as an aerial UE with a UUAA payload available.
    fn aerial_ue_config() -> UeConfig {
        let mut config = UeConfig::default();
        config.uav_config = Some(nextgsim_common::config::UavConfig {
            is_aerial_ue: true,
            uav_id: Some("FAA-N12345".to_string()),
            uuaa_payload_hex: Some("a1b2c3".to_string()),
            ..Default::default()
        });
        config
    }

    fn slaa_response_container(slar: ServiceLevelAaResult) -> Vec<u8> {
        ServiceLevelAaContainer {
            response: Some(ServiceLevelAaResponse {
                slar,
                c2ar: ServiceLevelAaResult::NoInformation,
            }),
            ..Default::default()
        }
        .encode()
    }

    #[test]
    fn a_uuaa_success_reaches_the_uav_context_authorization_state() {
        // The wiring the issue asks for: a DL NAS TRANSPORT Service-level-AA
        // response must land on UavContext::auth_state, not in a private field.
        let mut orch = MmOrchestrator::from_config(test_identity(), &aerial_ue_config());
        assert_eq!(
            orch.uav_authorization_state(),
            Some(UavAuthorizationState::NotAuthorized)
        );

        orch.handle_service_level_aa_container(&slaa_response_container(
            ServiceLevelAaResult::Successful,
        ));

        assert_eq!(orch.uuaa_state(), UuaaState::Authorized);
        assert_eq!(
            orch.uav_authorization_state(),
            Some(UavAuthorizationState::Authorized)
        );
    }

    #[test]
    fn a_uuaa_revocation_reaches_the_uav_context_authorization_state() {
        // The direction that matters for safety: an authorized UAV told its
        // authorization is revoked must stop reading as authorized.
        let mut orch = MmOrchestrator::from_config(test_identity(), &aerial_ue_config());
        orch.handle_service_level_aa_container(&slaa_response_container(
            ServiceLevelAaResult::Successful,
        ));
        assert_eq!(
            orch.uav_authorization_state(),
            Some(UavAuthorizationState::Authorized)
        );

        orch.handle_service_level_aa_container(&slaa_response_container(
            ServiceLevelAaResult::NotSuccessfulOrRevoked,
        ));

        assert_eq!(orch.uuaa_state(), UuaaState::Rejected);
        assert_eq!(
            orch.uav_authorization_state(),
            Some(UavAuthorizationState::Revoked)
        );
    }

    #[test]
    fn a_non_aerial_ue_has_no_uav_context_and_no_uuaa_payload() {
        // A UE that is not a UAV must not answer a UUAA pending indication: it
        // would be claiming a UAS identity it does not have.
        let mut orch = MmOrchestrator::from_config(test_identity(), &UeConfig::default());
        assert_eq!(orch.uav_authorization_state(), None);

        let pending = ServiceLevelAaContainer {
            pending_indication: Some(true),
            ..Default::default()
        }
        .encode();
        assert_eq!(
            orch.handle_service_level_aa_container(&pending),
            UuaaReaction::Nothing
        );
    }

    #[test]
    fn an_aerial_ue_with_an_unparsable_uuaa_payload_sends_nothing() {
        // "a1b2c" is odd-length hex: not a payload. The UE must not send a
        // half-decoded or empty one.
        let mut config = aerial_ue_config();
        config.uav_config.as_mut().unwrap().uuaa_payload_hex = Some("a1b2c".to_string());
        let mut orch = MmOrchestrator::from_config(test_identity(), &config);

        let pending = ServiceLevelAaContainer {
            pending_indication: Some(true),
            ..Default::default()
        }
        .encode();
        assert_eq!(
            orch.handle_service_level_aa_container(&pending),
            UuaaReaction::Nothing
        );
        assert_eq!(orch.uuaa_state(), UuaaState::Pending);
        // The UAV is not authorized while an unanswerable request is pending.
        assert_eq!(
            orch.uav_authorization_state(),
            Some(UavAuthorizationState::AuthorizationRequested)
        );
    }

    /// The `uuaa-mm` gate, asserted from the live orchestrator in whichever
    /// configuration is being built. Both arms exist so neither is compiled
    /// without being checked -- the CI `uuaa-mm` job runs the enabled one.
    #[cfg(feature = "uuaa-mm")]
    #[test]
    fn with_uuaa_mm_enabled_a_pending_indication_produces_an_uplink() {
        let mut orch = MmOrchestrator::from_config(test_identity(), &aerial_ue_config());
        let pending = ServiceLevelAaContainer {
            pending_indication: Some(true),
            ..Default::default()
        }
        .encode();

        let UuaaReaction::SendUplink(pdu) = orch.handle_service_level_aa_container(&pending) else {
            panic!("with uuaa-mm on, a pending indication must produce an uplink");
        };
        // Plain UL NAS TRANSPORT with payload container type 9, carrying the
        // configured payload.
        assert_eq!(&pdu[..4], &[0x7E, 0x00, 0x67, 0x09]);
        assert_eq!(
            ServiceLevelAaContainer::decode(&pdu[6..])
                .payload
                .as_deref(),
            Some(&[0xA1, 0xB2, 0xC3][..])
        );
        assert_eq!(orch.uuaa_state(), UuaaState::Requested);
    }

    #[cfg(not(feature = "uuaa-mm"))]
    #[test]
    fn without_uuaa_mm_a_pending_indication_is_recorded_and_not_answered() {
        let mut orch = MmOrchestrator::from_config(test_identity(), &aerial_ue_config());
        let pending = ServiceLevelAaContainer {
            pending_indication: Some(true),
            ..Default::default()
        }
        .encode();

        assert_eq!(
            orch.handle_service_level_aa_container(&pending),
            UuaaReaction::Nothing
        );
        // Recorded, so the default build is honest about having been asked.
        assert_eq!(orch.uuaa_state(), UuaaState::Pending);
        assert_eq!(
            orch.uav_authorization_state(),
            Some(UavAuthorizationState::AuthorizationRequested)
        );
    }

    #[test]
    fn the_configured_caa_id_reaches_the_uav_identity() {
        let orch = MmOrchestrator::from_config(test_identity(), &aerial_ue_config());
        assert_eq!(
            orch.uav.as_ref().unwrap().identity.caa_level_id.as_deref(),
            Some("FAA-N12345")
        );
    }

    #[test]
    fn a_uuaa_payload_hex_round_trips_through_the_config_accessor() {
        let config = aerial_ue_config();
        let uav = config.uav_config.as_ref().unwrap();
        assert_eq!(uav.uuaa_payload(), Some(vec![0xA1, 0xB2, 0xC3]));

        // Absent, empty, odd-length and non-hex all yield no payload rather
        // than a partial one.
        for hex in [None, Some(""), Some("a1b2c"), Some("zz")] {
            let candidate = nextgsim_common::config::UavConfig {
                uuaa_payload_hex: hex.map(str::to_string),
                ..Default::default()
            };
            assert_eq!(candidate.uuaa_payload(), None, "hex={hex:?}");
        }
    }
    // ========================================================================
    // LPP positioning over the NAS payload container (#46, TS 37.355)
    // ========================================================================

    /// The LMF's own hand-derived reference vector (see `nas::lpp`): a
    /// `RequestLocationInformation` asking for RSRP and RSRQ, transaction 0.
    const LMF_LOCATION_REQUEST: &[u8] = &[0x90, 0x01, 0x20, 0x09, 0x30];

    #[test]
    fn an_lpp_container_produces_a_ul_nas_transport_from_the_orchestrator() {
        // The wiring the issue asks for: a DL NAS TRANSPORT LPP container must be
        // answered here rather than falling through to the SM orchestrator, which
        // returns nothing for it.
        use crate::nas::lpp::{LppBody, LppMessage, LppUplink, ServingCellMeasurements};
        use nextgsim_nas::ies::ie1::PayloadContainerType;
        use nextgsim_nas::messages::mm::UlNasTransport;

        let mut orch = new_orch();
        orch.set_serving_cell_measurements(ServingCellMeasurements {
            phys_cell_id: 7,
            arfcn: 1850,
            system_frame_number: Some(100),
            rsrp_result: Some(60),
            rsrq_result: None,
            ..Default::default()
        });

        let LppUplink::Send(pdu) = orch.handle_lpp_container(LMF_LOCATION_REQUEST) else {
            panic!("an LPP location request must be answered");
        };
        assert_eq!(orch.lpp_replies_sent(), 1);

        let ul = UlNasTransport::decode(&mut &pdu[3..]).expect("decodes");
        assert_eq!(ul.payload_container_type, PayloadContainerType::LppMessage);
        let reply = LppMessage::decode(&ul.payload_container).expect("decodes");
        assert_eq!(reply.transaction_id.map(|t| t.transaction_number), Some(0));
        assert!(reply.end_transaction);
        match reply.body {
            Some(LppBody::ProvideLocationInformation {
                measurements: Some(measurements),
                ..
            }) => {
                let element = measurements.primary_cell.expect("primary");
                assert_eq!(element.phys_cell_id, 7, "the cell RRC reported");
                assert_eq!(element.arfcn, 1850);
                assert_eq!(element.system_frame_number, Some(100));
                assert_eq!(element.rsrp_result, Some(60));
            }
            other => panic!("expected ProvideLocationInformation, got {other:?}"),
        }
    }

    /// The SL-RTT measurement LEAVES THE UE in an SLPP container (nextgcore
    /// #557). The request is nextgcore's LMF golden REQUEST_LOCATION_INFORMATION,
    /// wrapped in DL NAS TRANSPORT type 12, and the reply must be announced as
    /// container type 12: an AMF routes on that type, so a reply in the LPP
    /// container would reach the wrong consumer.
    #[test]
    fn a_sidelink_measurement_leaves_the_ue_in_an_slpp_container() {
        use crate::nas::slpp::{SlRttMeasurement, SlppUplink};
        use nextgsim_nas::ies::ie1::PayloadContainerType;
        use nextgsim_nas::messages::mm::UlNasTransport;
        const LMF_REQUEST_LOCATION_INFORMATION: [u8; 10] =
            [0x44, 0x04, 0x22, 0x40, 0x08, 0x00, 0xA0, 0x08, 0x40, 0x00];

        let mut orch = new_orch();
        orch.set_slpp_application_layer_id(Some(vec![0xA5, 0xA5, 0xA5]));
        orch.set_sl_rtt_measurements(vec![SlRttMeasurement::from_range(
            vec![0x5A, 0x5A, 0x5A],
            50.0,
        )]);
        let SlppUplink::Send(pdu) =
            orch.handle_slpp_container(&LMF_REQUEST_LOCATION_INFORMATION, Some(b"corr-1"))
        else {
            panic!("an SLPP location request must be answered");
        };
        let ul = UlNasTransport::decode(&mut &pdu[3..]).expect("decodes");
        assert_eq!(ul.payload_container_type, PayloadContainerType::SlppMessage);
        assert_eq!(ul.additional_info.as_deref(), Some(&b"corr-1"[..]));
        let msg = nextgsim_slpp::decode(&ul.payload_container).expect("SLPP decodes");
        assert_eq!(
            msg.transaction_id.map(|t| t.0),
            Some(2),
            "the LMF's transaction is echoed"
        );
        assert_eq!(orch.slpp_messages_sent(), 1);
    }

    /// An LPP location reply carries no sidelink payload any more, whatever
    /// SL-RTT measurements the UE holds: sidelink ranging is SLPP's.
    #[test]
    fn an_lpp_location_reply_carries_no_sidelink_payload() {
        use crate::nas::lpp::{LppBody, LppMessage, LppUplink, ServingCellMeasurements};
        use crate::nas::slpp::SlRttMeasurement;
        use nextgsim_nas::ies::ie1::PayloadContainerType;
        use nextgsim_nas::messages::mm::UlNasTransport;

        let mut orch = new_orch();
        orch.set_serving_cell_measurements(ServingCellMeasurements {
            phys_cell_id: 7,
            arfcn: 1850,
            system_frame_number: None,
            rsrp_result: Some(60),
            rsrq_result: None,
            ..Default::default()
        });
        orch.set_sl_rtt_measurements(vec![SlRttMeasurement::from_range(vec![1, 2, 3], 50.0)]);
        let LppUplink::Send(pdu) = orch.handle_lpp_container(LMF_LOCATION_REQUEST) else {
            panic!("answered");
        };
        let ul = UlNasTransport::decode(&mut &pdu[3..]).expect("decodes");
        assert_eq!(ul.payload_container_type, PayloadContainerType::LppMessage);
        assert!(matches!(
            LppMessage::decode(&ul.payload_container)
                .expect("decodes")
                .body,
            Some(LppBody::ProvideLocationInformation {
                measurements: Some(_),
                nr_measurements: None,
            })
        ));
    }

    #[test]
    fn the_lpp_report_carries_the_measurements_rrc_last_reported() {
        // The cache is what makes the report a measurement rather than a guess, so a
        // later report must supersede an earlier one.
        use crate::nas::lpp::{LppBody, LppMessage, LppUplink, ServingCellMeasurements};
        use nextgsim_nas::messages::mm::UlNasTransport;

        let mut orch = new_orch();
        let mut reported = Vec::new();
        for (pci, rsrp) in [(1u16, 30u8), (2, 90)] {
            orch.set_serving_cell_measurements(ServingCellMeasurements {
                phys_cell_id: pci,
                arfcn: 1850,
                system_frame_number: None,
                rsrp_result: Some(rsrp),
                rsrq_result: None,
                ..Default::default()
            });
            let LppUplink::Send(pdu) = orch.handle_lpp_container(LMF_LOCATION_REQUEST) else {
                panic!("answered");
            };
            let ul = UlNasTransport::decode(&mut &pdu[3..]).expect("decodes");
            match LppMessage::decode(&ul.payload_container)
                .expect("decodes")
                .body
            {
                Some(LppBody::ProvideLocationInformation {
                    measurements: Some(measurements),
                    ..
                }) => {
                    let element = measurements.primary_cell.expect("primary");
                    reported.push((element.phys_cell_id, element.rsrp_result));
                }
                other => panic!("expected ProvideLocationInformation, got {other:?}"),
            }
        }
        assert_eq!(reported, vec![(1, Some(30)), (2, Some(90))]);
    }

    #[test]
    fn an_lpp_capability_request_is_answered_before_any_measurement_arrives() {
        // A capability transfer does not depend on the radio, so it must not wait for
        // one -- TS 37.355 §5.1.3 has the server ask this first.
        use crate::nas::lpp::{LppBody, LppMessage, LppUplink};
        use nextgsim_nas::messages::mm::UlNasTransport;

        let mut orch = new_orch();
        assert_eq!(
            orch.serving_cell_measurements(),
            crate::nas::lpp::ServingCellMeasurements::default(),
            "nothing has been measured yet"
        );
        // requestCapabilities (c1 index 0) with the E-CID body, transaction 0.
        let request = {
            use crate::nas::lpp::UperWriter;
            let mut w = UperWriter::new();
            w.write_sequence_preamble(None, &[true, false, false, true]);
            w.write_sequence_preamble(Some(false), &[]);
            w.write_extensible_enumerated(0, 1).expect("root");
            w.write_constrained(0, 0, 255).expect("in range");
            w.write_bit(false);
            w.write_choice_index(0, 2).expect("c1");
            w.write_choice_index(0, 16).expect("requestCapabilities");
            w.write_choice_index(0, 2).expect("critExt c1");
            w.write_choice_index(0, 4).expect("r9");
            w.write_sequence_preamble(Some(false), &[false, false, false, true, false]);
            w.write_sequence_preamble(Some(false), &[]);
            w.into_bytes()
        };
        let LppUplink::Send(pdu) = orch.handle_lpp_container(&request) else {
            panic!("a capability request must be answered");
        };
        let ul = UlNasTransport::decode(&mut &pdu[3..]).expect("decodes");
        assert!(matches!(
            LppMessage::decode(&ul.payload_container)
                .expect("decodes")
                .body,
            Some(LppBody::ProvideCapabilities { .. })
        ));
    }

    #[test]
    fn an_undecodable_lpp_container_sends_nothing() {
        use crate::nas::lpp::LppUplink;
        let mut orch = new_orch();
        assert_eq!(orch.handle_lpp_container(&[0xFF; 6]), LppUplink::Nothing);
        assert_eq!(orch.lpp_replies_sent(), 0);
    }

    // ------------------------------------------------------------------
    // #601: per-session user-plane state in CM-CONNECTED
    // ------------------------------------------------------------------

    /// The Uplink data status of the SERVICE REQUEST in `outs`, and whether it
    /// went from 5GMM-IDLE: `None` when `outs` sends none. Opened right after the
    /// send, before any other uplink moves the COUNT.
    fn sent_service_request_601(
        orch: &MmOrchestrator,
        outs: &[MmOutput],
    ) -> Option<(bool, Option<u16>)> {
        let pdu = outs.iter().find_map(|o| match o {
            MmOutput::SendNasPdu(pdu) => Some(pdu.clone()),
            _ => None,
        })?;
        if pdu[1] == 0x01 {
            let (outer, inner) = open_initial_service_request(orch, &pdu);
            let req = inner.unwrap_or(outer);
            return Some((true, req.uplink_data_status));
        }
        let plain = open_uplink(orch, &pdu);
        if plain[2] != 0x4C {
            return None;
        }
        let req = ServiceRequest::decode(&mut &plain[3..]).expect("a SERVICE REQUEST");
        Some((false, req.uplink_data_status))
    }

    /// A protected SERVICE ACCEPT whose PDU session reactivation result marks
    /// `failed` (bit n set = PSI n not re-established), or carries none.
    fn accept_service_request_601(
        orch: &mut MmOrchestrator,
        failed: Option<u16>,
        dl_count: u8,
    ) -> Vec<MmOutput> {
        let mut accept = ServiceAccept::new();
        accept.pdu_session_reactivation_result = failed;
        let mut plain = Vec::new();
        accept.encode(&mut plain);
        let protected = protect_downlink(orch, &plain, dl_count);
        orch.handle_downlink(&protected)
    }

    /// Registered with PDU sessions `psis` up, then the connection is lost
    /// (radio link failure) and the UE is CM-CONNECTED again on a new cell: no
    /// session has a user plane. The next downlink COUNT is 2.
    fn connected_with_sessions_down_601(psis: &[u8]) -> MmOrchestrator {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Connected);
        for &psi in psis {
            orch.on_pdu_session_established(psi);
        }
        let all = uplink_data_status(psis).unwrap();
        assert_eq!(orch.uplink_ready_psis() & all, all, "precondition: up");
        orch.on_nas_signalling_connection_released();
        reconnected_601(&mut orch);
        assert_eq!(orch.uplink_ready_psis() & all, 0, "the user plane went");
        orch
    }

    /// CM-CONNECTED again, on a new NAS signalling connection the AMF has
    /// answered. The initial NAS message that opened it and the AMF's ciphered
    /// reply, which established the secure exchange on it (TS 24.501 §4.4.2.5
    /// a)), are not modelled, so the uplink is ciphered (§4.4.5, #603).
    fn reconnected_601(orch: &mut MmOrchestrator) {
        orch.state_mut().switch_cm_state(CmState::Connected);
        orch.secure_exchange = true;
    }

    fn psi_bits_601(psis: &[u8]) -> u16 {
        uplink_data_status(psis).unwrap_or(0)
    }

    /// #601, the gNB-restart path seen live: RLF, a mobility registration on
    /// the new gNB with nothing held (no follow-on), the AN release, a page
    /// answered with a SERVICE REQUEST naming no session, and its SERVICE
    /// ACCEPT. The user plane of PSI 1 is still down, so its next uplink in
    /// CM-CONNECTED is held and asks with a SERVICE REQUEST naming exactly PSI 1.
    /// Before, any SERVICE ACCEPT cleared one flag: the uplink went to a gNB with
    /// no tunnel for it, and no request was ever sent.
    #[test]
    fn after_a_page_answered_for_no_session_uplink_asks_for_its_user_plane_601() {
        let psi1 = psi_bits_601(&[1]);
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Connected);
        orch.on_pdu_session_established(1);

        // gNB restart: RLF, then a mobility registration with nothing held.
        orch.on_nas_signalling_connection_released();
        let outs = orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
        let (_outer, full) = open_registration_request(&orch, first_sent_pdu(&outs));
        assert_eq!(full.uplink_data_status, None, "nothing held");
        let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
            SmsOverNasAllowed::NotAllowed,
            RegistrationResultValue::ThreeGppAccess,
        ));
        acc.tai_list = Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x01]);
        let mut plain = Vec::new();
        acc.encode(&mut plain);
        orch.state_mut().switch_cm_state(CmState::Connected);
        orch.handle_downlink(&protect_downlink(&orch, &plain, 2));
        assert_eq!(orch.uplink_ready_psis() & psi1, 0, "no user plane yet");

        // The AN release, then a page answered from 5GMM-IDLE.
        orch.on_nas_signalling_connection_released();
        let outs = orch.start_service_request(ServiceType::MobileTerminatedServices, None);
        assert_eq!(sent_service_request_601(&orch, &outs), Some((true, None)));
        orch.state_mut().switch_cm_state(CmState::Connected);
        accept_service_request_601(&mut orch, None, 3);
        assert!(!orch.service_request_in_progress());

        assert_eq!(
            orch.uplink_ready_psis() & psi1,
            0,
            "the page's SERVICE ACCEPT named no session: PSI 1's uplink is held"
        );
        let outs = orch.uplink_pending(Some(1));
        assert_eq!(
            sent_service_request_601(&orch, &outs),
            Some((false, Some(psi1))),
            "a SERVICE REQUEST from CM-CONNECTED naming PSI 1: {outs:?}"
        );
        // The burst behind the first packet sends nothing more.
        assert!(orch.uplink_pending(Some(1)).is_empty());
        assert_eq!(orch.uplink_ready_psis() & psi1, 0);

        accept_service_request_601(&mut orch, Some(0), 4);
        assert_eq!(orch.uplink_ready_psis() & psi1, psi1, "user plane back");
        assert!(orch.uplink_user_plane_ready());
        assert_eq!(orch.held_uplink_data_status, None);
        assert!(orch.uplink_pending(Some(1)).is_empty(), "sent, no request");
    }

    /// #601, the reactivation-failure path (nextgcore #2309): the SERVICE
    /// ACCEPT reports PSI 1 not re-established. Its uplink stays held, and it is
    /// asked for again only after a backoff of 1 s, then 2 s, ...: not once per
    /// packet. Success resets the backoff.
    #[test]
    fn a_session_the_network_did_not_re_establish_backs_off_before_asking_again_601() {
        let psi1 = psi_bits_601(&[1]);
        let mut orch = connected_with_sessions_down_601(&[1]);
        let outs = orch.uplink_pending(Some(1));
        assert_eq!(
            sent_service_request_601(&orch, &outs),
            Some((false, Some(psi1)))
        );
        let outs = accept_service_request_601(&mut orch, Some(psi1), 2);
        assert!(outs.is_empty(), "no new request at once: {outs:?}");
        assert_eq!(orch.uplink_ready_psis() & psi1, 0, "still down");
        assert_eq!(orch.held_uplink_data_status, Some(psi1), "still held");

        for _ in 0..50 {
            assert!(
                orch.uplink_pending(Some(1)).is_empty(),
                "inside the backoff"
            );
        }
        orch.up_clock_advance += std::time::Duration::from_millis(900);
        assert!(
            orch.tick().is_empty(),
            "0.9 s: still inside the 1 s backoff"
        );
        orch.up_clock_advance += std::time::Duration::from_millis(150);
        let outs = orch.tick();
        assert_eq!(
            sent_service_request_601(&orch, &outs),
            Some((false, Some(psi1))),
            "1 s over: asked again with no new packet"
        );

        // A second failure doubles the wait.
        accept_service_request_601(&mut orch, Some(psi1), 3);
        orch.up_clock_advance += std::time::Duration::from_millis(1500);
        assert!(orch.tick().is_empty(), "1.5 s of a 2 s backoff");
        assert!(orch.uplink_pending(Some(1)).is_empty());
        orch.up_clock_advance += std::time::Duration::from_millis(600);
        let outs = orch.uplink_pending(Some(1));
        assert_eq!(
            sent_service_request_601(&orch, &outs),
            Some((false, Some(psi1))),
            "2 s over: the next packet asks"
        );

        // Success brings the user plane back and resets the backoff.
        accept_service_request_601(&mut orch, Some(0), 4);
        assert_eq!(orch.uplink_ready_psis() & psi1, psi1);
        orch.on_nas_signalling_connection_released();
        reconnected_601(&mut orch);
        let outs = orch.uplink_pending(Some(1));
        assert!(sent_service_request_601(&orch, &outs).is_some());
        accept_service_request_601(&mut orch, Some(psi1), 5);
        orch.up_clock_advance += std::time::Duration::from_millis(1050);
        let outs = orch.tick();
        assert!(
            sent_service_request_601(&orch, &outs).is_some(),
            "back to a 1 s backoff after the success"
        );
    }

    /// #601: two sessions, the network re-establishes one. The good one flows
    /// at once; the bad one stays held and alone is asked for again after its
    /// backoff.
    #[test]
    fn with_two_sessions_a_partial_failure_lets_the_good_one_flow_601() {
        let (psi1, psi5) = (psi_bits_601(&[1]), psi_bits_601(&[5]));
        let mut orch = connected_with_sessions_down_601(&[1, 5]);
        // Uplink on both; one request names what is held. (The first request
        // times out with PSI 5's uplink arriving meanwhile, so the next one
        // names both.)
        let outs = orch.uplink_pending(Some(1));
        assert_eq!(
            sent_service_request_601(&orch, &outs),
            Some((false, Some(psi1)))
        );
        assert!(orch.uplink_pending(Some(5)).is_empty(), "one at a time");
        orch.handle_t3517_expiry();
        orch.timers.stop(TIMER_T3517, true);
        let outs = orch.uplink_pending(Some(1));
        assert_eq!(
            sent_service_request_601(&orch, &outs),
            Some((false, Some(psi1 | psi5))),
            "both down with uplink held"
        );

        // PSI 5 not re-established.
        let outs = accept_service_request_601(&mut orch, Some(psi5), 2);
        assert!(outs.is_empty(), "PSI 5 backs off: {outs:?}");
        assert_eq!(orch.uplink_ready_psis() & psi1, psi1, "PSI 1 flows");
        assert_eq!(orch.uplink_ready_psis() & psi5, 0, "PSI 5 held");
        assert!(!orch.uplink_user_plane_ready(), "not every session is up");
        assert!(
            orch.uplink_pending(Some(1)).is_empty(),
            "PSI 1 needs nothing"
        );
        assert!(orch.uplink_pending(Some(5)).is_empty(), "PSI 5 backs off");

        orch.up_clock_advance += std::time::Duration::from_millis(1050);
        let outs = orch.tick();
        assert_eq!(
            sent_service_request_601(&orch, &outs),
            Some((false, Some(psi5))),
            "PSI 5 alone is asked for again"
        );
        assert_eq!(
            orch.uplink_ready_psis() & psi1,
            psi1,
            "PSI 1 keeps flowing while PSI 5's request runs"
        );
        accept_service_request_601(&mut orch, Some(0), 3);
        assert_eq!(orch.uplink_ready_psis() & (psi1 | psi5), psi1 | psi5);
        assert!(orch.uplink_user_plane_ready());
    }

    /// #601: a session released while its user plane is down (by the PDU
    /// session status, or locally) leaves the state: it is not named again, and
    /// its backoff does not start a request for it.
    #[test]
    fn a_released_session_drops_out_of_the_user_plane_state_601() {
        let (psi1, psi5) = (psi_bits_601(&[1]), psi_bits_601(&[5]));
        let mut orch = connected_with_sessions_down_601(&[1, 5]);
        orch.uplink_pending(Some(5));
        accept_service_request_601(&mut orch, Some(psi5), 2);
        assert_eq!(orch.held_uplink_data_status, Some(psi5));

        orch.on_pdu_session_released(5);
        assert_eq!(orch.held_uplink_data_status, None, "its uplink goes");
        assert_eq!(orch.up_down & psi5, 0, "no user plane to wait for");
        orch.up_clock_advance += std::time::Duration::from_secs(120);
        assert!(orch.tick().is_empty(), "no request for a released session");

        // PSI 1 is still down and is named alone.
        let outs = orch.uplink_pending(Some(1));
        assert_eq!(
            sent_service_request_601(&orch, &outs),
            Some((false, Some(psi1)))
        );
        // Released while a request for it runs: the Accept does not bring it
        // back, nor ask for it.
        orch.uplink_pending(Some(5));
        orch.on_pdu_session_released(1);
        let outs = accept_service_request_601(&mut orch, Some(0), 3);
        assert!(outs.is_empty(), "{outs:?}");
        assert_eq!(orch.held_uplink_data_status, None);
        assert_eq!(orch.active_pdu_sessions(), 0);
    }

    /// #601, TS 24.501 §5.6.1.2: one SERVICE REQUEST procedure at a time.
    /// Uplink on any session while one runs starts no second one; the SERVICE
    /// ACCEPT then asks for what its request did not name.
    #[test]
    fn one_service_request_procedure_at_a_time_601() {
        let (psi1, psi5) = (psi_bits_601(&[1]), psi_bits_601(&[5]));
        let mut orch = connected_with_sessions_down_601(&[1, 5]);
        let outs = orch.uplink_pending(Some(1));
        assert_eq!(
            sent_service_request_601(&orch, &outs),
            Some((false, Some(psi1)))
        );
        assert!(orch.timers().t3517.is_running());
        for _ in 0..20 {
            assert!(orch.uplink_pending(Some(1)).is_empty());
            assert!(orch.uplink_pending(Some(5)).is_empty());
        }
        orch.up_clock_advance += std::time::Duration::from_secs(5);
        assert!(
            !orch
                .tick()
                .iter()
                .any(|o| matches!(o, MmOutput::SendNasPdu(_))),
            "nothing while T3517 runs"
        );

        let outs = accept_service_request_601(&mut orch, Some(0), 2);
        assert_eq!(
            sent_service_request_601(&orch, &outs),
            Some((false, Some(psi5))),
            "the Accept asks for the session its request did not name"
        );
        assert_eq!(orch.uplink_ready_psis() & psi1, psi1);
        assert_eq!(orch.uplink_ready_psis() & psi5, 0);
    }

    /// #601: against a network that refuses the user plane every time, a UE
    /// with uplink on every 100 ms tick for 10 minutes sends a bounded number of
    /// SERVICE REQUESTs, never two at once, spaced 1 s, 2 s, 4 s, ... and at most
    /// 60 s apart. Without the backoff it sent one per packet.
    #[test]
    fn a_refusing_network_gets_a_bounded_number_of_service_requests_601() {
        let psi1 = psi_bits_601(&[1]);
        let step = std::time::Duration::from_millis(100);
        let mut orch = connected_with_sessions_down_601(&[1]);
        let mut dl = 2u8;
        let mut sent_at = Vec::new();
        for i in 0..6000u32 {
            let mut outs = orch.tick();
            if outs.is_empty() {
                outs = orch.uplink_pending(Some(1));
            }
            if let Some((idle, uds)) = sent_service_request_601(&orch, &outs) {
                assert!(!idle);
                assert_eq!(uds, Some(psi1));
                sent_at.push(step * i);
                // The refusing stub answers at once: PSI 1 not re-established.
                let outs = accept_service_request_601(&mut orch, Some(psi1), dl);
                assert!(
                    sent_service_request_601(&orch, &outs).is_none(),
                    "no request straight after a refusal"
                );
                dl = dl.wrapping_add(1);
            } else {
                assert!(
                    outs.iter().all(|o| !matches!(o, MmOutput::SendNasPdu(_))),
                    "{outs:?}"
                );
            }
            orch.up_clock_advance += step;
        }
        // 0, 1, 3, 7, 15, 31, 63, 123, 183, ... 543 s: 15 requests.
        assert!(
            (14..=16).contains(&sent_at.len()),
            "{} requests: {sent_at:?}",
            sent_at.len()
        );
        let gaps: Vec<_> = sent_at.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(gaps[0] >= std::time::Duration::from_secs(1), "{gaps:?}");
        for w in gaps.windows(2) {
            assert!(w[1] + step >= w[0], "the wait never shrinks: {gaps:?}");
        }
        assert!(
            gaps.iter()
                .all(|g| *g <= UP_REESTABLISH_BACKOFF_MAX + step * 2),
            "capped at 60 s: {gaps:?}"
        );
    }

    // ------------------------------------------------------------------
    // #605: the lower layers' per-session user-plane indication
    // ------------------------------------------------------------------

    /// **#605**, the MT page (TS 24.501 §5.6.1.1 NOTE 1). PSI 1 is active and
    /// the UE is in 5GMM-IDLE. It answers a page with a SERVICE REQUEST naming
    /// no session, and the network sets up PSI 1's user plane: RRC indicates it
    /// established, before the SERVICE ACCEPT (a connected-mode setup, the DRB
    /// first) or after it (Initial Context Setup, the NAS PDU first). The first
    /// uplink on PSI 1 is sent with no further SERVICE REQUEST. Before #605 the
    /// Accept named no session, so PSI 1 stayed down and its first uplink cost
    /// one more request, answered as already up (nextgcore #1728).
    #[test]
    fn after_a_page_the_first_uplink_of_a_session_the_network_set_up_asks_nothing_605() {
        let psi1 = psi_bits_601(&[1]);
        for indication_first in [false, true] {
            let mut orch = establish_security_context();
            let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
            orch.handle_downlink(&acc);
            orch.state_mut().switch_cm_state(CmState::Connected);
            orch.on_pdu_session_established(1);
            orch.on_nas_signalling_connection_released();

            let outs = orch.start_service_request(ServiceType::MobileTerminatedServices, None);
            assert_eq!(sent_service_request_601(&orch, &outs), Some((true, None)));
            orch.state_mut().switch_cm_state(CmState::Connected);
            if indication_first {
                orch.on_user_plane_indication(1, true);
                assert_eq!(
                    orch.uplink_ready_psis(),
                    0,
                    "the request from idle still runs"
                );
            }
            accept_service_request_601(&mut orch, None, 2);
            if !indication_first {
                assert_eq!(
                    orch.uplink_ready_psis() & psi1,
                    0,
                    "the Accept named no session"
                );
                orch.on_user_plane_indication(1, true);
            }

            assert_eq!(
                orch.uplink_ready_psis() & psi1,
                psi1,
                "indication first: {indication_first}: PSI 1's user plane is up"
            );
            let outs = orch.uplink_pending(Some(1));
            assert_eq!(
                sent_service_request_601(&orch, &outs),
                None,
                "indication first: {indication_first}: no SERVICE REQUEST: {outs:?}"
            );
        }
    }

    /// **#605**, a network-initiated DRB release (the SMF deactivating PSI 1's
    /// user plane, TS 23.502 §4.3.7). RRC indicates PSI 1's user plane released:
    /// its uplink is held, and asks with a SERVICE REQUEST from CM-CONNECTED
    /// naming exactly PSI 1 (§5.6.1.1); PSI 2 keeps sending. The DRB that answers
    /// it brings PSI 1 back. A release for a session the UE does not hold changes
    /// nothing. Before #605 the NAS never learned of the release, and PSI 1's
    /// uplink went to a gNB that no longer forwarded it.
    #[test]
    fn a_user_plane_the_network_released_is_asked_for_again_605() {
        let (psi1, psi2) = (psi_bits_601(&[1]), psi_bits_601(&[2]));
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Connected);
        orch.on_pdu_session_established(1);
        orch.on_pdu_session_established(2);
        assert_eq!(orch.uplink_ready_psis() & (psi1 | psi2), psi1 | psi2);

        orch.on_user_plane_indication(5, false);
        assert_eq!(orch.up_down, 0, "PSI 5 is not the UE's");

        orch.on_user_plane_indication(1, false);
        assert_eq!(orch.uplink_ready_psis() & psi1, 0, "PSI 1's uplink is held");
        assert_eq!(orch.uplink_ready_psis() & psi2, psi2, "PSI 2 keeps sending");
        assert!(orch.uplink_pending(Some(2)).is_empty());
        let outs = orch.uplink_pending(Some(1));
        assert_eq!(
            sent_service_request_601(&orch, &outs),
            Some((false, Some(psi1))),
            "a SERVICE REQUEST from CM-CONNECTED naming PSI 1: {outs:?}"
        );

        orch.on_user_plane_indication(1, true);
        accept_service_request_601(&mut orch, Some(0), 2);
        assert_eq!(orch.uplink_ready_psis() & psi1, psi1, "PSI 1 is back");
        assert_eq!(orch.held_uplink_data_status, None);
    }

    /// Registered, CM-CONNECTED, with PDU session 1 up. The next downlink
    /// COUNT is 2 (#605).
    fn connected_with_session_up_605() -> MmOrchestrator {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Connected);
        orch.on_pdu_session_established(1);
        assert_eq!(
            orch.uplink_ready_psis() & psi_bits_601(&[1]),
            psi_bits_601(&[1])
        );
        orch
    }

    /// What RRC indicates for one reconfiguration (#605): the sessions that got
    /// their first DRB, then those that lost their last.
    fn lower_layer_605(orch: &mut MmOrchestrator, established: &[u8], released: &[u8]) {
        for &psi in established {
            orch.on_user_plane_indication(psi, true);
        }
        for &psi in released {
            orch.on_user_plane_indication(psi, false);
        }
    }

    /// **#605 review**, TS 24.501 §5.6.1.1 NOTE 1: the SERVICE ACCEPT inference
    /// does not override the lower layers. RRC released PSI 1's DRB on this
    /// connection and the UE asked for it with a SERVICE REQUEST from
    /// CM-CONNECTED. The SERVICE ACCEPT reports PSI 1 re-established, but no DRB
    /// came: the AMF builds it before the RAN's outcome (TS 23.502 §4.2.3.2
    /// step 12), and the gNB can fail the setup yet forward the NAS PDU. PSI 1
    /// stays down, and its next SERVICE REQUEST waits out the #601 backoff, so a
    /// network that answers without bearers is not asked once per packet. A DRB
    /// that arrives after the Accept brings it up and resets the backoff. On the
    /// next connection RRC has said nothing yet, so the inference applies again
    /// (an INITIAL CONTEXT SETUP delivers the Accept before the DRBs).
    ///
    /// REVERT-VERIFIED: with RRC's report not recorded, or the SERVICE ACCEPT
    /// inference not masked by it, this fails at "no DRB came with the Accept";
    /// with no backoff for a reported session still down, at the Accept's
    /// outputs (it asks again at once); with the report kept across the
    /// connection release, at "a new connection".
    #[test]
    fn the_service_accept_does_not_override_the_lower_layers_605() {
        let psi1 = psi_bits_601(&[1]);
        let mut orch = connected_with_session_up_605();
        lower_layer_605(&mut orch, &[], &[1]);
        let outs = orch.uplink_pending(Some(1));
        assert!(sent_service_request_601(&orch, &outs).is_some());
        let outs = accept_service_request_601(&mut orch, Some(0), 2);
        assert!(outs.is_empty(), "no new request at once: {outs:?}");
        assert_eq!(
            orch.uplink_ready_psis() & psi1,
            0,
            "no DRB came with the Accept: PSI 1 is still down"
        );
        for _ in 0..20 {
            assert!(
                orch.uplink_pending(Some(1)).is_empty(),
                "inside the backoff"
            );
        }
        orch.up_clock_advance += std::time::Duration::from_millis(1050);
        let outs = orch.tick();
        assert_eq!(
            sent_service_request_601(&orch, &outs),
            Some((false, Some(psi1))),
            "asked again after 1 s"
        );
        // The DRB arrives late: up, and the backoff is gone.
        lower_layer_605(&mut orch, &[1], &[]);
        accept_service_request_601(&mut orch, Some(0), 3);
        assert_eq!(orch.uplink_ready_psis() & psi1, psi1);
        assert_eq!(orch.up_backoff[1].failures, 0, "backoff reset");
        assert!(orch.up_backoff[1].until.is_none());

        // A new connection from 5GMM-IDLE: the Accept comes before any DRB,
        // and the lower layers have said nothing on this connection.
        orch.on_nas_signalling_connection_released();
        let outs = orch.uplink_pending(Some(1));
        assert_eq!(
            sent_service_request_601(&orch, &outs),
            Some((true, Some(psi1)))
        );
        orch.state_mut().switch_cm_state(CmState::Connected);
        accept_service_request_601(&mut orch, Some(0), 4);
        assert_eq!(
            orch.uplink_ready_psis() & psi1,
            psi1,
            "a new connection: the Accept's inference applies until the lower layers speak"
        );
    }

    /// **#605 review**: the REGISTRATION ACCEPT inference does not override the
    /// lower layers either. A registration for mobility from CM-CONNECTED names
    /// PSI 1, whose DRB RRC released, in its Uplink data status; the Accept
    /// reports it re-established but no DRB came, so it stays down until one
    /// does.
    ///
    /// REVERT-VERIFIED: with the REGISTRATION ACCEPT inference not masked by
    /// RRC's report, or the report not recorded, this fails at "no DRB yet".
    #[test]
    fn the_registration_accept_does_not_override_the_lower_layers_605() {
        let psi1 = psi_bits_601(&[1]);
        let mut orch = connected_with_session_up_605();
        lower_layer_605(&mut orch, &[], &[1]);
        orch.held_uplink_data_status = Some(psi1);
        let outs = orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
        let (_outer, full) = open_registration_request(&orch, first_sent_pdu(&outs));
        assert_eq!(full.uplink_data_status, Some(psi1), "precondition");
        let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
            SmsOverNasAllowed::NotAllowed,
            RegistrationResultValue::ThreeGppAccess,
        ));
        acc.tai_list = Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x01]);
        acc.pdu_session_reactivation_result = Some(0);
        let mut plain = Vec::new();
        acc.encode(&mut plain);
        orch.handle_downlink(&protect_downlink(&orch, &plain, 2));
        assert_eq!(orch.uplink_ready_psis() & psi1, 0, "no DRB yet");
        lower_layer_605(&mut orch, &[1], &[]);
        assert_eq!(orch.uplink_ready_psis() & psi1, psi1);
    }

    /// **#605 review**: a session RRC brings up leaves the held uplink at once.
    /// PSIs 1 and 2 both wait for their user plane, with uplink held for each;
    /// RRC indicates PSI 1's DRB. PSI 1's packets go now, so only PSI 2 stays
    /// held, and a later SERVICE REQUEST names only PSI 2 in its Uplink data
    /// status (§5.6.1.2: the sessions with pending uplink data).
    ///
    /// REVERT-VERIFIED: with the held uplink not trimmed on "established", this
    /// fails at "only PSI 2 is still held".
    #[test]
    fn a_session_rrc_brings_up_leaves_the_held_uplink_605() {
        let mut orch = connected_with_sessions_down_601(&[1, 2]);
        let outs = orch.uplink_pending(Some(1));
        assert!(sent_service_request_601(&orch, &outs).is_some());
        assert!(orch.uplink_pending(Some(2)).is_empty(), "one at a time");
        assert_eq!(
            orch.held_uplink_data_status,
            Some(psi_bits_601(&[1, 2])),
            "precondition: both held"
        );
        lower_layer_605(&mut orch, &[1], &[]);
        assert_eq!(
            orch.held_uplink_data_status,
            Some(psi_bits_601(&[2])),
            "only PSI 2 is still held"
        );
    }

    // ------------------------------------------------------------------
    // #643: on a connection RRC set up, an Accept's inference waits for the DRB
    // ------------------------------------------------------------------
    //
    // These drive the handlers main.rs calls, in its order: `NasMessage::
    // RrcConnectionSetup` and `RrcConnectionResumed` (`on_rrc_connection_setup`,
    // `on_rrc_connection_resumed`), the NAS PDU (`handle_downlink`), RRC's
    // `UserPlaneIndication` (`on_user_plane_indication`), and the 1 s timer tick
    // (`tick`).

    /// Registered with PDU sessions `psis`, whose user plane was up, then
    /// released: 5GMM-IDLE, every session down. The next downlink COUNT is 2.
    fn idle_with_sessions_643(psis: &[u8]) -> MmOrchestrator {
        let mut orch = establish_security_context();
        let acc = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
        orch.handle_downlink(&acc);
        orch.state_mut().switch_cm_state(CmState::Connected);
        for &psi in psis {
            orch.on_pdu_session_established(psi);
        }
        orch.on_nas_signalling_connection_released();
        assert!(orch.state().is_idle(), "precondition: 5GMM-IDLE");
        orch
    }

    /// From 5GMM-IDLE, uplink held on `psis`: the SERVICE REQUEST names them,
    /// and RRC sets a new connection up for it.
    fn service_request_on_a_new_connection_643(orch: &mut MmOrchestrator, psis: &[u8]) {
        let bits = psi_bits_601(psis);
        orch.held_uplink_data_status = Some(bits);
        let outs = orch.uplink_pending(Some(psis[0]));
        assert_eq!(
            sent_service_request_601(orch, &outs),
            Some((true, Some(bits))),
            "a SERVICE REQUEST from 5GMM-IDLE naming {psis:?}"
        );
        orch.on_rrc_connection_setup();
    }

    /// **#643**, the issue's case. PDU sessions 1 and 2, 5GMM-IDLE, uplink held on
    /// both: the SERVICE REQUEST names both, and RRC sets a new connection up.
    /// The AMF's Initial Context Setup carries the SERVICE ACCEPT, reporting
    /// both re-established (reactivation result 0, TS 24.501 §9.11.3.42). The gNB
    /// forwards it (TS 38.413 §8.3.1.2) but sets up only PSI 1's DRB; PSI 2 goes
    /// in the PDU Session Resource Failed to Setup List, to the AMF only. The
    /// Accept comes before the DRBs, so both send at once, and PSI 1's DRB
    /// confirms PSI 1. PSI 2 has no DRB by the wait (TS 23.502 §4.2.3.2 NOTE 9:
    /// the Accept does not imply one), so it is down again: its uplink is held
    /// and asks with a SERVICE REQUEST from CM-CONNECTED after the 1 s backoff
    /// of a failed session. A gNB that fails it again doubles the wait; a DRB
    /// ends it. Before #643 PSI 2 stayed up with no DRB until the next
    /// connection, and nothing asked for it.
    ///
    /// REVERT-VERIFIED (specs/evidence-643): with the inference not waiting
    /// for the DRB, this fails at "no DRB for PSI 2: down again"; with RRC's
    /// indication not settling a session, at "PSI 1's DRB came"; with no
    /// backoff when the wait ends, at "PSI 2 is held, inside the backoff";
    /// with the inference resetting the backoff, at "1.5 s of a 2 s backoff".
    #[test]
    fn a_session_with_no_drb_after_the_accept_goes_down_again_643() {
        let (psi1, psi2) = (psi_bits_601(&[1]), psi_bits_601(&[2]));
        let both = psi1 | psi2;
        let ms = std::time::Duration::from_millis;
        let mut orch = idle_with_sessions_643(&[1, 2]);
        service_request_on_a_new_connection_643(&mut orch, &[1, 2]);

        // The Initial Context Setup: its NAS PDU, then PSI 1's DRB only.
        let outs = accept_service_request_601(&mut orch, Some(0), 2);
        assert_eq!(sent_service_request_601(&orch, &outs), None, "{outs:?}");
        assert_eq!(
            orch.uplink_ready_psis() & both,
            both,
            "the Accept comes before the DRBs"
        );
        orch.on_user_plane_indication(1, true);
        orch.up_clock_advance += INFERRED_USER_PLANE_DRB_WAIT - ms(100);
        assert!(orch.tick().is_empty(), "inside the wait");
        assert_eq!(orch.uplink_ready_psis() & both, both, "inside the wait");

        orch.up_clock_advance += ms(150);
        assert!(orch.tick().is_empty(), "no request at once");
        assert_eq!(orch.uplink_ready_psis() & psi1, psi1, "PSI 1's DRB came");
        assert_eq!(
            orch.uplink_ready_psis() & psi2,
            0,
            "no DRB for PSI 2: down again"
        );
        assert!(!orch.uplink_user_plane_ready());
        assert!(orch.uplink_pending(Some(1)).is_empty(), "PSI 1 sends");
        assert!(
            orch.uplink_pending(Some(2)).is_empty(),
            "PSI 2 is held, inside the backoff"
        );
        assert_eq!(orch.held_uplink_data_status, Some(psi2));
        orch.up_clock_advance += ms(1050);
        let outs = orch.tick();
        assert_eq!(
            sent_service_request_601(&orch, &outs),
            Some((false, Some(psi2))),
            "asked for again from CM-CONNECTED after 1 s"
        );

        // The gNB fails it again: no DRB, and the backoff doubles.
        accept_service_request_601(&mut orch, Some(0), 3);
        assert_eq!(orch.uplink_ready_psis() & psi2, psi2, "inferred up again");
        orch.up_clock_advance += INFERRED_USER_PLANE_DRB_WAIT + ms(50);
        assert!(orch.tick().is_empty());
        assert_eq!(orch.uplink_ready_psis() & psi2, 0, "no DRB again");
        assert!(
            orch.uplink_pending(Some(2)).is_empty(),
            "inside the backoff"
        );
        orch.up_clock_advance += ms(1500);
        assert!(orch.tick().is_empty(), "1.5 s of a 2 s backoff");
        orch.up_clock_advance += ms(600);
        let outs = orch.tick();
        assert_eq!(
            sent_service_request_601(&orch, &outs),
            Some((false, Some(psi2))),
            "2 s over: asked for again"
        );

        // This time its DRB follows the Accept: up for good, the backoff reset.
        accept_service_request_601(&mut orch, Some(0), 4);
        orch.on_user_plane_indication(2, true);
        orch.up_clock_advance += INFERRED_USER_PLANE_DRB_WAIT * 2;
        assert!(orch.tick().is_empty());
        assert_eq!(orch.uplink_ready_psis() & both, both);
        assert!(orch.uplink_user_plane_ready());
        assert_eq!(orch.up_backoff[2].failures, 0, "backoff reset");
        assert!(orch.uplink_pending(Some(2)).is_empty(), "sent, no request");
    }

    /// **#643**, the REGISTRATION ACCEPT. A registration for mobility from
    /// 5GMM-IDLE names PSIs 1 and 2 in its Uplink data status, and RRC sets a
    /// new connection up. The Initial Context Setup carries the REGISTRATION
    /// ACCEPT, reporting both re-established (TS 24.501 §5.5.1.3.4), and sets up
    /// only PSI 1's DRB. PSI 2 is down again once its DRB is overdue.
    ///
    /// REVERT-VERIFIED (specs/evidence-643): with the REGISTRATION ACCEPT
    /// inference not waiting for the DRB, this fails at "no DRB for PSI 2".
    #[test]
    fn a_registration_accept_on_a_new_connection_waits_for_the_drbs_too_643() {
        let (psi1, psi2) = (psi_bits_601(&[1]), psi_bits_601(&[2]));
        let both = psi1 | psi2;
        let mut orch = idle_with_sessions_643(&[1, 2]);
        orch.held_uplink_data_status = Some(both);
        let outs = orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
        let (_outer, full) = open_registration_request(&orch, first_sent_pdu(&outs));
        assert_eq!(full.uplink_data_status, Some(both), "precondition");
        orch.on_rrc_connection_setup();

        let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
            SmsOverNasAllowed::NotAllowed,
            RegistrationResultValue::ThreeGppAccess,
        ));
        acc.tai_list = Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x01]);
        acc.pdu_session_reactivation_result = Some(0);
        let mut plain = Vec::new();
        acc.encode(&mut plain);
        orch.handle_downlink(&protect_downlink(&orch, &plain, 2));
        assert_eq!(
            orch.uplink_ready_psis() & both,
            both,
            "the Accept comes before the DRBs"
        );
        orch.on_user_plane_indication(1, true);
        orch.up_clock_advance +=
            INFERRED_USER_PLANE_DRB_WAIT + std::time::Duration::from_millis(50);
        orch.tick();
        assert_eq!(orch.uplink_ready_psis() & psi1, psi1, "PSI 1's DRB came");
        assert_eq!(orch.uplink_ready_psis() & psi2, 0, "no DRB for PSI 2");
    }

    /// **#643**: on a resumed connection the Accept still decides. The suspend
    /// kept the DRBs and the resume indicates none (TS 38.331 §5.3.13.4), so
    /// no indication follows the Accept for a session the resume brought back:
    /// waiting for one would take its user plane down after the wait, and loop
    /// it through SERVICE REQUESTs. A re-establishment after the resume (RRC
    /// reports it as a setup, from CM-CONNECTED, §5.3.7) keeps the connection
    /// and its DRBs, so it does not start the wait either.
    ///
    /// REVERT-VERIFIED (specs/evidence-643): with the resume not ending the
    /// wait for DRBs, this fails at "re-established: false"; with a
    /// re-establishment starting it, at "re-established: true".
    #[test]
    fn on_a_resumed_connection_the_accept_still_decides_643() {
        let psi1 = psi_bits_601(&[1]);
        for reestablished in [false, true] {
            let mut orch = idle_with_sessions_643(&[1]);
            service_request_on_a_new_connection_643(&mut orch, &[1]);
            accept_service_request_601(&mut orch, Some(0), 2);
            orch.on_user_plane_indication(1, true);
            assert_eq!(orch.uplink_ready_psis() & psi1, psi1, "precondition: up");

            // RRC suspends the connection, and resumes it for the next uplink.
            orch.on_rrc_connection_suspended();
            let outs = orch.uplink_pending(Some(1));
            assert_eq!(
                sent_service_request_601(&orch, &outs),
                Some((true, Some(psi1)))
            );
            orch.on_rrc_connection_resumed();
            if reestablished {
                orch.on_rrc_connection_setup();
            }
            let outs = accept_service_request_601(&mut orch, Some(0), 3);
            assert_eq!(sent_service_request_601(&orch, &outs), None, "{outs:?}");
            orch.up_clock_advance += INFERRED_USER_PLANE_DRB_WAIT * 2;
            assert!(orch.tick().is_empty(), "re-established: {reestablished}");
            assert_eq!(
                orch.uplink_ready_psis() & psi1,
                psi1,
                "re-established: {reestablished}: the resumed DRB is never indicated, and is \
                 not waited for"
            );
            assert!(orch.uplink_pending(Some(1)).is_empty());
        }
    }

    /// **#643**: the wait ends with the connection. PSI 2's DRB has not come
    /// when the connection is released (a release sets every session down
    /// anyway). On the next connection the UE asks for PSI 1 only; PSI 2 was
    /// never refused, so its first uplink asks at once, with no backoff.
    ///
    /// REVERT-VERIFIED (specs/evidence-643): with the release not ending the
    /// wait, this fails at "no backoff".
    #[test]
    fn the_wait_for_a_drb_ends_with_the_connection_643() {
        let psi2 = psi_bits_601(&[2]);
        let mut orch = idle_with_sessions_643(&[1, 2]);
        service_request_on_a_new_connection_643(&mut orch, &[1, 2]);
        accept_service_request_601(&mut orch, Some(0), 2);
        orch.on_user_plane_indication(1, true);
        orch.on_nas_signalling_connection_released();

        service_request_on_a_new_connection_643(&mut orch, &[1]);
        accept_service_request_601(&mut orch, Some(0), 3);
        orch.on_user_plane_indication(1, true);
        orch.up_clock_advance +=
            INFERRED_USER_PLANE_DRB_WAIT + std::time::Duration::from_millis(50);
        assert!(orch.tick().is_empty());
        assert_eq!(orch.uplink_ready_psis() & psi2, 0, "down since the release");
        let outs = orch.uplink_pending(Some(2));
        assert_eq!(
            sent_service_request_601(&orch, &outs),
            Some((false, Some(psi2))),
            "no backoff: PSI 2 was never refused: {outs:?}"
        );
    }

    /// **#643**: a session released while it waits for its DRB is not waited
    /// for. When the wait ends it does not join the sessions whose user plane
    /// is down, and does not back off.
    ///
    /// REVERT-VERIFIED (specs/evidence-643): with the sessions still active
    /// not singled out when the wait ends, this fails at "no user plane to
    /// wait for".
    #[test]
    fn a_session_released_during_the_wait_is_not_waited_for_643() {
        let psi2 = psi_bits_601(&[2]);
        let mut orch = idle_with_sessions_643(&[1, 2]);
        service_request_on_a_new_connection_643(&mut orch, &[1, 2]);
        accept_service_request_601(&mut orch, Some(0), 2);
        orch.on_user_plane_indication(1, true);
        orch.on_pdu_session_released(2);
        orch.up_clock_advance +=
            INFERRED_USER_PLANE_DRB_WAIT + std::time::Duration::from_millis(50);
        assert!(orch.tick().is_empty());
        assert_eq!(orch.up_down & psi2, 0, "no user plane to wait for");
        assert!(orch.up_backoff[2].until.is_none(), "no backoff");
        assert!(!orch.user_plane_reactivation_needed());
        assert!(orch.uplink_user_plane_ready());
    }

    // ------------------------------------------------------------------
    // #644: the REGISTRATION ACCEPT log names what came back
    // ------------------------------------------------------------------

    /// A registration for mobility from CM-CONNECTED that named PSI 1 in its
    /// Uplink data status, answered with a REGISTRATION ACCEPT reporting it
    /// re-established (reactivation result 0). With `released_by_rrc`, RRC
    /// released PSI 1's DRB on this connection first and none came back, so the
    /// Accept leaves it down (#605); otherwise PSI 1 went down with the last
    /// connection and the Accept brings it back.
    fn registration_accepted_644(released_by_rrc: bool) -> MmOrchestrator {
        let psi1 = psi_bits_601(&[1]);
        let mut orch = if released_by_rrc {
            let mut orch = connected_with_session_up_605();
            lower_layer_605(&mut orch, &[], &[1]);
            orch
        } else {
            connected_with_sessions_down_601(&[1])
        };
        orch.held_uplink_data_status = Some(psi1);
        let outs = orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
        let (_outer, full) = open_registration_request(&orch, first_sent_pdu(&outs));
        assert_eq!(full.uplink_data_status, Some(psi1), "precondition");
        let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
            SmsOverNasAllowed::NotAllowed,
            RegistrationResultValue::ThreeGppAccess,
        ));
        acc.tai_list = Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x01]);
        acc.pdu_session_reactivation_result = Some(0);
        let mut plain = Vec::new();
        acc.encode(&mut plain);
        orch.handle_downlink(&protect_downlink(&orch, &plain, 2));
        assert_eq!(
            orch.uplink_ready_psis() & psi1,
            if released_by_rrc { 0 } else { psi1 },
            "precondition: the behaviour, which #644 does not change"
        );
        orch
    }

    /// **#644** (#605 review n2): what the REGISTRATION ACCEPT logs names the
    /// sessions it brought back, and those still down. A session RRC released
    /// on this connection stays down when the Accept reports it re-established
    /// (#605), and the log said "re-established the user plane for held uplink"
    /// regardless. The handler logs `registration_accept_user_plane_report`;
    /// the test reads it from the state the real REGISTRATION ACCEPT left.
    /// Capturing the log itself flaked under the parallel test runner: 5 of 6
    /// runs lost the line, and 7 of 20 even after an uncaptured warm-up run
    /// (`tracing`'s process-global interest cache, `test_support` hazard 3).
    ///
    /// REVERT-VERIFIED (specs/evidence-643): with the old wording, this fails
    /// at "RRC released PSI 1".
    #[test]
    fn the_registration_accept_log_names_the_sessions_still_down_644() {
        let psi1 = psi_bits_601(&[1]);
        let orch = registration_accepted_644(true);
        assert_eq!(
            orch.registration_accept_user_plane_report(psi1),
            "re-established the user plane of 0x0000 for held uplink (0x0000 awaiting its \
             DRB); still down, released by RRC on this connection: 0x0002",
            "RRC released PSI 1"
        );
        let orch = registration_accepted_644(false);
        assert_eq!(
            orch.registration_accept_user_plane_report(psi1),
            "re-established the user plane of 0x0002 for held uplink (0x0000 awaiting its \
             DRB); still down, released by RRC on this connection: 0x0000",
            "PSI 1 brought back"
        );

        // On a connection RRC set up (#643): PSI 1's DRB came, PSI 2's is due.
        let (psi1, psi2) = (psi_bits_601(&[1]), psi_bits_601(&[2]));
        let mut orch = idle_with_sessions_643(&[1, 2]);
        orch.held_uplink_data_status = Some(psi1 | psi2);
        orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
        orch.on_rrc_connection_setup();
        let mut acc = RegistrationAccept::new(Ie5gsRegistrationResult::new(
            SmsOverNasAllowed::NotAllowed,
            RegistrationResultValue::ThreeGppAccess,
        ));
        acc.tai_list = Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x01]);
        acc.pdu_session_reactivation_result = Some(0);
        let mut plain = Vec::new();
        acc.encode(&mut plain);
        orch.handle_downlink(&protect_downlink(&orch, &plain, 2));
        orch.on_user_plane_indication(1, true);
        assert_eq!(
            orch.registration_accept_user_plane_report(psi1 | psi2),
            "re-established the user plane of 0x0006 for held uplink (0x0004 awaiting its \
             DRB); still down, released by RRC on this connection: 0x0000",
            "PSI 2's DRB is due"
        );
    }

    // ------------------------------------------------------------------
    // #675: the Additional 5G security information IE (HDP, RINMR)
    // ------------------------------------------------------------------

    /// A SECURITY MODE COMMAND naming native ngKSI `ksi`, selecting NEA2/NIA2,
    /// with the Additional 5G security information octet `info` when given,
    /// under security header type 3, its NAS-MAC computed under `kamf` at
    /// downlink COUNT `count` (#675).
    fn smc_675(
        orch: &MmOrchestrator,
        ksi: u8,
        kamf: &[u8; 32],
        count: NasCount,
        info: Option<u8>,
    ) -> Vec<u8> {
        let mut smc = SecurityModeCommand::new(
            IeNasSecurityAlgorithms::new(2, 2),
            NasKeySetIdentifier::new(SecurityContextType::Native, ksi),
            replayed_caps(orch),
        );
        smc.additional_5g_security_information = info.map(|i| vec![i]);
        let mut inner = Vec::new();
        smc.encode(&mut inner);
        let knas_int = nextgsim_crypto::kdf::derive_knas_int(kamf, 2);
        let mac = compute_nas_mac(
            IntegrityAlgorithm::Nia2,
            &knas_int,
            &count,
            NasDirection::Downlink,
            count.sqn,
            &inner,
        );
        let mut pdu = vec![0x7E, 0x03];
        pdu.extend_from_slice(&mac);
        pdu.push(count.sqn);
        pdu.extend_from_slice(&inner);
        pdu
    }

    /// The SECURITY MODE COMPLETE in `pdu`, opened under `orch`'s context in
    /// use (the one the command took into use) at uplink NAS COUNT `count`:
    /// security header type 4, the MAC checked, the payload deciphered (#675).
    fn security_mode_complete_675(
        orch: &MmOrchestrator,
        pdu: &[u8],
        count: NasCount,
    ) -> SecurityModeComplete {
        assert_eq!(
            pdu[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext),
            "the command is accepted: {pdu:02x?}"
        );
        let sec = orch.security_context();
        let mac = compute_nas_mac(
            sec.integrity_algorithm(),
            sec.keys().knas_int().expect("KNASint"),
            &count,
            NasDirection::Uplink,
            count.sqn,
            &pdu[7..],
        );
        assert_eq!(
            &pdu[2..6],
            &mac,
            "the COMPLETE's MAC verifies at uplink COUNT {}",
            count.to_u32()
        );
        let mut payload = pdu[7..].to_vec();
        nas_cipher(
            sec.ciphering_algorithm(),
            sec.keys().knas_enc().expect("KNASenc"),
            &count,
            NAS_BEARER,
            NasDirection::Uplink,
            &mut payload,
        );
        assert_eq!(payload[2], u8::from(MmMessageType::SecurityModeComplete));
        SecurityModeComplete::decode(&mut &payload[3..]).expect("a SECURITY MODE COMPLETE")
    }

    /// A registered UE in 5GMM-IDLE that has sent a protected REGISTRATION
    /// REQUEST for mobility. Returns it, its KAMF, and the uplink NAS COUNT
    /// the request went out at (#675).
    fn mobility_update_in_progress_675() -> (MmOrchestrator, [u8; 32], u32) {
        let mut orch = registered_ue_in(CmState::Idle);
        let kamf = *orch.security_context().keys().kamf().expect("KAMF");
        let count = orch.security_context().uplink_count().to_u32();
        let outs = orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
        let pdu = first_sent_pdu(&outs);
        assert_eq!(
            pdu[1],
            u8::from(SecurityHeaderType::IntegrityProtected),
            "precondition: an integrity protected initial NAS message"
        );
        assert_eq!(
            pdu[6], count as u8,
            "precondition: sent at uplink COUNT {count}"
        );
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredInitiated,
            "precondition"
        );
        (orch, kamf, count)
    }

    /// **#675**, TS 24.501 §5.4.2.3, TS 33.501 §6.9.3 and Annex A.13: a
    /// SECURITY MODE COMMAND with the horizontal derivation parameter, during
    /// a mobility registration whose request went out protected, is verified
    /// under K'AMF, derived from the K_AMF in use and the uplink NAS COUNT of
    /// the REGISTRATION REQUEST, at downlink COUNT 0. The UE takes K'AMF into
    /// use and its SECURITY MODE COMPLETE goes out at uplink COUNT 0. RINMR is
    /// set too, so it carries the REGISTRATION REQUEST. Before, HDP was not
    /// read: the command was taken for one about the context in use, checked
    /// under K_AMF at its own COUNT, and rejected for its MAC.
    ///
    /// REVERT-VERIFIED: with HDP ignored, this fails at "the command is
    /// accepted".
    #[test]
    fn a_security_mode_command_with_hdp_is_verified_under_kamf_prime_675() {
        let (mut orch, kamf, count) = mobility_update_in_progress_675();
        let ksi = orch.security_context().ng_ksi();
        let kamf_prime = derive_kamf_prime(&kamf, KAMF_PRIME_DIRECTION_IDLE_MOBILITY, count);
        assert_ne!(kamf_prime, kamf);

        let smc = smc_675(
            &orch,
            ksi,
            &kamf_prime,
            NasCount::new(0, 0),
            Some(ADDITIONAL_5G_SECURITY_HDP | ADDITIONAL_5G_SECURITY_RINMR),
        );
        let outs = orch.handle_downlink(&smc);
        let complete =
            security_mode_complete_675(&orch, first_sent_pdu(&outs), NasCount::new(0, 0));
        let sec = orch.security_context();
        assert_eq!(sec.keys().kamf(), Some(&kamf_prime), "K'AMF taken into use");
        assert_eq!(sec.ng_ksi(), ksi, "under the ngKSI the command named");
        assert_eq!(sec.downlink_count().to_u32(), 0, "downlink COUNT reset");
        assert_eq!(
            sec.uplink_count().to_u32(),
            1,
            "uplink COUNT reset, COMPLETE at 0"
        );
        assert_eq!(
            complete.nas_message_container, orch.last_registration_request,
            "RINMR: the whole REGISTRATION REQUEST"
        );
    }

    /// **#675**, abuse: a command with HDP is accepted only during a
    /// registration whose REGISTRATION REQUEST went out protected under the
    /// ngKSI it names, since the UE derives K'AMF from that request's uplink
    /// COUNT (TS 33.501 §6.9.3). Each command below carries the NAS-MAC a UE
    /// deriving anyway would verify (K'AMF from the uplink COUNT it has, or
    /// from 0), and each is rejected with cause #24, the context in use (or
    /// the one the authentication made) unchanged:
    /// - a registered UE with no registration in progress;
    /// - an initial registration whose request went out without a context
    ///   (after the authentication: a KAMF, but no protected request);
    /// - a UE whose mobility registration, with its protected request, has
    ///   completed.
    ///
    /// REVERT-VERIFIED: with the uplink COUNT taken from the context when no
    /// protected request is recorded, this fails at "no registration in
    /// progress: rejected".
    #[test]
    fn a_security_mode_command_with_hdp_and_no_protected_registration_request_is_rejected_675() {
        let mut orch = registered_ue_in(CmState::Connected);
        let old = orch.security_context().clone();
        let kamf = *old.keys().kamf().expect("KAMF");
        let kamf_prime = derive_kamf_prime(
            &kamf,
            KAMF_PRIME_DIRECTION_IDLE_MOBILITY,
            old.uplink_count().to_u32(),
        );
        let smc = smc_675(
            &orch,
            old.ng_ksi(),
            &kamf_prime,
            NasCount::new(0, 0),
            Some(ADDITIONAL_5G_SECURITY_HDP),
        );
        let outs = orch.handle_downlink(&smc);
        assert_security_mode_reject_664(
            &old,
            first_sent_pdu(&outs),
            "no registration in progress: rejected",
        );
        assert_eq!(
            orch.security_context().keys().kamf(),
            Some(&kamf),
            "K_AMF unchanged"
        );
        assert_eq!(
            orch.security_context().downlink_count(),
            old.downlink_count(),
            "COUNTs unchanged"
        );

        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        orch.handle_downlink(&build_auth_request_pdu([0, 0, 0, 0, 0, 1], [0x80, 0x00]));
        let kamf = *orch.security_context().keys().kamf().expect("KAMF");
        let kamf_prime = derive_kamf_prime(&kamf, KAMF_PRIME_DIRECTION_IDLE_MOBILITY, 0);
        let smc = smc_675(
            &orch,
            0,
            &kamf_prime,
            NasCount::new(0, 0),
            Some(ADDITIONAL_5G_SECURITY_HDP),
        );
        let outs = orch.handle_downlink(&smc);
        let pdu = first_sent_pdu(&outs);
        assert_eq!(
            pdu[2],
            u8::from(MmMessageType::SecurityModeReject),
            "unprotected request: rejected: {pdu:02x?}"
        );
        assert_eq!(pdu[3], MmCause::SecurityModeRejectedUnspecified as u8);
        assert!(
            !orch.security_context().is_active(),
            "no context taken into use"
        );
        assert_eq!(orch.security_context().keys().kamf(), Some(&kamf));

        let (mut orch, kamf, count) = mobility_update_in_progress_675();
        let sqn = next_downlink_count_663(&orch).sqn;
        let accept = protect_downlink(&orch, &build_registration_accept_pdu(false), sqn);
        orch.handle_downlink(&accept);
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::RegisteredNormalService,
            "precondition: the update completed"
        );
        let old = orch.security_context().clone();
        let kamf_prime = derive_kamf_prime(&kamf, KAMF_PRIME_DIRECTION_IDLE_MOBILITY, count);
        let smc = smc_675(
            &orch,
            old.ng_ksi(),
            &kamf_prime,
            NasCount::new(0, 0),
            Some(ADDITIONAL_5G_SECURITY_HDP),
        );
        let outs = orch.handle_downlink(&smc);
        assert_security_mode_reject_664(&old, first_sent_pdu(&outs), "update completed: rejected");
        assert_eq!(
            orch.security_context().keys().kamf(),
            Some(&kamf),
            "K_AMF unchanged"
        );
    }

    /// **#675**, TS 24.501 §5.4.2.3: RINMR decides whether the SECURITY MODE
    /// COMPLETE carries the initial NAS message, and which one: the whole
    /// REGISTRATION REQUEST, SERVICE REQUEST or DEREGISTRATION REQUEST of the
    /// procedure in progress. With RINMR clear, after a request that went out
    /// protected, it carries none. Before, it carried the last REGISTRATION
    /// REQUEST every time: with RINMR clear, and during a service request or
    /// a de-registration too. (A request sent without a context is always
    /// carried, §4.4.6: `test_smc_complete_round_trip_contains_container_and_imeisv`
    /// and the other first-registration tests pin that.)
    ///
    /// REVERT-VERIFIED: with the last REGISTRATION REQUEST always carried,
    /// this fails at "no IE: none"; with RINMR ignored but the message
    /// chosen by procedure, at the same place.
    #[test]
    fn rinmr_decides_what_the_security_mode_complete_carries_675() {
        // A command about the context in use, at the network's next downlink
        // COUNT; its COMPLETE goes out at the UE's uplink COUNT.
        let command = |orch: &mut MmOrchestrator, info: Option<u8>| {
            let ksi = orch.security_context().ng_ksi();
            let kamf = *orch.security_context().keys().kamf().expect("KAMF");
            let up = *orch.security_context().uplink_count();
            let smc = smc_675(orch, ksi, &kamf, next_downlink_count_663(orch), info);
            let outs = orch.handle_downlink(&smc);
            security_mode_complete_675(orch, first_sent_pdu(&outs), up)
        };

        let (mut orch, _, _) = mobility_update_in_progress_675();
        let complete = command(&mut orch, None);
        assert_eq!(complete.nas_message_container, None, "no IE: none");
        let complete = command(&mut orch, Some(0x00));
        assert_eq!(complete.nas_message_container, None, "RINMR clear: none");
        let complete = command(&mut orch, Some(ADDITIONAL_5G_SECURITY_RINMR));
        let rr = complete
            .nas_message_container
            .expect("RINMR set: the request");
        assert_eq!(Some(&rr), orch.last_registration_request.as_ref());
        assert_eq!(rr[2], u8::from(MmMessageType::RegistrationRequest));

        let mut orch = registered_ue_in(CmState::Idle);
        orch.start_service_request(ServiceType::Signalling, None);
        assert_eq!(
            orch.state().mm_substate(),
            MmSubState::ServiceRequestInitiated,
            "precondition"
        );
        let complete = command(&mut orch, Some(ADDITIONAL_5G_SECURITY_RINMR));
        let sr = complete.nas_message_container.expect("the SERVICE REQUEST");
        assert_eq!(sr[2], u8::from(MmMessageType::ServiceRequest), "{sr:02x?}");
        assert_eq!(Some(&sr), orch.last_service_request.as_ref());

        let mut orch = registered_ue_in(CmState::Connected);
        orch.start_deregistration(false);
        let complete = command(&mut orch, Some(ADDITIONAL_5G_SECURITY_RINMR));
        let dr = complete
            .nas_message_container
            .expect("the DEREGISTRATION REQUEST");
        assert_eq!(&dr[..3], &DEREG_REQUEST_HEADER, "{dr:02x?}");
        let complete = command(&mut orch, None);
        assert_eq!(complete.nas_message_container, None, "RINMR absent: none");
    }

    // ------------------------------------------------------------------
    // #676: an EAP message in the SECURITY MODE COMMAND
    // ------------------------------------------------------------------

    /// [`smc_637`] carrying an EAP-success or EAP-failure (`code`) in its EAP
    /// message IE (#676).
    fn smc_with_eap_676(
        orch: &MmOrchestrator,
        ksi: u8,
        sec: &NasSecurityContext,
        abba: Option<&[u8]>,
        code: nextgsim_nas::EapCode,
        bad_mac: Option<[u8; 4]>,
    ) -> Vec<u8> {
        let mut smc = SecurityModeCommand::new(
            IeNasSecurityAlgorithms::new(2, 2),
            NasKeySetIdentifier::new(SecurityContextType::Native, ksi),
            replayed_caps(orch),
        );
        smc.abba = abba.map(<[u8]>::to_vec);
        smc.eap_message = Some(nextgsim_nas::encode_eap_to_vec(
            &nextgsim_nas::Eap::Simple { code, id: 42 },
        ));
        let mut inner = Vec::new();
        smc.encode(&mut inner);
        let knas_int = nextgsim_crypto::kdf::derive_knas_int(sec.keys().kamf().expect("KAMF"), 2);
        let mac = bad_mac.unwrap_or_else(|| {
            compute_nas_mac(
                IntegrityAlgorithm::Nia2,
                &knas_int,
                &NasCount::new(0, 0),
                NasDirection::Downlink,
                0,
                &inner,
            )
        });
        let mut pdu = vec![0x7E, 0x03];
        pdu.extend_from_slice(&mac);
        pdu.push(0);
        pdu.extend_from_slice(&inner);
        pdu
    }

    /// **#676**, TS 24.501 §5.4.2.3, §5.4.1.2.2.8: the AMF may skip the
    /// AUTHENTICATION RESULT and put the EAP-success, with an ABBA, in the
    /// SECURITY MODE COMMAND that takes the new context into use (§5.4.2.2).
    /// After an EAP-AKA' re-authentication on a secured connection, such a
    /// command with ABBA 0002 (the challenge's was 0001) is verified under the
    /// KAMF that ABBA gives, and takes the new context into use: its KAUSF and
    /// KSEAF become the valid ones.
    ///
    /// REVERT-VERIFIED: with the SMC's ABBA not applied, this fails at "the
    /// command is accepted under the KAMF of ABBA 0002".
    #[test]
    fn an_eap_success_with_another_abba_in_a_security_mode_command_is_applied_676() {
        use nextgsim_nas::EapCode;
        let (mut orch, _, _, kausf, kseaf) = eap_reauthenticated_665();
        let abba = [0x00, 0x02];
        assert_ne!(abba, REAUTH_ABBA_637);
        let new = context_with_keys_637(&orch, &kausf, &kseaf, &abba);
        let smc = smc_with_eap_676(&orch, 1, &new, Some(&abba), EapCode::Success, None);
        let outs = orch.handle_downlink(&smc);
        let complete = first_sent_pdu(&outs);
        assert_eq!(
            complete[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext),
            "the command is accepted under the KAMF of ABBA 0002: {complete:02x?}"
        );
        let sec = orch.security_context();
        assert_eq!(sec.keys().kamf(), new.keys().kamf());
        assert_eq!(
            sec.keys().kausf(),
            Some(&kausf),
            "the new KAUSF is the valid one"
        );
        assert_eq!(
            sec.keys().kseaf(),
            Some(&kseaf),
            "the new KSEAF is the valid one"
        );
        assert_eq!(sec.ng_ksi(), 1);
        assert_eq!(orch.abba, abba.to_vec(), "the ABBA in use");
        assert!(
            orch.partial_native.is_none(),
            "the partial context is in use"
        );
    }

    /// **#676**, TS 24.501 §5.4.1.2.2.11, §5.4.2.5: a SECURITY MODE COMMAND
    /// carrying an EAP-failure is not accepted, and the partial native context
    /// it names is deleted. After a re-authentication on a secured connection:
    /// - with a bad NAS-MAC (a forged EAP-failure) the command is rejected and
    ///   the partial context stays, so a later genuine command still takes it
    ///   into use;
    /// - with a good NAS-MAC it is rejected with cause #24 under the context
    ///   in use, which stays, and the partial context is gone.
    ///
    /// After a first EAP-AKA' authentication (the context in `sec`, not in
    /// use), the same command leaves no context.
    ///
    /// Before, the EAP message was not read, and the context was taken into
    /// use.
    ///
    /// REVERT-VERIFIED: with the EAP-failure ignored, this fails at
    /// "re-authentication: rejected"; with the partial context kept, at "the
    /// partial context is deleted".
    #[test]
    fn an_eap_failure_in_a_security_mode_command_deletes_the_partial_context_676() {
        use nextgsim_nas::EapCode;
        let (mut orch, mut old, new, _, _) = eap_reauthenticated_665();
        let smc = smc_with_eap_676(&orch, 1, &new, None, EapCode::Failure, Some([0; 4]));
        let outs = orch.handle_downlink(&smc);
        assert_security_mode_reject_664(&old, first_sent_pdu(&outs), "forged: rejected");
        old.increment_uplink_count().expect("COUNT");
        assert_eq!(
            orch.partial_native.as_ref().map(NasSecurityContext::ng_ksi),
            Some(1),
            "forged: the partial context stays"
        );

        let smc = smc_with_eap_676(&orch, 1, &new, None, EapCode::Failure, None);
        let outs = orch.handle_downlink(&smc);
        assert_security_mode_reject_664(&old, first_sent_pdu(&outs), "re-authentication: rejected");
        assert!(
            orch.partial_native.is_none(),
            "re-authentication: the partial context is deleted"
        );
        let sec = orch.security_context();
        assert!(sec.is_active(), "the context in use stays");
        assert_eq!(sec.keys().kamf(), old.keys().kamf());
        assert_eq!(sec.ng_ksi(), 0);

        let mut orch = new_orch();
        orch.start_registration(RegistrationType::InitialRegistration);
        let req = eap_auth_request_665(&orch, 0, &[0x00, 0x00], [0, 0, 0, 0, 0, 1]);
        orch.handle_downlink(&req);
        let (kausf, kseaf) = eap_aka_prime_keys_665(&orch, [0, 0, 0, 0, 0, 1]);
        let new = context_with_keys_637(&orch, &kausf, &kseaf, &[0x00, 0x00]);
        let smc = smc_with_eap_676(&orch, 0, &new, None, EapCode::Failure, None);
        let outs = orch.handle_downlink(&smc);
        let pdu = first_sent_pdu(&outs);
        assert_eq!(
            pdu[2],
            u8::from(MmMessageType::SecurityModeReject),
            "first authentication: rejected: {pdu:02x?}"
        );
        assert_eq!(pdu[3], MmCause::SecurityModeRejectedUnspecified as u8);
        assert!(!orch.security_context().is_active());
        assert!(
            !orch.security_context().keys().has_kamf(),
            "first authentication: no context left"
        );
    }

    // ------------------------------------------------------------------
    // #677: the emergency null SECURITY MODE COMMAND, 5G-IA0 replay
    // ------------------------------------------------------------------

    /// An emergency SECURITY MODE COMMAND (TS 24.501 §5.4.2.2 a)): ngKSI
    /// "000", 5G-EA0 / 5G-IA0, under security header type 3 at downlink SQN
    /// `sqn`, with the Additional 5G security information octet `info` and
    /// the ABBA `abba` when given. 5G-IA0 has no MAC: the field is zero
    /// (#677).
    fn emergency_null_smc_677(
        orch: &MmOrchestrator,
        sqn: u8,
        info: Option<u8>,
        abba: Option<&[u8]>,
    ) -> Vec<u8> {
        let mut smc = SecurityModeCommand::new(
            IeNasSecurityAlgorithms::new(0, 0),
            NasKeySetIdentifier::new(SecurityContextType::Native, 0),
            replayed_caps(orch),
        );
        smc.additional_5g_security_information = info.map(|i| vec![i]);
        smc.abba = abba.map(<[u8]>::to_vec);
        let mut pdu = vec![0x7E, 0x03, 0, 0, 0, 0, sqn];
        smc.encode(&mut pdu);
        pdu
    }

    /// **#677**, TS 24.501 §5.4.2.3: on an emergency SECURITY MODE COMMAND
    /// "the UE shall locally derive and take in use 5G NAS security context",
    /// and delete the current one. An unauthenticated emergency registration
    /// has no K_AMF, and still takes the null context into use: the SECURITY
    /// MODE COMPLETE goes out under security header type 4 at uplink COUNT 0,
    /// with the REGISTRATION REQUEST, sent without a context, in it. HDP and
    /// an ABBA in that command are ignored: no key is derived for 5G-IA0. The context is
    /// never written to the state file. On a registered UE the same command
    /// replaces the context in use: its K_AMF is gone, the valid KAUSF stays.
    /// Before, the context in `sec` was staged, and with no K_AMF the command
    /// was rejected.
    ///
    /// REVERT-VERIFIED: with the context in `sec` staged, this fails at "no
    /// K_AMF: accepted"; with HDP or the ABBA not ignored for the null
    /// command, at the same place; with a 5G-IA0 context stored, at "never
    /// stored"; with the KAUSF not carried over, at "the valid KAUSF stays".
    #[test]
    fn an_emergency_null_smc_takes_a_locally_derived_context_into_use_677() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::EmergencyRegistration);
        assert!(!orch.security_context().keys().has_kamf(), "precondition");
        let smc = emergency_null_smc_677(
            &orch,
            0,
            Some(ADDITIONAL_5G_SECURITY_HDP | ADDITIONAL_5G_SECURITY_RINMR),
            Some(&[0x00, 0x01]),
        );
        let outs = orch.handle_downlink(&smc);
        let pdu = first_sent_pdu(&outs);
        assert_eq!(
            pdu[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext),
            "no K_AMF: accepted: {pdu:02x?}"
        );
        assert_eq!(pdu[6], 0, "at uplink COUNT 0");
        // 5G-EA0: the message is in clear after the header.
        assert_eq!(pdu[9], u8::from(MmMessageType::SecurityModeComplete));
        let complete = SecurityModeComplete::decode(&mut &pdu[10..]).expect("COMPLETE");
        assert_eq!(
            complete.nas_message_container, orch.last_registration_request,
            "the REGISTRATION REQUEST sent without a context"
        );
        let sec = orch.security_context();
        assert!(sec.is_active());
        assert_eq!(sec.integrity_algorithm(), IntegrityAlgorithm::Nia0);
        assert_eq!(sec.ciphering_algorithm(), CipheringAlgorithm::Nea0);
        assert_eq!(sec.ng_ksi(), 0);
        assert!(
            orch.state_snapshot().security.is_none(),
            "a 5G-IA0 context is never stored"
        );

        let mut orch = registered_ue_in(CmState::Connected);
        let old = orch.security_context().clone();
        orch.start_registration(RegistrationType::EmergencyRegistration);
        let outs = orch.handle_downlink(&emergency_null_smc_677(&orch, 0, None, None));
        assert_eq!(
            first_sent_pdu(&outs)[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext),
            "registered: accepted"
        );
        let sec = orch.security_context();
        assert_ne!(
            sec.keys().kamf(),
            old.keys().kamf(),
            "the context in use is deleted"
        );
        assert_eq!(
            sec.keys().kausf(),
            old.keys().kausf(),
            "the valid KAUSF stays"
        );
        assert_eq!(sec.integrity_algorithm(), IntegrityAlgorithm::Nia0);
    }

    /// **#677**, TS 24.501 §4.4.3.2: "Replay protection is not applicable when
    /// 5G-IA0 is used". Under the emergency null context a downlink message
    /// repeated at the same SQN is processed again, and so is a SECURITY MODE
    /// COMMAND about the context in use at a COUNT already seen. Under any
    /// other algorithm the replay is still discarded
    /// (`test_duplicate_downlink_pdu_replay_rejected`). Before, the COUNT
    /// check ran whatever the algorithm.
    ///
    /// REVERT-VERIFIED: with the downlink COUNT check under 5G-IA0, this
    /// fails at "the repeat is processed"; with the SECURITY MODE COMMAND's,
    /// at "a command at a COUNT already seen is accepted".
    #[test]
    fn replay_protection_is_not_applied_under_5g_ia0_677() {
        let mut orch = new_orch();
        orch.start_registration(RegistrationType::EmergencyRegistration);
        orch.handle_downlink(&emergency_null_smc_677(&orch, 0, None, None));
        assert_eq!(
            orch.security_context().integrity_algorithm(),
            IntegrityAlgorithm::Nia0,
            "precondition"
        );
        let mut req = Vec::new();
        IdentityRequest::new(nextgsim_nas::ies::ie1::IdentityType::Suci).encode(&mut req);
        let pdu = protect_downlink(&orch, &req, 1);
        let outs = orch.handle_downlink(&pdu);
        assert!(
            matches!(&outs[..], [MmOutput::NotHandled(_)]),
            "first: handed on: {outs:?}"
        );
        let outs = orch.handle_downlink(&pdu);
        assert!(
            matches!(&outs[..], [MmOutput::NotHandled(_)]),
            "the repeat is processed: {outs:?}"
        );

        // NEA2 / NIA0 about the null context in use, at SQN 1 again.
        let mut smc = SecurityModeCommand::new(
            IeNasSecurityAlgorithms::new(2, 0),
            NasKeySetIdentifier::new(SecurityContextType::Native, 0),
            replayed_caps(&orch),
        );
        smc.imeisv_request = None;
        let mut pdu = vec![0x7E, 0x03, 0, 0, 0, 0, 1];
        smc.encode(&mut pdu);
        let outs = orch.handle_downlink(&pdu);
        assert_eq!(
            first_sent_pdu(&outs)[1],
            u8::from(SecurityHeaderType::IntegrityProtectedAndCipheredWithNewSecurityContext),
            "a command at a COUNT already seen is accepted"
        );
    }

    // ------------------------------------------------------------------
    // #688: "Multiple payloads" DL NAS TRANSPORT
    // ------------------------------------------------------------------

    /// A protected DL NAS TRANSPORT of type "Multiple payloads" with
    /// `container` as its payload container, at downlink SQN `sqn`.
    fn multiple_payloads_688(orch: &MmOrchestrator, container: Vec<u8>, sqn: u8) -> Vec<u8> {
        let mut plain = Vec::new();
        DlNasTransport::new(
            nextgsim_nas::ies::ie1::PayloadContainerType::MultiplePayloads,
            container,
        )
        .encode(&mut plain);
        protect_downlink(orch, &plain, sqn)
    }

    /// **#688**, TS 24.501 §5.4.5.3.3 n): a "Multiple payloads" DL NAS
    /// TRANSPORT is decoded, and each entry handed on, in order, as the single
    /// DL NAS TRANSPORT it stands for, with its own optional IEs: N1 SM
    /// information with PDU session ID 5 and a back-off timer, a UE policy
    /// container, and a SOR transparent container. An entry of a type this UE
    /// has no handling for (CIoT user data) is ignored, and the others are
    /// still handled. Outside a de-registration a Service-level-AA entry is
    /// handed on too. Before, the message was handed on as it was, and the SM
    /// orchestrator, which acts on N1 SM information only, dropped it.
    ///
    /// REVERT-VERIFIED: without the "Multiple payloads" arm, this fails at
    /// "three entries"; with the entries' optional IEs dropped, at "the N1 SM
    /// entry".
    #[test]
    fn a_multiple_payloads_dl_nas_transport_is_handled_entry_by_entry_688() {
        use nextgsim_nas::ies::ie1::PayloadContainerType;
        let status = [0x2E, 0x05, 0x00, 0xD6, 0x6F];
        let policy = [0x01, 0x02, 0x03];
        let sor = [0x10, 0x20];
        let container = [
            vec![4],
            payload_container_entry_621(
                PayloadContainerType::N1SmInformation,
                &[(0x12, &[0x05]), (0x37, &[0x21])],
                &status,
            ),
            // CIoT user data container: valid, not handled by this UE.
            {
                let mut e = payload_container_entry_621(PayloadContainerType::Sms, &[], &[0xEE]);
                e[2] = 0x08;
                e
            },
            payload_container_entry_621(PayloadContainerType::UePolicyContainer, &[], &policy),
            payload_container_entry_621(PayloadContainerType::SorTransparentContainer, &[], &sor),
        ]
        .concat();
        let mut orch = establish_security_context();
        let outs = orch.handle_downlink(&multiple_payloads_688(&orch, container, 1));
        let handed: Vec<DlNasTransport> = outs
            .iter()
            .map(|o| match o {
                MmOutput::NotHandled(p) => {
                    assert_eq!(p[2], u8::from(MmMessageType::DlNasTransport));
                    DlNasTransport::decode(&mut &p[3..]).expect("a DL NAS TRANSPORT")
                }
                other => panic!("only entries handed on: {other:?}"),
            })
            .collect();
        assert_eq!(handed.len(), 3, "three entries: {handed:?}");
        let mut sm = DlNasTransport::new(PayloadContainerType::N1SmInformation, status.to_vec());
        sm.pdu_session_id = Some(5);
        sm.back_off_timer_value = Some(0x21);
        assert_eq!(handed[0], sm, "the N1 SM entry");
        assert_eq!(
            handed[1],
            DlNasTransport::new(PayloadContainerType::UePolicyContainer, policy.to_vec())
        );
        assert_eq!(
            handed[2],
            DlNasTransport::new(PayloadContainerType::SorTransparentContainer, sor.to_vec())
        );

        let container = [
            vec![1],
            payload_container_entry_621(PayloadContainerType::ServiceLevelAa, &[], &[0x01]),
        ]
        .concat();
        let outs = orch.handle_downlink(&multiple_payloads_688(&orch, container, 2));
        assert!(
            matches!(&outs[..], [MmOutput::NotHandled(p)]
                if DlNasTransport::decode(&mut &p[3..]).is_ok_and(|d| d.payload_container_type
                    == PayloadContainerType::ServiceLevelAa)),
            "registered: the Service-level-AA entry is handled: {outs:?}"
        );
    }

    /// **#688**, abuse cases, §7.5.1: a "Multiple payloads" container that
    /// does not decode (no entries, a count above the entries, a truncated
    /// entry, an optional IE overrunning its entry, trailing octets, a nested
    /// "Multiple payloads") is a syntactically incorrect mandatory IE. The UE
    /// answers 5GMM STATUS #96 and hands on no entry, not even the well-formed
    /// one before the fault.
    ///
    /// REVERT-VERIFIED: with a container that does not decode handed on as
    /// received, in place of the STATUS, this fails at "no entries: nothing
    /// handed on".
    #[test]
    fn a_malformed_multiple_payloads_container_is_answered_with_status_96_688() {
        use nextgsim_nas::ies::ie1::PayloadContainerType;
        let ok = payload_container_entry_621(
            PayloadContainerType::N1SmInformation,
            &[(0x12, &[0x05])],
            &[0x2E, 0x05, 0x00, 0xD6, 0x6F],
        );
        let mut overrun = ok.clone();
        overrun[4] = 0x20;
        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("no entries", vec![0]),
            ("count above the entries", [vec![2], ok.clone()].concat()),
            (
                "truncated entry",
                [vec![2], ok.clone(), ok[..4].to_vec()].concat(),
            ),
            (
                "optional IE overrun",
                [vec![2], ok.clone(), overrun].concat(),
            ),
            (
                "trailing octets",
                [vec![1], ok.clone(), vec![0x00]].concat(),
            ),
            (
                "nested multiple payloads",
                [vec![2], ok.clone(), {
                    let mut e = ok.clone();
                    e[2] = 0x1F;
                    e
                }]
                .concat(),
            ),
        ];
        for (what, container) in cases {
            let mut orch = establish_security_context();
            let outs = orch.handle_downlink(&multiple_payloads_688(&orch, container, 1));
            assert!(
                !outs.iter().any(|o| matches!(o, MmOutput::NotHandled(_))),
                "{what}: nothing handed on: {outs:?}"
            );
            assert_eq!(outs.len(), 1, "{what}: {outs:?}");
            assert_eq!(
                open_uplink(&orch, first_sent_pdu(&outs)),
                STATUS_96,
                "{what}: STATUS #96"
            );
        }
    }
}
