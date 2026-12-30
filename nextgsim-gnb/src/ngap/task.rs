//! NGAP Task Implementation
//!
//! This module implements the NGAP task for the gNB. The NGAP task handles:
//! - NG Setup procedure with AMF(s)
//! - UE context management
//! - NAS message routing between RRC and AMF
//! - PDU session resource management
//!
//! # Message Flow
//!
//! ```text
//! SCTP Task ---> NGAP Task ---> RRC Task (NAS delivery)
//!                    |
//!                    +-------> GTP Task (PDU sessions)
//!                    |
//!                    +-------> App Task (status updates)
//! ```

use std::collections::HashMap;
use tokio::sync::mpsc;
use tracing::{debug, error, info, warn};

use crate::queues::Outbox;
use crate::tasks::{
    AppMessage, BitRates, GnbTaskBase, GtpMessage, GtpUeContextUpdate, HandoverInitiation,
    NgapMessage, PduSessionResource, QosFlow, RegisteredAmf, RrcMessage, SctpMessage, StatusType,
    StatusUpdate, Task, TaskMessage, UeContextUpdate, UeReleaseRequestCause, CAUSE_NOT_AVAILABLE,
    NGAP_PPID,
};
use nextgsim_common::OctetString;

use super::amf_context::{AmfIdentity, AmfState, NgapAmfContext};
use super::amf_selection::{AmfChoice, AmfSelector, NewUe};
use super::as_algorithms::{self, AsAlgorithms};
use super::drb_identities::SessionDrbs;
use super::location_reporting::LocationReportDue;
use super::ue_context::{AsSecurityContext, NgapPduSession, NgapUeContext, OpenModification};
use super::up_security::{self, DrbSecurityDecision, UpSecurityRefusal};
use crate::mbs_ngap::{GnbMbsSession, MbsJoinRefusal, NgapMbsManager};
use crate::rrc::meas::a3_meas_config_params;
use crate::rrc::system_info::cell_sib19;
use crate::rrc::transaction::RrcProcedure;
use crate::rrc::warning::WarningCell;
// The RLS task's RLC mode decision, which `establish_drb` states (issue #616).
use crate::rls::task::drb_rlc_mode;
use nextgsim_gtp::qfi_drb::lcid_for;
#[cfg(feature = "sdap-dataplane")]
use nextgsim_gtp::qfi_drb::{DrbChoice, QfiDrbMap};
use nextgsim_ngap::procedures::mbs::{
    encode_multicast_session_activation_response, encode_multicast_session_deactivation_response,
    parse_multicast_group_paging, parse_multicast_session_activation_request,
    parse_multicast_session_deactivation_request, MbsSessionId,
};
use nextgsim_rrc::procedures::extended_drx::ExtendedDrx;
use nextgsim_rrc::procedures::handover_preparation::{
    encode_handover_preparation_information, HandoverPreparationParams,
};
// The single-DRB builder is not imported here: `establish_drb` goes through
// `build_multi_drb_reconfiguration_params` for one bearer as well as two (issue #44),
// so the only remaining caller of the single-DRB one is a test, which imports it
// itself rather than leaving an unused name in the production scope.
use nextgsim_rrc::procedures::rrc_reconfiguration::{
    build_drb_release_reconfiguration_params, build_multi_drb_reconfiguration_params,
    build_session_drb_change_params, encode_rrc_reconfiguration, DrbIntegrityProtection,
    DrbMappingUpdate, DrbSpec, MasterKeyUpdateParams, RrcReconfigurationParams,
};
use nextgsim_rrc::procedures::rrc_reestablishment::{phys_cell_id_from_nci, SIMULATED_C_RNTI};
use nextgsim_rrc::procedures::security_mode::{
    encode_security_mode_command, SecurityAlgorithms, SecurityModeCommandParams,
};

use nextgsim_ngap::codec::{decode_ngap_pdu, encode_ngap_pdu, NGAP_PDU};
use nextgsim_ngap::procedures::amf_status_indication::{
    decode_amf_status_indication, AmfStatusIndicationData,
};
use std::time::{Duration, Instant};

/// The UE radio capability a Source NG-RAN Node to Target NG-RAN Node Transparent
/// Container carries, as an encoded `UERadioAccessCapabilityInformation` (the form
/// the UE Radio Capability IE and the RACS cache hold): the NR container of the RRC
/// `HandoverPreparationInformation` in its `rRCContainer` (TS 38.413 §9.3.1.29,
/// TS 38.331 §11.2.2). `None` when the container is undecodable or carries no NR
/// capability.
fn capability_from_source_to_target_container(container: &[u8]) -> Option<Vec<u8>> {
    use nextgsim_ngap::procedures::handover::decode_source_to_target_container;
    use nextgsim_rrc::procedures::handover_preparation::decode_handover_preparation_information;
    use nextgsim_rrc::procedures::ue_capability::{
        encode_ue_radio_access_capability_information, RatType, UeCapabilityRatContainer,
    };
    let s2t = decode_source_to_target_container(container).ok()?;
    let nr = decode_handover_preparation_information(&s2t.rrc_container)
        .ok()?
        .nr_capability?;
    encode_ue_radio_access_capability_information(&[UeCapabilityRatContainer {
        rat_type: RatType::Nr,
        container: nr,
    }])
    .ok()
}

/// A UE Radio Capability Check (TS 38.413 §8.14.2) waiting for the UE's radio
/// capability before it can be answered.
#[derive(Debug, Clone)]
struct PendingCapabilityCheck {
    /// The AMF the response goes to.
    amf_id: i32,
    /// The UE-associated SCTP stream the request arrived on.
    stream: u16,
    /// The AMF UE NGAP ID to echo.
    amf_ue_ngap_id: u64,
    /// The RAN UE NGAP ID to echo.
    ran_ue_ngap_id: u32,
    /// An ignore-and-notify report the request owed its response, held here when
    /// the response waits beyond the request's dispatch (TS 38.413 §10.3.4.2).
    diagnostics: Option<CriticalityDiagnosticsInfo>,
}

use crate::ngap::timers::{GuardTimer, GuardTimers};
use nextgsim_ngap::procedures::error_indication::{
    decode_error_indication, encode_error_indication, error_indication_abstract_syntax_error,
    error_indication_missing_ie, error_indication_transfer_syntax_error,
    CriticalityDiagnosticsInfo, ErrorIndicationData, ErrorIndicationParams, TriggeringMessageValue,
};
use nextgsim_ngap::procedures::handover::{
    decode_handover_cancel_acknowledge, decode_handover_command,
    decode_handover_preparation_failure, decode_handover_request,
    decode_source_to_target_container, encode_handover_cancel, encode_handover_notify,
    encode_handover_request_acknowledge, encode_handover_required,
    encode_source_to_target_container, HandoverCancelParams, HandoverCause, HandoverCommandData,
    HandoverNotifyParams, HandoverPreparationFailureData, HandoverRequestAcknowledgeParams,
    HandoverRequestData, HandoverRequestSetupItem, HandoverRequiredParams, HandoverSecurityContext,
    HandoverTypeValue, NrCgiValue as HandoverNrCgiValue, PduSessionResourceAdmittedItem,
    PduSessionResourceFailedToSetupHoAckItem, PduSessionResourceHoRequiredItem,
    SourceToTargetContainerParams, TaiValue, TargetIdValue,
};
use nextgsim_ngap::procedures::initial_context_setup::{
    decode_initial_context_setup_request, encode_initial_context_setup_failure,
    encode_initial_context_setup_response, InitialContextSetupFailureParams,
    InitialContextSetupResponseParams, UeAggregateMaxBitRate, UeSecurityCapabilitiesValue,
};
use nextgsim_ngap::procedures::initial_ue_message::{FiveGSTmsi, UserLocationInfoNr};
use nextgsim_ngap::procedures::location_reporting::{
    decode_location_reporting_control, encode_location_report,
    encode_location_reporting_failure_indication, AreaPresence, LocationReportParams,
    LocationReportingRequest,
};
use nextgsim_ngap::procedures::mobility_restriction::MobilityRestrictions;
use nextgsim_ngap::procedures::nas_non_delivery_indication::{
    encode_nas_non_delivery_indication, NasNonDeliveryIndicationParams,
};
use nextgsim_ngap::procedures::ng_removal::decode_ng_removal_answer;
use nextgsim_ngap::procedures::ng_reset::{
    decode_amf_configuration_update, decode_ng_reset, encode_amf_configuration_update_acknowledge,
    encode_ng_reset_acknowledge, AmfConfigurationUpdateAcknowledgeParams, NgResetAcknowledgeParams,
    NgResetScope, UeAssociation,
};
use nextgsim_ngap::procedures::ng_setup::{
    NasCause, NgSetupFailureCause, ProtocolCause, RadioNetworkCause,
};
use nextgsim_ngap::procedures::nrppa::{
    build_nrppa_answer, encode_uplink_nrppa_transport, parse_downlink_nrppa_transport, srs_point_a,
    CellTime, NrppaAssociation, NrppaCellInfo, NrppaDecision, NrppaError, NrppaProcedure,
    NrppaRadioCause, NrppaRequest, TrpRxTxMeasurement, TRP_MEASUREMENT_GNB_RX_TX_TIME_DIFF,
};
use nextgsim_ngap::procedures::overload::{
    decode_overload_start, decode_overload_stop, OverloadData,
};
use nextgsim_ngap::procedures::paging::{decode_paging, PagingData, UePagingIdentityValue};
use nextgsim_ngap::procedures::path_switch::{
    decode_path_switch_request_acknowledge, decode_path_switch_request_failure,
    encode_path_switch_request, PathSwitchRequestAcknowledgeData, PathSwitchRequestFailureData,
    PathSwitchRequestParams, PathSwitchSessionItem, UeSecurityCapabilityBits,
};
use nextgsim_ngap::procedures::pdu_session_resource::{
    // Modify
    decode_pdu_session_resource_modify_request,
    // Release
    decode_pdu_session_resource_release_command,
    decode_pdu_session_resource_setup_request,
    encode_pdu_session_resource_modify_response,
    encode_pdu_session_resource_release_response,
    encode_pdu_session_resource_setup_response,
    PduSessionResourceFailedToModifyItem,
    PduSessionResourceFailedToSetupItem,
    PduSessionResourceModifyRequestData,
    PduSessionResourceModifyResponseItem,
    PduSessionResourceModifyResponseParams,
    PduSessionResourceReleaseCommandData,
    PduSessionResourceReleaseResponseParams,
    PduSessionResourceReleasedItem,
    PduSessionResourceSetupItem,
    PduSessionResourceSetupRequestData,
    PduSessionResourceSetupResponseItem,
    PduSessionResourceSetupResponseParams,
};
use nextgsim_ngap::procedures::pdu_session_resource_notify::{
    encode_pdu_session_resource_notify, NotifiedQosFlow, NotifiedSession, NotifyCause,
    PduSessionResourceNotifyParams, ReleasedSession,
};
use nextgsim_ngap::procedures::ran_configuration_update::{
    decode_ran_configuration_update_acknowledge, decode_ran_configuration_update_failure,
    encode_ran_configuration_update, RanConfigurationUpdateParams,
};
use nextgsim_ngap::procedures::ran_status_transfer::{
    decode_downlink_ran_status_transfer, encode_uplink_ran_status_transfer, DrbStatus,
    RanStatusTransfer,
};
use nextgsim_ngap::procedures::transfer::{
    decode_handover_command_transfer, decode_modify_request_transfer,
    decode_release_command_transfer, decode_setup_request_transfer, encode_handover_ack_transfer,
    encode_handover_required_transfer, encode_modify_response_transfer,
    encode_modify_unsuccessful_transfer, encode_release_response_transfer,
    encode_setup_response_transfer, encode_setup_unsuccessful_transfer, DlForwarding,
    GtpTunnelInfo, HandoverAckTransferParams, MbsSessionJoinOutcome, MbsSessionJoinRequest,
    MbsSessionLeaveRequest, ModifyResponseTransferParams, SetupResponseTransferParams,
    UpSecurityPolicy, UpSecurityResult,
};
use nextgsim_ngap::procedures::ue_context_modification::{
    decode_ue_context_modification_request, encode_ue_context_modification_failure,
    encode_ue_context_modification_response, UeContextModificationFailureCause,
    UeContextModificationRequestData,
};
use nextgsim_ngap::procedures::ue_context_release::{
    decode_ue_context_release_command, encode_ue_context_release_complete,
    encode_ue_context_release_request, UeContextReleaseCompleteParams,
    UeContextReleaseRequestParams,
};
use nextgsim_ngap::procedures::warning::{
    encode_pws_cancel_response, encode_pws_restart_indication,
    encode_write_replace_warning_response, parse_pws_cancel_request,
    parse_write_replace_warning_request, PwsRestartIndicationParams, WarningError,
};
use nextgsim_ngap::procedures::{
    build_ng_setup_request,
    // NAS Transport
    decode_downlink_nas_transport,
    // Initial UE Message
    encode_initial_ue_message,
    encode_uplink_nas_transport,
    is_ng_setup_failure,
    is_ng_setup_response,
    parse_ng_setup_failure,
    parse_ng_setup_response,
    BroadcastPlmnItem,
    DownlinkNasTransportData,
    GnbId,
    InitialUeMessageParams,
    NgSetupRequestParams,
    PagingDrx,
    RrcEstablishmentCauseValue,
    SNssai,
    SupportedTaItem,
    UeContextRequestValue,
    UplinkNasTransportParams,
};

/// NGAP Task for managing AMF communication and UE contexts
/// How long NGAP waits for the Agent task's inbound-handover verdict (nextgsim#483).
const INBOUND_ARBITRATION_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(1);

pub struct NgapTask {
    /// Task base with handles to other tasks
    task_base: GnbTaskBase,
    /// What the RRC task has no room for yet. The RRC task waits for room in this
    /// task's queue, so this one does not wait for it (#902).
    to_rrc: Outbox<RrcMessage>,
    /// The same for the App task.
    to_app: Outbox<AppMessage>,
    /// AMF contexts indexed by client ID
    amf_contexts: HashMap<i32, NgapAmfContext>,
    /// Selection of the AMF for new UEs
    amf_selector: AmfSelector,
    /// UE contexts indexed by UE ID
    ue_contexts: HashMap<i32, NgapUeContext>,
    /// Counter for generating RAN UE NGAP IDs
    ran_ue_ngap_id_counter: i64,
    /// The next handover-in UE id (`allocate_handover_ue_id`, #355 review).
    next_handover_ue_id: i32,
    /// Source side: the agent intent each UE's pending handover preparation
    /// actuates, reported back to the Agent task when the AMF answers (nextgsim#483).
    agent_handover_intents: HashMap<i32, String>,
    /// Demo D442S (nextgsim#451): the senfd Object Id whose HINT started each
    /// UE's pending handover preparation, whose outcome goes to the shared
    /// `isac-hints` ledger when the AMF answers (as `agent_handover_intents`).
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    sensing_hint_handovers: HashMap<i32, String>,
    /// Whether an inbound HANDOVER REQUEST is arbitrated by the Agent task
    /// (nextgsim#483): D446A active and the Agent task on. A field so a test can
    /// drive the wiring without installing the process-global demo state.
    inbound_arbitration: fn(&nextgsim_common::config::GnbConfig) -> bool,
    /// The D440A mode a release reads (nextgsim#462): the installed demo's. A
    /// field so a test can drive a mode without the process-global demo state.
    #[cfg(feature = "demo-d440a-ai-paging")]
    d440a_mode: fn() -> Option<String>,
    /// D440C's mode on this gNB, read at each PAGING (nextgsim#464): `Some` turns
    /// the PAGING assistance log on. A field so a test can drive it without
    /// installing the process-global demo state.
    #[cfg(feature = "demo-d440c-nwdaf-paging")]
    d440c_mode: fn() -> Option<String>,
    /// Test builds only: the INFO lines [`Self::log_paging`] logged, in order.
    /// A thread-scoped capture of the log can lose lines in parallel runs
    /// (nextgsim#805).
    #[cfg(test)]
    paging_lines: Vec<String>,
    /// Counter for generating downlink TEIDs
    #[allow(dead_code)]
    downlink_teid_counter: u32,
    /// Whether the NGAP task is initialized (at least one AMF ready)
    is_initialized: bool,
    /// The AMFs that the App task shows.
    shown_amfs: Vec<crate::app::AmfContext>,
    /// The gNB's MBS state (Rel-17), keyed by TMGI.
    ///
    /// The single MBS state machine: keyed by TMGI because `id-MBS-SessionID`
    /// (299) is the only MBS identifier that appears on the wire, on every MBS
    /// message. Driven from `handle_mbs_pdu` for the session-level §9.2.9
    /// procedures and from the PDU Session procedures for per-UE membership
    /// (IEs 318/319/317). A second manager keyed by a numeric session id with no
    /// wire representation was deleted in issue #188.
    mbs_ngap_sessions: NgapMbsManager,
    /// Next `RAN-UE-Measurement-ID` to hand out for an NRPPa E-CID measurement
    /// (TS 38.455 §9.2.4, issue #45).
    ///
    /// gNB-global rather than per-UE, and deliberately: the id distinguishes the
    /// node's measurements from the LMF's own `LMF-UE-Measurement-ID` in one
    /// exchange, so it only has to be unique among the measurements this node has
    /// outstanding — and a global counter cannot collide across UEs the way a
    /// per-UE one would once two UEs were measured concurrently.
    next_nrppa_measurement_id: u16,
    /// The next NRPPa `RAN-Measurement-ID ::= INTEGER (1..65536, ...)` of a
    /// TRP measurement (TS 38.455 §8.5.1).
    next_nrppa_ran_measurement_id: u32,
    /// The positioning SRS each UE was given (#347).
    positioning_srs: super::positioning::PositioningSrsTable,
    /// NGAP guard timers: TNGRELOCoverall, TNGRELOCprep and the NG Setup retry gated by
    /// an NG Setup Failure's Time to Wait (TS 38.413 §8.3.3.4, §8.4.1.2, §8.7.1.3).
    guard_timers: GuardTimers,
    /// The PDU session requests per UE that wait for the end of a Handover Cancel.
    held_session_requests: HashMap<i32, Vec<HeldSessionRequest>>,
    /// The number of the last change of key that RRC was asked for
    last_key_change: u32,
    /// RACS: UE radio capability sets learned by UE Radio Capability ID
    /// (TS 23.501 §5.4.4.1a). Bounded LRU; see `super::racs`.
    racs_cache: super::racs::RacsCache,
    /// RACS: IDs with a UE RADIO CAPABILITY ID MAPPING REQUEST outstanding, and the
    /// UEs waiting on each. One request per ID however many UEs present it.
    racs_pending: HashMap<Vec<u8>, Vec<i32>>,
    /// UE Radio Capability Checks (TS 38.413 §8.14.2) waiting for the UE's radio
    /// capability, keyed by UE, answered once it is known or on
    /// `GuardTimer::RadioCapabilityCheck`.
    capability_checks: HashMap<i32, PendingCapabilityCheck>,
    /// UEs whose Downlink NAS Transport carried UE Capability Info Request
    /// "requested" (TS 38.413 §8.6.2.2) before AS security was active: the
    /// enquiry is made once Initial Context Setup activates it (TS 38.331 §5.6.1.1).
    capability_info_requested: std::collections::HashSet<i32>,
    /// SCTP client IDs of TNL associations this node opened because an AMF
    /// Configuration Update asked it to (TS 38.413 §9.2.6.5, issue #41).
    ///
    /// Keyed by endpoint so a later remove request can be matched to the
    /// association it actually names. Separate from `amf_contexts` because the
    /// question "did I open this on request" is not answerable from a context that
    /// looks identical to a configured one.
    tnla_client_ids: HashMap<std::net::IpAddr, i32>,
    /// Next SCTP client ID for a dynamically added TNL association.
    ///
    /// Starts well above the configured range: `main.rs` assigns client IDs from
    /// the `amf_configs` INDEX (0, 1, 2 ...), so a dynamic ID drawn from the same
    /// space would collide with a configured AMF and the two would share a context.
    next_dynamic_tnla_id: i32,
    /// An ignore-and-notify report for the request being handled, attached to
    /// that request's response as it is sent (TS 38.413 §10.3.4.2). Set and
    /// cleared by `handle_ngap_pdu` around one dispatch; a Mutex only because the
    /// send path takes `&self`.
    pending_notify: std::sync::Mutex<Option<PendingNotify>>,
    /// AMF associations that got a PWS RESTART INDICATION
    pws_restart_indicated: std::collections::HashSet<i32>,
    /// PDU sessions whose next resource setup fails once, armed by the
    /// `up-setup-fail` test fault (nextgsim#609; `test_faults: true` only).
    armed_up_setup_faults: std::collections::BTreeSet<u8>,
}

/// Criticality Diagnostics owed to the response of procedure `procedure_code`.
#[derive(Debug, Clone)]
struct PendingNotify {
    procedure_code: u8,
    diagnostics: CriticalityDiagnosticsInfo,
}

/// How long the gNB waits for a HANDOVER CANCEL ACKNOWLEDGE. A missing one counts as
/// received (TS 38.413 §8.4.5.4, which names no timer).
const HANDOVER_CANCEL_ACK_TIMEOUT: Duration = Duration::from_secs(1);

/// A PDU session procedure of the AMF.
#[derive(Debug)]
enum SessionRequest {
    Setup(PduSessionResourceSetupRequestData),
    Modify(PduSessionResourceModifyRequestData),
    Release(PduSessionResourceReleaseCommandData),
}

impl SessionRequest {
    fn ran_ue_ngap_id(&self) -> u32 {
        match self {
            Self::Setup(req) => req.ran_ue_ngap_id,
            Self::Modify(req) => req.ran_ue_ngap_id,
            Self::Release(cmd) => cmd.ran_ue_ngap_id,
        }
    }
}

/// A [`SessionRequest`] that waits until the handover of its UE is cancelled.
#[derive(Debug)]
struct HeldSessionRequest {
    amf_id: i32,
    stream: u16,
    request: SessionRequest,
}

/// The first SCTP client ID used for a dynamically added TNL association.
///
/// Configured AMFs take 0..n from their `amf_configs` index, so this leaves room
/// for far more configured AMFs than any deployment has.
const DYNAMIC_TNLA_CLIENT_ID_BASE: i32 = 10_000;

/// The NGAP SCTP port to use for a TNL association the AMF named without one
/// (TS 38.412 §7: NGAP has no port IE, so the AMF can only give an address).
const DEFAULT_NGAP_PORT: u16 = 38412;

/// How long the gNB waits for an NG Setup Response or Failure before treating the
/// attempt as unanswered. TS 38.413 defines no NG Setup response timer and no rule
/// for an unanswered request; this value is the implementation's. An AMF answers NG Setup in milliseconds, so a few seconds is a lost
/// request or a hung peer, not a slow one (#312).
const NG_SETUP_RESPONSE_TIMEOUT: Duration = Duration::from_secs(5);

/// First NG Setup retry wait after a failure without Time to Wait, or no response.
/// Doubled per consecutive failed attempt up to [`NG_SETUP_BACKOFF_MAX`] (#312).
const NG_SETUP_BACKOFF_BASE: Duration = Duration::from_secs(1);

/// Ceiling of the NG Setup retry backoff. TS 38.413's longest Time to Wait is 60 s,
/// so an AMF is never retried less often than it could have asked for.
const NG_SETUP_BACKOFF_MAX: Duration = Duration::from_secs(60);

/// Wait time (T302 of the UE, 1 to 16 s) of a UE that is refused because the AMF is
/// overloaded.
const OVERLOAD_WAIT_TIME_S: u8 = 10;

/// The largest `UE-Measurement-ID`: `INTEGER (1..15, ..., 16..256)` (TS 38.455
/// §9.2.4). The RAN-side allocator wraps back to 1 after it.
const NRPPA_UE_MEASUREMENT_ID_MAX: u16 = 256;

/// The tracking area of this gNB, with its slices and slice groups.
fn supported_ta(config: &nextgsim_common::config::GnbConfig) -> SupportedTaItem {
    let slices = |list: &[nextgsim_common::SNssai]| -> Vec<SNssai> {
        let one = |s: &nextgsim_common::SNssai| SNssai {
            sst: s.sst,
            sd: s.sd,
        };
        list.iter().map(one).collect()
    };
    let groups = config.slice_groups.iter();
    let [_, tac @ ..] = config.tac.to_be_bytes();
    SupportedTaItem {
        tac,
        broadcast_plmn_list: vec![BroadcastPlmnItem {
            plmn_identity: config.plmn.to_ran_octets(),
            slice_support_list: match slices(&config.nssai) {
                none if none.is_empty() => vec![SNssai { sst: 1, sd: None }], // Default slice
                some => some,
            },
            slice_groups: groups.map(|g| (g.id, slices(&g.slices))).collect(),
            nid: snpn_nid(config),
        }],
    }
}

/// The NID of this cell when it is an SNPN cell. A wrong one is refused at start.
fn snpn_nid(config: &nextgsim_common::config::GnbConfig) -> Option<u64> {
    config.snpn_config.as_ref()?.nid_value()
}

/// The User Location Information of a UE in this cell (TS 38.413 §9.3.1.16).
fn cell_location(config: &nextgsim_common::config::GnbConfig) -> UserLocationInfoNr {
    let WarningCell { cell, tai, .. } = WarningCell::from_config(config);
    UserLocationInfoNr {
        nr_cgi: cell,
        tai,
        time_stamp: None,
        nid: snpn_nid(config),
    }
}

/// The octets of a Tracking Area Code.
fn tac_octets(tac: u32) -> [u8; 3] {
    let [_, tac @ ..] = tac.to_be_bytes();
    tac
}

/// Why this cell does not support the serving network that `list` states, with the cause.
fn serving_network_refusal(
    config: &nextgsim_common::config::GnbConfig,
    list: &MobilityRestrictions,
) -> Option<(&'static str, RadioNetworkCause)> {
    if list.serving_plmn != config.plmn.to_ran_octets() {
        return Some((
            "its serving PLMN is not the one of this cell",
            RadioNetworkCause::HoTargetNotAllowed,
        ));
    }
    (list.serving_nid.is_some() && list.serving_nid != snpn_nid(config)).then_some((
        "its serving SNPN is not the one of this cell",
        RadioNetworkCause::Other(
            nextgsim_ngap::codec::generated::CauseRadioNetwork::NPN_ACCESS_DENIED,
        ),
    ))
}

/// The C-RNTI a handover-in admission allocates for UE `ue_id`: the UE id reduced
/// into RNTI-Value (0..65535), unique among the admissions this gNB holds at once.
/// It goes to the UE in the reconfigurationWithSync and back to the RRC task in
/// `ExpectHandoverArrival`, which binds the arrival on it (#355 review).
fn handover_c_rnti(ue_id: i32) -> u16 {
    // RNTI-Value is 0..65535, but TS 38.321 §7.1 Table 7.1-1 reserves 0x0000
    // and 0xFFF0-0xFFFD, and assigns 0xFFFE (P-RNTI) and 0xFFFF (SI-RNTI): a
    // C-RNTI comes from 0x0001-0xFFEF (#355 review).
    const USABLE: u32 = 0xFFEF;
    ((ue_id as u32).wrapping_sub(FIRST_HANDOVER_UE_ID as u32) % USABLE + 1) as u16
}

/// The first UE id a handover-in admission allocates. The RLS hands detected UEs
/// ids below `DETECTED_UE_ID_LIMIT`, so an admission's id never equals the id of
/// a UE the cell detected itself (#355 review, round 3).
const FIRST_HANDOVER_UE_ID: i32 = nextgsim_rls::DETECTED_UE_ID_LIMIT as i32;

/// The failed setup of a PDU session ID that is active, or several times in the list
/// (TS 38.413 §8.2.1.4), cause "Multiple PDU Session ID Instances".
fn repeated_session_setup(pdu_session_id: u8) -> PduSessionResourceFailedToSetupItem {
    PduSessionResourceFailedToSetupItem {
        pdu_session_id,
        transfer: encode_setup_unsuccessful_transfer(&NgSetupFailureCause::RadioNetwork(
            RadioNetworkCause::Other(
                nextgsim_ngap::codec::generated::CauseRadioNetwork::MULTIPLE_PDU_SESSION_ID_INSTANCES,
            ),
        ))
        .unwrap_or_default(),
    }
}

/// Criticality Diagnostics for a HANDOVER REQUEST missing its Security Context
/// (TS 38.413 §9.2.3.4: mandatory, criticality reject; §10.3.5).
fn missing_ie_diagnostics(
    ie_id: u16,
) -> nextgsim_ngap::procedures::error_indication::CriticalityDiagnosticsInfo {
    use nextgsim_ngap::procedures::error_indication::{
        CriticalityDiagnosticsInfo, CriticalityValue, IeCriticalityDiagnosticsItem,
        TriggeringMessageValue, TypeOfErrorValue,
    };
    CriticalityDiagnosticsInfo {
        procedure_code: Some(nextgsim_ngap::codec::generated::ID_HANDOVER_RESOURCE_ALLOCATION),
        triggering_message: Some(TriggeringMessageValue::InitiatingMessage),
        procedure_criticality: Some(CriticalityValue::Reject),
        ies_criticality_diagnostics: vec![IeCriticalityDiagnosticsItem {
            ie_criticality: CriticalityValue::Reject,
            ie_id,
            type_of_error: TypeOfErrorValue::Missing,
        }],
    }
}

/// The NGAP cause of a local trigger (TS 38.413 §9.3.1.2).
fn release_request_cause(cause: UeReleaseRequestCause) -> NgSetupFailureCause {
    match cause {
        UeReleaseRequestCause::UserTriggered => NgSetupFailureCause::Nas(NasCause::NormalRelease),
        UeReleaseRequestCause::RadioLinkFailure => {
            NgSetupFailureCause::RadioNetwork(RadioNetworkCause::RadioConnectionWithUeLost)
        }
        UeReleaseRequestCause::RanOriginated => {
            NgSetupFailureCause::RadioNetwork(RadioNetworkCause::ReleaseDueToNgranGeneratedReason)
        }
        // TS 23.502 §4.2.6 / TS 38.413 §9.3.1.2 (#352)
        UeReleaseRequestCause::UserInactivity => {
            NgSetupFailureCause::RadioNetwork(RadioNetworkCause::UserInactivity)
        }
        // TS 38.413 §8.3.3.4, §9.3.1.2 "TNGRELOCoverall expiry" (#538)
        UeReleaseRequestCause::TngrelocOverallExpiry => {
            NgSetupFailureCause::RadioNetwork(RadioNetworkCause::TngrelocOverallExpiry)
        }
        // TS 38.413 §9.3.1.2 "Failure in the radio interface procedure":
        // "Radio interface procedure has failed", here the AS security
        // mode command procedure (TS 38.331 §5.3.4, #704).
        UeReleaseRequestCause::AsSecurityActivationFailure => {
            NgSetupFailureCause::RadioNetwork(RadioNetworkCause::FailureInRadioInterfaceProcedure)
        }
        // "The action is requested due to RAN paging failure" (#929)
        UeReleaseRequestCause::RanPagingFailure => {
            NgSetupFailureCause::RadioNetwork(RadioNetworkCause::UeInRrcInactiveStateNotReachable)
        }
    }
}

impl NgapTask {
    /// Creates a new NGAP task
    pub fn new(task_base: GnbTaskBase) -> Self {
        Self {
            to_rrc: Outbox::new("RRC", &task_base.rrc_tx, &task_base.signalling_backlogs),
            to_app: Outbox::new("App", &task_base.app_tx, &task_base.signalling_backlogs),
            task_base,
            amf_contexts: HashMap::new(),
            amf_selector: AmfSelector::default(),
            ue_contexts: HashMap::new(),
            ran_ue_ngap_id_counter: 0,
            next_handover_ue_id: FIRST_HANDOVER_UE_ID,
            agent_handover_intents: HashMap::new(),
            #[cfg(feature = "demo-d442s-sense-to-connect")]
            sensing_hint_handovers: HashMap::new(),
            inbound_arbitration: |config| crate::demo::d446a_active() && config.agent_enabled,
            #[cfg(feature = "demo-d440a-ai-paging")]
            d440a_mode: || nextgsim_demo::active_mode(crate::demo::D440A_KEY),
            #[cfg(feature = "demo-d440c-nwdaf-paging")]
            d440c_mode: || nextgsim_demo::active_mode(crate::demo::D440C_KEY),
            #[cfg(test)]
            paging_lines: Vec::new(),
            downlink_teid_counter: 0,
            is_initialized: false,
            shown_amfs: Vec::new(),
            mbs_ngap_sessions: NgapMbsManager::new(),
            // UE-Measurement-ID is INTEGER (1..256, ...), so ids start at 1.
            next_nrppa_measurement_id: 1,
            next_nrppa_ran_measurement_id: 1,
            positioning_srs: super::positioning::PositioningSrsTable::default(),
            guard_timers: GuardTimers::new(),
            held_session_requests: HashMap::new(),
            last_key_change: 0,
            racs_cache: super::racs::RacsCache::default(),
            racs_pending: HashMap::new(),
            capability_checks: HashMap::new(),
            capability_info_requested: std::collections::HashSet::new(),
            tnla_client_ids: HashMap::new(),
            next_dynamic_tnla_id: DYNAMIC_TNLA_CLIENT_ID_BASE,
            pending_notify: std::sync::Mutex::new(None),
            pws_restart_indicated: std::collections::HashSet::new(),
            armed_up_setup_faults: std::collections::BTreeSet::new(),
        }
    }

    /// Arm the `up-setup-fail` test fault for `psi` (nextgsim#609): its next
    /// resource setup fails once. Refused unless the config allows test faults,
    /// whatever the caller checked. Returns whether it was armed.
    fn arm_up_setup_fault(&mut self, psi: u8) -> bool {
        if !self.task_base.config.test_faults {
            warn!("up-setup-fail for PSI {psi} refused: test_faults is not enabled");
            return false;
        }
        self.armed_up_setup_faults.insert(psi);
        warn!(
            "TEST FAULT armed: the next PDU session resource setup of PSI {psi} fails \
             (radio resources not available)"
        );
        true
    }

    /// Whether the `up-setup-fail` test fault fires for this setup of `psi`,
    /// disarming it (nextgsim#609): it fires once.
    fn take_up_setup_fault(&mut self, ue_id: i32, psi: u8) -> bool {
        if !self.armed_up_setup_faults.remove(&psi) {
            return false;
        }
        warn!(
            "TEST FAULT fired: PDU session resource setup of PSI {psi} on UE {ue_id} failed \
             (radio resources not available)"
        );
        true
    }

    /// Generates a new RAN UE NGAP ID
    fn next_ran_ue_ngap_id(&mut self) -> i64 {
        self.ran_ue_ngap_id_counter += 1;
        self.ran_ue_ngap_id_counter
    }

    /// Generates a new downlink TEID
    #[allow(dead_code)]
    fn next_downlink_teid(&mut self) -> u32 {
        self.downlink_teid_counter += 1;
        self.downlink_teid_counter
    }

    // ========================================================================
    // AMF Context Management
    // ========================================================================

    /// Creates an AMF context for a new connection
    fn create_amf_context(&mut self, client_id: i32) {
        let ctx = NgapAmfContext::new(client_id);
        self.amf_contexts.insert(client_id, ctx);
        debug!("Created AMF context for client_id: {}", client_id);
    }

    /// Finds an AMF context by client ID
    #[allow(dead_code)]
    fn find_amf_context(&self, client_id: i32) -> Option<&NgapAmfContext> {
        self.amf_contexts.get(&client_id)
    }

    /// Finds a mutable AMF context by client ID
    #[allow(dead_code)]
    fn find_amf_context_mut(&mut self, client_id: i32) -> Option<&mut NgapAmfContext> {
        self.amf_contexts.get_mut(&client_id)
    }

    /// Selects the AMF for a new UE (TS 23.501 §6.3.5, [`AmfSelector::select`]).
    fn choose_amf(&mut self, ue: &NewUe<'_>) -> AmfChoice {
        let ue_contexts = &self.ue_contexts;
        let load = |association| {
            ue_contexts
                .values()
                .filter(|ue| ue.amf_ctx_id == association)
                .count()
        };
        self.amf_selector.select(&mut self.amf_contexts, load, ue)
    }

    /// The associations of the AMF that `association` belongs to. What an AMF says
    /// about itself on one of them holds for all.
    fn associations_of_same_amf(&self, association: i32) -> Vec<i32> {
        let identity = self
            .amf_contexts
            .get(&association)
            .and_then(NgapAmfContext::amf_identity);
        self.amf_contexts
            .values()
            .filter(|ctx| {
                ctx.ctx_id == association || (identity.is_some() && ctx.amf_identity() == identity)
            })
            .map(|ctx| ctx.ctx_id)
            .collect()
    }

    /// Groups AMF associations (TNLAs) by GUAMI identity so that multiple TNLAs
    /// serving the same AMF (TS 38.412 §7) are reported as one AMF. Only
    /// associations that carry a served GUAMI (post-NG-Setup) appear. Returned
    /// as (identity, sorted TNLA ids), ordered by lowest TNLA id.
    #[allow(dead_code)]
    fn amf_instances(&self) -> Vec<(AmfIdentity, Vec<i32>)> {
        let mut groups: HashMap<AmfIdentity, Vec<i32>> = HashMap::new();
        for ctx in self.amf_contexts.values() {
            if let Some(id) = ctx.amf_identity() {
                groups.entry(id).or_default().push(ctx.ctx_id);
            }
        }
        let mut out: Vec<(AmfIdentity, Vec<i32>)> = groups
            .into_iter()
            .map(|(id, mut tnlas)| {
                tnlas.sort();
                (id, tnlas)
            })
            .collect();
        out.sort_by_key(|(_, tnlas)| tnlas.first().copied().unwrap_or(i32::MAX));
        out
    }

    // ========================================================================
    // UE Context Management
    // ========================================================================

    /// Creates a UE context for a new UE
    ///
    /// `async` so that it can tell the App task about the new UE before returning
    /// (issue #199). Notifying from inside here rather than from each caller is the
    /// point: this is the only place a UE context comes into existence, so the CLI
    /// registry cannot be left unwritten by a caller that forgot — which is exactly
    /// the state the whole gNB was in, with `AppTask.ue_contexts` having no
    /// production writer at all and `ue-list` answering `ues: []` for a registered
    /// UE.
    async fn create_ue_context(&mut self, ue_id: i32, amf_ctx_id: i32) -> Option<i64> {
        // A live context is never overwritten: its NGAP IDs, sessions and
        // tunnels would silently pass to whichever UE asked second (#355 review).
        if self.ue_contexts.contains_key(&ue_id) {
            error!("UE context {ue_id} already exists; not overwritten");
            return None;
        }
        let amf_ctx = self.amf_contexts.get_mut(&amf_ctx_id)?;
        let stream_id = amf_ctx.allocate_stream()?;
        let ran_ue_ngap_id = self.next_ran_ue_ngap_id();

        let ctx = NgapUeContext::new(ue_id, ran_ue_ngap_id, amf_ctx_id, stream_id);
        self.ue_contexts.insert(ue_id, ctx);

        debug!(
            "Created UE context: ue_id={}, ran_ue_ngap_id={}, amf_ctx_id={}, stream={}",
            ue_id, ran_ue_ngap_id, amf_ctx_id, stream_id
        );

        self.sync_ue_context_to_app(ue_id).await;
        // N2 tee of demo d447f-nkef-knowledge (nextgsim#491): a no-op otherwise.
        #[cfg(feature = "nextgsim-nkef")]
        self.offer_to_nkef(ue_id, crate::nkef::live::Event::UeCame);

        Some(ran_ue_ngap_id)
    }

    /// Reports this UE's NGAP ID pair to the App task, so `ue-list`, `ue-info`,
    /// `ue-release`, `ue-suspend` and `xn-path-switch` can resolve it (issue #199).
    ///
    /// Called at context creation and again wherever the AMF UE NGAP ID is adopted
    /// — Downlink NAS Transport, Initial Context Setup, UE Context Modification,
    /// PDU Session Resource Setup, Handover Request and Path Switch Acknowledge.
    /// Re-sending is intentional and cheap: the App task upserts, and the ID pair
    /// is only complete after the AMF has answered, so a single send at creation
    /// would publish a UE whose `amf_ue_ngap_id` stayed `None` for its whole life.
    ///
    /// An App task that has ended is logged by the `Outbox` rather than propagated: a gNB
    /// whose CLI has gone away must still serve the UE.
    async fn sync_ue_context_to_app(&mut self, ue_id: i32) {
        let Some(ctx) = self.ue_contexts.get(&ue_id) else {
            return;
        };
        let msg = AppMessage::UeContextUpdate(UeContextUpdate {
            ue_id: ctx.ue_id,
            ran_ue_ngap_id: ctx.ran_ue_ngap_id,
            amf_ue_ngap_id: ctx.amf_ue_ngap_id,
        });
        self.to_app.send(msg);
    }

    /// Finds a UE context by UE ID
    #[allow(dead_code)]
    fn find_ue_context(&self, ue_id: i32) -> Option<&NgapUeContext> {
        self.ue_contexts.get(&ue_id)
    }

    /// Finds a mutable UE context by UE ID
    #[allow(dead_code)]
    fn find_ue_context_mut(&mut self, ue_id: i32) -> Option<&mut NgapUeContext> {
        self.ue_contexts.get_mut(&ue_id)
    }

    /// Finds a UE context by RAN UE NGAP ID
    #[allow(dead_code)]
    fn find_ue_by_ran_id(&self, ran_ue_ngap_id: i64) -> Option<&NgapUeContext> {
        self.ue_contexts
            .values()
            .find(|ctx| ctx.ran_ue_ngap_id == ran_ue_ngap_id)
    }

    /// Finds a UE context by AMF UE NGAP ID
    #[allow(dead_code)]
    fn find_ue_by_amf_id(&self, amf_ue_ngap_id: i64) -> Option<&NgapUeContext> {
        self.ue_contexts
            .values()
            .find(|ctx| ctx.amf_ue_ngap_id == Some(amf_ue_ngap_id))
    }

    /// The UE that `ran_ue_ngap_id` and `amf_ue_ngap_id` in a message on
    /// `association` name. Only the UEs of the sending AMF count, on any of its
    /// associations: another AMF can use the same AMF UE NGAP ID. An AMF UE NGAP ID
    /// that is not known yet fits.
    ///
    /// `Err` is the cause for the ERROR INDICATION (TS 38.413 §10.6, #878, #879).
    fn ue_of_ap_ids(
        &self,
        association: i32,
        amf_ue_ngap_id: u64,
        ran_ue_ngap_id: u32,
    ) -> Result<i32, RadioNetworkCause> {
        let associations = self.associations_of_same_amf(association);
        let ctx = self
            .find_ue_by_ran_id(ran_ue_ngap_id.into())
            .filter(|ctx| associations.contains(&ctx.amf_ctx_id))
            .ok_or(RadioNetworkCause::UnknownLocalUeNgapId)?;
        match ctx.amf_ue_ngap_id {
            Some(known) if known != amf_ue_ngap_id as i64 => {
                Err(RadioNetworkCause::InconsistentRemoteUeNgapId)
            }
            _ => Ok(ctx.ue_id),
        }
    }

    /// The UEs of the AMF on `association` that have this AMF UE NGAP ID.
    fn ues_with_amf_id(&self, association: i32, amf_ue_ngap_id: u64) -> Vec<i32> {
        let associations = self.associations_of_same_amf(association);
        self.ue_contexts
            .values()
            .filter(|ctx| {
                ctx.amf_ue_ngap_id == Some(amf_ue_ngap_id as i64)
                    && associations.contains(&ctx.amf_ctx_id)
            })
            .map(|ctx| ctx.ue_id)
            .collect()
    }

    /// TS 38.413 §10.6 for a received message with an erroneous AP ID: ERROR
    /// INDICATION with the received IDs, and local release of the connections of this
    /// AMF that have the erroneous ID. No connection has an unknown RAN UE NGAP ID;
    /// an inconsistent AMF UE NGAP ID can be the one of another UE.
    async fn report_erroneous_ap_ids(
        &mut self,
        association: i32,
        stream: u16,
        amf_ue_ngap_id: u64,
        ran_ue_ngap_id: Option<u32>,
        cause: RadioNetworkCause,
    ) {
        warn!(
            "NGAP message from AMF[{association}] with amf_ue_ngap_id={amf_ue_ngap_id}, \
             ran_ue_ngap_id={ran_ue_ngap_id:?} not carried out: {cause:?}; sending Error \
             Indication (TS 38.413 §10.6)"
        );
        self.send_error_indication_on(
            association,
            stream,
            ErrorIndicationParams {
                amf_ue_ngap_id: Some(amf_ue_ngap_id),
                ran_ue_ngap_id,
                cause: Some(NgSetupFailureCause::RadioNetwork(cause)),
                criticality_diagnostics: None,
            },
        )
        .await;
        if cause == RadioNetworkCause::InconsistentRemoteUeNgapId {
            for ue_id in self.ues_with_amf_id(association, amf_ue_ngap_id) {
                self.local_release_ue(ue_id).await;
            }
        }
    }

    /// The common check of the AP IDs in a received message (TS 38.413 §10.6, #878).
    /// Returns whether the message is to be handled.
    ///
    /// A message that does not have both IDs is left to its handler: HANDOVER REQUEST,
    /// NG RESET, UE CONTEXT RELEASE COMMAND and the non-UE-associated ones.
    async fn check_ap_ids(&mut self, association: i32, stream: u16, pdu_bytes: &[u8]) -> bool {
        use nextgsim_ngap::codec::generated::{
            ID_DOWNLINK_RAN_STATUS_TRANSFER, ID_ERROR_INDICATION, ID_PATH_SWITCH_REQUEST,
        };

        let (Some(amf_ue_ngap_id), Some(ran_ue_ngap_id)) =
            super::unknown_ies::ue_ngap_ids(pdu_bytes)
        else {
            return true;
        };
        let procedure = pdu_bytes.get(1).copied();
        // Never answered with another one (§8.7.5)
        if procedure == Some(ID_ERROR_INDICATION) {
            return true;
        }
        // Ignored for a UE without a prepared handover, one unknown here too (§8.4.7.3)
        if procedure == Some(ID_DOWNLINK_RAN_STATUS_TRANSFER) {
            return true;
        }
        if super::unknown_ies::has_old_amf(pdu_bytes) {
            self.redirect_ue(association, amf_ue_ngap_id, ran_ue_ngap_id);
        }
        match self.ue_of_ap_ids(association, amf_ue_ngap_id, ran_ue_ngap_id) {
            Ok(_) => true,
            // The AMF may give the UE a new ID in its answer to the path switch
            Err(RadioNetworkCause::InconsistentRemoteUeNgapId)
                if procedure == Some(ID_PATH_SWITCH_REQUEST) =>
            {
                true
            }
            Err(cause) => {
                self.report_erroneous_ap_ids(
                    association,
                    stream,
                    amf_ue_ngap_id,
                    Some(ran_ue_ngap_id),
                    cause,
                )
                .await;
                false
            }
        }
    }

    /// The Old AMF IE says that the connection of this UE "was redirected to this AMF
    /// from another AMF" (TS 38.413 §8.3.1.2, §8.6.2.2): the UE belongs to the sending
    /// AMF from now on.
    fn redirect_ue(&mut self, association: i32, amf_ue_ngap_id: u64, ran_ue_ngap_id: u32) {
        let Some((ue_id, old_association, old_stream)) = self
            .find_ue_by_ran_id(ran_ue_ngap_id.into())
            .map(|ctx| (ctx.ue_id, ctx.amf_ctx_id, ctx.stream_id))
        else {
            return;
        };
        if self
            .associations_of_same_amf(association)
            .contains(&old_association)
        {
            return;
        }
        let Some(stream_id) = self
            .amf_contexts
            .get_mut(&association)
            .and_then(NgapAmfContext::allocate_stream)
        else {
            warn!("UE[{ue_id}]: no stream for its redirection to AMF[{association}]");
            return;
        };
        if let Some(old) = self.amf_contexts.get_mut(&old_association) {
            old.release_stream(old_stream);
        }
        if let Some(ctx) = self.ue_contexts.get_mut(&ue_id) {
            info!("UE[{ue_id}]: redirected from AMF[{old_association}] to AMF[{association}]");
            ctx.amf_ctx_id = association;
            ctx.stream_id = stream_id;
            ctx.amf_ue_ngap_id = Some(amf_ue_ngap_id as i64);
        }
    }

    /// Deletes a UE context
    ///
    /// `async` for the same reason `create_ue_context` is: this is the single point
    /// every release route converges on — AMF UE Context Release Command,
    /// gNB-initiated release request, radio link failure, NG Reset, Error
    /// Indication and SCTP association loss all reach it — so telling the App task
    /// from here means no route can leave a released UE's ID on offer to
    /// `ue-suspend` (issue #199).
    async fn delete_ue_context(&mut self, ue_id: i32) {
        self.delete_released_ue_context(ue_id, false).await;
    }

    /// Tee of demo d447f-nkef-knowledge (nextgsim#491): a no-op otherwise.
    #[cfg(feature = "nextgsim-nkef")]
    fn offer_to_nkef(&self, ue_id: i32, event: crate::nkef::live::Event) {
        crate::nkef::live::offer_event(&self.task_base, ue_id, event);
    }

    /// [`Self::delete_ue_context`]. `successful_handover`: the AMF released the UE
    /// with that cause, which only the NKEF tee asks for.
    async fn delete_released_ue_context(&mut self, ue_id: i32, successful_handover: bool) {
        #[cfg(not(feature = "nextgsim-nkef"))]
        let _ = successful_handover;
        // D442S (#451): every release route converges here, and ids are reused:
        // a released UE takes its pending hint outcome, hold-off and consent
        // override with it.
        #[cfg(feature = "demo-d442s-sense-to-connect")]
        {
            self.sensing_hint_handovers.remove(&ue_id);
            self.task_base.sensing_hints.forget_ue(ue_id);
        }
        if let Some(ctx) = self.ue_contexts.remove(&ue_id) {
            // A released UE no longer waits on any RACS mapping, nor has a
            // capability check or capability info request outstanding.
            self.forget_racs_waiter(ue_id);
            self.capability_checks.remove(&ue_id);
            self.capability_info_requested.remove(&ue_id);
            self.guard_timers
                .cancel(GuardTimer::RadioCapabilityCheck { ue_id });
            // Nor a handover's overall guard: ids are reused, and an expiry for a
            // freed id would ask the AMF to release a UE that is not this one.
            for timer in [
                GuardTimer::HandoverPreparation { ue_id },
                GuardTimer::HandoverCancelAck { ue_id },
                GuardTimer::HandoverOverall { ue_id },
                GuardTimer::UeContextRelease { ue_id },
            ] {
                self.guard_timers.cancel(timer);
            }
            self.held_session_requests.remove(&ue_id);
            // Release the stream back to the AMF
            if let Some(amf_ctx) = self.amf_contexts.get_mut(&ctx.amf_ctx_id) {
                amf_ctx.release_stream(ctx.stream_id);
            }
            // A released UE is no longer receiving anything, so it must not stay
            // on any MBS session's member list. An MBS session outlives the UEs
            // that join it, so without this a long-running session accumulates
            // the ids of every UE that ever joined and its member count stops
            // meaning "UEs currently receiving this".
            let left = self.mbs_ngap_sessions.remove_ue_everywhere(ue_id);
            if !left.is_empty() {
                debug!(
                    "UE {} removed from {} MBS session(s) on context deletion: {:?}",
                    ue_id,
                    left.len(),
                    left.iter().map(tmgi_hex).collect::<Vec<_>>()
                );
            }
            debug!("Deleted UE context: ue_id={}", ue_id);
            #[cfg(feature = "nextgsim-nkef")]
            self.offer_to_nkef(
                ue_id,
                crate::nkef::live::Event::UeLeft {
                    successful_handover,
                },
            );

            // Drop the CLI's entry too. Inside the `if let` on purpose: a delete for
            // a ue_id this task never held must not tell the App task to forget an
            // id that belongs to a live UE, and ids are reused.
            self.to_app.send(AppMessage::UeContextRemove { ue_id });
        }
    }

    // ========================================================================
    // SCTP Event Handlers
    // ========================================================================

    /// Handles SCTP association up event
    ///
    /// Public because it is a real message-handler entry point
    /// (`NgapMessage::SctpAssociationUp`) also driven directly by the in-process
    /// paging harness (`tests/src/paging_mt_service_request.rs`), which brings
    /// the AMF association up the way the SCTP task does rather than mutating
    /// the AMF context state from outside.
    pub async fn handle_association_up(
        &mut self,
        client_id: i32,
        association_id: i32,
        in_streams: u16,
        out_streams: u16,
    ) {
        info!(
            "SCTP association up: client_id={}, association_id={}, in={}, out={}",
            client_id, association_id, in_streams, out_streams
        );

        // Create or update AMF context
        if !self.amf_contexts.contains_key(&client_id) {
            self.create_amf_context(client_id);
        }

        if let Some(ctx) = self.amf_contexts.get_mut(&client_id) {
            ctx.on_association_up(association_id, in_streams, out_streams);
        }

        self.start_association(client_id).await;
    }

    /// The associations to the AMF of `amf_id`, itself excluded: the configured one
    /// and those the AMF asked for. Known without a served GUAMI.
    fn sibling_associations(&self, amf_id: i32) -> impl Iterator<Item = &NgapAmfContext> {
        let configured = self
            .amf_contexts
            .get(&amf_id)
            .map(NgapAmfContext::configured_association);
        self.amf_contexts.values().filter(move |ctx| {
            ctx.ctx_id != amf_id && Some(ctx.configured_association()) == configured
        })
    }

    /// Sends the first message on an association that is up. NG SETUP erases the
    /// configuration of an NG interface that exists (TS 38.413 §8.7.1.1), so it is
    /// sent only when no association to this AMF is set up. An additional one starts
    /// with RAN CONFIGURATION UPDATE (TS 38.412 §7, #885).
    async fn start_association(&mut self, amf_id: i32) {
        let states: Vec<_> = self
            .sibling_associations(amf_id)
            .map(|ctx| (ctx.is_selectable(), ctx.state))
            .collect();
        if states.iter().any(|(set_up, _)| *set_up) {
            if let Some(ctx) = self.amf_contexts.get_mut(&amf_id) {
                ctx.on_association_update_sent();
            }
            self.guard_timers.start(
                Instant::now(),
                NG_SETUP_RESPONSE_TIMEOUT,
                GuardTimer::NgSetupResponse { amf_id },
            );
            self.send_ran_configuration_update(amf_id, true).await;
        } else if states
            .iter()
            .any(|(_, state)| *state == AmfState::WaitingNgSetup)
        {
            // Its outcome decides what comes first here
            self.guard_timers.start(
                Instant::now(),
                NG_SETUP_BACKOFF_BASE,
                GuardTimer::NgSetupRetry { amf_id },
            );
        } else {
            self.send_ng_setup_request(amf_id).await;
        }
    }

    /// Handles what the AMF sends on an association that waits for the RAN
    /// CONFIGURATION UPDATE ACKNOWLEDGE.
    async fn handle_association_update_answer(&mut self, amf_id: i32, pdu_bytes: &[u8]) {
        if decode_ran_configuration_update_acknowledge(pdu_bytes).is_ok() {
            self.stop_setup_timers(amf_id);
            let set_up = self
                .sibling_associations(amf_id)
                .find(|ctx| ctx.is_selectable())
                .cloned();
            match (set_up, self.amf_contexts.get_mut(&amf_id)) {
                (Some(other), Some(ctx)) => {
                    ctx.join(&other);
                    info!(
                        "AMF[{amf_id}] is an additional association to the AMF of AMF[{}]",
                        other.ctx_id
                    );
                    // It is not a new AMF
                    self.pws_restart_indicated.insert(amf_id);
                    self.update_initialization_status().await;
                }
                // The interface has gone with its last association
                _ => self.send_ng_setup_request(amf_id).await,
            }
        } else if let Ok(failure) = decode_ran_configuration_update_failure(pdu_bytes) {
            self.stop_setup_timers(amf_id);
            warn!(
                "AMF[{amf_id}] refuses the additional association: cause={:?}, \
                 time_to_wait={:?}",
                failure.cause, failure.time_to_wait
            );
            self.end_refused_association(amf_id, failure.time_to_wait)
                .await;
        } else {
            warn!("Unexpected NGAP PDU from AMF[{amf_id}] before its RAN Configuration Update Acknowledge");
        }
    }

    fn stop_setup_timers(&mut self, amf_id: i32) {
        self.guard_timers
            .cancel(GuardTimer::NgSetupResponse { amf_id });
        self.guard_timers
            .cancel(GuardTimer::NgSetupRetry { amf_id });
    }

    /// Closes an association that the AMF asked for and then refused. A configured
    /// one stays wanted, so it is tried again after the wait.
    async fn end_refused_association(
        &mut self,
        amf_id: i32,
        time_to_wait: Option<nextgsim_ngap::procedures::TimeToWaitValue>,
    ) {
        let Some(ctx) = self.amf_contexts.get_mut(&amf_id) else {
            return;
        };
        let Some(configured) = ctx.added_to else {
            ctx.on_ng_setup_attempt_failed();
            let wait = match time_to_wait {
                Some(wait) => wait.as_duration(),
                None => self.ng_setup_backoff(amf_id),
            };
            self.guard_timers
                .start(Instant::now(), wait, GuardTimer::NgSetupRetry { amf_id });
            return;
        };
        self.amf_contexts.remove(&amf_id);
        let endpoint = self
            .tnla_client_ids
            .iter()
            .find_map(|(endpoint, id)| (*id == amf_id).then_some(*endpoint));
        if let Some(endpoint) = endpoint {
            self.tnla_client_ids.remove(&endpoint);
            if let Some(ctx) = self.amf_contexts.get_mut(&configured) {
                ctx.on_tnla_removed(&endpoint);
            }
        }
        let msg = SctpMessage::ConnectionClose { client_id: amf_id };
        if let Err(e) = self.task_base.sctp_tx.send(msg).await {
            error!("Failed to close the refused association AMF[{amf_id}]: {e}");
        }
    }

    /// Handles SCTP association down event
    async fn handle_association_down(&mut self, client_id: i32) {
        info!("SCTP association down: client_id={}", client_id);

        // Update AMF context
        if let Some(ctx) = self.amf_contexts.get_mut(&client_id) {
            ctx.on_association_down();
        }

        self.release_ues_of_association(client_id).await;

        // Update initialization status
        self.update_initialization_status().await;
    }

    /// Releases all UEs of the association `client_id` without the AMF.
    async fn release_ues_of_association(&mut self, client_id: i32) {
        let ue_ids: Vec<i32> = self
            .ue_contexts
            .values()
            .filter(|ctx| ctx.amf_ctx_id == client_id)
            .map(|ctx| ctx.ue_id)
            .collect();

        // Each UE is released locally, like the other AMF-less release routes
        // (Error Indication, NG Reset): NGAP context, RRC, AND the GTP-U tunnels.
        // Releasing only the first two left every UE's PDU session state and
        // TEIDs in the GTP task after an AMF restart. Because `ue_id` is keyed by
        // the UE's STI, a UE that re-registered came back with the same id and
        // its uplink could ride the stale tunnel toward the old UPF TEID (#310).
        if !ue_ids.is_empty() {
            info!(
                "AMF[{}] association ends: releasing {} UE(s) locally",
                client_id,
                ue_ids.len()
            );
        }
        for ue_id in ue_ids {
            self.local_release_ue(ue_id).await;
        }
    }

    // ========================================================================
    // NG Setup Procedure
    // ========================================================================

    /// Sends NG Setup Request to an AMF
    async fn send_ng_setup_request(&mut self, amf_id: i32) {
        let config = &self.task_base.config;

        // Build PLMN identity bytes
        let plmn_bytes = config.plmn.to_ran_octets();

        let params = NgSetupRequestParams {
            gnb_id: GnbId {
                plmn_identity: plmn_bytes,
                gnb_id_value: (config.nci >> (36 - config.gnb_id_length)) as u32,
                gnb_id_length: config.gnb_id_length,
            },
            ran_node_name: Some("nextgsim-gnb".to_string()),
            supported_ta_list: vec![supported_ta(config)],
            default_paging_drx: PagingDrx::V128,
        };

        match build_ng_setup_request(&params) {
            Ok(pdu) => {
                match encode_ngap_pdu(&pdu) {
                    Ok(bytes) => {
                        // Mark AMF as waiting for response
                        if let Some(ctx) = self.amf_contexts.get_mut(&amf_id) {
                            ctx.on_ng_setup_sent();
                        }
                        // A request now in flight supersedes any scheduled retry,
                        // so a retry timer armed before (for example) an
                        // association re-up cannot send a second, duplicate
                        // request (#312). The response timer bounds the wait.
                        self.guard_timers
                            .cancel(GuardTimer::NgSetupRetry { amf_id });
                        self.guard_timers.start(
                            Instant::now(),
                            NG_SETUP_RESPONSE_TIMEOUT,
                            GuardTimer::NgSetupResponse { amf_id },
                        );

                        // Send via SCTP
                        self.send_ngap_non_ue(amf_id, 0, bytes).await;
                        info!("Sent NG Setup Request to AMF {}", amf_id);
                    }
                    Err(e) => {
                        error!("Failed to encode NG Setup Request: {}", e);
                    }
                }
            }
            Err(e) => {
                error!("Failed to build NG Setup Request: {}", e);
            }
        }
    }

    /// Handles NG Setup Response
    fn handle_ng_setup_response(&mut self, amf_id: i32, pdu_bytes: &[u8]) -> bool {
        let pdu = match decode_ngap_pdu(pdu_bytes) {
            Ok(p) => p,
            Err(e) => {
                error!("Failed to decode NGAP PDU: {}", e);
                return false;
            }
        };

        if !is_ng_setup_response(&pdu) {
            return false;
        }

        match parse_ng_setup_response(&pdu) {
            Ok(response) => {
                info!(
                    "Received NG Setup Response from AMF {}: name={}",
                    amf_id, response.amf_name
                );

                // A late answer (after the response timer already scheduled a
                // retry) completes the procedure all the same: nothing is
                // re-sent.
                self.guard_timers
                    .cancel(GuardTimer::NgSetupResponse { amf_id });
                self.guard_timers
                    .cancel(GuardTimer::NgSetupRetry { amf_id });
                // N2 tee of demo d447a-nkef-live (nextgsim#488): a no-op unless
                // that demo is on.
                #[cfg(feature = "nextgsim-nkef")]
                crate::nkef::live::offer_ng_setup(&self.task_base, amf_id, &response);
                if let Some(ctx) = self.amf_contexts.get_mut(&amf_id) {
                    ctx.on_ng_setup_response(response);
                }

                true
            }
            Err(e) => {
                error!("Failed to parse NG Setup Response: {}", e);
                false
            }
        }
    }

    /// The wait before the next NG Setup attempt toward `amf_id` when no Time to
    /// Wait applies: `NG_SETUP_BACKOFF_BASE` doubled per consecutive failed
    /// attempt, capped at `NG_SETUP_BACKOFF_MAX` (#312).
    fn ng_setup_backoff(&self, amf_id: i32) -> Duration {
        let failures = self
            .amf_contexts
            .get(&amf_id)
            .map_or(1, |c| c.ng_setup_failures.max(1));
        let doublings = (failures - 1).min(16);
        NG_SETUP_BACKOFF_BASE
            .saturating_mul(1u32 << doublings)
            .min(NG_SETUP_BACKOFF_MAX)
    }

    /// Handles NG Setup Failure
    fn handle_ng_setup_failure(&mut self, amf_id: i32, pdu_bytes: &[u8]) -> bool {
        let pdu = match decode_ngap_pdu(pdu_bytes) {
            Ok(p) => p,
            Err(e) => {
                error!("Failed to decode NGAP PDU: {}", e);
                return false;
            }
        };

        if !is_ng_setup_failure(&pdu) {
            return false;
        }

        match parse_ng_setup_failure(&pdu) {
            Ok(failure) => {
                warn!(
                    "Received NG Setup Failure from AMF {}: cause={:?}",
                    amf_id, failure.cause
                );

                // Only an NG Setup in flight can fail. A Failure for an AMF that
                // is already set up (duplicated, or from a request answered
                // since) would otherwise clear its served GUAMIs and PLMN support
                // and drop it to `Connected` under live UEs.
                let in_flight = self
                    .amf_contexts
                    .get(&amf_id)
                    .is_some_and(|c| c.state == AmfState::WaitingNgSetup);
                if !in_flight {
                    // A LATE Failure, for a request whose response timer already
                    // fired and whose retry is now pending: its cause is moot, but
                    // its Time to Wait still binds the next request. TS 38.413
                    // §8.7.1.3: the gNB "shall wait at least for the indicated time
                    // before reinitiating the NG Setup procedure towards the same
                    // AMF". The pending retry, as short as the first backoff, is
                    // pushed out to at least that wait (#328 review).
                    let retry = GuardTimer::NgSetupRetry { amf_id };
                    if let (Some(time_to_wait), Some(due)) =
                        (failure.time_to_wait, self.guard_timers.deadline(retry))
                    {
                        let now = Instant::now();
                        let wait = time_to_wait.as_duration();
                        if due < now + wait {
                            info!(
                                "Late NG Setup Failure from AMF {amf_id} asks for a {wait:?} \
                                 wait ({time_to_wait:?}); the pending NG Setup retry is \
                                 deferred to honour it"
                            );
                            self.guard_timers.start(now, wait, retry);
                        }
                        return true;
                    }
                    warn!("NG Setup Failure from AMF {amf_id} with no NG Setup in flight: ignored");
                    return true;
                }
                self.guard_timers
                    .cancel(GuardTimer::NgSetupResponse { amf_id });
                if let Some(ctx) = self.amf_contexts.get_mut(&amf_id) {
                    ctx.on_ng_setup_attempt_failed();
                }

                // TS 38.413 §8.7.1.3: with a Time to Wait IE the gNB "shall wait at
                // least for the indicated time before reinitiating the NG Setup
                // procedure towards the same AMF". Without the IE no wait is
                // mandated, but the procedure must still be re-initiated: the
                // association is up, so no SCTP reconnection will ever come along
                // to do it, and the gNB used to stay un-set-up until it restarted
                // (#312). It is retried after a bounded exponential backoff rather
                // than at once, because an AMF that just refused (for example one
                // still starting up) is unlikely to accept a request sent
                // immediately.
                let wait = match failure.time_to_wait {
                    Some(time_to_wait) => {
                        let wait = time_to_wait.as_duration();
                        info!(
                            "AMF {} requested a {:?} wait before retry ({:?}); NG Setup retry scheduled",
                            amf_id, wait, time_to_wait
                        );
                        wait
                    }
                    None => {
                        let wait = self.ng_setup_backoff(amf_id);
                        info!(
                            "NG Setup Failure from AMF {amf_id} carried no Time to Wait; \
                             retrying NG Setup in {wait:?}"
                        );
                        wait
                    }
                };
                self.guard_timers
                    .start(Instant::now(), wait, GuardTimer::NgSetupRetry { amf_id });
                true
            }
            Err(e) => {
                error!("Failed to parse NG Setup Failure: {}", e);
                false
            }
        }
    }

    // ========================================================================
    // NAS Message Routing
    // ========================================================================

    /// Handles Downlink NAS Transport from AMF
    async fn handle_downlink_nas_transport(
        &mut self,
        amf_id: i32,
        stream: u16,
        dl_nas: DownlinkNasTransportData,
    ) {
        info!(
            "Downlink NAS Transport: amf_ue_ngap_id={}, ran_ue_ngap_id={}, nas_pdu_len={}",
            dl_nas.amf_ue_ngap_id,
            dl_nas.ran_ue_ngap_id,
            dl_nas.nas_pdu.len()
        );

        // Find UE context by RAN-UE-NGAP-ID
        let ue_ctx = self
            .ue_contexts
            .values_mut()
            .find(|ctx| ctx.ran_ue_ngap_id == dl_nas.ran_ue_ngap_id as i64);

        let ue_id = match ue_ctx {
            Some(ctx) => {
                // Update AMF-UE-NGAP-ID if not set
                if ctx.amf_ue_ngap_id.is_none() {
                    ctx.amf_ue_ngap_id = Some(dl_nas.amf_ue_ngap_id as i64);
                    info!(
                        "Updated UE context: ue_id={}, amf_ue_ngap_id={}",
                        ctx.ue_id, dl_nas.amf_ue_ngap_id
                    );
                }
                ctx.ue_id
            }
            None => {
                // `check_ap_ids` has answered it
                warn!(
                    "No UE context found for RAN-UE-NGAP-ID {}",
                    dl_nas.ran_ue_ngap_id
                );
                return;
            }
        };

        self.use_ue_ambr(ue_id, dl_nas.ue_aggregate_max_bit_rate.clone())
            .await;
        // §8.6.2.2: a list replaces the stored one, no list leaves it.
        if let Some(list) = &dl_nas.mobility_restrictions {
            self.use_mobility_restrictions(ue_id, Some(list.clone()));
        }

        // Republish the (possibly now complete) NGAP ID pair to the CLI registry
        // (issue #199). This is the FIRST message that can carry an AMF UE NGAP ID
        // during a registration -- the AMF answers the Initial UE Message with a
        // Downlink NAS Transport carrying the Authentication Request -- so without
        // this, `ue-info` would show no `amf_ue_ngap_id` until Initial Context Setup.
        self.sync_ue_context_to_app(ue_id).await;

        // TS 38.413 §8.6.2.2 (RACS): store the UE Radio Capability, or resolve the
        // UE Radio Capability ID, the AMF sent along with the NAS. Never an enquiry
        // here: a DL NAS Transport can precede AS security (TS 38.331 §5.6.1.1).
        if dl_nas.ue_radio_capability.is_some() || dl_nas.ue_radio_capability_id.is_some() {
            let refresh = dl_nas.ue_radio_capability_id.is_some()
                && self
                    .ue_contexts
                    .get(&ue_id)
                    .and_then(|c| c.ue_radio_capability_id.as_ref())
                    != dl_nas.ue_radio_capability_id.as_ref();
            self.resolve_ue_radio_capability(
                amf_id,
                ue_id,
                dl_nas.ue_radio_capability.clone(),
                dl_nas.ue_radio_capability_id.clone(),
                false,
                refresh,
            )
            .await;
        }
        // "Interaction with the UE Radio Capability Info Indication procedure"
        // (§8.6.2.2): retrieve the capability from the UE and report it. Only once AS
        // security is active; until then the request waits for Initial Context Setup.
        if dl_nas.ue_capability_info_requested {
            let secured = self
                .ue_contexts
                .get(&ue_id)
                .is_some_and(|c| c.as_security.is_some());
            if secured {
                info!("UE[{ue_id}]: UE Capability Info Request; enquiring the UE (TS 38.413 §8.6.2.2)");
                self.to_rrc.send(RrcMessage::UeCapabilityEnquiry { ue_id });
            } else {
                self.capability_info_requested.insert(ue_id);
            }
        }

        // Log the NAS PDU content for debugging
        debug!(
            "NAS PDU (first 16 bytes): {:02x?}",
            &dl_nas.nas_pdu[..dl_nas.nas_pdu.len().min(16)]
        );

        // Forward NAS PDU to RRC for delivery to UE
        let msg = RrcMessage::NasDelivery {
            ue_id,
            pdu: OctetString::from_slice(&dl_nas.nas_pdu),
        };

        if !self.to_rrc.send(msg) {
            // TS 38.413 §8.6.4: RRC could not accept the NAS-PDU for delivery to
            // the UE — report non-delivery to the AMF.
            self.send_nas_non_delivery_indication(
                amf_id,
                stream,
                dl_nas.amf_ue_ngap_id,
                dl_nas.ran_ue_ngap_id,
                &dl_nas.nas_pdu,
                NgSetupFailureCause::RadioNetwork(RadioNetworkCause::RadioConnectionWithUeLost),
            )
            .await;
        } else {
            info!(
                "Forwarded NAS PDU to RRC: ue_id={}, nas_len={}",
                ue_id,
                dl_nas.nas_pdu.len()
            );
        }
    }

    /// Encode + send a NAS NON DELIVERY INDICATION (TS 38.413 §8.6.4) carrying
    /// the original NAS-PDU and a cause, UE-associated on `stream`.
    async fn send_nas_non_delivery_indication(
        &self,
        amf_id: i32,
        stream: u16,
        amf_ue_ngap_id: u64,
        ran_ue_ngap_id: u32,
        nas_pdu: &[u8],
        cause: NgSetupFailureCause,
    ) {
        let params = NasNonDeliveryIndicationParams {
            amf_ue_ngap_id,
            ran_ue_ngap_id,
            nas_pdu: nas_pdu.to_vec(),
            cause,
        };
        match encode_nas_non_delivery_indication(&params) {
            Ok(bytes) => {
                let _ = self.send_ngap_ue_associated(amf_id, stream, bytes).await;
            }
            Err(e) => error!("Failed to encode NAS Non Delivery Indication: {}", e),
        }
    }

    /// `NgapMessage::NasNotDelivered`: returns the NAS PDU to the AMF.
    async fn handle_nas_not_delivered(
        &self,
        ue_id: i32,
        nas_pdu: &OctetString,
        cause: UeReleaseRequestCause,
    ) {
        let Some((ctx, amf_ue_ngap_id)) = self
            .ue_contexts
            .get(&ue_id)
            .and_then(|ctx| Some((ctx, ctx.amf_ue_ngap_id?)))
        else {
            debug!("UE[{ue_id}] has no N2 connection for a NAS non-delivery report");
            return;
        };
        self.send_nas_non_delivery_indication(
            ctx.amf_ctx_id,
            ctx.stream_id,
            amf_ue_ngap_id as u64,
            ctx.ran_ue_ngap_id as u32,
            nas_pdu.data(),
            release_request_cause(cause),
        )
        .await;
    }

    /// The AS algorithms for a UE with `caps`, `None` when it is to be rejected.
    fn select_as_algorithms(&self, caps: &UeSecurityCapabilitiesValue) -> Option<AsAlgorithms> {
        AsAlgorithms::select(caps, self.task_base.config.nia0_enabled)
    }

    /// Establish AS security at Initial Context Setup (TS 33.501 §6.7 / §6.9,
    /// TS 38.331 §5.3.4): select algorithms from the UE Security Capabilities,
    /// derive the AS keys (K_RRCenc/int, K_UPenc/int) from KgNB (SecurityKey IE)
    /// per TS 33.501 Annex A.8, store the security context, and send the RRC
    /// SecurityModeCommand to the UE on SRB1.
    async fn activate_as_security(
        &mut self,
        ue_id: i32,
        kgnb: [u8; 32],
        caps: &nextgsim_ngap::procedures::initial_context_setup::UeSecurityCapabilitiesValue,
    ) {
        let Some(AsAlgorithms {
            ciphering: (ciph_id, ciph_alg),
            integrity: (int_id, int_alg),
        }) = self.select_as_algorithms(caps)
        else {
            error!("UE[{ue_id}]: no AS algorithms for its capabilities, so no AS security");
            return;
        };

        // Derive the four AS keys from KgNB (TS 33.501 Annex A.8). Shared with the
        // handover re-keying path (issue #39), so a re-keyed UE's four keys come from the
        // same four calls the initial activation made.
        let sec_ctx = AsSecurityContext::from_kgnb(kgnb, ciph_id, int_id);
        let (srb_k_int, srb_k_enc) = (sec_ctx.k_rrc_int, sec_ctx.k_rrc_enc);
        // Wave-6 C4-final: allocate the SecurityModeCommand tid from THIS UE's
        // per-context allocator (TS 38.331 §5.3.4 / §6.3.2). Pinned to 0 on the
        // wire while C5_TYPED_DCCH_DISPATCH is off (the UE DL-DCCH dispatcher is
        // still the legacy nibble matcher, on which a non-zero tid shuffles the
        // routed leading-byte nibble); becomes the per-UE 0..3 cycle once C5
        // types both DL dispatchers.
        let rrc_transaction_id =
            if let Some(ctx) = self.ue_contexts.values_mut().find(|c| c.ue_id == ue_id) {
                ctx.set_as_security(sec_ctx);
                ctx.transactions.allocate(RrcProcedure::SecurityMode)
            } else {
                0
            };
        info!(
            "AS security established for UE {}: ciphering=NEA{}, integrity=NIA{}",
            ue_id, ciph_id, int_id
        );

        // The keys go to the RRC task BEFORE the SecurityModeCommand. `to_rrc` is
        // one FIFO queue, and the RRC task integrity-protects the command with
        // the K_RRCint it holds when the command arrives: sent second, the keys
        // arrived after the command, so with `as_security_enabled` on the command
        // still went out bare ("no AS security keys yet") and every UE answered
        // SecurityModeFailure (#284).
        //
        // The RRC task verifies an RRCReestablishmentRequest's shortMAC-I with
        // K_RRCint (TS 38.331 §5.3.7.2) and answers with the AS context's
        // nextHopChainingCount, neither of which it can reach on its own: the AS
        // context lives here. Hand it the subset it needs (issue #37).
        //
        // NCC 0 is the spec's own initial value, not a placeholder: TS 33.501
        // §6.8.2.1.1 gives the KgNB established at Initial Context Setup an NCC of 0. A
        // fresh {NH, NCC} pair arrives in a Handover Request or a Path Switch Request
        // Acknowledge.
        let reestablishment_security = RrcMessage::AsSecurityForReestablishment {
            ue_id,
            k_rrc_int: srb_k_int,
            // K_RRCenc too (issue #31): the RRC plane sends and receives SRB1
            // PDUs, so it is the plane that has to cipher them.
            k_rrc_enc: srb_k_enc,
            integrity_alg_id: int_id,
            ciphering_alg_id: ciph_id,
            c_rnti: SIMULATED_C_RNTI,
            phys_cell_id: phys_cell_id_from_nci(self.task_base.config.nci),
            next_hop_chaining_count: 0,
            kgnb,
        };
        self.to_rrc.send(reestablishment_security);

        // Encode + send the RRC SecurityModeCommand (SRB1, DL-DCCH).
        let params = SecurityModeCommandParams {
            rrc_transaction_id,
            security_algorithms: SecurityAlgorithms {
                ciphering_algorithm: ciph_alg,
                integrity_algorithm: Some(int_alg),
            },
        };
        match encode_security_mode_command(&params) {
            Ok(pdu) => {
                let msg = RrcMessage::SecurityModeCommand {
                    ue_id,
                    pdu: OctetString::from_slice(&pdu),
                };
                self.to_rrc.send(msg);
            }
            Err(e) => error!("Failed to encode RRC SecurityModeCommand: {}", e),
        }
    }

    /// Handles Initial Context Setup Request from AMF
    ///
    /// Establishes UE security context (KgNB), stores security capabilities,
    /// forwards piggybacked NAS PDU to UE, and sends response back to AMF.
    async fn handle_initial_context_setup_request(
        &mut self,
        amf_id: i32,
        stream: u16,
        ics_req: nextgsim_ngap::procedures::initial_context_setup::InitialContextSetupRequestData,
    ) {
        info!(
            "Initial Context Setup Request: amf_ue_ngap_id={}, ran_ue_ngap_id={}, security_key_len={}",
            ics_req.amf_ue_ngap_id,
            ics_req.ran_ue_ngap_id,
            ics_req.security_key.len()
        );

        let is_possible = self
            .select_as_algorithms(&ics_req.ue_security_capabilities)
            .is_some();
        // Find UE context by RAN-UE-NGAP-ID
        let ue_ctx = self
            .ue_contexts
            .values_mut()
            .find(|ctx| ctx.ran_ue_ngap_id == ics_req.ran_ue_ngap_id as i64);

        let ue_id = match ue_ctx {
            Some(ctx) if !is_possible => {
                warn!(
                    "UE[{}]: no AS algorithms for its capabilities (is nia0_enabled off?); \
                     INITIAL CONTEXT SETUP FAILURE (TS 33.501 §6.7.3.6)",
                    ctx.ue_id
                );
                let failure = InitialContextSetupFailureParams {
                    amf_ue_ngap_id: ics_req.amf_ue_ngap_id,
                    ran_ue_ngap_id: ics_req.ran_ue_ngap_id,
                    cause: NgSetupFailureCause::RadioNetwork(as_algorithms::NOT_SUPPORTED),
                };
                match encode_initial_context_setup_failure(&failure) {
                    Ok(pdu) => {
                        self.send_ngap_ue_associated(amf_id, stream, pdu).await;
                    }
                    Err(e) => error!("Failed to encode Initial Context Setup Failure: {e}"),
                }
                return;
            }
            Some(ctx) => {
                // Update AMF-UE-NGAP-ID
                if ctx.amf_ue_ngap_id.is_none() {
                    ctx.amf_ue_ngap_id = Some(ics_req.amf_ue_ngap_id as i64);
                }
                // Store the AMF-provided UE Security Capabilities as the baseline; UE
                // Context Modification may later replace them.
                ctx.ue_security_capabilities = Some(ics_req.ue_security_capabilities.clone());
                ctx.guami = Some(AmfIdentity::from(&ics_req.guami));
                // Transition UE state
                ctx.on_initial_context_setup();
                #[cfg(feature = "nextgsim-nkef")]
                crate::nkef::live::offer_ue_n2(
                    &self.task_base,
                    ctx.ue_id,
                    ctx.amf_ctx_id,
                    ics_req.amf_ue_ngap_id as i64,
                );
                info!(
                    "UE context updated: ue_id={}, state={}, amf_ue_ngap_id={}",
                    ctx.ue_id, ctx.state, ics_req.amf_ue_ngap_id
                );
                ctx.ue_id
            }
            None => {
                warn!(
                    "No UE context found for RAN-UE-NGAP-ID {}",
                    ics_req.ran_ue_ngap_id
                );
                return;
            }
        };

        self.use_ue_ambr(ue_id, ics_req.ue_aggregate_max_bit_rate.clone())
            .await;
        // §8.3.1.2: without a list no restriction applies.
        self.use_mobility_restrictions(ue_id, ics_req.mobility_restrictions.clone());

        // Publish the complete NGAP ID pair to the CLI registry (issue #199). This
        // is the point nextgcore #403 depends on: a UE that has reached Initial
        // Context Setup is one `ue-suspend` can legitimately drive to RRC_INACTIVE.
        self.sync_ue_context_to_app(ue_id).await;

        // TS 33.501 §6.7 / TS 38.331 §5.3.4: establish AS security — derive the
        // AS keys from KgNB, select algorithms from the UE Security
        // Capabilities, and send the RRC SecurityModeCommand — before
        // completing the context.
        self.activate_as_security(
            ue_id,
            ics_req.security_key,
            &ics_req.ue_security_capabilities,
        )
        .await;

        // Forward piggybacked NAS PDU (e.g., SecurityModeCommand) to UE via RRC
        if let Some(nas_pdu) = &ics_req.nas_pdu {
            debug!(
                "Forwarding piggybacked NAS PDU ({} bytes) to UE {}",
                nas_pdu.len(),
                ue_id
            );
            let msg = RrcMessage::NasDelivery {
                ue_id,
                pdu: OctetString::from_slice(nas_pdu),
            };
            self.to_rrc.send(msg);
        }

        // TS 38.413 §8.3.1.2 / TS 23.501 §5.4.4.1a: take the UE radio capability
        // from the request, or resolve its UE Radio Capability ID (RACS), or -- when
        // the request carried neither -- retrieve it from the UE now that AS security
        // is active (TS 38.331 §5.6.1.1).
        let resolve_enquires = ics_req.ue_radio_capability.is_none()
            && ics_req.ue_radio_capability_id.is_none()
            && self
                .ue_contexts
                .get(&ue_id)
                .is_some_and(|c| c.ue_radio_capability.is_none());
        self.resolve_ue_radio_capability(
            amf_id,
            ue_id,
            ics_req.ue_radio_capability.clone(),
            ics_req.ue_radio_capability_id.clone(),
            true,
            false,
        )
        .await;
        // A UE Capability Info Request that arrived in a DL NAS Transport before AS
        // security (TS 38.413 §8.6.2.2) is honoured now that security is active,
        // unless the resolution above already enquires the UE.
        if self.capability_info_requested.remove(&ue_id) && !resolve_enquires {
            info!("UE[{ue_id}]: deferred UE Capability Info Request; enquiring the UE");
            self.to_rrc.send(RrcMessage::UeCapabilityEnquiry { ue_id });
        }

        // Transition to Active state (security context established)
        if let Some(ctx) = self.ue_contexts.values_mut().find(|ctx| ctx.ue_id == ue_id) {
            ctx.on_context_setup_complete();
            info!("UE {} context setup complete, state={}", ue_id, ctx.state);
        }

        // amfg-01: set up any PDU sessions carried inside the ICS Request
        // (PDUSessionResourceSetupListCxtReq). Real AMFs (e.g. Open5GS) deliver
        // the first PDU session this way during registration+PDU, so the N3
        // tunnel must be established here, not only on the dedicated PDU Session
        // Resource Setup procedure.
        let gnb_ip = self.task_base.config.n3_address();
        let mut cxt_res_items = Vec::new();
        let mut cxt_failed_items = Vec::new();
        for item in &ics_req.pdu_session_setup_list {
            match self.setup_one_pdu_session(ue_id, item, gnb_ip).await {
                Ok(resp) => cxt_res_items.push(resp),
                Err(failed) => cxt_failed_items.push(failed),
            }
        }

        // The NG UE context is established (above: state, AS security, the
        // NAS-PDU passed to the UE), so this is a successful operation even when
        // none of the carried PDU sessions could be set up: TS 38.413 §8.3.1.2,
        // an INITIAL CONTEXT SETUP RESPONSE that reports each failed session, with
        // its cause, in the PDU Session Resource Failed to Setup List (#670).
        // INITIAL CONTEXT SETUP FAILURE is for an NG-RAN node "not able to
        // establish an NG UE context" (§8.3.1.3); on it the AMF "may consider that
        // the NAS PDU ... was not delivered", which here it was. This used to
        // answer FAILURE whenever every session failed, citing §8.3.1.4 (the
        // abnormal conditions).
        if !cxt_failed_items.is_empty() && cxt_res_items.is_empty() {
            warn!(
                "ICS carried {} PDU session(s) and none could be set up; reported as \
                 failed in the Initial Context Setup Response",
                cxt_failed_items.len()
            );
        }

        // Send Initial Context Setup Response (with the CxtRes / FailedToSetup
        // lists when the ICS Request carried PDU sessions).
        let response_params = InitialContextSetupResponseParams {
            amf_ue_ngap_id: ics_req.amf_ue_ngap_id,
            ran_ue_ngap_id: ics_req.ran_ue_ngap_id,
            setup_list: if cxt_res_items.is_empty() {
                None
            } else {
                Some(cxt_res_items)
            },
            failed_list: if cxt_failed_items.is_empty() {
                None
            } else {
                Some(cxt_failed_items)
            },
        };
        match encode_initial_context_setup_response(&response_params) {
            Ok(response_bytes) => {
                self.send_ngap_ue_associated(amf_id, stream, response_bytes)
                    .await;
                info!(
                    "Initial Context Setup Response sent for RAN-UE-NGAP-ID {}",
                    ics_req.ran_ue_ngap_id
                );
            }
            Err(e) => {
                error!("Failed to encode Initial Context Setup Response: {}", e);
            }
        }
        if let Some(request) = &ics_req.location_reporting {
            self.request_location(ue_id, request).await;
        }
    }

    /// Handle an inbound UE CONTEXT MODIFICATION REQUEST (TS 38.413 §8.3.4).
    ///
    /// Applies any updated UE Security Capabilities and replaced UE-AMBR to the
    /// stored UE context, and — when a new Security Key IE is present — re-derives
    /// the AS keys.
    /// Replies with a UE CONTEXT MODIFICATION RESPONSE on success, or a UE CONTEXT
    /// MODIFICATION FAILURE — never an Error Indication — on error. Context state
    /// is mutated only after every failure precondition has passed, so a failed
    /// procedure leaves the UE context unchanged (TS 38.413 §8.3.4).
    ///
    /// A new Security Key for a UE with AS security goes to RRC, which changes the key
    /// with the UE in an intra-cell handover (TS 33.501 §6.9.4.4, #994). Without
    /// `as_security_enabled` nothing on the air is protected, and the key is taken as
    /// at the Initial Context Setup.
    async fn handle_ue_context_modification_request(
        &mut self,
        amf_id: i32,
        stream: u16,
        ucm_req: UeContextModificationRequestData,
    ) {
        info!(
            "UE Context Modification Request: amf_ue_ngap_id={}, ran_ue_ngap_id={}, rekey={}",
            ucm_req.amf_ue_ngap_id,
            ucm_req.ran_ue_ngap_id,
            ucm_req.security_key.is_some()
        );

        // Phase 1 (read-only): locate the UE by RAN-UE-NGAP-ID and resolve the
        // capabilities a possible AS re-key would use — the request's caps when
        // present, otherwise the capabilities stored at Initial Context Setup. No
        // context state is mutated here so that a failed procedure leaves the UE
        // context unchanged.
        let (ue_id, stored_caps) = match self
            .ue_contexts
            .values()
            .find(|ctx| ctx.ran_ue_ngap_id == ucm_req.ran_ue_ngap_id as i64)
        {
            Some(ctx) => (ctx.ue_id, ctx.ue_security_capabilities.clone()),
            None => {
                // `check_ap_ids` has answered it
                warn!(
                    "UE Context Modification for unknown RAN-UE-NGAP-ID {}",
                    ucm_req.ran_ue_ngap_id
                );
                return;
            }
        };

        let rekey_caps = ucm_req.ue_security_capabilities.clone().or(stored_caps);

        // Precondition: a Security Key re-key needs the UE Security Capabilities
        // to select the AS algorithms. Fail BEFORE mutating any context state so
        // the procedure is atomic.
        if ucm_req.security_key.is_some() && rekey_caps.is_none() {
            warn!(
                "UE Context Modification for UE {ue_id} carried a Security Key but no UE Security Capabilities are available; replying with UE CONTEXT MODIFICATION FAILURE"
            );
            self.answer_ue_context_modification(
                ue_id,
                (amf_id, stream),
                &ucm_req,
                Err(UeContextModificationFailureCause::Protocol(
                    ProtocolCause::SemanticError,
                )),
            )
            .await;
            return;
        }

        // TS 33.501 §6.7.3.6. A key change keeps the algorithms, so it cannot take a UE from
        // the null algorithms to others, or back.
        let in_use = self
            .ue_contexts
            .get(&ue_id)
            .and_then(|c| c.as_security.as_ref())
            .filter(|_| self.task_base.config.as_security_enabled)
            .map(|s| s.integrity_alg_id == 0);
        let is_possible = match (&rekey_caps, ucm_req.security_key.is_some()) {
            (Some(caps), true) => self.select_as_algorithms(caps).is_some_and(|selected| {
                in_use.is_none_or(|is_null| is_null == (selected.integrity.0 == 0))
            }),
            _ => ucm_req
                .ue_security_capabilities
                .as_ref()
                .is_none_or(|caps| self.select_as_algorithms(caps).is_some()),
        };
        if !is_possible {
            warn!(
                "UE[{ue_id}]: no AS algorithms for the capabilities in a UE Context Modification; \
                 UE CONTEXT MODIFICATION FAILURE"
            );
            self.answer_ue_context_modification(
                ue_id,
                (amf_id, stream),
                &ucm_req,
                Err(UeContextModificationFailureCause::RadioNetwork(
                    as_algorithms::NOT_SUPPORTED,
                )),
            )
            .await;
            return;
        }

        let keyed = self.task_base.config.as_security_enabled
            && self
                .ue_contexts
                .get(&ue_id)
                .is_some_and(|c| c.as_security.is_some());
        // The keys of a handover come from the KgNB of before, at the target too
        // (TS 33.501 §6.9.2.3.3). The AMF gives the next gNB a key of its own.
        if keyed && ucm_req.security_key.is_some() && self.n2_handover_runs(ue_id) {
            warn!("UE[{ue_id}]: a new K_gNB during its N2 handover is refused");
            self.answer_ue_context_modification(
                ue_id,
                (amf_id, stream),
                &ucm_req,
                Err(UeContextModificationFailureCause::RadioNetwork(
                    RadioNetworkCause::InteractionWithOtherProcedure,
                )),
            )
            .await;
            return;
        }

        // Phase 2 (commit): every failure precondition has passed — apply the
        // non-security updates (replaced UE-AMBR and updated UE Security
        // Capabilities, TS 38.413 §8.3.4.2) to the stored UE context.
        if let Some(ctx) = self.ue_contexts.values_mut().find(|ctx| ctx.ue_id == ue_id) {
            if ctx.amf_ue_ngap_id.is_none() {
                ctx.amf_ue_ngap_id = Some(ucm_req.amf_ue_ngap_id as i64);
            }
            if let Some(caps) = ucm_req.ue_security_capabilities.clone() {
                ctx.ue_security_capabilities = Some(caps);
            }
            // §8.3.4.2: for the signalling from now on, the answer included (#886)
            if let Some(id) = ucm_req.new_amf_ue_ngap_id {
                info!("UE[{ue_id}]: the AMF changed its AMF UE NGAP ID to {id}");
                ctx.amf_ue_ngap_id = Some(id as i64);
            }
            if let Some(guami) = &ucm_req.new_guami {
                ctx.guami = Some(AmfIdentity::from(guami));
            }
        }

        if let Some(id) = ucm_req.new_amf_ue_ngap_id {
            self.send_gtp_ue_context_update(ue_id, Some(id as i64))
                .await;
        }

        self.use_ue_ambr(ue_id, ucm_req.ue_aggregate_max_bit_rate.clone())
            .await;

        // Republish to the CLI registry (issue #199): a modification can be the
        // first message that carries this UE's AMF UE NGAP ID.
        self.sync_ue_context_to_app(ue_id).await;

        // TS 38.413 §8.3.4.2 (RACS): a UE Radio Capability ID is used as TS 23.501
        // §5.4.4.1a specifies. A different ID than the held capability was learned
        // under means the UE's capability set changed: resolve it afresh (cache, else
        // mapping), keeping the held capability in use until the new one is known.
        if let Some(id) = ucm_req.ue_radio_capability_id.clone() {
            let refresh = self
                .ue_contexts
                .get(&ue_id)
                .and_then(|c| c.ue_radio_capability_id.as_ref())
                != Some(&id);
            self.resolve_ue_radio_capability(amf_id, ue_id, None, Some(id), false, refresh)
                .await;
        }

        // AS re-keying (TS 33.501 §6.9.2): re-derive the AS key set from the new
        // KgNB. `rekey_caps` is guaranteed present here by the precondition above.
        let mut change = None;
        if let (true, Some(kgnb)) = (keyed, ucm_req.security_key) {
            self.last_key_change = self.last_key_change.wrapping_add(1);
            change = Some(self.last_key_change);
            self.to_rrc.send(RrcMessage::ChangeKgnb {
                ue_id,
                change: self.last_key_change,
                kgnb,
            });
        } else if let (Some(new_kgnb), Some(caps)) = (ucm_req.security_key, rekey_caps.as_ref()) {
            self.activate_as_security(ue_id, new_kgnb, caps).await;
            info!("AS re-keying completed for UE {ue_id} via UE Context Modification");
        }
        self.answer_ue_context_modification(ue_id, (amf_id, stream), &ucm_req, Ok(change))
            .await;
    }

    /// Whether an N2 handover of `ue_id` from this gNB is prepared or executed.
    fn n2_handover_runs(&self, ue_id: i32) -> bool {
        [
            GuardTimer::HandoverPreparation { ue_id },
            GuardTimer::HandoverOverall { ue_id },
        ]
        .into_iter()
        .any(|timer| self.guard_timers.is_pending(timer))
    }

    /// Answers a UE CONTEXT MODIFICATION REQUEST after the ones before it: with a
    /// RESPONSE, when the change of key in `outcome` has ended if there is one, or with
    /// a FAILURE.
    async fn answer_ue_context_modification(
        &mut self,
        ue_id: i32,
        (amf_id, stream): (i32, u16),
        request: &UeContextModificationRequestData,
        outcome: Result<Option<u32>, UeContextModificationFailureCause>,
    ) {
        let refused = outcome.is_err();
        // A request that is refused at once has changed nothing (§8.3.4.3 allows both)
        let amf_ue_ngap_id = match request.new_amf_ue_ngap_id {
            Some(new) if !refused => new,
            _ => request.amf_ue_ngap_id,
        };
        let ids = (amf_ue_ngap_id, request.ran_ue_ngap_id);
        let (waits_for, cause) = match outcome {
            Ok(change) => (
                change,
                UeContextModificationFailureCause::RadioNetwork(
                    RadioNetworkCause::FailureInRadioInterfaceProcedure,
                ),
            ),
            Err(cause) => (None, cause),
        };
        let response = encode_ue_context_modification_response(ids.0, ids.1);
        let failure = encode_ue_context_modification_failure(ids.0, ids.1, &cause);
        let (response, failure) = match (response, failure) {
            (Ok(response), Ok(failure)) => (response, failure),
            (Err(e), _) | (_, Err(e)) => {
                error!("Failed to encode the answer to a UE Context Modification: {e}");
                return;
            }
        };
        // Now, as it can be sent when another message is handled
        let [response, failure] = self.with_pending_diagnostics_in([response, failure]);
        if let Some(ctx) = self.ue_contexts.get_mut(&ue_id) {
            ctx.open_modifications.push_back(OpenModification {
                amf_id,
                stream,
                waits_for,
                refused,
                response,
                failure,
            });
        }
        self.send_due_modification_answers(ue_id).await;
    }

    /// Sends the answers to UE CONTEXT MODIFICATION REQUESTs that wait for nothing.
    async fn send_due_modification_answers(&mut self, ue_id: i32) {
        while let Some(due) = self.ue_contexts.get_mut(&ue_id).and_then(|ctx| {
            let open = &mut ctx.open_modifications;
            if open.front()?.waits_for.is_some() {
                return None;
            }
            open.pop_front()
        }) {
            let (what, pdu) = if due.refused {
                ("Failure", due.failure)
            } else {
                ("Response", due.response)
            };
            if self
                .send_ngap_ue_associated(due.amf_id, due.stream, pdu)
                .await
            {
                info!("UE Context Modification {what} sent for UE[{ue_id}]");
            }
        }
    }

    /// The change of key of a UE has ended: the UE and this gNB are on `kgnb`, or on the
    /// key of before.
    pub(crate) async fn handle_key_change_ended(
        &mut self,
        ue_id: i32,
        change: Option<u32>,
        kgnb: Option<[u8; 32]>,
    ) {
        if let Some(kgnb) = kgnb {
            self.rekey_as_context(ue_id, kgnb, true).await;
        }
        // By way of NGAP, so that RLS has the new keys of the DRBs before
        let msg = crate::tasks::RlsMessage::UeKeyChange { ue_id, runs: false };
        if let Err(e) = self.task_base.rls_tx.send(msg).await {
            error!("RLS not told that the key change of UE[{ue_id}] has ended: {e}");
        }
        if let (Some(change), Some(ctx)) = (change, self.ue_contexts.get_mut(&ue_id)) {
            for open in &mut ctx.open_modifications {
                if open.waits_for == Some(change) {
                    open.waits_for = None;
                    open.refused = kgnb.is_none();
                }
            }
        }
        self.send_due_modification_answers(ue_id).await;
    }

    /// amfg-01: set up a single PDU session and return its per-session result.
    ///
    /// Decodes the APER PDUSessionResourceSetupRequestTransfer (TS 38.413
    /// §9.3.4.1), allocates the gNB DL F-TEID, stores the session in the UE
    /// context, creates the GTP-U N3 tunnel, forwards any piggybacked NAS, and
    /// builds the PDUSessionResourceSetupResponseTransfer (§9.3.4.2).
    ///
    /// Shared by the dedicated PDU Session Resource Setup procedure and the PDU
    /// sessions carried inside an INITIAL CONTEXT SETUP REQUEST
    /// (`PDUSessionResourceSetupListCxtReq`, TS 38.413 §8.3.1.2). Returns the
    /// success item, or a FailedToSetup item (with an APER unsuccessful-transfer)
    /// on any error.
    /// TS 38.331 §5.3.5.6 / TS 38.300 §16.1.4: establish the user-plane DRB for
    /// a PDU session by sending an RRCReconfiguration carrying a
    /// RadioBearerConfig (one DRB-ToAddMod with an SDAP-Config keyed to the PDU
    /// session id and the accepted QFIs in mappedQoS-FlowsToAdd) plus the
    /// matching CellGroupConfig (one RLC bearer). Requires AS security to be
    /// active (established at Initial Context Setup, C5).
    ///
    /// # With `sdap-dataplane`: TWO DRBs, and the QFI decides which (issue #44)
    ///
    /// TS 37.324 §5.1 has an SDAP entity map each QoS flow onto a DRB. With the
    /// feature on, the session gets a default DRB and a GBR DRB, each carrying the
    /// subset of QFIs the policy in `nextgsim_gtp::qfi_drb` assigns it, and the UE
    /// is **told** the mapping through each DRB's `mappedQoS-FlowsToAdd`.
    ///
    /// The default DRB keeps the identity the PSI produced, so a session with one
    /// flow is numbered identically with the feature on or off.
    ///
    /// # The session's NAS-PDU rides it (#690)
    ///
    /// `nas_pdu`, the PDU Session NAS-PDU of the setup (for example the PDU
    /// SESSION ESTABLISHMENT ACCEPT), goes in this message's
    /// `dedicatedNAS-MessageList`: TS 23.502 §4.3.2.2.1 step 13 has the (R)AN
    /// "only provide the NAS message to the UE if the AN specific signalling
    /// exchange with the UE includes the (R)AN resource additions associated to
    /// the received N2 command", and the UE forwards the list to its NAS after it
    /// has applied the radioBearerConfig (TS 38.331 §5.3.5.3).
    ///
    /// Returns whether the message, and with it `nas_pdu`, was handed to the RRC
    /// task. `false` when it could not be built or the hand-off failed: the
    /// session's resources were then not set up over Uu, and the caller fails the
    /// session without passing its NAS-PDU (TS 38.413 §8.2.1.2: the NG-RAN node
    /// "shall not send to the UE the PDU Session NAS PDUs associated to the failed
    /// PDU sessions").
    /// The DRBs of a PDU session that has the identities `drbs`, and which QFIs ride
    /// each (issue #44). One place for the session setup, its modification and the
    /// handover-in (#626).
    ///
    /// Without `sdap-dataplane`: a single bearer with all QFIs on it, and **no SDAP
    /// header** (#696): this build puts no header on the wire in either direction, so
    /// the message says `sdap-HeaderDL/UL absent` (TS 38.331 §6.3.2 SDAP-Config, TS
    /// 37.324 §6.2.2.1). A DRB without the UL header cannot be the default DRB
    /// (sdap-HeaderUL is "present if the field defaultDRB is set to true"), so every
    /// admitted QFI is mapped to it in `mappedQoS-FlowsToAdd`, which is the mapping
    /// rule the UE sends them by (TS 37.324 §5.2.1).
    ///
    /// With the feature: two bearers, split by the 5QI's resource type, and the
    /// GBR one is **omitted when no admitted flow maps to it** — a DRB with no QoS
    /// flow is an RLC and PDCP entity nothing would ever feed, and signalling it
    /// would have the UE build the same pair of idle entities. A session without an
    /// identity for the GBR bearer has every flow on the default one.
    fn session_drb_layout(
        drbs: SessionDrbs,
        accepted_flows: &[QosFlow],
        integrity_protection: DrbIntegrityProtection,
    ) -> Vec<DrbSpec> {
        #[cfg(not(feature = "sdap-dataplane"))]
        {
            vec![DrbSpec {
                drb_id: drbs.default_drb,
                lcid: lcid_for(drbs.default_drb),
                qfis: accepted_flows.iter().map(|f| f.qfi).collect(),
                default_drb: false,
                sdap_header: false,
                integrity_protection,
            }]
        }
        #[cfg(feature = "sdap-dataplane")]
        {
            let map = qfi_drb_map(accepted_flows);
            let mut default_qfis = map.qfis_for(DrbChoice::Default);
            let mut gbr_qfis = map.qfis_for(DrbChoice::Gbr);
            if drbs.gbr_drb.is_none() {
                default_qfis.append(&mut gbr_qfis);
                default_qfis.sort_unstable();
            }
            let spec = |drb_id, qfis, default_drb| DrbSpec {
                drb_id,
                lcid: lcid_for(drb_id),
                qfis,
                default_drb,
                // The SDAP entity of this build puts the header on both ways.
                sdap_header: true,
                integrity_protection,
            };
            let mut specs = vec![spec(drbs.default_drb, default_qfis, true)];
            if let Some(gbr_drb) = drbs.gbr_drb.filter(|_| !gbr_qfis.is_empty()) {
                specs.push(spec(gbr_drb, gbr_qfis, false));
            }
            specs
        }
    }

    async fn establish_drb(
        &mut self,
        ue_id: i32,
        psi: u8,
        drbs: SessionDrbs,
        accepted_flows: &[QosFlow],
        integrity_protection: DrbIntegrityProtection,
        nas_pdu: Option<&[u8]>,
    ) -> bool {
        if !self
            .ue_contexts
            .values()
            .any(|c| c.ue_id == ue_id && c.as_security.is_some())
        {
            warn!(
                "Establishing DRB for PDU session {} on UE {} without active AS security",
                psi, ue_id
            );
        }
        let qfis: Vec<u8> = accepted_flows.iter().map(|f| f.qfi).collect();
        // Wave-6 C4-final: allocate the RRCReconfiguration tid from THIS UE's
        // per-context allocator (TS 38.331 §5.3.5 / §6.3.2). Pinned to 0 on the
        // wire while C5_TYPED_DCCH_DISPATCH is off (a non-zero tid shuffles the
        // leading-byte nibble the UE's legacy DL-DCCH dispatcher routes on, e.g.
        // tid 2 -> byte0 0x04 -> misrouted into the DL-information-transfer arm);
        // becomes the per-UE 0..3 cycle once C5 types both DL dispatchers.
        let rrc_transaction_id = self
            .ue_contexts
            .values_mut()
            .find(|c| c.ue_id == ue_id)
            .map(|c| c.transactions.allocate(RrcProcedure::Reconfiguration))
            .unwrap_or(0);
        // Configure the UE's A3 REPORTING measurement on this reconfiguration
        // (issue #170). This is the message that establishes the user plane, so it
        // is the first one a connected UE gets that can carry a `measConfig` — and
        // a UE that is about to carry traffic is exactly the UE whose mobility
        // reporting has to be on the gNB's margin rather than a local default.
        //
        // `None` when the configured margin is not signallable: the DRB half of
        // this message still goes out. See `rrc::meas::a3_meas_config_params`.
        let meas_config = a3_meas_config_params(&self.task_base.config);

        let specs = Self::session_drb_layout(drbs, accepted_flows, integrity_protection);
        // The RLC mode the RLS task's entities for this session run, which the
        // message's `rlc-Config` must state (issue #616).
        let rlc_mode = drb_rlc_mode(&self.task_base.config, psi);
        let params = match build_multi_drb_reconfiguration_params(
            rrc_transaction_id,
            psi,
            &specs,
            rlc_mode,
            meas_config,
        ) {
            Ok(p) => p,
            Err(e) => {
                error!(
                    "Failed to build DRB reconfiguration for PDU session {}: {}",
                    psi, e
                );
                return false;
            }
        };
        // Carry the serving cell's `ntn-Config` on this reconfiguration for the
        // connected-mode NTN update path (TS 38.300 §16.14.2.2, issue #56).
        //
        // This message, not a later one: it is what takes the UE into carrying
        // traffic, and §16.14.2.2 says a UE without a valid ephemeris and Common TA
        // "shall not transmit". A UE that acquired SIB19 in idle already has the
        // configuration; this is the refresh that keeps it valid past
        // `ntn-UlSyncValidityDuration` without requiring it to keep reading BCCH.
        //
        // From the same `cell_sib19` as the RRC task's broadcast, so the two cannot hand a UE two different ephemerides. `None` on a
        // terrestrial cell, where the field is simply absent.
        let params = RrcReconfigurationParams {
            ntn_config: cell_sib19(&self.task_base.site),
            dedicated_nas_message_list: nas_pdu.into_iter().map(<[u8]>::to_vec).collect(),
            ..params
        };
        match encode_rrc_reconfiguration(&params) {
            Ok(pdu) => {
                let msg = RrcMessage::RrcReconfiguration {
                    ue_id,
                    pdu: OctetString::from_slice(&pdu),
                };
                if !self.to_rrc.send(msg) {
                    false
                } else {
                    // What a release of the session's resources releases (#605).
                    if let Some(session) = self
                        .ue_contexts
                        .values_mut()
                        .find(|c| c.ue_id == ue_id)
                        .and_then(|c| c.pdu_sessions.get_mut(&psi))
                    {
                        session.drbs = specs.iter().map(|s| (s.drb_id, s.lcid)).collect();
                        session.drb_specs = specs.clone();
                    }
                    info!(
                        "Sent RRCReconfiguration establishing {} DRB(s) for PDU session {}: {} (all QFIs {:?}){}",
                        specs.len(),
                        psi,
                        specs
                            .iter()
                            .map(|s| format!("DRB {} <- QFIs {:?}", s.drb_id, s.qfis))
                            .collect::<Vec<_>>()
                            .join(", "),
                        qfis,
                        if nas_pdu.is_some() {
                            ", with the session's NAS-PDU"
                        } else {
                            ""
                        }
                    );
                    true
                }
            }
            Err(e) => {
                error!(
                    "Failed to encode RRCReconfiguration for PDU session {}: {}",
                    psi, e
                );
                false
            }
        }
    }

    /// Send the UE an RRCReconfiguration changing the QoS flow to DRB mapping of
    /// PDU session `psi`'s DRBs (TS 38.331 §5.3.5.6.5, SDAP-Config; nextgsim
    /// #701), and setting up the session's new DRBs `new_drbs` (#952), with
    /// `nas_pdu`, if any, in its `dedicatedNAS-MessageList` (TS 23.502 §4.3.3.2
    /// step 5).
    ///
    /// Returns whether the message, and with it `nas_pdu`, was handed to the RRC
    /// task. `false` when it could not be built or the hand-off failed: the caller
    /// then keeps the mapping it had and sends `nas_pdu` alone.
    async fn send_drb_mapping_update(
        &mut self,
        ue_id: i32,
        psi: u8,
        updates: &[DrbMappingUpdate],
        new_drbs: &[DrbSpec],
        nas_pdu: Option<&[u8]>,
    ) -> bool {
        let rrc_transaction_id = self
            .ue_contexts
            .values_mut()
            .find(|c| c.ue_id == ue_id)
            .map(|c| c.transactions.allocate(RrcProcedure::Reconfiguration))
            .unwrap_or(0);
        let pdu = build_session_drb_change_params(
            rrc_transaction_id,
            psi,
            updates,
            new_drbs,
            drb_rlc_mode(&self.task_base.config, psi),
        )
        .and_then(|mut params| {
            params.dedicated_nas_message_list = nas_pdu.into_iter().map(<[u8]>::to_vec).collect();
            encode_rrc_reconfiguration(&params)
        });
        match pdu {
            Ok(pdu) => {
                let msg = RrcMessage::RrcReconfiguration {
                    ue_id,
                    pdu: OctetString::from_slice(&pdu),
                };
                if !self.to_rrc.send(msg) {
                    return false;
                }
                info!(
                    "Sent RRCReconfiguration remapping PDU session {psi}'s QoS flows: {}{}",
                    updates
                        .iter()
                        .map(|u| format!(
                            "DRB {} <- QFIs {:?}, released {:?}",
                            u.spec.drb_id, u.spec.qfis, u.released_qfis
                        ))
                        .chain(
                            new_drbs
                                .iter()
                                .map(|s| format!("new DRB {} <- QFIs {:?}", s.drb_id, s.qfis))
                        )
                        .collect::<Vec<_>>()
                        .join("; "),
                    if nas_pdu.is_some() {
                        ", with the NAS-PDU"
                    } else {
                        ""
                    }
                );
                true
            }
            Err(e) => {
                error!("Failed to build PSI {psi}'s DRB mapping update for UE {ue_id}: {e}");
                false
            }
        }
    }

    /// Send the UE an RRCReconfiguration releasing `bearers`, each `(DRB
    /// identity, LCID)` (TS 38.331 §5.3.5.6.4, §5.3.5.5.3; nextgsim #605), with
    /// `nas_pdu`, if any, in its `dedicatedNAS-MessageList` (#627).
    ///
    /// Returns whether the message, and with it `nas_pdu`, was handed to the RRC
    /// task. `false` when it could not be built or the hand-off failed (the RRC
    /// task has gone): the caller must then not count `nas_pdu` as passed to the
    /// UE, and tries it alone in a DLInformationTransfer.
    async fn send_drb_release(
        &mut self,
        ue_id: i32,
        bearers: &[(u8, u8)],
        nas_pdu: Option<&[u8]>,
    ) -> bool {
        let rrc_transaction_id = self
            .ue_contexts
            .values_mut()
            .find(|c| c.ue_id == ue_id)
            .map(|c| c.transactions.allocate(RrcProcedure::Reconfiguration))
            .unwrap_or(0);
        let pdu = build_drb_release_reconfiguration_params(rrc_transaction_id, bearers).and_then(
            |mut params| {
                params.dedicated_nas_message_list =
                    nas_pdu.into_iter().map(<[u8]>::to_vec).collect();
                encode_rrc_reconfiguration(&params)
            },
        );
        match pdu {
            Ok(pdu) => {
                let msg = RrcMessage::RrcReconfiguration {
                    ue_id,
                    pdu: OctetString::from_slice(&pdu),
                };
                if !self.to_rrc.send(msg) {
                    return false;
                }
                info!(
                    "Sent RRCReconfiguration releasing DRB(s) {bearers:?} of UE {ue_id}{}",
                    if nas_pdu.is_some() {
                        ", with the NAS-PDU"
                    } else {
                        ""
                    }
                );
                true
            }
            Err(e) => {
                error!("Failed to build the DRB release for UE {ue_id}: {e}");
                false
            }
        }
    }

    /// Whether this build can protect a DRB at all: the `up-security` feature.
    ///
    /// A `const` read by [`up_security::resolve`] rather than a `cfg!` inside it, so
    /// the refusal and protection paths are both compiled and unit-tested in every
    /// build and only the *wiring* is feature-gated.
    const UP_SECURITY_AVAILABLE: bool = cfg!(feature = "up-security");

    /// Resolve the SMF's user-plane security policy for one session and log what the
    /// gNB will do about it (issue #32, TS 33.501 §6.6.1).
    fn resolve_up_security(
        &self,
        ue_id: i32,
        psi: u8,
        requested: Option<UpSecurityPolicy>,
    ) -> Result<(UpSecurityPolicy, DrbSecurityDecision), UpSecurityRefusal> {
        let policy = requested.unwrap_or_else(|| {
            debug!(
                "PDU session {psi} on UE {ue_id}: the SMF sent no SecurityIndication,                  applying the locally configured policy"
            );
            UpSecurityPolicy::locally_configured_default()
        });
        // With no AS security context there are no negotiated algorithms, so the
        // null identities are the truth -- and a `required` policy then refuses,
        // which is right: nothing has been keyed.
        let (ciph, integ) = self
            .ue_contexts
            .values()
            .find(|c| c.ue_id == ue_id)
            .and_then(|c| c.as_security.as_ref())
            .map(|s| (s.ciphering_alg_id, s.integrity_alg_id))
            .unwrap_or((up_security::NULL_ALGORITHM, up_security::NULL_ALGORITHM));

        let decision = up_security::resolve(&policy, ciph, integ, Self::UP_SECURITY_AVAILABLE)?;
        info!(
            "PDU session {psi} on UE {ue_id}: user-plane security integrity={}              ciphering={} (policy integrity={:?} confidentiality={:?}, NEA{ciph}/NIA{integ})",
            decision.integrity, decision.ciphering, policy.integrity, policy.confidentiality
        );
        if !up_security::honours_confidentiality_policy(&policy, decision) {
            info!(
                "PDU session {psi} on UE {ue_id}: the SMF asked for no user-plane                  confidentiality, but PDCP-Config.cipheringDisabled is absent from this                  codec, so the DRB is ciphered anyway (issue #32 ceiling)"
            );
        }
        Ok((policy, decision))
    }

    /// Tell the RLS task which PDU session each of `specs`' DRBs belongs to (#683).
    ///
    /// The RLS task attributes an uplink SDU to a session, and picks its RLC
    /// entity's mode, from this record. It used to be written only by the first
    /// downlink SDU (or, with `up-security`, the keys), so a GBR DRB whose first
    /// packet was uplink fell back to its DRB identity as the PSI: another
    /// session's tunnel and RLC mode.
    /// The RLS task sets the bearers up anew.
    async fn register_session_drbs(&self, ue_id: i32, psi: u8, drb_ids: &[u8]) {
        let msg = crate::tasks::RlsMessage::RegisterSessionDrbs {
            ue_id,
            psi: i32::from(psi),
            drb_ids: drb_ids.iter().copied().map(i32::from).collect(),
        };
        if let Err(e) = self.task_base.rls_tx.send(msg).await {
            error!("PDU session {psi} on UE {ue_id}: failed to register its DRBs with RLS: {e}");
        }
    }

    /// Gives PDU session `psi` the identities of the DRBs that `flows` need, and tells
    /// the GTP task, which sends the downlink packets on them. `None` when the UE has
    /// no identity left.
    async fn assign_session_drbs(
        &mut self,
        ue_id: i32,
        psi: u8,
        flows: &[QosFlow],
        decision: DrbSecurityDecision,
    ) -> Option<SessionDrbs> {
        let ids = &mut self.ue_contexts.get_mut(&ue_id)?.drb_identities;
        let before = ids.of_session(psi);
        let Some(drbs) = ids.assign(psi, wants_gbr_drb(flows), decision.any()) else {
            warn!(
                "PDU session {psi} on UE {ue_id}: every DRB identity is in use or was used \
                 with the current K_gNB (TS 38.331 §5.3.1.2)"
            );
            return None;
        };
        if before != Some(drbs) {
            let msg = GtpMessage::SessionDrbs { ue_id, psi, drbs };
            if let Err(e) = self.task_base.gtp_tx.send(msg).await {
                error!("PDU session {psi} on UE {ue_id}: GTP not told its DRBs: {e}");
            }
        }
        Some(drbs)
    }

    /// Takes PDU session `psi` out of the context of `ue_id`, and releases its DRBs on
    /// this side (TS 38.331 §5.3.5.6.4).
    async fn remove_session(&mut self, ue_id: i32, psi: u8) -> Option<NgapPduSession> {
        let ctx = self.ue_contexts.get_mut(&ue_id)?;
        let session = ctx.remove_pdu_session(psi);
        if let Some(drbs) = ctx.drb_identities.release(psi, std::time::Instant::now()) {
            let msg = crate::tasks::RlsMessage::ReleaseSessionDrbs {
                ue_id,
                drb_ids: drbs.ids().map(i32::from).collect(),
            };
            if let Err(e) = self.task_base.rls_tx.send(msg).await {
                error!("PDU session {psi} on UE {ue_id}: DRBs not released in RLS: {e}");
            }
        }
        self.tell_forbidden_neighbours(ue_id);
        session
    }

    /// Hand the user-plane keys of a session's DRBs `drb_ids` to the RLS task, which
    /// owns the PDCP entities. Each DRB gets its own binding, with its own BEARER, as
    /// at the UE.
    ///
    /// A no-op without the `up-security` feature, where there is no `PdcpSecurity`
    /// to install and no `InstallDrbSecurity` variant to send.
    #[allow(unused_variables)]
    async fn install_drb_security(
        &self,
        ue_id: i32,
        psi: u8,
        drb_ids: &[u8],
        decision: DrbSecurityDecision,
        reestablish: bool,
    ) {
        #[cfg(feature = "up-security")]
        for &drb_id in drb_ids {
            use nextgsim_pdcp::{PdcpSecurity, UpSecurity, DIRECTION_DOWNLINK};

            let security = if !decision.any() {
                None
            } else {
                let Some(as_ctx) = self
                    .ue_contexts
                    .values()
                    .find(|c| c.ue_id == ue_id)
                    .and_then(|c| c.as_security.as_ref())
                else {
                    // Unreachable via `resolve_up_security`, which reports the null
                    // algorithms when there is no context and so decides nothing to
                    // apply. Logged rather than asserted because a future caller
                    // could reach it, and an unprotected DRB is the safe outcome
                    // only if somebody is told.
                    warn!(
                        "PDU session {psi} on UE {ue_id}: user-plane security was                          decided but there is no AS security context to key it with;                          leaving the DRB unprotected"
                    );
                    return;
                };
                match UpSecurity::new(
                    as_ctx.k_up_enc,
                    as_ctx.k_up_int,
                    if decision.ciphering {
                        as_ctx.ciphering_alg_id
                    } else {
                        up_security::NULL_ALGORITHM
                    },
                    decision.integrity.then_some(as_ctx.integrity_alg_id),
                ) {
                    Ok(sec) => Some(Box::new(PdcpSecurity {
                        security: sec,
                        // BEARER is the radio bearer identity minus one
                        // (TS 33.501 Annex D.3.1.2), and the identity is the one
                        // `establish_drb` puts on the wire -- not the PSI, which the
                        // UE never sees in `drb-Identity`.
                        bearer: drb_id.saturating_sub(1),
                        tx_direction: DIRECTION_DOWNLINK,
                    })),
                    Err(e) => {
                        error!("PDU session {psi} on UE {ue_id}: refusing to key the DRB: {e}");
                        return;
                    }
                }
            };
            let msg = crate::tasks::RlsMessage::InstallDrbSecurity {
                ue_id,
                psi: psi as i32,
                // The DRB that `bearer` above was derived from (issue #44)
                drb_id: i32::from(drb_id),
                security,
                reestablish,
            };
            if let Err(e) = self.task_base.rls_tx.send(msg).await {
                error!("Failed to install DRB security on the RLS task: {e}");
            }
        }
    }

    /// Key the DRB's PDCP entity and send the RRCReconfiguration that establishes it.
    ///
    /// Shared by the PDU Session Resource Setup path and the handover-in admission path
    /// (issue #39): a handover-in *is* a session setup whose QoS, tunnel and security
    /// policy arrived by a different route, so it must allocate the same way. Two copies
    /// of this is how a handover comes to establish a DRB the gNB cannot decipher.
    ///
    /// Keys before the reconfiguration, deliberately: the RRCReconfiguration tells the
    /// UE to start protecting, so the gNB's own entity has to be able to verify by the
    /// time the UE's first protected uplink PDU arrives.
    /// `accepted_flows` has each admitted QoS flow with its 5QI. The 5QI rides
    /// along because it is what the QFI→DRB policy decides on (issue #44): a flow's
    /// resource type comes from its 5QI, and the QFI alone says nothing about
    /// whether the flow is GBR. `None` for a dynamic 5QI.
    async fn key_and_establish_drb(
        &mut self,
        ue_id: i32,
        psi: u8,
        drbs: SessionDrbs,
        accepted_flows: &[QosFlow],
        decision: DrbSecurityDecision,
        nas_pdu: Option<&[u8]>,
    ) -> bool {
        let integrity = if decision.integrity {
            DrbIntegrityProtection::Enabled
        } else {
            DrbIntegrityProtection::Disabled
        };
        let drb_ids: Vec<u8> = Self::session_drb_layout(drbs, accepted_flows, integrity)
            .iter()
            .map(|s| s.drb_id)
            .collect();
        // Before the keys, which are for the new bearers (#988)
        self.register_session_drbs(ue_id, psi, &drb_ids).await;
        self.install_drb_security(ue_id, psi, &drb_ids, decision, false)
            .await;
        self.establish_drb(ue_id, psi, drbs, accepted_flows, integrity, nas_pdu)
            .await
    }

    async fn setup_one_pdu_session(
        &mut self,
        ue_id: i32,
        item: &PduSessionResourceSetupItem,
        gnb_ip: std::net::IpAddr,
    ) -> Result<PduSessionResourceSetupResponseItem, PduSessionResourceFailedToSetupItem> {
        let psi = item.pdu_session_id;

        // TS 38.413 §8.2.1.4: the active session stays as it is (#887)
        if self
            .ue_contexts
            .get(&ue_id)
            .is_some_and(|ctx| ctx.get_pdu_session(psi).is_some())
        {
            warn!("PDU Session {psi} on UE {ue_id} is active already; its setup failed");
            return Err(repeated_session_setup(psi));
        }

        // nextgsim#609: the `up-setup-fail` test fault, before anything is set
        // up, so the failed session leaves no tunnel, context entry or DRB.
        if self.take_up_setup_fault(ue_id, psi) {
            let transfer = encode_setup_unsuccessful_transfer(&NgSetupFailureCause::RadioNetwork(
                RadioNetworkCause::RadioResourcesNotAvailable,
            ))
            .unwrap_or_default();
            return Err(PduSessionResourceFailedToSetupItem {
                pdu_session_id: psi,
                transfer,
            });
        }

        // Decode the APER PDUSessionResourceSetupRequestTransfer (TS 38.413 §9.3.4.1)
        let request = match decode_setup_request_transfer(&item.transfer) {
            Ok(req) => req,
            Err(e) => {
                warn!(
                    "PDU Session {}: failed to decode SetupRequestTransfer ({} bytes): {}",
                    psi,
                    item.transfer.len(),
                    e
                );
                let transfer = encode_setup_unsuccessful_transfer(&NgSetupFailureCause::Protocol(
                    ProtocolCause::TransferSyntaxError,
                ))
                .unwrap_or_default();
                return Err(PduSessionResourceFailedToSetupItem {
                    pdu_session_id: psi,
                    transfer,
                });
            }
        };

        // TS 33.501 §6.6.1: a `required` policy this gNB cannot satisfy fails the
        // session. Checked BEFORE any TEID is allocated or GTP is told anything, so
        // a refused session leaves no state behind to clean up.
        let (policy, decision) =
            match self.resolve_up_security(ue_id, psi, request.security_indication) {
                Ok(resolved) => resolved,
                Err(refusal) => {
                    warn!("PDU Session {psi} on UE {ue_id} refused: {refusal}");
                    let cause = NgSetupFailureCause::RadioNetwork(match refusal {
                        UpSecurityRefusal::IntegrityNotPossible => {
                            RadioNetworkCause::UpIntegrityProtectionNotPossible
                        }
                        UpSecurityRefusal::ConfidentialityNotPossible => {
                            RadioNetworkCause::UpConfidentialityProtectionNotPossible
                        }
                    });
                    let transfer = encode_setup_unsuccessful_transfer(&cause).unwrap_or_default();
                    return Err(PduSessionResourceFailedToSetupItem {
                        pdu_session_id: psi,
                        transfer,
                    });
                }
            };

        let upf_teid = request.ul_tunnel.teid;
        let upf_addr = request.ul_tunnel.address;
        // First QoS flow is the default flow for the session
        let qfi = request.qos_flows[0].qfi;
        // The 5QI rides with the QFI because it is what the QFI→DRB policy decides
        // on (issue #44): a flow's resource type comes from its 5QI, and the QFI
        // alone says nothing about whether the flow is GBR. Built here, above the
        // `SessionCreate`, because the GTP task's SDAP entity needs the same set the
        // RRCReconfiguration below describes -- the two must agree on the mapping or
        // the gNB sends an SDU down a bearer the UE was never told about.
        let accepted_flows: Vec<QosFlow> = request.qos_flows.iter().map(admitted_flow).collect();
        let Some(drbs) = self
            .assign_session_drbs(ue_id, psi, &accepted_flows, decision)
            .await
        else {
            let transfer = encode_setup_unsuccessful_transfer(&NgSetupFailureCause::RadioNetwork(
                RadioNetworkCause::RadioResourcesNotAvailable,
            ))
            .unwrap_or_default();
            return Err(PduSessionResourceFailedToSetupItem {
                pdu_session_id: psi,
                transfer,
            });
        };

        // Allocate gNB DL TEID for the N3 tunnel
        let gnb_teid = self.next_downlink_teid();

        info!(
            "PDU Session {}: UPF TEID=0x{:08x}, UPF addr={}, QFIs={:?}, gNB TEID=0x{:08x}",
            psi,
            upf_teid,
            upf_addr,
            request.qos_flows.iter().map(|f| f.qfi).collect::<Vec<_>>(),
            gnb_teid
        );

        // Store PDU session in UE context
        if let Some(ctx) = self.ue_contexts.get_mut(&ue_id) {
            ctx.add_pdu_session(NgapPduSession {
                psi,
                qfi: Some(qfi),
                qos_flows: accepted_flows.clone(),
                uplink_teid: gnb_teid,
                downlink_teid: upf_teid,
                upf_address: upf_addr,
                up_security_policy: policy,
                up_security: decision,
                drbs: Vec::new(),
                drb_specs: Vec::new(),
            });
        }
        self.tell_forbidden_neighbours(ue_id);

        // Send GTP SessionCreate to GTP task
        let resource = PduSessionResource {
            psi: psi as i32,
            qfi: Some(qfi),
            qos_flows: accepted_flows.clone(),
            session_ambr: session_ambr(request.ambr_dl, request.ambr_ul),
            // Stored for the GTP task to act on, "if supported" (TS 38.413 §8.2.1.2).
            qos_monitoring: request
                .qos_flows
                .iter()
                .filter_map(|f| f.qos_monitoring_request.map(|r| (f.qfi, r)))
                .collect(),
            // uplink_teid = UPF's N3 TEID (where the gNB sends uplink G-PDUs);
            // downlink_teid = gNB's own TEID (where the UPF sends downlink). See gtp/task.rs:148-149.
            qos_flows_to_release: Vec::new(),
            uplink_teid: upf_teid,
            downlink_teid: gnb_teid,
            upf_address: upf_addr,
        };
        let msg = GtpMessage::SessionCreate { ue_id, resource };
        if let Err(e) = self.task_base.gtp_tx.send(msg).await {
            error!("Failed to send SessionCreate to GTP: {}", e);
            self.remove_session(ue_id, psi).await;
            let transfer = encode_setup_unsuccessful_transfer(&NgSetupFailureCause::RadioNetwork(
                RadioNetworkCause::RadioResourcesNotAvailable,
            ))
            .unwrap_or_default();
            return Err(PduSessionResourceFailedToSetupItem {
                pdu_session_id: psi,
                transfer,
            });
        }
        info!(
            "GTP session created for PSI={}, gNB TEID=0x{:08x}",
            psi, gnb_teid
        );

        // TS 38.331 §5.3.5.6: establish the PDU session's user-plane DRB via an
        // RRCReconfiguration carrying the accepted QoS flows (QFIs).
        let accepted_qfis: Vec<u8> = request.qos_flows.iter().map(|f| f.qfi).collect();
        // `accepted_flows` is the same set the `SessionCreate` above carried, by
        // construction: one binding shared by both, so the GTP task's SDAP mapping and
        // the mapping the UE is told cannot drift apart.
        //
        // The session's NAS-PDU (the PDU SESSION ESTABLISHMENT ACCEPT) rides that
        // RRCReconfiguration, in its `dedicatedNAS-MessageList` (#690): TS 23.502
        // §4.3.2.2.1 step 13 has the (R)AN "only provide the NAS message to the UE
        // if the AN specific signalling exchange with the UE includes the (R)AN
        // resource additions associated to the received N2 command". Before #690 it
        // went first, alone, in a DLInformationTransfer, so the UE learned of the
        // session before its DRB existed, and kept the Accept when the DRB setup
        // then failed.
        if !self
            .key_and_establish_drb(
                ue_id,
                psi,
                drbs,
                &accepted_flows,
                decision,
                item.nas_pdu.as_deref(),
            )
            .await
        {
            // No DRB over Uu: the session failed (TS 38.413 §8.2.1.2: "establish at
            // least one DRB"), and its NAS-PDU is not passed to the UE ("shall not
            // send to the UE the PDU Session NAS PDUs associated to the failed PDU
            // sessions"). The tunnel and the context entry made above go with it.
            warn!("PDU Session {psi} on UE {ue_id}: no DRB set up; the session failed");
            self.remove_session(ue_id, psi).await;
            let msg = GtpMessage::SessionRelease {
                ue_id,
                psi: psi as i32,
            };
            if let Err(e) = self.task_base.gtp_tx.send(msg).await {
                error!("Failed to release the GTP session of failed PSI {psi}: {e}");
            }
            let transfer = encode_setup_unsuccessful_transfer(&NgSetupFailureCause::RadioNetwork(
                RadioNetworkCause::RadioResourcesNotAvailable,
            ))
            .unwrap_or_default();
            return Err(PduSessionResourceFailedToSetupItem {
                pdu_session_id: psi,
                transfer,
            });
        }

        // Per-UE MBS membership from `MBSSessionSetupRequestList` (318), applied
        // after the unicast session is up: the MBS flows are associated with the
        // unicast QoS flows of *this* session (TS 23.247 §5.2), so there is
        // nothing to associate them with until those exist. A refused join is
        // reported in the response transfer and does not fail the PDU session,
        // because the IE is `CRITICALITY ignore` — the unicast service must
        // survive a RAN that cannot serve the multicast one.
        let mbs_join_outcomes =
            self.apply_mbs_membership_changes(ue_id, &request.mbs_sessions_to_join, &[]);

        // Build the APER PDUSessionResourceSetupResponseTransfer (TS 38.413
        // §9.3.4.2) with the real gNB F-TEID and the accepted QoS flows
        let transfer_params = SetupResponseTransferParams {
            dl_tunnel: GtpTunnelInfo {
                address: gnb_ip,
                teid: gnb_teid,
            },
            accepted_qfis,
            failed_qos_flows: vec![],
            mbs_join_outcomes,
        };
        match encode_setup_response_transfer(&transfer_params) {
            Ok(response_transfer) => Ok(PduSessionResourceSetupResponseItem {
                pdu_session_id: psi,
                transfer: response_transfer,
            }),
            Err(e) => {
                error!(
                    "Failed to encode SetupResponseTransfer for PSI {}: {}",
                    psi, e
                );
                let transfer = encode_setup_unsuccessful_transfer(&NgSetupFailureCause::Misc(
                    nextgsim_ngap::procedures::ng_setup::MiscCause::Unspecified,
                ))
                .unwrap_or_default();
                Err(PduSessionResourceFailedToSetupItem {
                    pdu_session_id: psi,
                    transfer,
                })
            }
        }
    }

    /// Handles PDU Session Resource Setup Request from AMF
    async fn handle_pdu_session_resource_setup(
        &mut self,
        amf_id: i32,
        stream: u16,
        setup_req: PduSessionResourceSetupRequestData,
    ) {
        info!(
            "PDU Session Resource Setup Request: amf_ue_ngap_id={}, ran_ue_ngap_id={}, {} items",
            setup_req.amf_ue_ngap_id,
            setup_req.ran_ue_ngap_id,
            setup_req.pdu_session_resource_setup_list.len()
        );

        // Find UE context by RAN-UE-NGAP-ID
        let ue_id = {
            let ue_ctx = self
                .ue_contexts
                .values_mut()
                .find(|ctx| ctx.ran_ue_ngap_id == setup_req.ran_ue_ngap_id as i64);
            match ue_ctx {
                Some(ctx) => {
                    if ctx.amf_ue_ngap_id.is_none() {
                        ctx.amf_ue_ngap_id = Some(setup_req.amf_ue_ngap_id as i64);
                    }
                    ctx.ue_id
                }
                None => {
                    warn!(
                        "No UE context for RAN-UE-NGAP-ID {} in PDU Session Resource Setup",
                        setup_req.ran_ue_ngap_id
                    );
                    return;
                }
            }
        };

        self.use_ue_ambr(ue_id, setup_req.ue_aggregate_max_bit_rate.clone())
            .await;

        // Republish to the CLI registry (issue #199), for the same reason as at
        // Initial Context Setup: this can be where the ID pair first completes.
        self.sync_ue_context_to_app(ue_id).await;

        let mut setup_response_items = Vec::new();
        let mut failed_items = Vec::new();
        let gnb_ip = self.task_base.config.n3_address();

        // TS 38.413 §8.2.1.4: an ID that is in the list several times fails, once (#887)
        let mut listed: HashMap<u8, usize> = HashMap::new();
        for item in &setup_req.pdu_session_resource_setup_list {
            *listed.entry(item.pdu_session_id).or_default() += 1;
        }
        for item in &setup_req.pdu_session_resource_setup_list {
            match listed.get(&item.pdu_session_id) {
                Some(1) => {}
                Some(_) => {
                    warn!(
                        "PDU Session {} is in the setup list several times; its setup failed",
                        item.pdu_session_id
                    );
                    failed_items.push(repeated_session_setup(item.pdu_session_id));
                    listed.remove(&item.pdu_session_id);
                    continue;
                }
                None => continue,
            }
            match self.setup_one_pdu_session(ue_id, item, gnb_ip).await {
                Ok(resp) => setup_response_items.push(resp),
                Err(failed) => failed_items.push(failed),
            }
        }

        // The MESSAGE-level NAS-PDU (TS 38.413 §9.2.1.1, e.g. the SERVICE ACCEPT
        // of a connected-mode Service Request, TS 23.502 §4.2.3.2 step 12) goes to
        // the UE AFTER every session's GTP tunnel and DRB: it is queued on the
        // same FIFO `to_rrc` behind the RRCReconfiguration(s) above, so the UE
        // learns its user plane is back only once the gNB can carry it. It used
        // to be dropped (only the per-item NAS-PDU was forwarded), and with the
        // AMF sending the Accept this way the UE would never have received it.
        if let Some(ref nas_pdu) = setup_req.nas_pdu {
            let msg = RrcMessage::NasDelivery {
                ue_id,
                pdu: OctetString::from_slice(nas_pdu),
            };
            self.to_rrc.send(msg);
        }

        // Build and send PDU Session Resource Setup Response
        let response_params = PduSessionResourceSetupResponseParams {
            amf_ue_ngap_id: setup_req.amf_ue_ngap_id,
            ran_ue_ngap_id: setup_req.ran_ue_ngap_id,
            setup_list: if setup_response_items.is_empty() {
                None
            } else {
                Some(setup_response_items)
            },
            failed_list: if failed_items.is_empty() {
                None
            } else {
                Some(failed_items)
            },
        };

        match encode_pdu_session_resource_setup_response(&response_params) {
            Ok(response_bytes) => {
                self.send_ngap_ue_associated(amf_id, stream, response_bytes)
                    .await;
                info!("PDU Session Resource Setup Response sent to AMF");
            }
            Err(e) => {
                error!(
                    "Failed to encode PDU Session Resource Setup Response: {}",
                    e
                );
            }
        }
    }

    /// Handles PDU Session Resource Modify Request from AMF
    async fn handle_pdu_session_resource_modify(
        &mut self,
        amf_id: i32,
        stream: u16,
        modify_req: PduSessionResourceModifyRequestData,
    ) {
        info!(
            "PDU Session Resource Modify Request: amf_ue_ngap_id={}, ran_ue_ngap_id={}, {} items",
            modify_req.amf_ue_ngap_id,
            modify_req.ran_ue_ngap_id,
            modify_req.pdu_session_resource_modify_list.len()
        );

        let ue_id = {
            let ue_ctx = self
                .ue_contexts
                .values()
                .find(|ctx| ctx.ran_ue_ngap_id == modify_req.ran_ue_ngap_id as i64);
            match ue_ctx {
                Some(ctx) => ctx.ue_id,
                None => {
                    warn!(
                        "No UE context for RAN-UE-NGAP-ID {} in PDU Session Modify",
                        modify_req.ran_ue_ngap_id
                    );
                    return;
                }
            }
        };

        let mut modify_response_items = Vec::new();
        let mut failed_items = Vec::new();
        let gnb_ip = self.task_base.config.n3_address();

        for item in &modify_req.pdu_session_resource_modify_list {
            let psi = item.pdu_session_id;

            // Decode the APER PDUSessionResourceModifyRequestTransfer (§9.3.4.3)
            let mut request = match decode_modify_request_transfer(&item.transfer) {
                Ok(req) => req,
                Err(e) => {
                    warn!(
                        "PDU Session {} modify: failed to decode ModifyRequestTransfer: {}",
                        psi, e
                    );
                    if let Ok(transfer) = encode_modify_unsuccessful_transfer(
                        &NgSetupFailureCause::Protocol(ProtocolCause::TransferSyntaxError),
                    ) {
                        failed_items.push(PduSessionResourceFailedToModifyItem {
                            pdu_session_id: psi,
                            transfer,
                        });
                    }
                    continue;
                }
            };

            // The session must already exist to be modified
            let existing = self
                .ue_contexts
                .get(&ue_id)
                .and_then(|ctx| ctx.get_pdu_session(psi).cloned());
            let Some(existing) = existing else {
                warn!("PDU Session {} modify: session not established", psi);
                if let Ok(transfer) = encode_modify_unsuccessful_transfer(
                    &NgSetupFailureCause::RadioNetwork(RadioNetworkCause::UnknownPduSessionId),
                ) {
                    failed_items.push(PduSessionResourceFailedToModifyItem {
                        pdu_session_id: psi,
                        transfer,
                    });
                }
                continue;
            };

            // TS 38.413 §8.2.3.2: a QoS flow in both the QoS Flow Add or Modify
            // Request List and the QoS Flow to Release List is reported in the QoS
            // Flow Failed to Add or Modify List, and is not released when it
            // already exists. So it is neither added, modified nor released here
            // (#522).
            let conflicting: Vec<u8> = request
                .qos_flows_add_or_modify
                .iter()
                .map(|flow| flow.qfi)
                .filter(|qfi| request.qos_flows_to_release.iter().any(|f| f.qfi == *qfi))
                .collect();
            if !conflicting.is_empty() {
                warn!(
                    "PDU Session {psi} modify: QoS flow(s) {conflicting:?} both added or \
                     modified and released; reported as failed, left as they were \
                     (TS 38.413 §8.2.3.2)"
                );
                request
                    .qos_flows_add_or_modify
                    .retain(|flow| !conflicting.contains(&flow.qfi));
                request
                    .qos_monitoring_requests
                    .retain(|(qfi, _)| !conflicting.contains(qfi));
                request
                    .qos_flows_to_release
                    .retain(|f| !conflicting.contains(&f.qfi));
            }

            // Apply UL tunnel modification if requested, otherwise keep current
            let (upf_teid, upf_addr) = match request.new_ul_tunnel {
                Some(tunnel) => (tunnel.teid, tunnel.address),
                None => (existing.downlink_teid, existing.upf_address),
            };
            // The flows `qosFlowToReleaseList` releases (#522); `conflicting` ones
            // are already out of it.
            let released: Vec<u8> = request.qos_flows_to_release.iter().map(|f| f.qfi).collect();
            let modified_qfis: Vec<u8> = request
                .qos_flows_add_or_modify
                .iter()
                .map(|f| f.qfi)
                .collect();
            // Each added or modified flow as it is from now on: with the QoS
            // parameters of its item, or the ones it has when the item states none
            // (TS 38.413 §9.3.4.3, #952).
            let changed: Vec<QosFlow> = request
                .qos_flows_add_or_modify
                .iter()
                .map(|flow| match flow.parameters {
                    Some(p) => QosFlow {
                        qfi: flow.qfi,
                        five_qi: p.five_qi,
                        gbr: p.gbr,
                        arp_priority_level: Some(p.arp_priority_level),
                    },
                    None => existing
                        .qos_flows
                        .iter()
                        .find(|f| f.qfi == flow.qfi)
                        .copied()
                        .unwrap_or(QosFlow::new(flow.qfi, None)),
                })
                .collect();
            let mut qos_flows = existing.qos_flows.clone();
            crate::tasks::amend_qos_flows(&mut qos_flows, &changed, &released);
            // A modify does not change which flow is the default one. Only its
            // release does (#869).
            let qfi = existing
                .qfi
                .filter(|qfi| !released.contains(qfi))
                .or(qos_flows.first().map(|f| f.qfi))
                .or(existing.qfi)
                .unwrap_or(1);

            // Re-allocate the gNB DL TEID only when the UL tunnel changed
            let gnb_teid = if request.new_ul_tunnel.is_some() {
                self.next_downlink_teid()
            } else {
                existing.uplink_teid
            };

            info!(
                "PDU Session {} modify: UPF TEID=0x{:08x}, gNB TEID=0x{:08x}",
                psi, upf_teid, gnb_teid
            );

            // Before the GTP task learns of the flows
            let Some(drbs) = self
                .assign_session_drbs(ue_id, psi, &changed, existing.up_security)
                .await
            else {
                if let Ok(transfer) =
                    encode_modify_unsuccessful_transfer(&NgSetupFailureCause::RadioNetwork(
                        RadioNetworkCause::RadioResourcesNotAvailable,
                    ))
                {
                    failed_items.push(PduSessionResourceFailedToModifyItem {
                        pdu_session_id: psi,
                        transfer,
                    });
                }
                continue;
            };

            // Update UE context
            if let Some(ctx) = self.ue_contexts.get_mut(&ue_id) {
                ctx.add_pdu_session(NgapPduSession {
                    psi,
                    qfi: Some(qfi),
                    qos_flows,
                    uplink_teid: gnb_teid,
                    downlink_teid: upf_teid,
                    upf_address: upf_addr,
                    // The Modify Request Transfer carries no `SecurityIndication`
                    // (TS 38.413 §9.3.4.3), so the session keeps the policy it was
                    // set up with. Carried across from `existing` explicitly:
                    // rebuilding the session with the local default would silently
                    // downgrade a `required` session on any QoS change.
                    up_security_policy: existing.up_security_policy,
                    up_security: existing.up_security,
                    drbs: existing.drbs.clone(),
                    drb_specs: existing.drb_specs.clone(),
                });
            }
            self.tell_forbidden_neighbours(ue_id);

            // Send SessionModify to GTP task
            let resource = PduSessionResource {
                psi: psi as i32,
                qfi: Some(qfi),
                qos_flows: changed.clone(),
                session_ambr: session_ambr(request.ambr_dl, request.ambr_ul),
                // TS 38.413 §8.2.3.2: store each added or modified flow's QoS
                // Monitoring Request; flows it does not name keep theirs. A flow in
                // `qosFlowToReleaseList` is gone, so its monitoring ends with it:
                // carried as `stop`, which is what the GTP task acts on.
                qos_monitoring: request
                    .qos_monitoring_requests
                    .iter()
                    .copied()
                    .chain(released.iter().map(|&qfi| {
                        (
                            qfi,
                            nextgsim_ngap::procedures::transfer::QosMonitoringRequest::Stop,
                        )
                    }))
                    .collect(),
                // §8.2.3.2: "the NG-RAN node shall de-associate the QoS flow with
                // the previously associated DRB" (#522).
                qos_flows_to_release: released.clone(),
                // uplink_teid = UPF's N3 TEID (where the gNB sends uplink G-PDUs);
                // downlink_teid = gNB's own TEID (where the UPF sends downlink). See gtp/task.rs:148-149.
                uplink_teid: upf_teid,
                downlink_teid: gnb_teid,
                upf_address: upf_addr,
            };
            let msg = GtpMessage::SessionModify { ue_id, resource };
            if let Err(e) = self.task_base.gtp_tx.send(msg).await {
                error!("Failed to send SessionModify to GTP: {}", e);
                if let Ok(transfer) =
                    encode_modify_unsuccessful_transfer(&NgSetupFailureCause::RadioNetwork(
                        RadioNetworkCause::RadioResourcesNotAvailable,
                    ))
                {
                    failed_items.push(PduSessionResourceFailedToModifyItem {
                        pdu_session_id: psi,
                        transfer,
                    });
                }
                continue;
            }

            // Per-UE MBS membership from `MBSSessionSetuporModifyRequestList`
            // (319) and `MBSSessionToReleaseList` (317), applied in that order:
            // see `apply_mbs_membership_changes` for what a TMGI named in both
            // lists resolves to.
            let mbs_join_outcomes = self.apply_mbs_membership_changes(
                ue_id,
                &request.mbs_sessions_to_join,
                &request.mbs_sessions_to_leave,
            );

            // Build the APER PDUSessionResourceModifyResponseTransfer (§9.3.4.4)
            let transfer_params = ModifyResponseTransferParams {
                dl_tunnel: request.new_ul_tunnel.map(|_| GtpTunnelInfo {
                    address: gnb_ip,
                    teid: gnb_teid,
                }),
                ul_tunnel: None,
                modified_qfis,
                failed_qos_flows: conflicting
                    .iter()
                    .map(|&qfi| nextgsim_ngap::procedures::transfer::FailedQosFlow {
                        qfi,
                        cause: NgSetupFailureCause::Protocol(ProtocolCause::SemanticError),
                    })
                    .collect(),
                mbs_join_outcomes,
            };
            match encode_modify_response_transfer(&transfer_params) {
                Ok(response_transfer) => {
                    modify_response_items.push(PduSessionResourceModifyResponseItem {
                        pdu_session_id: psi,
                        transfer: response_transfer,
                    });
                }
                Err(e) => {
                    error!(
                        "Failed to encode ModifyResponseTransfer for PSI {}: {}",
                        psi, e
                    );
                    // Reported, rather than left out of both lists (#690).
                    if let Ok(transfer) =
                        encode_modify_unsuccessful_transfer(&NgSetupFailureCause::Misc(
                            nextgsim_ngap::procedures::ng_setup::MiscCause::Unspecified,
                        ))
                    {
                        failed_items.push(PduSessionResourceFailedToModifyItem {
                            pdu_session_id: psi,
                            transfer,
                        });
                    }
                    continue;
                }
            }

            // TS 38.413 §8.2.3.2: the NAS-PDU (a PDU SESSION MODIFICATION COMMAND)
            // is passed to the UE "only if at least one of the requests included in
            // the PDU Session Resource Modify Request Transfer IE is successful
            // (i.e. the PDU session is included in the PDU Session Resource Modify
            // Response Item IE ...)" -- so only here, once the session is in that
            // list (#690).
            //
            // A modify that adds or releases QoS flows changes the QoS flow to DRB
            // mapping, and the UE is told in an RRCReconfiguration (TS 38.331
            // §5.3.5.6.5, SDAP-Config) that carries the NAS-PDU in its
            // dedicatedNAS-MessageList (#701). TS 23.502 §4.3.3.2 step 5: "an RRC
            // Connection Reconfiguration may take place with the UE modifying the
            // necessary (R)AN resources related to the PDU Session", and "As part
            // of this, the N1 SM container is provided to the UE". One that changes
            // no mapping sends the NAS-PDU alone, in a DLInformationTransfer: "if
            // only N1 SM container is received in step 4 from AMF, RAN transports
            // only the N1 SM container to the UE".
            let integrity = if existing.up_security.integrity {
                DrbIntegrityProtection::Enabled
            } else {
                DrbIntegrityProtection::Disabled
            };
            // The DRB that the QFI→DRB policy gives each changed flow, as a session
            // with that flow alone would have it: the GTP task's SDAP entity places
            // the flow by the same policy and the same 5QI (#952).
            let placed: Vec<(u8, Option<DrbSpec>)> = changed
                .iter()
                .map(|flow| {
                    let layout = Self::session_drb_layout(drbs, &[*flow], integrity);
                    let drb = layout.into_iter().find(|s| s.qfis.contains(&flow.qfi));
                    (flow.qfi, drb)
                })
                .collect();
            let DrbChange {
                updates,
                new_drbs,
                after: specs_after,
            } = drb_mapping_updates(&existing.drb_specs, drbs.default_drb, &placed, &released);
            // A new DRB is protected like the others of the session, and before the UE
            // learns of it.
            if !new_drbs.is_empty() {
                let drb_ids: Vec<u8> = new_drbs.iter().map(|s| s.drb_id).collect();
                self.register_session_drbs(ue_id, psi, &drb_ids).await;
                self.install_drb_security(ue_id, psi, &drb_ids, existing.up_security, false)
                    .await;
            }
            let nas_rode = if updates.is_empty() && new_drbs.is_empty() {
                false
            } else if self
                .send_drb_mapping_update(ue_id, psi, &updates, &new_drbs, item.nas_pdu.as_deref())
                .await
            {
                if let Some(session) = self
                    .ue_contexts
                    .get_mut(&ue_id)
                    .and_then(|c| c.pdu_sessions.get_mut(&psi))
                {
                    session.drbs = specs_after.iter().map(|s| (s.drb_id, s.lcid)).collect();
                    session.drb_specs = specs_after;
                }
                true
            } else {
                false
            };
            if !nas_rode {
                if let Some(ref nas_pdu) = item.nas_pdu {
                    let msg = RrcMessage::NasDelivery {
                        ue_id,
                        pdu: OctetString::from_slice(nas_pdu),
                    };
                    self.to_rrc.send(msg);
                }
            }
        }

        let response_params = PduSessionResourceModifyResponseParams {
            amf_ue_ngap_id: modify_req.amf_ue_ngap_id,
            ran_ue_ngap_id: modify_req.ran_ue_ngap_id,
            modify_list: if modify_response_items.is_empty() {
                None
            } else {
                Some(modify_response_items)
            },
            failed_list: if failed_items.is_empty() {
                None
            } else {
                Some(failed_items)
            },
        };

        match encode_pdu_session_resource_modify_response(&response_params) {
            Ok(response_bytes) => {
                self.send_ngap_ue_associated(amf_id, stream, response_bytes)
                    .await;
                info!("PDU Session Resource Modify Response sent to AMF");
            }
            Err(e) => {
                error!(
                    "Failed to encode PDU Session Resource Modify Response: {}",
                    e
                );
            }
        }
    }

    /// Handles PDU Session Resource Release Command from AMF
    async fn handle_pdu_session_resource_release(
        &mut self,
        amf_id: i32,
        stream: u16,
        release_cmd: PduSessionResourceReleaseCommandData,
    ) {
        info!(
            "PDU Session Resource Release Command: amf_ue_ngap_id={}, ran_ue_ngap_id={}, {} items",
            release_cmd.amf_ue_ngap_id,
            release_cmd.ran_ue_ngap_id,
            release_cmd.pdu_session_resource_to_release_list.len()
        );

        let ue_id = {
            let ue_ctx = self
                .ue_contexts
                .values()
                .find(|ctx| ctx.ran_ue_ngap_id == release_cmd.ran_ue_ngap_id as i64);
            match ue_ctx {
                Some(ctx) => ctx.ue_id,
                None => {
                    warn!(
                        "No UE context for RAN-UE-NGAP-ID {} in PDU Session Release",
                        release_cmd.ran_ue_ngap_id
                    );
                    return;
                }
            }
        };

        // The NAS-PDU (a PDU SESSION RELEASE COMMAND) is passed to the UE below,
        // once it is known whether there are DRBs to release with it (#627).
        let mut released_items = Vec::new();
        // The released sessions' DRBs, released at the UE too (#605).
        let mut released_drbs: Vec<(u8, u8)> = Vec::new();

        for item in &release_cmd.pdu_session_resource_to_release_list {
            let psi = item.pdu_session_id;

            // Decode the APER PDUSessionResourceReleaseCommandTransfer cause (§9.3.4.11)
            match decode_release_command_transfer(&item.transfer) {
                Ok(cause) => {
                    info!("PDU Session {} release cause: {:?}", psi, cause);
                }
                Err(e) => {
                    warn!(
                        "PDU Session {}: failed to decode ReleaseCommandTransfer: {}",
                        psi, e
                    );
                }
            }

            // Remove from UE context
            if let Some(session) = self.remove_session(ue_id, psi).await {
                released_drbs.extend(session.drbs);
            }

            // Release GTP session
            let msg = GtpMessage::SessionRelease {
                ue_id,
                psi: psi as i32,
            };
            if let Err(e) = self.task_base.gtp_tx.send(msg).await {
                error!("Failed to send SessionRelease to GTP: {}", e);
            }

            info!("PDU Session {} released for ue_id={}", psi, ue_id);

            // Real APER PDUSessionResourceReleaseResponseTransfer (§9.3.4.12):
            // a single SEQUENCE preamble octet
            let transfer = match encode_release_response_transfer() {
                Ok(bytes) => bytes,
                Err(e) => {
                    error!("Failed to encode ReleaseResponseTransfer: {}", e);
                    continue;
                }
            };
            released_items.push(PduSessionResourceReleasedItem {
                pdu_session_id: psi,
                transfer,
            });
        }

        // TS 38.413 §8.2.2.2: "release the corresponding resources over Uu and
        // over NG". An RRCReconfiguration releasing the sessions' DRBs (TS 38.331
        // §5.3.5.6.4) is what tells the UE's RRC, and through it the UE's NAS
        // (TS 24.501 §5.6.1.1 NOTE 1), that a session's user plane is gone. Before
        // #605 only the GTP tunnel went: after a release without a NAS message
        // (the SMF deactivating the user plane, TS 23.502 §4.3.7) the UE kept
        // sending uplink to a DRB the gNB no longer forwarded.
        //
        // §8.2.2.2: "If a NAS-PDU IE is contained in the PDU SESSION RESOURCE
        // RELEASE COMMAND message, the NG-RAN node shall pass it to the UE." It
        // rides the same RRCReconfiguration, in `dedicatedNAS-MessageList` (TS
        // 23.502 §4.3.4.2 step 5: the NAS message "is sent to the UE in an RRC
        // message which may take place with the UE releasing the NG-RAN resources
        // related to the PDU Session"), and the UE applies the DRB release before
        // it forwards the NAS message (TS 38.331 §5.3.5.3). Before #627 the NAS-PDU
        // went first, in a DLInformationTransfer, so the UE's NAS could act on the
        // PDU SESSION RELEASE COMMAND while the DRBs were still configured.
        let nas_pdu = release_cmd.nas_pdu.as_deref();
        let nas_carried = !released_drbs.is_empty()
            && self.send_drb_release(ue_id, &released_drbs, nas_pdu).await;
        // No DRB to release (no released session has one here), no message built,
        // or the message not handed to the RRC task: the NAS-PDU goes alone, in a
        // DLInformationTransfer. After a failed hand-off this goes to the same
        // channel and most likely fails the same way; it is then logged as not
        // passed to the UE rather than counted as carried.
        if let Some(nas_pdu) = nas_pdu.filter(|_| !nas_carried) {
            let msg = RrcMessage::NasDelivery {
                ue_id,
                pdu: OctetString::from_slice(nas_pdu),
            };
            self.to_rrc.send(msg);
        }

        let response_params = PduSessionResourceReleaseResponseParams {
            amf_ue_ngap_id: release_cmd.amf_ue_ngap_id,
            ran_ue_ngap_id: release_cmd.ran_ue_ngap_id,
            released_list: released_items,
        };

        match encode_pdu_session_resource_release_response(&response_params) {
            Ok(response_bytes) => {
                self.send_ngap_ue_associated(amf_id, stream, response_bytes)
                    .await;
                info!("PDU Session Resource Release Response sent to AMF");
            }
            Err(e) => {
                error!(
                    "Failed to encode PDU Session Resource Release Response: {}",
                    e
                );
            }
        }
    }

    /// Handles UE Context Release Command from AMF
    async fn handle_ue_context_release_command(
        &mut self,
        amf_id: i32,
        stream: u16,
        release_cmd: nextgsim_ngap::procedures::ue_context_release::UeContextReleaseCommandData,
    ) {
        use nextgsim_ngap::procedures::ue_context_release::UeNgapIds;

        info!(
            "UE Context Release Command: ids={:?}, cause={:?}",
            release_cmd.ue_ngap_ids, release_cmd.cause
        );

        let (amf_id_value, ran_id_value, found) = match release_cmd.ue_ngap_ids {
            UeNgapIds::Pair {
                amf_ue_ngap_id,
                ran_ue_ngap_id,
            } => (
                amf_ue_ngap_id,
                Some(ran_ue_ngap_id),
                self.ue_of_ap_ids(amf_id, amf_ue_ngap_id, ran_ue_ngap_id),
            ),
            UeNgapIds::AmfOnly(amf_ue_ngap_id) => (
                amf_ue_ngap_id,
                None,
                self.ues_with_amf_id(amf_id, amf_ue_ngap_id)
                    .first()
                    .copied()
                    .ok_or(RadioNetworkCause::InconsistentRemoteUeNgapId),
            ),
        };
        let ue_id = match found {
            Ok(ue_id) => ue_id,
            Err(cause) => {
                self.report_erroneous_ap_ids(amf_id, stream, amf_id_value, ran_id_value, cause)
                    .await;
                return;
            }
        };

        // The AMF answered, so TNGRELOCoverall has done its job (TS 38.413 §8.3.3.4).
        // Cancelled rather than left to expire: an expiry after the release completed
        // would act on a ue_id this release is about to free, and ids are reused.
        self.guard_timers
            .cancel(GuardTimer::UeContextRelease { ue_id });
        // The UE Context Release procedure was initiated, which is what the source's
        // TNGRELOCoverall waits for after a HANDOVER COMMAND (§8.3.3.4, #538).
        self.guard_timers
            .cancel(GuardTimer::HandoverOverall { ue_id });

        // Release all PDU sessions for this UE via GTP
        let msg = GtpMessage::UeContextRelease { ue_id };
        if let Err(e) = self.task_base.gtp_tx.send(msg).await {
            error!("Failed to send UE context release to GTP: {}", e);
        }

        // Notify RRC
        self.send_an_release(ue_id).await;

        // Get NGAP IDs before deletion
        let (amf_ue_ngap_id, ran_ue_ngap_id) = {
            let ctx = self.ue_contexts.get(&ue_id);
            match ctx {
                Some(c) => (
                    c.amf_ue_ngap_id.unwrap_or(0) as u64,
                    c.ran_ue_ngap_id as u32,
                ),
                None => (0, 0),
            }
        };

        // Demo D440A (nextgsim#462): the paging recommendation, asked of the
        // NWDAF task while the context still says how long the UE stayed. None
        // with the demo off or in mode page-all.
        #[cfg(feature = "demo-d440a-ai-paging")]
        let recommended_paging = self.d440a_recommendation(ue_id, &release_cmd.cause).await;
        #[cfg(not(feature = "demo-d440a-ai-paging"))]
        let recommended_paging = None;

        // Delete UE context
        let successful_handover = matches!(
            release_cmd.cause,
            NgSetupFailureCause::RadioNetwork(RadioNetworkCause::SuccessfulHandover)
        );
        self.delete_released_ue_context(ue_id, successful_handover)
            .await;

        // Send UE Context Release Complete
        let mut complete_params = UeContextReleaseCompleteParams {
            amf_ue_ngap_id,
            ran_ue_ngap_id,
            recommended_paging,
        };

        let mut encoded = encode_ue_context_release_complete(&complete_params);
        if let (Err(e), Some(_)) = (&encoded, &complete_params.recommended_paging) {
            // The IE is optional: a recommendation that does not encode must
            // not cost the AMF its Release Complete.
            error!(
                "UE Context Release Complete for ue_id={ue_id}: the paging recommendation did \
                 not encode ({e}); sent without it"
            );
            complete_params.recommended_paging = None;
            encoded = encode_ue_context_release_complete(&complete_params);
        }
        match encoded {
            Ok(complete_bytes) => {
                self.send_ngap_ue_associated(amf_id, stream, complete_bytes)
                    .await;
                info!(
                    "UE Context Release Complete sent to AMF for ue_id={}",
                    ue_id
                );
                #[cfg(feature = "demo-d440a-ai-paging")]
                if let Some(info) = &complete_params.recommended_paging {
                    nextgsim_demo::demo_log!(
                        info,
                        crate::demo::D440A_KEY,
                        "UE Context Release Complete sent ue_id={ue_id} amf_ue_ngap_id={amf_ue_ngap_id} {}",
                        crate::nwdaf::d440a::describe(info)
                    );
                }
            }
            Err(e) => {
                error!("Failed to encode UE Context Release Complete: {}", e);
            }
        }
    }

    /// Demo D440A (nextgsim#462): the paging recommendation for the UE being
    /// released, when the demo is active in a predictor mode. Asks the NWDAF
    /// task and waits at most [`crate::nwdaf::d440a::RECOMMEND_TIMEOUT`]; no
    /// answer sends the Release Complete without the IE, which the AMF pages
    /// as with no recommendation. The mode is read here, so an `nr-cli` switch
    /// applies from the next release.
    ///
    /// Not asked when the release follows a handover, or a handover
    /// preparation that failed at this target (cause "successful handover",
    /// "handover cancelled", "ho-failure-in-target-5GC-ngran-node-or-target-
    /// system" or "tngrelocprep-expiry", TS 38.413 §9.3.1.2): the UE stays
    /// CM-CONNECTED at another gNB or this one, so there is no idle UE to page.
    ///
    /// Known limit: the wait runs on the NGAP task, so while it lasts this
    /// gNB's other NGAP messages queue behind it. The NWDAF answers from
    /// memory in well under a millisecond, but a slow or stalled NWDAF task
    /// costs up to the timeout per release, serially. Acceptable for a demo
    /// gNB; a production path would answer from a cache the NWDAF task
    /// updates.
    #[cfg(feature = "demo-d440a-ai-paging")]
    async fn d440a_recommendation(
        &self,
        ue_id: i32,
        cause: &NgSetupFailureCause,
    ) -> Option<nextgsim_ngap::procedures::ue_context_release::RecommendedPagingInfo> {
        use crate::demo::D440A_KEY;
        use crate::nwdaf::d440a;
        use nextgsim_ngap::procedures::ng_setup::RadioNetworkCause;
        let mode = (self.d440a_mode)()?;
        let predictor = d440a::Predictor::for_mode(&mode)?;
        if matches!(
            cause,
            NgSetupFailureCause::RadioNetwork(
                RadioNetworkCause::SuccessfulHandover
                    | RadioNetworkCause::HandoverCancelled
                    | RadioNetworkCause::HoFailureInTarget5gcNgranNodeOrTargetSystem
                    | RadioNetworkCause::TngrelocPrepExpiry
            )
        ) {
            return None;
        }
        let time_stayed = self
            .ue_contexts
            .get(&ue_id)
            .map(|c| c.d440a_since.elapsed().as_secs().min(4095) as u16);
        let Some(sixg) = &self.task_base.sixg else {
            nextgsim_demo::demo_log!(
                warn,
                D440A_KEY,
                "mode={mode}: no NWDAF task on this gNB (is nwdaf_enabled set?); the Release \
                 Complete for ue_id={ue_id} carries no IE"
            );
            return None;
        };
        let (reply, answer) = tokio::sync::oneshot::channel();
        let asked = async {
            sixg.nwdaf_tx
                .send(crate::tasks::NwdafMessage::D440aRecommend {
                    ue_id,
                    predictor,
                    reply,
                })
                .await
                .map_err(|_| true)?;
            answer.await.map_err(|_| true)
        };
        let answer = match tokio::time::timeout(d440a::RECOMMEND_TIMEOUT, asked).await {
            Ok(Ok(rec)) => Some(rec),
            // The channel or the reply was dropped: no NWDAF task is running.
            Ok(Err(_)) => {
                nextgsim_demo::demo_log!(
                    warn,
                    D440A_KEY,
                    "mode={mode}: no NWDAF task running on this gNB (is nwdaf_enabled set?); \
                     the Release Complete for ue_id={ue_id} carries no IE"
                );
                None
            }
            Err(_) => {
                nextgsim_demo::demo_log!(
                    warn,
                    D440A_KEY,
                    "mode={mode}: the NWDAF task did not answer for ue_id={ue_id} within {} \
                     ms; the Release Complete carries no IE",
                    d440a::RECOMMEND_TIMEOUT.as_millis()
                );
                None
            }
        };
        answer.map(|rec| rec.paging_info(time_stayed))
    }

    /// Handles Initial NAS delivery from RRC (Initial UE Message)
    async fn handle_initial_nas_delivery(
        &mut self,
        ue_id: i32,
        pdu: OctetString,
        redcap: bool,
        rrc_establishment_cause: i64,
        registered_amf: Option<RegisteredAmf>,
        s_nssai_list: Vec<nextgsim_common::SNssai>,
    ) {
        debug!(
            "Initial NAS delivery: ue_id={}, cause={}, pdu_len={}, s_nssai_count={}",
            ue_id,
            rrc_establishment_cause,
            pdu.len(),
            s_nssai_list.len()
        );

        // The UE's requested S-NSSAI(s) (from RRCSetupComplete) drive slice-aware
        // AMF selection. Map the common S-NSSAI onto the NGAP type.
        let requested_nssai: Vec<SNssai> = s_nssai_list
            .iter()
            .map(|s| SNssai {
                sst: s.sst,
                sd: s.sd,
            })
            .collect();
        let serving_plmn = self.task_base.config.plmn.to_ran_octets();

        // Convert RRC establishment cause to NGAP value
        let rrc_cause = match rrc_establishment_cause {
            0 => RrcEstablishmentCauseValue::Emergency,
            1 => RrcEstablishmentCauseValue::HighPriorityAccess,
            2 => RrcEstablishmentCauseValue::MtAccess,
            3 => RrcEstablishmentCauseValue::MoSignalling,
            4 => RrcEstablishmentCauseValue::MoData,
            5 => RrcEstablishmentCauseValue::MoVoiceCall,
            6 => RrcEstablishmentCauseValue::MoVideoCall,
            7 => RrcEstablishmentCauseValue::MoSms,
            8 => RrcEstablishmentCauseValue::MpsHighPriorityAccess,
            9 => RrcEstablishmentCauseValue::McsHighPriorityAccess,
            CAUSE_NOT_AVAILABLE => RrcEstablishmentCauseValue::NotAvailable,
            _ => RrcEstablishmentCauseValue::MoSignalling, // Default
        };

        let new_ue = NewUe {
            plmn: serving_plmn,
            requested: &requested_nssai,
            registered: registered_amf.as_ref(),
            cause: rrc_cause,
        };
        // No UE context is created before this: one that is abandoned leaks a RAN
        // UE NGAP ID and a stream for a UE the AMF never heard of.
        let amf_id = match self.choose_amf(&new_ue) {
            AmfChoice::Selected(id) => id,
            AmfChoice::Overloaded => {
                // TS 38.413 §8.7.7.2: the connection is refused. The UE is told to
                // wait, so that it does not come back at once (#874).
                warn!(
                    "Initial UE Message for UE {ue_id} refused: the AMF is overloaded \
                     (TS 38.413 §8.7.7); releasing the RRC connection with a wait time of \
                     {OVERLOAD_WAIT_TIME_S} s"
                );
                self.send_an_release_and_wait(ue_id, Some(OVERLOAD_WAIT_TIME_S))
                    .await;
                return;
            }
            AmfChoice::NoAmf => {
                // The RRC connection this NAS arrived on can reach no core: release
                // it, so the UE sees its connection go and retries once a cell is
                // usable, instead of sitting on a connection that leads nowhere
                // (#336; TS 24.501 §5.6.1.7 l) / §5.5.1.2.7 on the UE side).
                warn!(
                    "No AMF available for UE {}; releasing its RRC connection",
                    ue_id
                );
                self.send_an_release(ue_id).await;
                return;
            }
        };

        // Create UE context
        let ran_ue_ngap_id = match self.create_ue_context(ue_id, amf_id).await {
            Some(id) => id,
            None => {
                error!("Failed to create UE context for UE {}", ue_id);
                return;
            }
        };

        // Get stream for this UE
        let stream = self
            .ue_contexts
            .get(&ue_id)
            .map(|ctx| ctx.stream_id)
            .unwrap_or(1); // Use stream 1 for UE-associated signaling

        let params = InitialUeMessageParams {
            ran_ue_ngap_id: ran_ue_ngap_id as u32,
            nas_pdu: pdu.data().to_vec(),
            user_location_info: cell_location(&self.task_base.config),
            rrc_establishment_cause: rrc_cause,
            five_g_s_tmsi: registered_amf.and_then(|amf| {
                Some(FiveGSTmsi {
                    amf_set_id: amf.amf_set_id,
                    amf_pointer: amf.amf_pointer,
                    five_g_tmsi: amf.tmsi?,
                })
            }),
            amf_set_id: None,
            ue_context_request: Some(UeContextRequestValue::Requested),
            // Only an INITIAL UE MESSAGE after a REROUTE NAS REQUEST carries the
            // Allowed NSSAI, which the AMF gave (TS 38.413 §8.6.1.2, §8.6.5.2)
            allowed_nssai: None,
            redcap,
        };

        match encode_initial_ue_message(&params) {
            Ok(bytes) => {
                info!(
                    "Sending Initial UE Message: ue_id={}, ran_ue_ngap_id={}, amf_id={}, stream={}, len={}",
                    ue_id, ran_ue_ngap_id, amf_id, stream, bytes.len()
                );
                self.send_ngap_ue_associated(amf_id, stream, bytes).await;
            }
            Err(e) => {
                error!("Failed to encode Initial UE Message: {}", e);
                // Clean up UE context on failure
                self.delete_ue_context(ue_id).await;
                return;
            }
        }

        // Notify GTP task of new UE context
        self.send_gtp_ue_context_update(ue_id, None).await;
    }

    /// Handles Uplink NAS delivery from RRC
    async fn handle_uplink_nas_delivery(&mut self, ue_id: i32, pdu: OctetString) {
        debug!(
            "Uplink NAS delivery: ue_id={}, pdu_len={}",
            ue_id,
            pdu.len()
        );

        let ctx = match self.ue_contexts.get(&ue_id) {
            Some(c) => c,
            None => {
                warn!("UE context not found for uplink NAS: ue_id={}", ue_id);
                return;
            }
        };

        let amf_ue_ngap_id = match ctx.amf_ue_ngap_id {
            Some(id) => id as u64,
            None => {
                warn!("AMF UE NGAP ID not set for UE {}", ue_id);
                return;
            }
        };

        let ran_ue_ngap_id = ctx.ran_ue_ngap_id as u32;
        let amf_ctx_id = ctx.amf_ctx_id;
        let stream = ctx.stream_id;

        let params = UplinkNasTransportParams {
            amf_ue_ngap_id,
            ran_ue_ngap_id,
            nas_pdu: pdu.data().to_vec(),
            user_location_info: cell_location(&self.task_base.config),
        };

        match encode_uplink_nas_transport(&params) {
            Ok(bytes) => {
                info!(
                    "Sending Uplink NAS Transport: ue_id={}, ran_ue_ngap_id={}, amf_ue_ngap_id={}, amf_ctx_id={}, stream={}, len={}",
                    ue_id, ran_ue_ngap_id, amf_ue_ngap_id, amf_ctx_id, stream, bytes.len()
                );
                self.send_ngap_ue_associated(amf_ctx_id, stream, bytes)
                    .await;
            }
            Err(e) => {
                error!("Failed to encode Uplink NAS Transport: {}", e);
            }
        }
    }

    /// Delivers downlink NAS to RRC
    #[allow(dead_code)]
    async fn deliver_downlink_nas(&mut self, ue_id: i32, pdu: OctetString) {
        let msg = RrcMessage::NasDelivery { ue_id, pdu };
        self.to_rrc.send(msg);
    }

    // ========================================================================
    // PDU Session Management
    // ========================================================================

    /// Handles PDU Session Resource Setup from AMF
    #[allow(dead_code)]
    async fn handle_pdu_session_setup(
        &mut self,
        ue_id: i32,
        psi: u8,
        qfi: Option<u8>,
        uplink_teid: u32,
        upf_address: std::net::IpAddr,
    ) {
        let downlink_teid = self.next_downlink_teid();

        // Add session to UE context
        if let Some(ctx) = self.ue_contexts.get_mut(&ue_id) {
            let session = NgapPduSession {
                psi,
                qfi,
                qos_flows: qfi.map(|qfi| QosFlow::new(qfi, None)).into_iter().collect(),
                uplink_teid,
                downlink_teid,
                upf_address,
                // No `SecurityIndication` reaches this path -- it adds a session
                // from a handover or a context transfer, not from a Setup Request --
                // so the local default applies and nothing is protected until an
                // SMF states a policy. Stated rather than inherited, because there
                // is no source session here to inherit from.
                up_security_policy: UpSecurityPolicy::locally_configured_default(),
                up_security: DrbSecurityDecision::default(),
                drbs: Vec::new(),
                drb_specs: Vec::new(),
            };
            ctx.add_pdu_session(session);
        }

        // Notify GTP task
        let resource = PduSessionResource {
            psi: psi as i32,
            qfi,
            // This path adds a session from a handover or context transfer and never
            // sees a `QosFlowSetupInfo`, so the only flow it can name is the default
            // one it was handed -- with no 5QI, since nothing told it one. Consistent
            // with the local security default the same function applies just above:
            // where no policy arrived, state the conservative one rather than invent.
            qos_flows: qfi.map(|qfi| QosFlow::new(qfi, None)).into_iter().collect(),
            session_ambr: None,
            // No `QosFlowLevelQosParameters` reach this path either, so no QoS
            // Monitoring Request does.
            qos_monitoring: Vec::new(),
            qos_flows_to_release: Vec::new(),
            uplink_teid,
            downlink_teid,
            upf_address,
        };

        let msg = GtpMessage::SessionCreate { ue_id, resource };
        if let Err(e) = self.task_base.gtp_tx.send(msg).await {
            error!("Failed to send PDU session create to GTP: {}", e);
        }

        info!(
            "PDU session setup: ue_id={}, psi={}, ul_teid={:08x}, dl_teid={:08x}",
            ue_id, psi, uplink_teid, downlink_teid
        );
    }

    /// Handles PDU Session Resource Release from AMF
    #[allow(dead_code)]
    async fn handle_pdu_session_release(&mut self, ue_id: i32, psi: u8) {
        // Remove session from UE context
        self.remove_session(ue_id, psi).await;

        // Notify GTP task
        let msg = GtpMessage::SessionRelease {
            ue_id,
            psi: psi as i32,
        };
        if let Err(e) = self.task_base.gtp_tx.send(msg).await {
            error!("Failed to send PDU session release to GTP: {}", e);
        }

        info!("PDU session release: ue_id={}, psi={}", ue_id, psi);
    }

    // ========================================================================
    // Radio Link Failure
    // ========================================================================

    /// The radio link of `ue_id` is lost for good (from RRC, #915): request the
    /// release of its context (TS 23.502 §4.2.6 step 1, TS 38.413 §8.3.2).
    ///
    /// A UE the AMF cannot name yet is released here, without a message to the AMF.
    /// So is one the AMF does not answer for: the request starts
    /// `GuardTimer::UeContextRelease`, and the loss of the association releases all
    /// its UEs.
    ///
    /// A source cell also stops hearing a UE that follows a HANDOVER COMMAND.
    /// TNGRELOCoverall already guards that UE, and its expiry requests the release.
    async fn handle_radio_link_failure(&mut self, ue_id: i32) {
        let Some(ctx) = self.ue_contexts.get_mut(&ue_id) else {
            warn!(
                "UE[{ue_id}]: radio link lost before it was known to the AMF; \
                 released in the gNB"
            );
            self.local_release_ue(ue_id).await;
            return;
        };
        if ctx.state == crate::ngap::UeState::Releasing {
            debug!("UE[{ue_id}]: radio link lost; its release is already requested");
            return;
        }
        if self
            .guard_timers
            .is_pending(GuardTimer::HandoverOverall { ue_id })
        {
            info!("UE[{ue_id}]: radio link lost during a handover; TNGRELOCoverall decides");
            return;
        }
        if self
            .guard_timers
            .is_pending(GuardTimer::HandoverPreparation { ue_id })
        {
            info!(
                "UE[{ue_id}]: radio link lost during a handover preparation; released if \
                 the preparation fails"
            );
            ctx.release_if_handover_fails = true;
            return;
        }
        match ctx.amf_ue_ngap_id {
            Some(_) => warn!("UE[{ue_id}]: radio link lost; requesting its release from the AMF"),
            None => warn!(
                "UE[{ue_id}]: radio link lost before the AMF gave it an id; released in the gNB"
            ),
        }
        self.handle_ue_context_release_request(ue_id, UeReleaseRequestCause::RadioLinkFailure)
            .await;
    }

    /// The handover preparation of `ue_id` failed or was cancelled, so the UE stays
    /// here: release it now if its radio link was lost meanwhile (#915).
    async fn release_if_lost_during_preparation(&mut self, ue_id: i32) {
        let lost = self
            .ue_contexts
            .get_mut(&ue_id)
            .is_some_and(|ctx| std::mem::take(&mut ctx.release_if_handover_fails));
        if lost {
            self.handle_radio_link_failure(ue_id).await;
        }
    }

    /// Handles UE Context Release Request (from App or RRC)
    /// Sends a PDU Session Resource Notify (TS 38.413 §8.3.5, issue #98).
    ///
    /// The conformant way for the gNB to tell the AMF that specific PDU session
    /// resources are released, or that specific QoS flows are no longer fulfilled,
    /// without the AMF having asked. Per-SESSION granularity, unlike
    /// `UE CONTEXT RELEASE REQUEST`, which tears down the whole UE context and so
    /// takes down sessions on unaffected UPFs with it.
    ///
    /// There is **no response message** for this procedure, so nothing is queued
    /// on a guard timer and no context state changes here. The gNB has already
    /// released whatever it is reporting; this tells the 5GC so the SMF and AMF
    /// stop believing otherwise. That also means delivery is best-effort: an AMF
    /// that is down when this is sent never learns, and there is no retry (see the
    /// ceiling in the spec).
    async fn send_pdu_session_resource_notify(
        &mut self,
        ue_id: i32,
        released_sessions: Vec<(u8, NotifyCause)>,
        notified_sessions: Vec<(u8, Vec<NotifiedQosFlow>)>,
    ) {
        let Some(ctx) = self.ue_contexts.get(&ue_id) else {
            warn!("UE context not found for PDU Session Resource Notify: ue_id={ue_id}");
            return;
        };
        let amf_ctx_id = ctx.amf_ctx_id;
        let ran_ue_ngap_id = ctx.ran_ue_ngap_id;
        let stream = ctx.stream_id;
        // The Notify is UE-associated and AMF-UE-NGAP-ID is MANDATORY, so a UE the
        // AMF has not yet given an ID cannot be the subject of one. Reported rather
        // than sent with a fabricated ID, which the AMF would fail to resolve.
        let Some(amf_ue_ngap_id) = ctx.amf_ue_ngap_id else {
            warn!(
                "Cannot send PDU Session Resource Notify for ue_id={ue_id}: no \
                 AMF-UE-NGAP-ID yet, and the IE is mandatory"
            );
            return;
        };

        let params = PduSessionResourceNotifyParams {
            amf_ue_ngap_id: amf_ue_ngap_id as u64,
            ran_ue_ngap_id: ran_ue_ngap_id as u32,
            notified_sessions: notified_sessions
                .into_iter()
                .map(|(pdu_session_id, notified_flows)| NotifiedSession {
                    pdu_session_id,
                    notified_flows,
                    // Per-flow release within a surviving session is not driven by
                    // any caller yet; the encoder supports it.
                    released_flows: Vec::new(),
                })
                .collect(),
            released_sessions: released_sessions
                .into_iter()
                .map(|(pdu_session_id, cause)| ReleasedSession {
                    pdu_session_id,
                    cause,
                })
                .collect(),
        };

        match encode_pdu_session_resource_notify(&params) {
            Ok(bytes) => {
                info!(
                    "Sending PDU Session Resource Notify: ue_id={ue_id}, \
                     ran_ue_ngap_id={ran_ue_ngap_id}, amf_ue_ngap_id={amf_ue_ngap_id}, \
                     released={}, notified={}",
                    params.released_sessions.len(),
                    params.notified_sessions.len()
                );
                self.send_ngap_ue_associated(amf_ctx_id, stream, bytes)
                    .await;
            }
            // The encoder refuses a Notify that reports nothing, which is a caller
            // bug rather than a peer problem -- so it is logged and dropped rather
            // than escalated.
            Err(e) => error!("Failed to encode PDU Session Resource Notify: {e}"),
        }
    }

    /// Release what is left of PDU sessions that this gNB lost: the entry in the UE
    /// context, the DRBs at the UE and, should it have been set up again meanwhile,
    /// the GTP session (#888).
    ///
    /// The PDU SESSION RESOURCE NOTIFY says that they are released (TS 38.413
    /// §8.2.4.2), so they must be: with its DRBs in place the UE sent on into a
    /// session that has no tunnel, and a later modify, path switch or handover still
    /// named it. The release of its DRBs also tells the UE's NAS that the user plane
    /// is gone (TS 24.501 §5.6.1.1 NOTE 1).
    async fn release_lost_sessions(&mut self, ue_id: i32, lost: &[(u8, NotifyCause)]) {
        let mut sessions = Vec::new();
        for (psi, _) in lost {
            sessions.extend(self.remove_session(ue_id, *psi).await);
        }
        for session in &sessions {
            let msg = GtpMessage::SessionRelease {
                ue_id,
                psi: i32::from(session.psi),
            };
            if let Err(e) = self.task_base.gtp_tx.send(msg).await {
                error!("Failed to send SessionRelease to GTP: {}", e);
            }
        }
        let drbs: Vec<(u8, u8)> = sessions.into_iter().flat_map(|s| s.drbs).collect();
        if !drbs.is_empty() {
            self.send_drb_release(ue_id, &drbs, None).await;
        }
    }

    async fn handle_ue_context_release_request(
        &mut self,
        ue_id: i32,
        cause: UeReleaseRequestCause,
    ) {
        info!(
            "UE context release request: ue_id={}, cause={:?}",
            ue_id, cause
        );

        let ctx = match self.ue_contexts.get(&ue_id) {
            Some(c) => c,
            None => {
                warn!("UE context not found for release: ue_id={}", ue_id);
                return;
            }
        };

        let amf_ctx_id = ctx.amf_ctx_id;
        let ran_ue_ngap_id = ctx.ran_ue_ngap_id;
        let amf_ue_ngap_id = ctx.amf_ue_ngap_id;
        let stream = ctx.stream_id;

        // Send UE Context Release Request to AMF if we have the AMF UE NGAP ID
        if let Some(amf_id) = amf_ue_ngap_id {
            // TS 23.502 §4.2.6 step 1 / TS 38.413 §9.2.2.4: list the UE's PDU
            // sessions so the AMF releases their user plane too. Sorted so the
            // wire form is deterministic.
            let mut pdu_session_ids: Vec<u8> = ctx.pdu_sessions.keys().copied().collect();
            pdu_session_ids.sort_unstable();
            let params = UeContextReleaseRequestParams {
                amf_ue_ngap_id: amf_id as u64,
                ran_ue_ngap_id: ran_ue_ngap_id as u32,
                pdu_session_ids,
                cause: release_request_cause(cause),
            };

            match encode_ue_context_release_request(&params) {
                Ok(bytes) => {
                    info!(
                        "Sending UE Context Release Request: ue_id={}, ran_ue_ngap_id={}, amf_ue_ngap_id={}, amf_ctx_id={}, cause={:?}",
                        ue_id, ran_ue_ngap_id, amf_id, amf_ctx_id, cause
                    );
                    self.send_ngap_ue_associated(amf_ctx_id, stream, bytes)
                        .await;

                    // Keep the context in Releasing state; cleanup happens when the
                    // AMF answers with UE Context Release Command -- or when
                    // TNGRELOCoverall expires, which is what stops "waiting for the
                    // AMF" from meaning "forever" (TS 38.413 §8.3.3.4).
                    if let Some(ctx) = self.ue_contexts.get_mut(&ue_id) {
                        ctx.on_context_release();
                    }
                    let overall =
                        Duration::from_secs(self.task_base.config.ngap_tngreloc_overall_secs);
                    self.guard_timers.start(
                        Instant::now(),
                        overall,
                        GuardTimer::UeContextRelease { ue_id },
                    );
                    return;
                }
                Err(e) => {
                    error!("Failed to encode UE Context Release Request: {}", e);
                    // Fall through to local cleanup
                }
            }
        } else {
            info!(
                "UE context release without AMF UE NGAP ID: ue_id={}, ran_ue_ngap_id={}",
                ue_id, ran_ue_ngap_id
            );
        }

        // Local cleanup (no AMF association for this UE, or encoding failed).
        self.local_release_ue(ue_id).await;
    }

    /// Locally release a UE's NG-associated resources without sending any further
    /// NGAP message to the AMF: delete the NGAP UE context, tell RRC to release
    /// the access-network resources, and tell GTP-U to tear down the bearers.
    ///
    /// Used for AMF-less release, and for local release on a received ERROR
    /// INDICATION (TS 38.413 §10.6, Handling of AP ID) — where echoing another
    /// NGAP message back to the AMF would be wrong.
    async fn local_release_ue(&mut self, ue_id: i32) {
        self.delete_ue_context(ue_id).await;
        self.send_an_release(ue_id).await;
        let msg = GtpMessage::UeContextRelease { ue_id };
        if let Err(e) = self.task_base.gtp_tx.send(msg).await {
            error!("Failed to send UE context release to GTP: {}", e);
        }
    }

    /// Handle an inbound ERROR INDICATION (TS 38.413 §8.7.5).
    ///
    /// It is processed locally and never answered with another one, which could go on
    /// for ever.
    ///
    /// The UE connection is released only when the cause says that the AMF does not
    /// know an AP ID or found it inconsistent (§10.6, #880). The erroneous ID is then
    /// the one that the AMF names: its own ID when it is unknown there, this gNB's ID
    /// when it is inconsistent. With any other cause the connection stays, and a
    /// procedure of this gNB that waits for an answer ends as failed.
    async fn handle_error_indication(&mut self, amf_id: i32, err_ind: ErrorIndicationData) {
        use nextgsim_ngap::codec::generated::{
            ID_HANDOVER_CANCEL, ID_HANDOVER_PREPARATION, ID_PATH_SWITCH_REQUEST,
        };

        let (amf_ue, ran_ue) = (err_ind.amf_ue_ngap_id, err_ind.ran_ue_ngap_id);
        warn!(
            "Received ERROR INDICATION from AMF[{amf_id}]: amf_ue_ngap_id={amf_ue:?}, \
             ran_ue_ngap_id={ran_ue:?}, cause={:?}, diagnostics={:?}",
            err_ind.cause, err_ind.criticality_diagnostics
        );

        let associations = self.associations_of_same_amf(amf_id);
        let by_ran_id: Vec<i32> = ran_ue
            .and_then(|id| self.find_ue_by_ran_id(id.into()))
            .filter(|ctx| associations.contains(&ctx.amf_ctx_id))
            .map(|ctx| ctx.ue_id)
            .into_iter()
            .collect();
        let by_amf_id = amf_ue.map_or_else(Vec::new, |id| self.ues_with_amf_id(amf_id, id));
        let erroneous = match err_ind.cause {
            Some(NgSetupFailureCause::RadioNetwork(RadioNetworkCause::UnknownLocalUeNgapId)) => {
                Some(if amf_ue.is_some() {
                    by_amf_id
                } else {
                    by_ran_id.clone()
                })
            }
            Some(NgSetupFailureCause::RadioNetwork(
                RadioNetworkCause::InconsistentRemoteUeNgapId,
            )) => Some(if ran_ue.is_some() {
                by_ran_id.clone()
            } else {
                by_amf_id
            }),
            _ => None,
        };
        if let Some(ue_ids) = erroneous {
            for ue_id in ue_ids {
                warn!("UE[{ue_id}]: the AMF does not know its connection; released locally");
                self.local_release_ue(ue_id).await;
            }
            return;
        }

        let Some(&ue_id) = by_ran_id.first() else {
            return;
        };
        match err_ind
            .criticality_diagnostics
            .and_then(|d| d.procedure_code)
        {
            Some(ID_HANDOVER_PREPARATION)
                if self
                    .guard_timers
                    .cancel(GuardTimer::HandoverPreparation { ue_id }) =>
            {
                self.end_failed_preparation(ue_id, "ERROR INDICATION for HANDOVER REQUIRED")
                    .await;
            }
            Some(ID_HANDOVER_CANCEL) => self.finish_handover_cancel(ue_id).await,
            Some(ID_PATH_SWITCH_REQUEST) => {
                self.handle_ue_context_release_request(ue_id, UeReleaseRequestCause::RanOriginated)
                    .await;
            }
            _ => {}
        }
    }

    // ========================================================================
    // UE radio capability and RACS (TS 38.413 §8.14, TS 23.501 §5.4.4.1a)
    // ========================================================================

    /// Settle where this UE's radio capability comes from.
    ///
    /// * `capability` given (the UE Radio Capability IE): use it, and if an ID came
    ///   with it, remember the pair in the RACS cache.
    /// * only `id` given: a cache hit is used at once; a miss starts UE Radio
    ///   Capability ID Mapping toward `amf_id` (TS 38.413 §8.14.3), one request per
    ///   ID however many UEs wait on it.
    /// * neither: when `enquire_if_absent` (the Initial Context Setup case,
    ///   §8.3.1.2) and the gNB holds no capability for the UE, ask the UE.
    ///
    /// `refresh` resolves an ID even when the UE already has a capability: the AMF
    /// sent a *different* ID than the one the held capability was learned under
    /// (UE Context Modification, TS 38.413 §8.3.4.2), so the held one may be stale.
    /// It stays in use until the new one is known.
    async fn resolve_ue_radio_capability(
        &mut self,
        amf_id: i32,
        ue_id: i32,
        capability: Option<Vec<u8>>,
        id: Option<Vec<u8>>,
        enquire_if_absent: bool,
        refresh: bool,
    ) {
        let plmn = self.task_base.config.plmn.to_ran_octets();
        let Some(ctx) = self.ue_contexts.get_mut(&ue_id) else {
            return;
        };
        if id.is_some() {
            ctx.ue_radio_capability_id = id.clone();
        }
        let already_known = ctx.ue_radio_capability.is_some();

        if let Some(cap) = capability {
            if let Some(id) = id {
                self.racs_cache.insert((plmn, id), cap.clone());
            }
            self.apply_ue_radio_capability(ue_id, cap).await;
            return;
        }

        if let Some(id) = id {
            if already_known && !refresh {
                return;
            }
            if let Some(cap) = self.racs_cache.get(&(plmn, id.clone())) {
                info!("UE[{ue_id}]: UE Radio Capability ID resolved from the RACS cache");
                self.apply_ue_radio_capability(ue_id, cap).await;
                return;
            }
            let first = !self.racs_pending.contains_key(&id);
            let waiters = self.racs_pending.entry(id.clone()).or_default();
            if !waiters.contains(&ue_id) {
                waiters.push(ue_id);
            }
            self.guard_timers.start(
                Instant::now(),
                Duration::from_secs(super::racs::RACS_MAPPING_TIMEOUT_SECS),
                GuardTimer::RacsMapping { ue_id },
            );
            if first {
                match nextgsim_ngap::procedures::ue_radio_capability::encode_ue_radio_capability_id_mapping_request(&id) {
                    Ok(bytes) => {
                        info!(
                            "UE[{ue_id}]: UE Radio Capability ID not cached; sending UE RADIO \
                             CAPABILITY ID MAPPING REQUEST to AMF[{amf_id}] (TS 38.413 §8.14.3)"
                        );
                        // Non-UE-associated signalling (§8.14.3.1): stream 0.
                        self.send_ngap_non_ue(amf_id, 0, bytes).await;
                    }
                    Err(e) => error!("Failed to encode UE Radio Capability ID Mapping Request: {e}"),
                }
            }
            return;
        }

        if enquire_if_absent && !already_known {
            self.to_rrc.send(RrcMessage::UeCapabilityEnquiry { ue_id });
        }
    }

    /// Store `capability` on the UE and hand it to RRC, which applies it exactly as
    /// it would a `UECapabilityInformation` from the UE.
    async fn apply_ue_radio_capability(&mut self, ue_id: i32, capability: Vec<u8>) {
        if let Some(ctx) = self.ue_contexts.get_mut(&ue_id) {
            ctx.ue_radio_capability = Some(capability.clone());
        }
        self.answer_capability_check(ue_id).await;
        self.to_rrc.send(RrcMessage::UeRadioCapability {
            ue_id,
            ue_radio_capability: capability,
        });
    }

    /// A UE RADIO CAPABILITY ID MAPPING RESPONSE (TS 38.413 §8.14.3.2): cache the
    /// mapping and give it to every UE waiting on that ID.
    async fn handle_ue_radio_capability_id_mapping_response(
        &mut self,
        mapping: nextgsim_ngap::procedures::ue_radio_capability::UeRadioCapabilityIdMappingResponseData,
    ) {
        let plmn = self.task_base.config.plmn.to_ran_octets();
        self.racs_cache.insert(
            (plmn, mapping.ue_radio_capability_id.clone()),
            mapping.ue_radio_capability.clone(),
        );
        let waiters = self
            .racs_pending
            .remove(&mapping.ue_radio_capability_id)
            .unwrap_or_default();
        info!(
            "UE RADIO CAPABILITY ID MAPPING RESPONSE: cached, {} UE(s) waiting",
            waiters.len()
        );
        for ue_id in waiters {
            self.guard_timers.cancel(GuardTimer::RacsMapping { ue_id });
            let needs = self
                .ue_contexts
                .get(&ue_id)
                .is_some_and(|c| c.ue_radio_capability.is_none());
            if needs {
                self.apply_ue_radio_capability(ue_id, mapping.ue_radio_capability.clone())
                    .await;
            }
        }
    }

    /// Drop `ue_id` from every outstanding RACS mapping and cancel its timer.
    fn forget_racs_waiter(&mut self, ue_id: i32) {
        self.guard_timers.cancel(GuardTimer::RacsMapping { ue_id });
        self.racs_pending.retain(|_, waiters| {
            waiters.retain(|w| *w != ue_id);
            !waiters.is_empty()
        });
    }

    /// Answer the UE Radio Capability Check waiting on `ue_id`, if any, from the
    /// capability the UE context now holds (TS 38.413 §8.14.2.2).
    async fn answer_capability_check(&mut self, ue_id: i32) {
        let Some(check) = self.capability_checks.remove(&ue_id) else {
            return;
        };
        self.guard_timers
            .cancel(GuardTimer::RadioCapabilityCheck { ue_id });
        let capability = self
            .ue_contexts
            .get(&ue_id)
            .and_then(|c| c.ue_radio_capability.clone());
        self.send_capability_check_response(&check, capability.as_deref())
            .await;
    }

    /// Send a UE RADIO CAPABILITY CHECK RESPONSE whose IMS Voice Support Indicator is
    /// derived from `capability` and this gNB's IMS voice configuration. No capability
    /// means "not-supported": nothing shows the UE can do IMS voice over NR.
    async fn send_capability_check_response(
        &mut self,
        check: &PendingCapabilityCheck,
        capability: Option<&[u8]>,
    ) {
        let supported = capability.is_some_and(|cap| {
            super::racs::ims_voice_compatible(self.task_base.config.ims_voice_over_nr, cap)
        });
        let data =
            nextgsim_ngap::procedures::ue_radio_capability::UeRadioCapabilityCheckResponseData {
                amf_ue_ngap_id: check.amf_ue_ngap_id,
                ran_ue_ngap_id: check.ran_ue_ngap_id,
                ims_voice_supported: supported,
            };
        match nextgsim_ngap::procedures::ue_radio_capability::encode_ue_radio_capability_check_response(&data) {
            Ok(bytes) => {
                let bytes = match &check.diagnostics {
                    Some(diagnostics) => super::unknown_ies::with_criticality_diagnostics(
                        &bytes,
                        nextgsim_ngap::codec::generated::ID_UE_RADIO_CAPABILITY_CHECK,
                        diagnostics,
                    )
                    .unwrap_or(bytes),
                    None => bytes,
                };
                info!(
                    "RAN-UE-NGAP-ID {}: UE RADIO CAPABILITY CHECK RESPONSE, IMS voice {} \
                     (TS 38.413 §8.14.2)",
                    check.ran_ue_ngap_id,
                    if supported { "supported" } else { "not supported" }
                );
                self.send_ngap_ue_associated(check.amf_id, check.stream, bytes)
                    .await;
            }
            Err(e) => error!("Failed to encode UE Radio Capability Check Response: {e}"),
        }
    }

    /// UE RADIO CAPABILITY CHECK REQUEST (TS 38.413 §8.14.2.2): decide whether the UE
    /// radio capabilities are compatible with this network's IMS voice configuration.
    ///
    /// * The UE Radio Capability IE, when present, is what the decision uses.
    /// * Otherwise the UE Radio Capability ID is resolved (RACS cache, else UE Radio
    ///   Capability ID Mapping) and the answer waits for it.
    /// * With neither, a capability the gNB already holds is used; failing that the
    ///   gNB retrieves it from the UE and sends it in a UE Radio Capability Info
    ///   Indication ("Interactions with UE Radio Capability Info Indication").
    ///
    /// §8.14.2.3 makes the procedure unconditionally successful, so a wait that never
    /// ends is bounded by `GuardTimer::RadioCapabilityCheck` and then answered.
    async fn handle_ue_radio_capability_check_request(
        &mut self,
        amf_id: i32,
        stream: u16,
        req: nextgsim_ngap::procedures::ue_radio_capability::UeRadioCapabilityCheckRequestData,
    ) {
        let check = PendingCapabilityCheck {
            amf_id,
            stream,
            amf_ue_ngap_id: req.amf_ue_ngap_id,
            ran_ue_ngap_id: req.ran_ue_ngap_id,
            diagnostics: None,
        };
        let Some(ue_id) = self
            .find_ue_by_ran_id(i64::from(req.ran_ue_ngap_id))
            .map(|c| c.ue_id)
        else {
            // `check_ap_ids` has answered it
            warn!(
                "UE Radio Capability Check for unknown RAN-UE-NGAP-ID {}",
                req.ran_ue_ngap_id
            );
            return;
        };
        if let Some(ctx) = self.ue_contexts.get_mut(&ue_id) {
            if ctx.amf_ue_ngap_id.is_none() {
                // §8.14.2.2: the request may establish the UE-associated connection.
                ctx.amf_ue_ngap_id = Some(req.amf_ue_ngap_id as i64);
            }
        }

        if let Some(cap) = req.ue_radio_capability.as_deref() {
            if let Some(id) = req.ue_radio_capability_id.clone() {
                let plmn = self.task_base.config.plmn.to_ran_octets();
                self.racs_cache.insert((plmn, id), cap.to_vec());
            }
            self.send_capability_check_response(&check, Some(cap)).await;
            return;
        }

        let held = self
            .ue_contexts
            .get(&ue_id)
            .and_then(|c| c.ue_radio_capability.clone());
        let held_id = self
            .ue_contexts
            .get(&ue_id)
            .and_then(|c| c.ue_radio_capability_id.clone());
        let id_is_new =
            req.ue_radio_capability_id.is_some() && req.ue_radio_capability_id != held_id;
        if let (Some(cap), false) = (held.as_deref(), id_is_new) {
            self.send_capability_check_response(&check, Some(cap)).await;
            return;
        }

        // Wait for the capability: by ID (cache / mapping) or from the UE. A
        // §10.3.4.2 report owed to the response waits with it.
        let mut check = check;
        {
            let mut pending = self.pending_notify_lock();
            if pending.as_ref().is_some_and(|p| {
                p.procedure_code == nextgsim_ngap::codec::generated::ID_UE_RADIO_CAPABILITY_CHECK
            }) {
                check.diagnostics = pending.take().map(|p| p.diagnostics);
            }
        }
        self.capability_checks.insert(ue_id, check);
        self.guard_timers.start(
            Instant::now(),
            Duration::from_secs(super::racs::RADIO_CAPABILITY_CHECK_TIMEOUT_SECS),
            GuardTimer::RadioCapabilityCheck { ue_id },
        );
        if req.ue_radio_capability_id.is_some() {
            self.resolve_ue_radio_capability(
                amf_id,
                ue_id,
                None,
                req.ue_radio_capability_id,
                false,
                true,
            )
            .await;
        } else {
            info!(
                "UE[{ue_id}]: UE Radio Capability Check with no capability held; \
                 retrieving it from the UE (TS 38.413 §8.14.2.2)"
            );
            self.to_rrc.send(RrcMessage::UeCapabilityEnquiry { ue_id });
        }
    }

    /// The UE answered a capability enquiry: store the capability and report it to
    /// the AMF in a UE RADIO CAPABILITY INFO INDICATION (TS 38.413 §8.14.1).
    async fn report_ue_radio_capability(&mut self, ue_id: i32, capability: Vec<u8>) {
        let Some(ctx) = self.ue_contexts.get_mut(&ue_id) else {
            return;
        };
        ctx.ue_radio_capability = Some(capability.clone());
        // A UE Radio Capability Check waiting on this UE can be answered now; the
        // Info Indication below is sent regardless (TS 38.413 §8.14.2.2).
        self.answer_capability_check(ue_id).await;
        let Some(ctx) = self.ue_contexts.get_mut(&ue_id) else {
            return;
        };
        let Some(amf_ue_ngap_id) = ctx.amf_ue_ngap_id else {
            debug!("UE[{ue_id}]: capability stored; no AMF UE NGAP ID yet, nothing to report");
            return;
        };
        let (amf_id, stream, ran_ue_ngap_id) = (ctx.amf_ctx_id, ctx.stream_id, ctx.ran_ue_ngap_id);
        let data =
            nextgsim_ngap::procedures::ue_radio_capability::UeRadioCapabilityInfoIndicationData {
                amf_ue_ngap_id: amf_ue_ngap_id as u64,
                ran_ue_ngap_id: ran_ue_ngap_id as u32,
                ue_radio_capability: capability,
            };
        match nextgsim_ngap::procedures::ue_radio_capability::encode_ue_radio_capability_info_indication(&data) {
            Ok(bytes) => {
                info!("UE[{ue_id}]: sending UE RADIO CAPABILITY INFO INDICATION (TS 38.413 §8.14.1)");
                self.send_ngap_ue_associated(amf_id, stream, bytes).await;
            }
            Err(e) => error!("Failed to encode UE Radio Capability Info Indication: {e}"),
        }
    }

    // ========================================================================
    // NGAP guard timers (TS 38.413 §8.3.3.4, §8.4.1.2, §8.7.1.3)
    // ========================================================================

    /// Act on every guard timer due at `now`.
    ///
    /// `now` is a parameter so the whole expiry path is testable without sleeping; the
    /// run loop passes `Instant::now()`.
    async fn process_expired_guard_timers(&mut self, now: Instant) {
        for timer in self.guard_timers.expired(now) {
            match timer {
                GuardTimer::UeContextRelease { ue_id } => {
                    // TS 38.413 §8.3.3.4: the AMF never answered the UE Context Release
                    // Request. Release locally rather than leave the context in
                    // `Releasing` forever -- every one that stays holds a
                    // RAN-UE-NGAP-ID, and the id space is finite.
                    warn!(
                        "TNGRELOCoverall expired for UE[{ue_id}]: no UE Context Release \
                         Command from the AMF, releasing locally"
                    );
                    self.local_release_ue(ue_id).await;
                }
                GuardTimer::HandoverPreparation { ue_id } => {
                    // TS 38.413 §8.4.1.2: on expiry the source cancels the preparation.
                    // Cancelling means SENDING Handover Cancel (§8.4.5), not just
                    // dropping the wait: the AMF and the target may already hold
                    // resources for this handover, and only the cancel releases them.
                    // `encode_handover_cancel` existed in nextgsim-ngap with no
                    // production caller -- this is it.
                    warn!(
                        "TNGRELOCprep expired for UE[{ue_id}]: cancelling handover \
                         preparation, UE stays on the source cell"
                    );
                    self.send_handover_cancel(ue_id, RadioNetworkCause::TngrelocPrepExpiry)
                        .await;
                    #[cfg(feature = "demo-d442s-sense-to-connect")]
                    self.d442s_outcome(
                        ue_id,
                        crate::sensing_hints::Outcome::Failed("tngrelocprep-expiry".into()),
                    );
                    self.end_failed_preparation(
                        ue_id,
                        "TNGRELOCprep expired; HANDOVER CANCEL sent",
                    )
                    .await;
                }
                GuardTimer::HandoverCancelAck { ue_id } => {
                    // §8.4.5.4: a missing acknowledge counts as received
                    debug!("UE[{ue_id}]: no HANDOVER CANCEL ACKNOWLEDGE");
                    self.finish_handover_cancel(ue_id).await;
                }
                GuardTimer::HandoverOverall { ue_id } => {
                    self.on_handover_overall_expiry(ue_id).await;
                }
                GuardTimer::RacsMapping { ue_id } => {
                    // TS 38.413 §8.14.3 has no unsuccessful outcome, so an AMF that
                    // cannot (or does not) map the ID simply never answers. Stop
                    // waiting and, as an implementation choice, retrieve the
                    // capability from the UE instead (TS 38.331 §5.6.1), which is
                    // always available to the network once AS security is active.
                    self.forget_racs_waiter(ue_id);
                    let has_capability = self
                        .ue_contexts
                        .get(&ue_id)
                        .is_some_and(|c| c.ue_radio_capability.is_some());
                    if self.ue_contexts.contains_key(&ue_id) && !has_capability {
                        warn!(
                            "UE[{ue_id}]: no UE RADIO CAPABILITY ID MAPPING RESPONSE \
                             within {}s; retrieving the capability from the UE",
                            super::racs::RACS_MAPPING_TIMEOUT_SECS
                        );
                        self.to_rrc.send(RrcMessage::UeCapabilityEnquiry { ue_id });
                    }
                }
                GuardTimer::RadioCapabilityCheck { ue_id } => {
                    // §8.14.2 has no unsuccessful outcome: answer with whatever the
                    // gNB holds rather than leave the AMF waiting.
                    if let Some(check) = self.capability_checks.remove(&ue_id) {
                        warn!(
                            "UE[{ue_id}]: UE radio capability not obtained within {}s; \
                             answering the UE Radio Capability Check with what is held",
                            super::racs::RADIO_CAPABILITY_CHECK_TIMEOUT_SECS
                        );
                        let capability = self
                            .ue_contexts
                            .get(&ue_id)
                            .and_then(|c| c.ue_radio_capability.clone());
                        self.send_capability_check_response(&check, capability.as_deref())
                            .await;
                    }
                }
                GuardTimer::NgSetupRetry { amf_id } => {
                    // TS 38.413 §8.7.1.3: the wait (Time to Wait, or this gNB's
                    // backoff) has elapsed, so NG Setup may be re-initiated.
                    // Only from `Connected`: the association is up and no NG Setup
                    // is in flight or done. Anything else means the retry is stale
                    // -- the association went down (its re-up sends NG Setup), or
                    // already re-sent it -- and acting on it would send a duplicate
                    // NG Setup Request (#312).
                    match self.amf_contexts.get(&amf_id).map(|c| c.state) {
                        Some(AmfState::Connected) => {
                            info!("NG Setup retry wait elapsed, re-initiating NG Setup toward AMF {amf_id}");
                            self.start_association(amf_id).await;
                        }
                        Some(state) => {
                            debug!(
                                "NG Setup retry for AMF {amf_id} dropped: AMF is {state}, \
                                 not waiting for a retry"
                            );
                        }
                        None => {
                            debug!(
                                "NG Setup retry for AMF {amf_id}, which is no longer \
                                 configured; no retry"
                            );
                        }
                    }
                }
                GuardTimer::NgRemovalResponse { amf_id } => {
                    warn!(
                        "AMF[{amf_id}] does not answer the NG Removal Request: the NG \
                         interface stays"
                    );
                }
                GuardTimer::NgSetupResponse { amf_id } => {
                    // TS 38.413 defines no NG Setup response timer and says nothing
                    // about an unanswered NG SETUP REQUEST (§8.7.1.4 covers only the
                    // AMF's rejections). The gNB re-sends an identical request, by
                    // analogy with §8.7.2.4, which allows re-initiating an
                    // unanswered RAN Configuration Update "provided that the content
                    // of the new ... message is identical". The request is rebuilt
                    // from the same configuration, so it is. Retried after the
                    // backoff, as for a failure without Time to Wait.
                    let waiting = self.amf_contexts.get(&amf_id).is_some_and(|c| {
                        matches!(
                            c.state,
                            AmfState::WaitingNgSetup | AmfState::WaitingAssociation
                        )
                    });
                    if waiting {
                        if let Some(ctx) = self.amf_contexts.get_mut(&amf_id) {
                            ctx.on_ng_setup_attempt_failed();
                        }
                        let wait = self.ng_setup_backoff(amf_id);
                        warn!(
                            "No answer from AMF {amf_id} to the first message within {:?}; \
                             sending it again in {wait:?}",
                            NG_SETUP_RESPONSE_TIMEOUT
                        );
                        self.guard_timers
                            .start(now, wait, GuardTimer::NgSetupRetry { amf_id });
                    }
                }
            }
        }
    }

    /// Send Handover Cancel for `ue_id` (TS 38.413 §8.4.5) with `cause`.
    ///
    /// On TNGRELOCprep expiry the cause is `tNGRELOCprep-expiry`, which is the value
    /// TS 38.413 defines for exactly this: a preparation the source abandoned
    /// because its own supervision timer ran out. (`tNGRELOCoverall-expiry` is the
    /// sibling value and belongs to the other timer, so using it there would
    /// misreport which one fired.) A HANDOVER COMMAND whose container carries no
    /// usable RRC HandoverCommand is cancelled with
    /// `ho-failure-in-target-5GC-ngran-node-or-target-system`: what the target
    /// returned cannot be executed (#560 review). One this gNB's own RRC task
    /// cannot take is cancelled with `unspecified`: the fault is not the
    /// target's (#570).
    async fn send_handover_cancel(&mut self, ue_id: i32, cause: RadioNetworkCause) {
        let Some(ctx) = self.ue_contexts.get(&ue_id) else {
            debug!("Handover Cancel for UE[{ue_id}]: the context is already gone");
            return;
        };
        let (Some(amf_ue_ngap_id), ran_ue_ngap_id, amf_ctx_id, stream) = (
            ctx.amf_ue_ngap_id,
            ctx.ran_ue_ngap_id,
            ctx.amf_ctx_id,
            ctx.stream_id,
        ) else {
            // Without an AMF UE NGAP ID there is no UE-associated signalling connection
            // to cancel on, and the IE is mandatory.
            warn!(
                "Handover Cancel for UE[{ue_id}] skipped: no AMF UE NGAP ID, so the \
                 mandatory IE cannot be filled"
            );
            return;
        };

        #[cfg(feature = "nextgsim-nkef")]
        self.offer_to_nkef(ue_id, crate::nkef::live::Event::HandoverCancelled);
        let params = HandoverCancelParams {
            amf_ue_ngap_id: amf_ue_ngap_id as u64,
            ran_ue_ngap_id: ran_ue_ngap_id as u32,
            cause: HandoverCause::RadioNetwork(cause),
        };
        match encode_handover_cancel(&params) {
            Ok(bytes) => {
                self.send_ngap_ue_associated(amf_ctx_id, stream, bytes)
                    .await;
                self.guard_timers.start(
                    Instant::now(),
                    HANDOVER_CANCEL_ACK_TIMEOUT,
                    GuardTimer::HandoverCancelAck { ue_id },
                );
                info!(
                    "Sent Handover Cancel: ue_id={ue_id}, ran_ue_ngap_id={ran_ue_ngap_id}, \
                     cause={cause:?}"
                );
            }
            Err(e) => error!("Failed to encode Handover Cancel for UE[{ue_id}]: {e}"),
        }
    }

    /// The handover preparation of `ue_id` ended without a handover, and the UE stays
    /// here: say so to the agent that asked for it, and release the UE if its radio
    /// link was lost meanwhile. The caller has stopped TNGRELOCprep.
    async fn end_failed_preparation(&mut self, ue_id: i32, why: &str) {
        if let Some(intent) = self.agent_handover_intents.remove(&ue_id) {
            self.report_agent_actuation(intent, ue_id, false, true, why.to_string());
        }
        self.release_if_lost_during_preparation(ue_id).await;
    }

    /// The Handover Cancel procedure of `ue_id` is over: carry out the session
    /// requests that waited for it, in their order (TS 38.413 §8.4.1.2).
    async fn finish_handover_cancel(&mut self, ue_id: i32) {
        self.guard_timers
            .cancel(GuardTimer::HandoverCancelAck { ue_id });
        for held in self
            .held_session_requests
            .remove(&ue_id)
            .unwrap_or_default()
        {
            self.carry_out_session_request(held).await;
        }
    }

    /// A PDU session procedure of the AMF. During a handover preparation the target
    /// would not learn of the change, so the preparation is cancelled first, and the
    /// procedure goes on after that (TS 38.413 §8.4.1.2, #883). The other option of
    /// that clause, to refuse the procedure, loses the change with an SMF that does
    /// not repeat it, and a release cannot be refused.
    async fn handle_session_request(&mut self, held: HeldSessionRequest) {
        let ue_id = self
            .find_ue_by_ran_id(held.request.ran_ue_ngap_id().into())
            .map(|ctx| ctx.ue_id);
        if let Some(ue_id) = ue_id {
            if self
                .guard_timers
                .cancel(GuardTimer::HandoverPreparation { ue_id })
            {
                warn!(
                    "UE[{ue_id}]: PDU session procedure during a handover preparation; the \
                     handover is cancelled"
                );
                self.send_handover_cancel(ue_id, RadioNetworkCause::InteractionWithOtherProcedure)
                    .await;
                #[cfg(feature = "demo-d442s-sense-to-connect")]
                self.d442s_outcome(
                    ue_id,
                    crate::sensing_hints::Outcome::Failed(
                        "interaction-with-other-procedure".into(),
                    ),
                );
                self.end_failed_preparation(ue_id, "PDU session procedure; HANDOVER CANCEL sent")
                    .await;
            }
            if self
                .guard_timers
                .is_pending(GuardTimer::HandoverCancelAck { ue_id })
            {
                self.held_session_requests
                    .entry(ue_id)
                    .or_default()
                    .push(held);
                return;
            }
        }
        self.carry_out_session_request(held).await;
    }

    async fn carry_out_session_request(&mut self, held: HeldSessionRequest) {
        let HeldSessionRequest {
            amf_id,
            stream,
            request,
        } = held;
        match request {
            SessionRequest::Setup(req) => {
                self.handle_pdu_session_resource_setup(amf_id, stream, req)
                    .await;
            }
            SessionRequest::Modify(req) => {
                self.handle_pdu_session_resource_modify(amf_id, stream, req)
                    .await;
            }
            SessionRequest::Release(cmd) => {
                self.handle_pdu_session_resource_release(amf_id, stream, cmd)
                    .await;
            }
        }
    }

    // ========================================================================
    // NGAP PDU Handling
    // ========================================================================

    /// Handles received NGAP PDU from SCTP
    ///
    /// Public because it is a real message-handler entry point
    /// (`NgapMessage::ReceiveNgapPdu`) also driven directly by the in-process
    /// paging harness (`tests/src/paging_mt_service_request.rs`), which feeds it
    /// an AMF-encoded PDU so the NGAP decode is production code rather than a
    /// hand-built `PagingData`.
    pub async fn handle_ngap_pdu(&mut self, client_id: i32, stream: u16, pdu: OctetString) {
        debug!(
            "Received NGAP PDU: client_id={}, stream={}, len={}",
            client_id,
            stream,
            pdu.len()
        );

        // TS 38.413 §10.3.4.2: an IE this schema does not know is handled by the
        // criticality the AMF gave it, not by refusing the whole message.
        use super::unknown_ies::{RejectAnswer, UnknownIeVerdict};
        let gated: Vec<u8>;
        let mut notify = None;
        let pdu_bytes: &[u8] = match super::unknown_ies::classify(pdu.data()) {
            UnknownIeVerdict::Clean | UnknownIeVerdict::Undecodable => pdu.data(),
            UnknownIeVerdict::Proceed { bytes, notify: n } => {
                notify = n;
                gated = bytes;
                &gated
            }
            UnknownIeVerdict::Reject {
                answer,
                ue_associated,
            } => {
                // A UE-associated answer goes back on the UE's stream (§8.7.5.1).
                let out_stream = if ue_associated { stream } else { 0 };
                match answer {
                    RejectAnswer::Failure(failure) => {
                        warn!(
                            "NGAP request from AMF[{}] carries an unknown reject IE; \
                             procedure rejected with its failure message (§10.3.4.2)",
                            client_id
                        );
                        self.send_ngap_on(client_id, out_stream, failure).await;
                    }
                    RejectAnswer::ErrorIndication(report) => {
                        warn!(
                            "NGAP initiating message from AMF[{}] carries an unknown reject \
                             IE; procedure not executed, sending Error Indication (§10.3.4.2)",
                            client_id
                        );
                        self.send_error_indication_on(client_id, out_stream, report)
                            .await;
                    }
                    RejectAnswer::Local => warn!(
                        "NGAP response from AMF[{}] carries an unknown reject IE; procedure \
                         terminated with local error handling (§10.3.4.2)",
                        client_id
                    ),
                }
                return;
            }
        };

        let Some(notify) = notify else {
            self.dispatch_ngap_pdu(client_id, stream, pdu_bytes).await;
            return;
        };
        // ignore-and-notify IEs: the procedure runs without them. For a request
        // the report rides in the procedure's response (`send_ngap_on` attaches
        // it); only a procedure that sends none -- or a response message, or a
        // Class 2 procedure -- is answered by Error Indication (§10.3.4.2).
        if notify.initiating {
            *self.pending_notify_lock() = Some(PendingNotify {
                procedure_code: notify.procedure_code,
                diagnostics: notify.diagnostics.clone(),
            });
        }
        self.dispatch_ngap_pdu(client_id, stream, pdu_bytes).await;
        let unreported = !notify.initiating || self.pending_notify_lock().take().is_some();
        if unreported {
            warn!(
                "NGAP PDU from AMF[{}] carried unknown ignore-and-notify IE(s); processed \
                 without them, reporting by Error Indication (§10.3.4.2)",
                client_id
            );
            let out_stream = if notify.ue_associated { stream } else { 0 };
            self.send_error_indication_on(client_id, out_stream, notify.error_indication)
                .await;
        } else {
            info!(
                "NGAP request from AMF[{}] carried unknown ignore-and-notify IE(s); reported \
                 in the response's Criticality Diagnostics (§10.3.4.2)",
                client_id
            );
        }
    }

    /// Routes one received NGAP PDU, already through the §10.3.4 gate, to its
    /// handler by AMF state and message type.
    async fn dispatch_ngap_pdu(&mut self, client_id: i32, stream: u16, pdu_bytes: &[u8]) {
        // Check AMF state
        let amf_state = self
            .amf_contexts
            .get(&client_id)
            .map(|ctx| ctx.state)
            .unwrap_or(AmfState::NotConnected);

        match amf_state {
            AmfState::WaitingNgSetup => {
                // Expecting NG Setup Response or Failure
                if self.handle_ng_setup_response(client_id, pdu_bytes) {
                    self.update_initialization_status().await;
                    self.indicate_pws_restart(client_id).await;
                } else if self.handle_ng_setup_failure(client_id, pdu_bytes) {
                    // Already handled
                } else {
                    warn!("Unexpected NGAP PDU while waiting for NG Setup response");
                }
            }
            AmfState::WaitingAssociation => {
                self.handle_association_update_answer(client_id, pdu_bytes)
                    .await;
            }
            AmfState::Ready | AmfState::Overloaded => {
                if !self.check_ap_ids(client_id, stream, pdu_bytes).await {
                    return;
                }
                let session_request = |request| HeldSessionRequest {
                    amf_id: client_id,
                    stream,
                    request,
                };
                // Handle operational messages
                // Try to decode as Downlink NAS Transport
                if let Ok(dl_nas) = decode_downlink_nas_transport(pdu_bytes) {
                    self.handle_downlink_nas_transport(client_id, stream, dl_nas)
                        .await;
                } else if let Ok(setup_req) = decode_pdu_session_resource_setup_request(pdu_bytes) {
                    self.handle_session_request(session_request(SessionRequest::Setup(setup_req)))
                        .await;
                } else if let Ok(modify_req) = decode_pdu_session_resource_modify_request(pdu_bytes)
                {
                    self.handle_session_request(session_request(SessionRequest::Modify(modify_req)))
                        .await;
                } else if let Ok(release_cmd) =
                    decode_pdu_session_resource_release_command(pdu_bytes)
                {
                    self.handle_session_request(session_request(SessionRequest::Release(
                        release_cmd,
                    )))
                    .await;
                } else if let Ok(ue_release_cmd) = decode_ue_context_release_command(pdu_bytes) {
                    self.handle_ue_context_release_command(client_id, stream, ue_release_cmd)
                        .await;
                } else if let Ok(ho_cmd) = decode_handover_command(pdu_bytes) {
                    self.handle_handover_command(client_id, stream, ho_cmd)
                        .await;
                } else if let Ok(ack) = decode_handover_cancel_acknowledge(pdu_bytes) {
                    // The answer to this gNB's HANDOVER CANCEL; nothing is sent back (#881)
                    let ue_id = self
                        .find_ue_by_ran_id(ack.ran_ue_ngap_id.into())
                        .map(|ctx| ctx.ue_id);
                    if let Some(ue_id) = ue_id {
                        info!("UE[{ue_id}]: HANDOVER CANCEL ACKNOWLEDGE received");
                        self.finish_handover_cancel(ue_id).await;
                    }
                } else if let Ok(ho_req) = decode_handover_request(pdu_bytes) {
                    self.handle_handover_request(client_id, stream, ho_req)
                        .await;
                } else if let Ok(transfer) = decode_downlink_ran_status_transfer(pdu_bytes) {
                    self.handle_downlink_ran_status_transfer(&transfer);
                } else if let Ok(ho_fail) = decode_handover_preparation_failure(pdu_bytes) {
                    self.handle_handover_preparation_failure(client_id, stream, ho_fail)
                        .await;
                } else if let Ok(ps_ack) = decode_path_switch_request_acknowledge(pdu_bytes) {
                    self.handle_path_switch_request_acknowledge(client_id, stream, ps_ack)
                        .await;
                } else if let Ok(ps_fail) = decode_path_switch_request_failure(pdu_bytes) {
                    self.handle_path_switch_request_failure(client_id, stream, ps_fail)
                        .await;
                } else if let Ok(ics_req) = decode_initial_context_setup_request(pdu_bytes) {
                    self.handle_initial_context_setup_request(client_id, stream, ics_req)
                        .await;
                } else if let Ok(ucm_req) = decode_ue_context_modification_request(pdu_bytes) {
                    self.handle_ue_context_modification_request(client_id, stream, ucm_req)
                        .await;
                } else if let Ok(reset) = decode_ng_reset(pdu_bytes) {
                    self.handle_ng_reset(client_id, stream, reset).await;
                } else if let Ok(update) = decode_amf_configuration_update(pdu_bytes) {
                    self.handle_amf_configuration_update(client_id, stream, update)
                        .await;
                } else if let Ok(paging) = decode_paging(pdu_bytes) {
                    self.handle_paging(client_id, paging).await;
                } else if let Ok(overload) = decode_overload_start(pdu_bytes) {
                    self.handle_overload_start(client_id, overload).await;
                } else if decode_overload_stop(pdu_bytes).is_ok() {
                    self.handle_overload_stop(client_id).await;
                } else if self.handle_warning_pdu(client_id, pdu_bytes).await {
                    // WRITE-REPLACE WARNING or PWS CANCEL (§8.9), now with RRC.
                } else if let Ok(status) = decode_amf_status_indication(pdu_bytes) {
                    self.handle_amf_status_indication(client_id, status).await;
                } else if decode_ran_configuration_update_acknowledge(pdu_bytes).is_ok() {
                    info!("Received RAN Configuration Update Acknowledge from AMF[{client_id}]");
                } else if let Ok(answer) = decode_ng_removal_answer(pdu_bytes) {
                    self.handle_ng_removal_answer(client_id, answer).await;
                } else if let Ok(fail) = decode_ran_configuration_update_failure(pdu_bytes) {
                    warn!(
                        "Received RAN Configuration Update Failure from AMF[{}]: cause={:?}, time_to_wait={:?}",
                        client_id, fail.cause, fail.time_to_wait
                    );
                } else if let Ok(mapping) =
                    nextgsim_ngap::procedures::ue_radio_capability::decode_ue_radio_capability_id_mapping_response(
                        pdu_bytes,
                    )
                {
                    self.handle_ue_radio_capability_id_mapping_response(mapping)
                        .await;
                } else if let Ok(check) =
                    nextgsim_ngap::procedures::ue_radio_capability::decode_ue_radio_capability_check_request(
                        pdu_bytes,
                    )
                {
                    self.handle_ue_radio_capability_check_request(client_id, stream, check)
                        .await;
                } else if let Ok(control) = decode_location_reporting_control(pdu_bytes) {
                    // `check_ap_ids` has found the UE
                    if let Some(ue_id) = self
                        .find_ue_by_ran_id(control.ran_ue_ngap_id.into())
                        .map(|ctx| ctx.ue_id)
                    {
                        self.request_location(ue_id, &control.request).await;
                    }
                } else if let Ok(err_ind) = decode_error_indication(pdu_bytes) {
                    // TS 38.413 §8.7.5: a received Error Indication is processed
                    // locally and MUST NOT be answered with another Error
                    // Indication (which would create an on-wire ping-pong).
                    self.handle_error_indication(client_id, err_ind).await;
                } else if self.handle_mbs_pdu(client_id, pdu_bytes).await {
                    // An MBS session procedure (71/72/74) was decoded and
                    // applied to `mbs_ngap_sessions`; see `handle_mbs_pdu`.
                } else if self.handle_nrppa_transport(client_id, pdu_bytes).await {
                    // An NRPPa transport (NGAP 5 / 8) was decoded, the tunnelled
                    // NRPPa procedure answered and the answer sent back on the
                    // matching uplink transport; see `handle_nrppa_transport`.
                } else {
                    // amfg-05: this operational PDU could not be routed to a
                    // handler. Per TS 38.413 §8.7.5 / §10, answer with an NGAP
                    // Error Indication rather than silently dropping it.
                    self.handle_unroutable_pdu(client_id, pdu_bytes).await;
                }
            }
            _ => {
                warn!("Received NGAP PDU in unexpected AMF state: {:?}", amf_state);
            }
        }
    }

    // ========================================================================
    // NG Reset / AMF Configuration Update (amfg-07)
    // ========================================================================

    /// Handles an inbound NG Reset (TS 38.413 §8.7.4.2).
    ///
    /// Clears the indicated UE-associated logical NG-connections — all of them
    /// for a `NG Interface` reset, or the listed subset for a
    /// `Part of NG Interface` reset — and replies with an NG Reset Acknowledge
    /// echoing the associations actually released.
    async fn handle_ng_reset(
        &mut self,
        client_id: i32,
        stream: u16,
        reset: nextgsim_ngap::procedures::ng_reset::NgResetData,
    ) {
        info!(
            "NG Reset received from AMF[{}]: scope={:?}, cause={:?}",
            client_id, reset.scope, reset.cause
        );

        // Collect the UE ids to release, recording the released associations.
        let associations = self.associations_of_same_amf(client_id);
        let mut ue_ids: Vec<i32> = Vec::new();
        let mut released: Vec<UeAssociation> = Vec::new();

        match &reset.scope {
            NgResetScope::All => {
                for ctx in self.ue_contexts.values() {
                    if associations.contains(&ctx.amf_ctx_id) {
                        ue_ids.push(ctx.ue_id);
                        released.push(UeAssociation {
                            amf_ue_ngap_id: ctx.amf_ue_ngap_id.map(|v| v as u64),
                            ran_ue_ngap_id: Some(ctx.ran_ue_ngap_id as u32),
                        });
                    }
                }
            }
            NgResetScope::Part(list) => {
                for assoc in list {
                    // Match by RAN UE NGAP ID first, then AMF UE NGAP ID.
                    let found = self.ue_contexts.values().find(|ctx| {
                        associations.contains(&ctx.amf_ctx_id)
                            && ((assoc.ran_ue_ngap_id.is_some()
                                && Some(ctx.ran_ue_ngap_id as u32) == assoc.ran_ue_ngap_id)
                                || (assoc.amf_ue_ngap_id.is_some()
                                    && ctx.amf_ue_ngap_id.map(|v| v as u64)
                                        == assoc.amf_ue_ngap_id))
                    });
                    if let Some(ctx) = found {
                        ue_ids.push(ctx.ue_id);
                        released.push(UeAssociation {
                            amf_ue_ngap_id: ctx.amf_ue_ngap_id.map(|v| v as u64),
                            ran_ue_ngap_id: Some(ctx.ran_ue_ngap_id as u32),
                        });
                    } else {
                        // Echo back the requested association even if unknown,
                        // so the AMF can complete its bookkeeping.
                        released.push(assoc.clone());
                    }
                }
            }
        }

        for ue_id in ue_ids {
            self.release_ue_for_reset(ue_id).await;
        }

        // Build the Acknowledge. Always include the (possibly empty) released
        // list so the AMF sees exactly which associations were cleared.
        let params = NgResetAcknowledgeParams {
            released: Some(released),
        };
        match encode_ng_reset_acknowledge(&params) {
            Ok(data) => {
                self.send_ngap_non_ue(client_id, stream, data).await;
                info!("Sent NG Reset Acknowledge to AMF[{}]", client_id);
            }
            Err(e) => error!("Failed to encode NG Reset Acknowledge: {}", e),
        }
    }

    /// Releases a UE context as part of an NG Reset: drop the NGAP context and
    /// notify the RRC and GTP tasks (no UE Context Release Complete is sent —
    /// NG Reset is acknowledged at the interface level).
    async fn release_ue_for_reset(&mut self, ue_id: i32) {
        self.delete_ue_context(ue_id).await;
        self.send_an_release(ue_id).await;
        let msg = GtpMessage::UeContextRelease { ue_id };
        if let Err(e) = self.task_base.gtp_tx.send(msg).await {
            error!("Failed to send UE context release to GTP: {}", e);
        }
    }

    /// Handle an inbound OVERLOAD START (TS 38.413 §8.7.7): from now on the AMF
    /// gets the new UEs that it still wants, on all its associations. No reply is
    /// sent (Overload Start is a class-2 procedure).
    async fn handle_overload_start(&mut self, amf_id: i32, overload: OverloadData) {
        if !self.amf_contexts.contains_key(&amf_id) {
            warn!("OVERLOAD START for unknown AMF association {}", amf_id);
            return;
        }
        info!("AMF[{amf_id}] is overloaded: {overload:?}");
        for id in self.associations_of_same_amf(amf_id) {
            if let Some(ctx) = self.amf_contexts.get_mut(&id) {
                ctx.on_overload_start(overload.clone());
            }
        }
    }

    /// The two requests of TS 38.413 §8.9 go to the RRC task, which knows what
    /// the cell broadcasts and answers with [`NgapMessage::WarningBroadcast`] or
    /// [`NgapMessage::WarningCancelled`]. Returns whether `pdu_bytes` was one.
    async fn handle_warning_pdu(&mut self, amf_id: i32, pdu_bytes: &[u8]) -> bool {
        let Ok(pdu) = decode_ngap_pdu(pdu_bytes) else {
            return false;
        };
        let read = match parse_write_replace_warning_request(&pdu) {
            Err(WarningError::InvalidMessageType { .. }) => {
                parse_pws_cancel_request(&pdu).map(|request| RrcMessage::CancelWarning {
                    amf_id,
                    request: Box::new(request),
                })
            }
            read => read.map(|request| RrcMessage::WriteReplaceWarning {
                amf_id,
                request: Box::new(request),
            }),
        };
        match read {
            Ok(request) => {
                self.to_rrc.send(request);
            }
            Err(WarningError::MissingMandatoryIe {
                procedure_code,
                ie_id,
            }) => {
                warn!("Warning request from AMF[{amf_id}] without its mandatory IE {ie_id}");
                self.send_error_indication(
                    amf_id,
                    error_indication_missing_ie(None, None, procedure_code, ie_id),
                )
                .await;
            }
            Err(_) => return false,
        }
        true
    }

    /// Sends the response to a warning request (TS 38.413 §9.2.8.2, §9.2.8.4).
    async fn send_warning_response(&self, amf_id: i32, response: Result<Vec<u8>, WarningError>) {
        match response {
            Ok(data) => self.send_ngap_non_ue(amf_id, 0, data).await,
            Err(e) => error!("Failed to encode a warning response: {e}"),
        }
    }

    /// PWS RESTART INDICATION (TS 38.413 §8.9.3): this gNB started without the
    /// warnings it may have broadcast before, so the CBC may load them again.
    /// Sent once to each AMF in the life of the process: an association set up
    /// again leaves the broadcasts as they are.
    async fn indicate_pws_restart(&mut self, amf_id: i32) {
        if !self.pws_restart_indicated.insert(amf_id) {
            return;
        }
        let config = &self.task_base.config;
        let cell = WarningCell::from_config(config);
        let params = PwsRestartIndicationParams {
            gnb_id: GnbId {
                plmn_identity: cell.tai.plmn_identity,
                gnb_id_value: (config.nci >> (36 - config.gnb_id_length)) as u32,
                gnb_id_length: config.gnb_id_length,
            },
            cells: vec![cell.cell],
            tracking_areas: vec![cell.tai],
            emergency_areas: cell.emergency_areas,
        };
        match encode_pws_restart_indication(&params) {
            Ok(data) => self.send_ngap_non_ue(amf_id, 0, data).await,
            Err(e) => error!("Failed to encode PWS Restart Indication: {e}"),
        }
    }

    /// Handle an inbound OVERLOAD STOP (TS 38.413 §8.7.8): the AMF gets all new
    /// UEs again.
    async fn handle_overload_stop(&mut self, amf_id: i32) {
        if !self.amf_contexts.contains_key(&amf_id) {
            warn!("OVERLOAD STOP for unknown AMF association {}", amf_id);
            return;
        }
        info!("AMF[{amf_id}] is not overloaded any more");
        for id in self.associations_of_same_amf(amf_id) {
            if let Some(ctx) = self.amf_contexts.get_mut(&id) {
                ctx.on_overload_stop();
            }
        }
    }

    /// Handle an inbound AMF STATUS INDICATION (TS 38.413 §8.7.6): mark the
    /// reported GUAMIs unavailable on every association that serves them. An AMF
    /// gets new UEs as long as one of its GUAMIs is available (#877). No reply is
    /// sent. Migrating already-connected UEs to the backup AMF is out of scope
    /// here; they reselect on their next Initial UE Message.
    async fn handle_amf_status_indication(&mut self, amf_id: i32, status: AmfStatusIndicationData) {
        if status.unavailable_guami_list.is_empty() {
            warn!("AMF Status Indication from AMF[{amf_id}] with empty unavailable GUAMI list");
            return;
        }
        let mut marked = 0;
        for ctx in self.amf_contexts.values_mut() {
            for item in &status.unavailable_guami_list {
                marked += usize::from(ctx.mark_guami_unavailable(AmfIdentity::from(&item.guami)));
            }
        }
        let takes_none = self
            .amf_contexts
            .values()
            .filter(|ctx| !ctx.takes_new_ues())
            .count();
        info!(
            "AMF Status Indication from AMF[{}]: {} unavailable GUAMI(s), {} of them served; \
             {} AMF association(s) without an available GUAMI",
            amf_id,
            status.unavailable_guami_list.len(),
            marked,
            takes_none
        );
    }

    /// Handles an inbound AMF Configuration Update (TS 38.413 §8.7.3).
    ///
    /// Updates the stored AMF configuration (name, relative capacity, served
    /// GUAMI count) and replies with an AMF Configuration Update Acknowledge.
    /// Initiate a RAN CONFIGURATION UPDATE toward the AMF (TS 38.413 §8.7.2) to
    /// refresh this gNB's advertised RAN node name, TA/slice list and paging DRX.
    /// The AMF replies with a RAN CONFIGURATION UPDATE ACKNOWLEDGE or FAILURE,
    /// both handled in `handle_ngap_pdu`.
    ///
    /// Triggered by the `ran-config-update` CLI command via
    /// `NgapMessage::SendRanConfigurationUpdate` (issue #41). Operator-driven
    /// rather than automatic, and that is not a shortcut: TS 38.413 §8.7.2 sends
    /// this when the NG-RAN node's application-level configuration CHANGES, and
    /// nothing changes a simulator's configuration except an operator. An automatic
    /// trigger would have to invent a configuration change to have something to
    /// report.
    ///
    /// `on_new_association`: the message is the first one on an additional
    /// association, so it has the Global RAN Node ID (TS 38.412 §7).
    async fn send_ran_configuration_update(&mut self, amf_id: i32, on_new_association: bool) {
        let config = &self.task_base.config;
        let plmn_bytes = config.plmn.to_ran_octets();
        let params = RanConfigurationUpdateParams {
            ran_node_name: Some("nextgsim-gnb".to_string()),
            supported_ta_list: Some(vec![supported_ta(config)]),
            default_paging_drx: Some(PagingDrx::V128),
            global_ran_node_id: on_new_association.then(|| GnbId {
                plmn_identity: plmn_bytes,
                gnb_id_value: config.gnb_id(),
                gnb_id_length: config.gnb_id_length,
            }),
        };
        match encode_ran_configuration_update(&params) {
            Ok(bytes) => {
                self.send_ngap_non_ue(amf_id, 0, bytes).await;
                info!("Sent RAN Configuration Update to AMF[{amf_id}]");
            }
            Err(e) => error!("Failed to encode RAN Configuration Update: {e}"),
        }
    }

    async fn handle_amf_configuration_update(
        &mut self,
        client_id: i32,
        stream: u16,
        update: nextgsim_ngap::procedures::ng_reset::AmfConfigurationUpdateData,
    ) {
        info!(
            "AMF Configuration Update from AMF[{}]: name={:?}, served_guami={}, capacity={:?}, \
             plmn_support={}",
            client_id,
            update.amf_name,
            update.served_guami_list.len(),
            update.relative_amf_capacity,
            update.plmn_support_list.len()
        );

        for id in self.associations_of_same_amf(client_id) {
            let Some(ctx) = self.amf_contexts.get_mut(&id) else {
                continue;
            };
            if let Some(ref name) = update.amf_name {
                ctx.amf_name = Some(name.clone());
            }
            if let Some(cap) = update.relative_amf_capacity {
                ctx.relative_capacity = cap;
            }
            // TS 38.413 §8.7.3: apply the updated served-GUAMI and PLMN-support
            // lists when present (an empty list means the IE was absent).
            if !update.served_guami_list.is_empty() {
                ctx.set_served_guamis(update.served_guami_list.clone());
            }
            if !update.plmn_support_list.is_empty() {
                ctx.plmn_support_list = update.plmn_support_list.clone();
            }
        }

        self.sync_amf_list_to_app();

        // TS 38.413 §8.7.3: act on the TNL-association lists, and report the
        // outcome. Before this they were not even parsed, so an AMF that asked the
        // gNB to add a second TNLA got a bare acknowledge -- which reads as "done"
        // -- and then balanced traffic onto an association that did not exist
        // (issue #41).
        let (tnla_setup, tnla_failed_to_setup) = self.apply_tnla_changes(client_id, &update).await;

        let params = AmfConfigurationUpdateAcknowledgeParams {
            tnla_setup,
            tnla_failed_to_setup,
        };
        match encode_amf_configuration_update_acknowledge(&params) {
            Ok(data) => {
                self.send_ngap_non_ue(client_id, stream, data).await;
                info!(
                    "Sent AMF Configuration Update Acknowledge to AMF[{}]",
                    client_id
                );
            }
            Err(e) => error!(
                "Failed to encode AMF Configuration Update Acknowledge: {}",
                e
            ),
        }
    }

    /// Allocates the next SCTP client ID for a dynamically added TNL association.
    fn next_tnla_client_id(&mut self) -> i32 {
        let id = self.next_dynamic_tnla_id;
        self.next_dynamic_tnla_id += 1;
        id
    }

    /// Applies an AMF Configuration Update's TNL-association lists
    /// (TS 38.413 §8.7.3, §9.2.6.5, issue #41).
    ///
    /// Returns `(setup, failed_to_setup)` for the Acknowledge.
    ///
    /// # What "add" and "remove" mean here
    ///
    /// The gNB's TNLAs are SCTP associations it initiated, so adding one is a
    /// `SctpMessage::ConnectionRequest` to the address the AMF named and removing
    /// one is a `ConnectionClose`. Both are real actions, not bookkeeping.
    ///
    /// # Why an add is reported as SET UP before the association is confirmed
    ///
    /// `ConnectionRequest` is asynchronous: the SCTP task answers later with
    /// `AssociationSetup` or nothing. The Acknowledge cannot wait for that without
    /// holding the procedure open past its point. So an accepted request is
    /// reported in the setup list and a *rejected* one — an address this gNB cannot
    /// use, or a queue it could not reach — in the failed list. That is a real
    /// distinction rather than optimism: the failure cases below are the ones the
    /// gNB knows about at Acknowledge time, and they are the ones an AMF can act
    /// on. An association that is accepted here and then fails to come up shows up
    /// as an association that never reaches `Ready`, which `select_amf` already
    /// excludes.
    async fn apply_tnla_changes(
        &mut self,
        client_id: i32,
        update: &nextgsim_ngap::procedures::ng_reset::AmfConfigurationUpdateData,
    ) -> (
        Vec<nextgsim_ngap::procedures::ng_reset::AmfTnlAssociationAddress>,
        Vec<nextgsim_ngap::procedures::ng_reset::AmfTnlAssociationAddress>,
    ) {
        let mut setup = Vec::new();
        let mut failed = Vec::new();

        // REMOVE first. An update that removes an address and adds it back with a
        // different usage would otherwise close the association it had just asked
        // for.
        for address in &update.tnla_to_remove {
            // `tnla_client_ids` is the SINGLE source of truth for "did this gNB open
            // this association on request". A second check against the AMF context's
            // own record was redundant with it -- a revert round proved so by making
            // that check always say yes and changing nothing -- so the context record
            // is updated as bookkeeping and the decision rests here.
            //
            // The association carrying this very message is NOT in this map (it came
            // from `amf_configs`), which is what stops a remove request tearing down
            // the procedure mid-flight.
            match self.tnla_client_ids.remove(&address.endpoint) {
                Some(id) => {
                    info!(
                        "AMF[{client_id}] asked to remove TNL association {}; closing \
                         it (AMF[{id}])",
                        address.endpoint
                    );
                    if let Some(ctx) = self.amf_contexts.get_mut(&client_id) {
                        ctx.on_tnla_removed(&address.endpoint);
                    }
                    let msg = SctpMessage::ConnectionClose { client_id: id };
                    if let Err(e) = self.task_base.sctp_tx.send(msg).await {
                        error!("Failed to close TNL association {}: {e}", address.endpoint);
                    }
                    self.amf_contexts.remove(&id);
                }
                None => warn!(
                    "AMF[{client_id}] asked to remove TNL association {}, which this \
                     gNB never opened on request; ignoring rather than closing \
                     something else",
                    address.endpoint
                ),
            }
        }

        for item in &update.tnla_to_add {
            let endpoint = item.address.endpoint;
            // Adding the association that carries this message is a no-op the AMF
            // may legitimately send (it is describing its own pool); reported as
            // set up, since it demonstrably is.
            // Already opened on a previous request: report it as set up (it
            // demonstrably is) rather than opening a second association to the same
            // endpoint.
            if self.tnla_client_ids.contains_key(&endpoint) {
                setup.push(item.address);
                continue;
            }

            let new_id = self.next_tnla_client_id();
            let amf_port = self
                .task_base
                .config
                .amf_configs
                .first()
                .map_or(DEFAULT_NGAP_PORT, |a| a.port);
            let msg = SctpMessage::ConnectionRequest {
                client_id: new_id,
                local_address: self.task_base.config.ngap_ip.to_string(),
                local_port: 0,
                remote_address: endpoint.to_string(),
                remote_port: amf_port,
                ppid: NGAP_PPID,
            };
            match self.task_base.sctp_tx.send(msg).await {
                Ok(()) => {
                    info!(
                        "AMF[{client_id}] asked to add TNL association {endpoint} \
                         (usage={:?}, weight={}); connecting as AMF[{new_id}]",
                        item.usage, item.weight_factor
                    );
                    let configured = self
                        .amf_contexts
                        .get(&client_id)
                        .map_or(client_id, NgapAmfContext::configured_association);
                    self.create_amf_context(new_id);
                    if let Some(ctx) = self.amf_contexts.get_mut(&new_id) {
                        ctx.added_to = Some(configured);
                    }
                    self.tnla_client_ids.insert(endpoint, new_id);
                    if let Some(ctx) = self.amf_contexts.get_mut(&client_id) {
                        ctx.on_tnla_established(endpoint);
                    }
                    setup.push(item.address);
                }
                Err(e) => {
                    warn!("Cannot add TNL association {endpoint}: {e}");
                    failed.push(item.address);
                }
            }
        }

        // UPDATE carries only usage and weight, neither of which this gNB acts on:
        // it has no per-association traffic split to weight and no usage-based
        // routing. Reported at INFO and NOT acknowledged as a setup, because
        // acknowledging an update it did not apply is the misreport this issue is
        // about.
        for item in &update.tnla_to_update {
            info!(
                "AMF[{client_id}] updated TNL association {} (usage={:?}, weight={:?}); \
                 recorded, not acted on: this gNB has no per-association traffic \
                 split to weight",
                item.address.endpoint, item.usage, item.weight_factor
            );
        }

        (setup, failed)
    }

    // ========================================================================
    // Paging (amfg-06)
    // ========================================================================

    /// Logs one INFO line of an inbound PAGING.
    fn log_paging(&mut self, line: String) {
        #[cfg(test)]
        self.paging_lines.push(line.clone());
        info!("{line}");
    }

    /// Handles an inbound PAGING from the AMF (TS 38.413 §8.6.1 / §9.2.3.1).
    ///
    /// Matches the TAIListForPaging against this gNB's served TAI and, on a
    /// match, triggers RRC Paging toward the air interface carrying the
    /// 5G-S-TMSI. PagingPriority / PagingDRX are honored on a best-effort
    /// (logged) basis.
    async fn handle_paging(&mut self, client_id: i32, paging: PagingData) {
        let config = &self.task_base.config;
        let served_plmn = config.plmn.to_ran_octets();
        let served_tac = [
            ((config.tac >> 16) & 0xFF) as u8,
            ((config.tac >> 8) & 0xFF) as u8,
            (config.tac & 0xFF) as u8,
        ];

        // Collect the TAIs from the paging list that this gNB serves.
        let matching: Vec<&nextgsim_ngap::procedures::initial_ue_message::Tai> = paging
            .tai_list_for_paging
            .iter()
            .filter(|tai| tai.plmn_identity == served_plmn && tai.tac == served_tac)
            .collect();

        if matching.is_empty() {
            debug!(
                "PAGING from AMF[{}] not for a served TAI (served plmn={:02x?} tac={:02x?}); ignoring",
                client_id, served_plmn, served_tac
            );
            return;
        }

        if paging.paging_priority.is_some() || paging.paging_drx.is_some() {
            debug!(
                "PAGING QoS hints: priority={:?}, drx={:?}",
                paging.paging_priority, paging.paging_drx
            );
        }

        // Serialize the 5G-S-TMSI for the RRC Paging record.
        let ue_paging_tmsi = serialize_five_g_s_tmsi(&paging.ue_paging_identity);

        // Serialize the matching TAIs (plmn(3) + tac(3) per entry).
        let mut tai_list_for_paging = Vec::with_capacity(matching.len() * 6);
        for tai in &matching {
            tai_list_for_paging.extend_from_slice(&tai.plmn_identity);
            tai_list_for_paging.extend_from_slice(&tai.tac);
        }

        self.log_paging(format!(
            "PAGING from AMF[{}]: matched {} served TAI(s); triggering RRC Paging",
            client_id,
            matching.len()
        ));

        // Demo d440c-nwdaf-paging (nextgsim#464): show what the AMF's Assistance
        // Data for Paging asked of this gNB (TS 38.413 §8.5.1.2: it "may be
        // used"). Logged only; the paging below is unchanged.
        #[cfg(feature = "demo-d440c-nwdaf-paging")]
        if let (Some(_), Some(assistance)) = ((self.d440c_mode)(), &paging.assistance_data) {
            self.log_paging(nextgsim_demo::demo_line(
                crate::demo::D440C_KEY,
                format_args!("{}", crate::demo::d440c_assistance_line(assistance)),
            ));
        }

        let msg = RrcMessage::Paging {
            ue_paging_tmsi,
            tai_list_for_paging,
            // The (default)PagingDRX the AMF signalled, converted to radio frames
            // -- the `T` of TS 38.304 §7.1. Before issue #99 this IE was decoded,
            // logged and dropped, so the paging occasion could not follow what the
            // network asked for.
            drx_cycle_frames: paging
                .paging_drx
                .map(nextgsim_ngap::procedures::PagingDrxValue::radio_frames),
            extended_drx: paging
                .nr_extended_drx
                .map(|drx| ExtendedDrx::new(drx.cycle, drx.paging_time_window)),
        };
        self.to_rrc.send(msg);
    }

    // ========================================================================
    // Handover Procedures
    // ========================================================================

    /// TS 38.413 §8.3.3.4: "If the UE returns to the NG-RAN node before the
    /// reception of the UE CONTEXT RELEASE COMMAND message or the expiry of the
    /// timer TNGRELOCoverall, the NG-RAN node shall stop the timer TNGRELOCoverall
    /// and continue to serve the UE" (#538). The return is an RRC re-establishment
    /// committed on this gNB, for example after T304 expired at the target.
    ///
    /// TS 23.502 §4.11.1.2.3: "A handover cancel message shall also be sent by the source RAN
    /// node after a handover command message is sent to the UE for the case where the handover
    /// fails and the UE returns to the old cell", for the resources reserved at the target
    /// (#1073).
    async fn handle_ue_reestablished(&mut self, ue_id: i32) {
        if let Some(ctx) = self.ue_contexts.get_mut(&ue_id) {
            ctx.release_if_handover_fails = false;
        }
        let returned = self
            .guard_timers
            .cancel(GuardTimer::HandoverOverall { ue_id });
        if returned {
            info!(
                "UE[{ue_id}] returned to the source by RRC re-establishment: \
                 TNGRELOCoverall stopped, the UE is served here"
            );
            self.stop_forwarding(ue_id).await;
            // It tells the NKEF agent as well.
            self.send_handover_cancel(ue_id, RadioNetworkCause::HandoverCancelled)
                .await;
        }
        #[cfg(feature = "nextgsim-nkef")]
        if !returned {
            self.offer_to_nkef(ue_id, crate::nkef::live::Event::HandoverCancelled);
        }
    }

    /// TNGRELOCoverall expired at the source (TS 38.413 §8.3.3.4, §8.4.1.2; #538):
    /// no UE Context Release Command arrived and the UE did not come back after the
    /// HANDOVER COMMAND, so the source requests the AMF to release the UE context,
    /// cause "TNGRELOCoverall expiry".
    async fn on_handover_overall_expiry(&mut self, ue_id: i32) {
        match self.ue_contexts.get(&ue_id).map(|c| c.state) {
            None => {}
            Some(crate::ngap::UeState::Releasing) => debug!(
                "TNGRELOCoverall expired for UE[{ue_id}], whose release is already \
                 requested; nothing more to ask"
            ),
            Some(_) => {
                warn!(
                    "TNGRELOCoverall expired for UE[{ue_id}]: no UE Context Release \
                     Command after the HANDOVER COMMAND, requesting the AMF to release \
                     the UE context"
                );
                self.handle_ue_context_release_request(
                    ue_id,
                    UeReleaseRequestCause::TngrelocOverallExpiry,
                )
                .await;
            }
        }
    }

    /// Handles Handover Command from AMF (source gNB side)
    /// AMF sends this after receiving `HandoverRequestAcknowledge` from target gNB.
    /// Source gNB must forward the transparent container to UE via RRC and
    /// release resources after UE completes handover.
    async fn handle_handover_command(
        &mut self,
        _client_id: i32,
        _stream: u16,
        ho_cmd: HandoverCommandData,
    ) {
        info!(
            "Handover Command received: amf_ue_ngap_id={}, ran_ue_ngap_id={}, type={:?}",
            ho_cmd.amf_ue_ngap_id, ho_cmd.ran_ue_ngap_id, ho_cmd.handover_type
        );

        // Find the UE by RAN UE NGAP ID
        let ue_id = self
            .find_ue_by_ran_id(ho_cmd.ran_ue_ngap_id as i64)
            .map(|ctx| ctx.ue_id);

        if let Some(ue_id) = ue_id {
            // Preparation completed, so TNGRELOCprep is done (TS 38.413 §8.4.1.2).
            // One that comes after the HANDOVER CANCEL is ignored (§8.4.1.3, #882).
            if !self
                .guard_timers
                .cancel(GuardTimer::HandoverPreparation { ue_id })
            {
                warn!(
                    "Handover Command for UE[{ue_id}] ignored: no handover preparation is \
                     running; it was cancelled, or this gNB never started one"
                );
                return;
            }
            #[cfg(feature = "nextgsim-nkef")]
            self.offer_to_nkef(ue_id, crate::nkef::live::Event::HandoverCommand);
            // TS 38.300 §9.2.3.2.1 step 8: the source sends the UE the
            // RRCReconfiguration inside the target's HandoverCommand, the
            // Target-to-Source container's rRCContainer (TS 38.413 §9.3.1.21). It was
            // forwarded whole as a NAS PDU, which the UE could not act on (#324).
            let reconfiguration =
                nextgsim_ngap::procedures::handover::decode_target_to_source_container(
                    &ho_cmd.target_to_source_transparent_container,
                )
                .ok()
                .and_then(|rrc| {
                    nextgsim_rrc::procedures::handover_preparation::decode_rrc_handover_command(
                        &rrc,
                    )
                    .ok()
                    .flatten()
                });
            // Why the command could not be executed, if it could not: the cause
            // the HANDOVER CANCEL carries (TS 38.413 §9.3.1.2) and the audit text.
            let refused = match reconfiguration {
                Some(reconfiguration) => {
                    let forwards = self.start_forwarding(ue_id, &ho_cmd).await;
                    let msg = RrcMessage::SendHandoverCommand {
                        ue_id,
                        pdu: OctetString::from_slice(&reconfiguration),
                    };
                    if self.to_rrc.send(msg) {
                        None
                    } else {
                        if forwards {
                            self.stop_forwarding(ue_id).await;
                        }
                        // A fault inside this gNB, not at the target: what the
                        // target returned was executable (#570).
                        Some((
                            RadioNetworkCause::Unspecified,
                            "the RRC task could not take the HANDOVER COMMAND",
                        ))
                    }
                }
                None => {
                    warn!(
                        "UE[{ue_id}]: HANDOVER COMMAND's Target-to-Source container carries \
                         no RRC HandoverCommand; the UE stays"
                    );
                    Some((
                        RadioNetworkCause::HoFailureInTarget5gcNgranNodeOrTargetSystem,
                        "the HANDOVER COMMAND carries no executable RRC HandoverCommand",
                    ))
                }
            };
            let intent = self.agent_handover_intents.remove(&ue_id);
            #[cfg(feature = "demo-d442s-sense-to-connect")]
            self.d442s_outcome(
                ue_id,
                match &refused {
                    None => crate::sensing_hints::Outcome::Acted,
                    Some((_, why)) => crate::sensing_hints::Outcome::Failed((*why).to_string()),
                },
            );
            let Some((cause, why)) = refused else {
                // TS 38.413 §8.4.1.2: "Upon reception of the HANDOVER COMMAND message
                // the source NG-RAN node shall stop the timer TNGRELOCprep and start
                // the timer TNGRELOCoverall" (#538). Started once the UE has been
                // given the command: TNGRELOCoverall guards a handover the source is
                // executing, and its expiry asks the AMF to release the UE.
                let overall = Duration::from_secs(self.task_base.config.ngap_tngreloc_overall_secs);
                self.guard_timers.start(
                    Instant::now(),
                    overall,
                    GuardTimer::HandoverOverall { ue_id },
                );

                // §8.4.1.2: the PDU Session Resource to Release List names the
                // sessions "that could not be admitted in the target". The UE is
                // leaving for that target, so they end here. Only on this path: a
                // cancelled handover leaves the UE, and those sessions, on this
                // cell (#570).
                if let Some(ref release_list) = ho_cmd.pdu_session_resource_to_release_list {
                    for item in release_list {
                        let msg = GtpMessage::SessionRelease {
                            ue_id,
                            psi: item.pdu_session_id as i32,
                        };
                        if let Err(e) = self.task_base.gtp_tx.send(msg).await {
                            error!(
                                "Failed to release PDU session {}: {}",
                                item.pdu_session_id, e
                            );
                        }
                    }
                }
                if let Some(intent) = intent {
                    self.report_agent_actuation(
                        intent,
                        ue_id,
                        true,
                        true,
                        "HANDOVER COMMAND received".to_string(),
                    );
                }
                info!(
                    "Handover Command processed for UE[{}], forwarded to RRC",
                    ue_id
                );
                return;
            };

            // The UE was told nothing, so it stays on this cell and the handover
            // cannot be executed. TS 38.413 §8.4.5.1: the Handover Cancellation
            // procedure lets the source "cancel ... an already prepared
            // handover", which releases what the AMF and the target reserved.
            // Not TNGRELOCoverall, whose expiry would release a UE that never
            // left (#560 review). The UE keeps every PDU session it has here,
            // including those the target could not admit (#570).
            self.send_handover_cancel(ue_id, cause).await;
            if let Some(intent) = intent {
                // The preparation reached the network (HANDOVER REQUIRED went
                // out), so this is a final failure, not one lb-1 retries.
                self.report_agent_actuation(
                    intent,
                    ue_id,
                    false,
                    true,
                    format!("{why}; HANDOVER CANCEL sent"),
                );
            }
            info!("Handover Command for UE[{ue_id}] not executed: {why}; HANDOVER CANCEL sent");
            self.release_if_lost_during_preparation(ue_id).await;
        } else {
            warn!(
                "Handover Command for unknown RAN UE NGAP ID: {}",
                ho_cmd.ran_ue_ngap_id
            );
        }
    }

    /// Handles Handover Request from AMF (target gNB side)
    /// AMF sends this to the target gNB to prepare handover resources.
    /// Target gNB must allocate resources and respond with `HandoverRequestAcknowledge`.
    async fn handle_handover_request(
        &mut self,
        client_id: i32,
        stream: u16,
        ho_req: HandoverRequestData,
    ) {
        info!(
            "Handover Request received (target gNB): amf_ue_ngap_id={}, type={:?}, {} requested session(s), cause={:?}",
            ho_req.amf_ue_ngap_id,
            ho_req.handover_type,
            ho_req.pdu_sessions.len(),
            ho_req.cause
        );

        // TS 38.413 §9.2.3.4: the Security Context IE is mandatory with criticality
        // reject, and §10.3.5 has a request missing it rejected "using the message
        // normally used to report unsuccessful outcome of the procedure". Without
        // it there is no {NH, NCC} to derive KgNB* or to signal (#355 review).
        let Some(security_context) = ho_req.security_context else {
            warn!(
                "Handover Request for amf_ue_ngap_id={} has no Security Context; \
                 HANDOVER FAILURE (TS 38.413 §10.3.5)",
                ho_req.amf_ue_ngap_id
            );
            self.send_handover_failure(
                client_id,
                stream,
                ho_req.amf_ue_ngap_id,
                NgSetupFailureCause::Protocol(ProtocolCause::AbstractSyntaxErrorReject),
                // §10.3.5: "report the missing IEs/IE groups": the Security
                // Context (§9.2.3.4, criticality reject), missing, in the
                // initiating message of Handover Resource Allocation.
                Some(missing_ie_diagnostics(
                    nextgsim_ngap::codec::generated::ID_SECURITY_CONTEXT,
                )),
            )
            .await;
            return;
        };

        // The UE Security Capabilities are mandatory too, and NIA0 is no substitute for them
        // (TS 33.501 §6.7.3.6).
        let refusal = match &ho_req.ue_security_capabilities {
            None => Some((
                "no UE Security Capabilities",
                NgSetupFailureCause::Protocol(ProtocolCause::AbstractSyntaxErrorReject),
                Some(missing_ie_diagnostics(
                    nextgsim_ngap::codec::generated::ID_UE_SECURITY_CAPABILITIES,
                )),
            )),
            Some(caps) if self.select_as_algorithms(caps).is_none() => Some((
                "no AS algorithms for the capabilities of the UE",
                NgSetupFailureCause::RadioNetwork(as_algorithms::NOT_SUPPORTED),
                None,
            )),
            Some(_) => None,
        };
        if let Some((why, cause, diagnostics)) = refusal {
            warn!(
                "Handover Request for amf_ue_ngap_id={}: {why}; HANDOVER FAILURE",
                ho_req.amf_ue_ngap_id
            );
            self.send_handover_failure(
                client_id,
                stream,
                ho_req.amf_ue_ngap_id,
                cause,
                diagnostics,
            )
            .await;
            return;
        }

        // §8.4.2.4: the cell must support the serving network of the UE. Without a list it
        // is the PLMN of this cell, which has only one.
        if let Some((why, cause)) = ho_req
            .mobility_restrictions
            .as_ref()
            .and_then(|list| serving_network_refusal(&self.task_base.config, list))
        {
            warn!(
                "Handover Request for amf_ue_ngap_id={}: {why}; HANDOVER FAILURE \
                 (TS 38.413 §8.4.2.4)",
                ho_req.amf_ue_ngap_id
            );
            self.send_handover_failure(
                client_id,
                stream,
                ho_req.amf_ue_ngap_id,
                NgSetupFailureCause::RadioNetwork(cause),
                None,
            )
            .await;
            return;
        }

        // TS 38.300 §15.5.1.3: the target cell performs admission control for
        // load-balancing handovers. With the D446A demo active the Agent task
        // arbitrates the request against its own intents before anything is
        // allocated (nextgsim#483); otherwise every request is admitted as before.
        let handback_hold = match self.arbitrate_inbound_handover(&ho_req).await {
            crate::tasks::InboundHandoverVerdict::Refuse => {
                self.send_handover_failure(
                    client_id,
                    stream,
                    ho_req.amf_ue_ngap_id,
                    NgSetupFailureCause::RadioNetwork(
                        nextgsim_ngap::procedures::ng_setup::RadioNetworkCause::CellNotAvailable,
                    ),
                    None,
                )
                .await;
                return;
            }
            crate::tasks::InboundHandoverVerdict::Admit { handback_hold } => handback_hold,
        };

        // Allocate a new UE context for the incoming handover, under an id no live
        // context holds (#355 review: `ue_contexts.len() + 1000` reused the id of a
        // context still alive once an earlier one was released).
        let new_id = self.allocate_handover_ue_id();
        let Some(ran_ue_ngap_id) = self.create_ue_context(new_id, client_id).await else {
            error!(
                "Failed to create UE context for handover, amf_ue_ngap_id={}",
                ho_req.amf_ue_ngap_id
            );
            return;
        };
        let Some(ue_id) = self.find_ue_by_ran_id(ran_ue_ngap_id).map(|ctx| ctx.ue_id) else {
            error!("Handover UE context vanished immediately after creation");
            return;
        };
        if let Some(ctx) = self.ue_contexts.get_mut(&ue_id) {
            ctx.amf_ue_ngap_id = Some(ho_req.amf_ue_ngap_id as i64);
        }
        if let Some((cell, hold)) = handback_hold {
            self.to_rrc
                .send(RrcMessage::HandbackHold { ue_id, cell, hold });
        }
        // Republish to the CLI registry (issue #199). A handed-over UE arrives with
        // its AMF UE NGAP ID already known, so `create_ue_context`'s send above
        // published an incomplete pair.
        self.sync_ue_context_to_app(ue_id).await;
        // The GTP task's UE context, before any session is admitted below: the
        // Initial UE Message path creates it, and a handover-in never ran that path.
        // Without it every `SessionCreate` for the admitted sessions failed ("UE
        // context not found") and the UE arrived with no user plane: every uplink
        // PDU was dropped (#324, seen with nextgcore #978).
        self.send_gtp_ue_context_update(ue_id, Some(ho_req.amf_ue_ngap_id as i64))
            .await;
        // TS 38.413 §8.4.2.2: the target stores the UE-AMBR and uses it (#891).
        self.use_ue_ambr(ue_id, ho_req.ue_aggregate_max_bit_rate.clone())
            .await;
        self.use_mobility_restrictions(ue_id, ho_req.mobility_restrictions.clone());

        // TS 33.501 §6.9.2.3.1: derive this target's KgNB* BEFORE admitting any
        // session, because the admitted DRBs are keyed from it. Doing it after would
        // hand `install_drb_security` the source's keys, and every PDCP MAC on this
        // cell would fail with nothing to say why.
        // The NCC the AMF's {NH, NCC} carries, for the masterKeyUpdate below.
        let ho_ncc = security_context.next_hop_chaining_count;
        // TS 38.413 §9.2.3.4 / TS 33.501 §6.7.3.1: the target selects its AS
        // algorithms from the UE Security Capabilities the Handover Request
        // carries (#325). Stored first, because the adoption below keys with them.
        if let Some(caps) = ho_req.ue_security_capabilities.clone() {
            if let Some(ctx) = self.ue_contexts.values_mut().find(|c| c.ue_id == ue_id) {
                ctx.ue_security_capabilities = Some(caps);
            }
        }
        self.adopt_handover_security_context(ue_id, Some(security_context));

        // TS 23.502 §4.9.1.3.2 step 9 (RACS): the target uses the UE radio capability
        // the Source to Target Transparent Container carries -- the RRC
        // HandoverPreparationInformation's ue-CapabilityRAT-List (TS 38.413 §9.3.1.29,
        // TS 38.331 §11.2.2) -- and only when it carries none resolves the UE Radio
        // Capability ID (cache, else UE Radio Capability ID Mapping). The UE is not
        // asked here (the handover proceeds either way).
        let container_capability = capability_from_source_to_target_container(
            &ho_req.source_to_target_transparent_container,
        );
        self.resolve_ue_radio_capability(
            client_id,
            ue_id,
            container_capability,
            ho_req.ue_radio_capability_id.clone(),
            false,
            false,
        )
        .await;

        // Admit the requested sessions -- each one allocating a real DL F-TEID, a GTP-U
        // tunnel and a DRB through the SAME path a PDU Session Resource Setup uses
        // (TS 38.413 §8.4.2.2: "shall attempt to execute the requested PDU session
        // configuration and associated security"). Before this the gNB admitted a
        // hardcoded session 1 with a `vec![0x00]` transfer and allocated nothing.
        let gnb_ip = self.task_base.config.n3_address();
        let mut admitted_list = Vec::new();
        let mut failed_list = Vec::new();
        // The flows whose data the source can forward (TS 38.413 §9.3.1.20). One that
        // proposes nothing forwards nothing, as a gNB of before #901.
        let proposed: HashMap<u8, Vec<u8>> =
            decode_source_to_target_container(&ho_req.source_to_target_transparent_container)
                .map(|container| container.dl_forwarding_proposed.into_iter().collect())
                .unwrap_or_default();
        for session in &ho_req.pdu_sessions {
            let proposed = proposed
                .get(&session.pdu_session_id)
                .map_or(&[][..], Vec::as_slice);
            match self
                .admit_one_handover_session(ue_id, session, gnb_ip, proposed)
                .await
            {
                Ok(item) => admitted_list.push(item),
                Err(item) => failed_list.push(item),
            }
        }
        if admitted_list.is_empty() {
            // TS 38.413 §8.4.2.3: "If the target NG-RAN node does not admit any of
            // the PDU session resources, ... it shall send the HANDOVER FAILURE
            // message to the AMF with an appropriate cause value." An acknowledge
            // was attempted here instead, and `PDUSessionResourceAdmittedList` is
            // SIZE(1..), so it failed to encode and the AMF heard nothing until
            // the source's TNGRELOCprep expired (#324, seen against amfd).
            warn!(
                "Handover for amf_ue_ngap_id={}: no requested session could be admitted; \
                 HANDOVER FAILURE (TS 38.413 §8.4.2.3)",
                ho_req.amf_ue_ngap_id
            );
            self.send_handover_failure(
                client_id,
                stream,
                ho_req.amf_ue_ngap_id,
                NgSetupFailureCause::RadioNetwork(
                    RadioNetworkCause::HoFailureInTarget5gcNgranNodeOrTargetSystem,
                ),
                None,
            )
            .await;
            self.local_release_ue(ue_id).await;
            return;
        }

        // TS 38.413 §9.3.1.21 / TS 38.300 §9.2.3.2.1: the Target-to-Source container
        // carries the RRC HandoverCommand (TS 38.331 §11.2.2) whose
        // handoverCommandMessage is the RRCReconfiguration with reconfigurationWithSync
        // the source sends the UE: this cell's PCI, the UE's new C-RNTI and T304, and
        // the key update for the KgNB* derived above. It used to echo the
        // Source-to-Target container back -- a HandoverPreparationInformation -- so the
        // UE was never told where to go (#324).
        let key_update = MasterKeyUpdateParams {
            key_set_change_indicator: ho_req.new_security_context,
            next_hop_chaining_count: ho_ncc,
            nas_container: ho_req.nasc.clone(),
        };
        let container = self.build_target_to_source_container(ue_id, key_update);
        let target_to_source_container = match container {
            Some(c) => c,
            None => {
                error!("UE[{ue_id}]: cannot build the handover command for the source; HANDOVER FAILURE");
                self.send_handover_failure(
                    client_id,
                    stream,
                    ho_req.amf_ue_ngap_id,
                    NgSetupFailureCause::RadioNetwork(
                        RadioNetworkCause::HoFailureInTarget5gcNgranNodeOrTargetSystem,
                    ),
                    None,
                )
                .await;
                self.local_release_ue(ue_id).await;
                return;
            }
        };

        match encode_handover_request_acknowledge(&HandoverRequestAcknowledgeParams {
            amf_ue_ngap_id: ho_req.amf_ue_ngap_id,
            ran_ue_ngap_id: ran_ue_ngap_id as u32,
            pdu_session_resource_admitted_list: admitted_list,
            pdu_session_resource_failed_list: if failed_list.is_empty() {
                None
            } else {
                Some(failed_list)
            },
            target_to_source_transparent_container: target_to_source_container,
        }) {
            Ok(data) => {
                let delivered = self.send_ngap_ue_associated(client_id, stream, data).await;
                if !delivered {
                    // #169: the acknowledge ENCODED but never reached the SCTP task, so the
                    // AMF has not been told this target admitted anything. Arming here would
                    // have the target report a HANDOVER NOTIFY for a handover the AMF has no
                    // record of -- exactly the hazard the arming was placed after the
                    // acknowledge to avoid. The guard used to cover only the encode, and
                    // `send_ngap_ue_associated` swallowed its own send error, so this branch
                    // was indistinguishable from success.
                    error!(
                        "Handover Request Acknowledge for UE[{ue_id}] could not be delivered \
                         to the AMF: NOT arming arrival detection (TS 38.413 §8.4.3)"
                    );
                    return;
                }
                info!(
                    "Sent Handover Request Acknowledge: amf_ue_ngap_id={}, ran_ue_ngap_id={}",
                    ho_req.amf_ue_ngap_id, ran_ue_ngap_id
                );
                // Arm the arrival detection (TS 38.413 §8.4.3, issue #156). Only once the
                // acknowledge is encoded AND away: an admission the AMF was never told
                // about must not have the target report an arrival for it.
                self.to_rrc.send(RrcMessage::ExpectHandoverArrival {
                    ue_id,
                    c_rnti: handover_c_rnti(ue_id),
                    security: self.handover_arrival_security(ue_id, ho_ncc),
                    drbs: self.handover_bearer_sessions(ue_id),
                });
                self.keep_location_request(ue_id, ho_req.location_reporting.as_ref())
                    .await;
            }
            Err(e) => {
                error!("Failed to encode Handover Request Acknowledge: {}", e);
            }
        }
    }

    /// Admit one PDU session on a handover-in, allocating the same resources a PDU
    /// Session Resource Setup would (TS 38.413 §8.4.2.2, issue #39).
    ///
    /// The `handoverRequestTransfer` **contains** a
    /// `PDUSessionResourceSetupRequestTransfer`, so this decodes it with the same
    /// function and resolves the same user-plane security policy — including the
    /// `SecurityIndication` (issue #32). A handover-in that took a different path would
    /// be a second place for the QoS, tunnel and security decisions to be made
    /// differently.
    async fn admit_one_handover_session(
        &mut self,
        ue_id: i32,
        session: &HandoverRequestSetupItem,
        gnb_ip: std::net::IpAddr,
        forwarding_proposed: &[u8],
    ) -> Result<PduSessionResourceAdmittedItem, PduSessionResourceFailedToSetupHoAckItem> {
        let psi = session.pdu_session_id;
        let failed =
            |cause: NgSetupFailureCause| PduSessionResourceFailedToSetupHoAckItem {
                pdu_session_id: psi,
                handover_resource_allocation_unsuccessful_transfer:
                    encode_setup_unsuccessful_transfer(&cause).unwrap_or_default(),
            };

        let request = match decode_setup_request_transfer(&session.transfer) {
            Ok(req) => req,
            Err(e) => {
                warn!("Handover session {psi}: undecodable handoverRequestTransfer: {e}");
                return Err(failed(NgSetupFailureCause::Protocol(
                    ProtocolCause::TransferSyntaxError,
                )));
            }
        };

        let (policy, decision) =
            match self.resolve_up_security(ue_id, psi, request.security_indication) {
                Ok(resolved) => resolved,
                Err(refusal) => {
                    warn!("Handover session {psi} refused: {refusal}");
                    return Err(failed(NgSetupFailureCause::RadioNetwork(match refusal {
                        UpSecurityRefusal::IntegrityNotPossible => {
                            RadioNetworkCause::UpIntegrityProtectionNotPossible
                        }
                        UpSecurityRefusal::ConfidentialityNotPossible => {
                            RadioNetworkCause::UpConfidentialityProtectionNotPossible
                        }
                    })));
                }
            };

        let upf_teid = request.ul_tunnel.teid;
        let upf_addr = request.ul_tunnel.address;
        let qfi = request.qos_flows[0].qfi;
        // See the same binding in `setup_one_pdu_session`: hoisted above the
        // `SessionCreate` so the GTP task's SDAP entity and the RRCReconfiguration
        // below describe one mapping. A handover-in that got this wrong would hand the
        // UE a bearer set the target gNB does not route to.
        let accepted_flows: Vec<QosFlow> = request.qos_flows.iter().map(admitted_flow).collect();
        let Some(drbs) = self
            .assign_session_drbs(ue_id, psi, &accepted_flows, decision)
            .await
        else {
            return Err(failed(NgSetupFailureCause::RadioNetwork(
                RadioNetworkCause::RadioResourcesNotAvailable,
            )));
        };
        let gnb_teid = self.next_downlink_teid();

        if let Some(ctx) = self.ue_contexts.get_mut(&ue_id) {
            ctx.add_pdu_session(NgapPduSession {
                psi,
                qfi: Some(qfi),
                qos_flows: accepted_flows.clone(),
                uplink_teid: gnb_teid,
                downlink_teid: upf_teid,
                upf_address: upf_addr,
                up_security_policy: policy,
                up_security: decision,
                drbs: Vec::new(),
                drb_specs: Vec::new(),
            });
        }
        self.tell_forbidden_neighbours(ue_id);

        let resource = PduSessionResource {
            psi: psi as i32,
            qfi: Some(qfi),
            qos_flows: accepted_flows.clone(),
            session_ambr: session_ambr(request.ambr_dl, request.ambr_ul),
            // Stored for the GTP task to act on, "if supported" (TS 38.413 §8.2.1.2).
            qos_monitoring: request
                .qos_flows
                .iter()
                .filter_map(|f| f.qos_monitoring_request.map(|r| (f.qfi, r)))
                .collect(),
            qos_flows_to_release: Vec::new(),
            uplink_teid: upf_teid,
            downlink_teid: gnb_teid,
            upf_address: upf_addr,
        };
        if let Err(e) = self
            .task_base
            .gtp_tx
            .send(GtpMessage::SessionCreate { ue_id, resource })
            .await
        {
            error!("Handover session {psi}: failed to create the GTP session: {e}");
            self.remove_session(ue_id, psi).await;
            return Err(failed(NgSetupFailureCause::RadioNetwork(
                RadioNetworkCause::RadioResourcesNotAvailable,
            )));
        }

        let accepted_qfis: Vec<u8> = request.qos_flows.iter().map(|f| f.qfi).collect();
        // The session's DRBs on this cell are stated to the UE in the handover
        // command (`build_target_to_source_container`, #626), the message that
        // reaches it, so they are keyed and recorded here and nothing is sent.
        // An RRCReconfiguration establishing them went to the RRC task here
        // before, for a UE that had not arrived: refused under AS security, sent
        // nowhere otherwise.
        let specs = Self::session_drb_layout(
            drbs,
            &accepted_flows,
            if decision.integrity {
                DrbIntegrityProtection::Enabled
            } else {
                DrbIntegrityProtection::Disabled
            },
        );
        let drb_ids: Vec<u8> = specs.iter().map(|s| s.drb_id).collect();
        // The RLS task learns the bearers' session now, before the command that
        // states them can reach the UE (#683), and before their keys (#988).
        self.register_session_drbs(ue_id, psi, &drb_ids).await;
        self.install_drb_security(ue_id, psi, &drb_ids, decision, false)
            .await;
        if let Some(session) = self
            .ue_contexts
            .get_mut(&ue_id)
            .and_then(|c| c.pdu_sessions.get_mut(&psi))
        {
            // What the command states and a release of the session releases (#605).
            session.drbs = specs.iter().map(|s| (s.drb_id, s.lcid)).collect();
            session.drb_specs = specs;
        }

        // TS 38.413 §8.4.2.2: no tunnel if the SMF says that there is no forwarding.
        let forwarded_qfis: Vec<u8> = accepted_qfis
            .iter()
            .copied()
            .filter(|q| !request.data_forwarding_not_possible && forwarding_proposed.contains(q))
            .collect();
        let dl_forwarding = if forwarded_qfis.is_empty() {
            None
        } else {
            self.accept_forwarding(ue_id, psi)
                .await
                .map(|teid| DlForwarding {
                    tunnel: GtpTunnelInfo {
                        address: gnb_ip,
                        teid,
                    },
                    qfis: forwarded_qfis,
                })
        };

        let transfer = match encode_handover_ack_transfer(&HandoverAckTransferParams {
            dl_tunnel: GtpTunnelInfo {
                address: gnb_ip,
                teid: gnb_teid,
            },
            admitted_qfis: accepted_qfis.clone(),
            dl_forwarding,
            failed_qos_flows: vec![],
            // What this target ACTUALLY applied, not what was asked for -- the AMF has
            // to learn whether the new serving node honoured the policy (issue #32).
            security_result: decision.any().then_some(UpSecurityResult {
                integrity_performed: decision.integrity,
                confidentiality_performed: decision.ciphering,
            }),
        }) {
            Ok(bytes) => bytes,
            Err(e) => {
                error!("Handover session {psi}: failed to encode the ack transfer: {e}");
                return Err(failed(NgSetupFailureCause::Misc(
                    nextgsim_ngap::procedures::ng_setup::MiscCause::Unspecified,
                )));
            }
        };
        info!(
            "Handover session {psi} admitted: gNB TEID=0x{gnb_teid:08x}, QFIs={accepted_qfis:?}, \
             integrity={} ciphering={}",
            decision.integrity, decision.ciphering
        );
        Ok(PduSessionResourceAdmittedItem {
            pdu_session_id: psi,
            handover_request_ack_transfer: transfer,
        })
    }

    /// Opens a tunnel for the downlink packets of PDU session `psi` that the source
    /// forwards (TS 38.300 §9.2.3.2.3, #901), and gives its TEID.
    async fn accept_forwarding(&mut self, ue_id: i32, psi: u8) -> Option<u32> {
        let teid = self.next_downlink_teid();
        let msg = GtpMessage::AcceptForwarding { ue_id, psi, teid };
        match self.task_base.gtp_tx.send(msg).await {
            Ok(()) => Some(teid),
            Err(e) => {
                error!("Handover session {psi}: no data forwarding: {e}");
                None
            }
        }
    }

    /// The HANDOVER COMMAND says to which tunnels the downlink of `ue_id` goes. Returns
    /// when it goes there, so that the UE is not told to leave before (#901), and whether any
    /// does.
    async fn start_forwarding(&self, ue_id: i32, command: &HandoverCommandData) -> bool {
        let sessions: Vec<_> = command
            .pdu_session_resource_handover_list
            .iter()
            .flatten()
            .filter_map(|item| {
                let psi = item.pdu_session_id;
                match decode_handover_command_transfer(&item.handover_command_transfer) {
                    Ok(forwarding) => Some((psi, forwarding?)),
                    Err(e) => {
                        warn!(
                            "UE[{ue_id}] PDU session {psi}: no data forwarding, the Handover \
                             Command Transfer cannot be read: {e}"
                        );
                        None
                    }
                }
            })
            .collect();
        if sessions.is_empty() {
            return false;
        }
        let (started, answer) = tokio::sync::oneshot::channel();
        let msg = GtpMessage::StartForwarding {
            ue_id,
            sessions,
            started,
        };
        if let Err(e) = self.task_base.gtp_tx.send(msg).await {
            error!("UE[{ue_id}]: no data forwarding: {e}");
            return false;
        }
        // The GTP task never waits for this one, so the answer comes, or the task has ended.
        answer.await.is_ok()
    }

    /// `ue_id` stays on this cell, so its downlink does too.
    async fn stop_forwarding(&self, ue_id: i32) {
        let msg = GtpMessage::StopForwarding { ue_id };
        if let Err(e) = self.task_base.gtp_tx.send(msg).await {
            error!("GTP not told that UE[{ue_id}] stays: {e}");
        }
    }

    /// Sends the UPLINK RAN STATUS TRANSFER (TS 38.413 §8.4.6) of a UE that has the
    /// command of an N2 handover.
    async fn handle_drbs_frozen(&self, ue_id: i32, drbs: Vec<DrbStatus>) {
        let leaving = self
            .guard_timers
            .is_pending(GuardTimer::HandoverOverall { ue_id });
        let Some((ctx, amf_ue_ngap_id)) = self.ue_with_amf_id(ue_id).filter(|_| leaving) else {
            debug!("UE[{ue_id}] is in no handover any more: no RAN status transfer");
            return;
        };
        let transfer = RanStatusTransfer {
            amf_ue_ngap_id,
            ran_ue_ngap_id: ctx.ran_ue_ngap_id as u32,
            drbs,
        };
        match encode_uplink_ran_status_transfer(&transfer) {
            Ok(data) => {
                self.send_ngap_ue_associated(ctx.amf_ctx_id, ctx.stream_id, data)
                    .await;
                info!(
                    "UE[{ue_id}]: sent Uplink RAN Status Transfer for {} DRB(s)",
                    transfer.drbs.len()
                );
            }
            Err(e) => error!("Failed to encode Uplink RAN Status Transfer: {e}"),
        }
    }

    /// Takes a DOWNLINK RAN STATUS TRANSFER (TS 38.413 §8.4.7). The handover command of
    /// this gNB has fullConfig (`build_target_to_source_container`), so the DRBs start at
    /// COUNT 0, and §8.4.7.2 has the target ignore the status. §8.4.7.3 has it ignore a
    /// message for a UE without a prepared handover.
    fn handle_downlink_ran_status_transfer(&self, transfer: &RanStatusTransfer) {
        let ue_id = self
            .find_ue_by_ran_id(transfer.ran_ue_ngap_id.into())
            .map(|ctx| ctx.ue_id);
        debug!(
            "Downlink RAN Status Transfer for UE {ue_id:?} with {} DRB(s): not used, full \
             configuration",
            transfer.drbs.len()
        );
    }

    /// Demo D442S: how the preparation of `ue_id`'s hinted handover ended, if
    /// a HINT started it.
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    fn d442s_outcome(&mut self, ue_id: i32, outcome: crate::sensing_hints::Outcome) {
        if let Some(obj) = self.sensing_hint_handovers.remove(&ue_id) {
            self.d442s_outcome_for(ue_id, obj, outcome);
        }
    }

    /// Demo D442S: log `outcome` for object `obj`'s hinted handover of
    /// `ue_id`, and record it (a failed or superseded one ends the UE's
    /// hold-off, so its A3 can still hand it over).
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    fn d442s_outcome_for(
        &mut self,
        ue_id: i32,
        obj: String,
        outcome: crate::sensing_hints::Outcome,
    ) {
        use crate::sensing_hints::Outcome;
        let key = crate::demo::D442S_KEY;
        match &outcome {
            Outcome::Acted => {
                nextgsim_demo::demo_log!(info, key, "ISAC: SEN2 hint obj={obj} acted (UE {ue_id})");
            }
            Outcome::Failed(cause) => nextgsim_demo::demo_log!(
                info,
                key,
                "ISAC: SEN2 hint obj={obj} failed ({cause}) (UE {ue_id})"
            ),
            Outcome::Superseded => nextgsim_demo::demo_log!(
                info,
                key,
                "ISAC: SEN2 hint obj={obj} superseded: a preparation of UE {ue_id} was already \
                 running"
            ),
        }
        self.task_base.sensing_hints.outcome(ue_id, &obj, outcome);
    }

    /// `NgapMessage::InitiateHandover`: the production caller `initiate_handover`
    /// never had (issue #39).
    ///
    /// One preparation per UE at a time (TS 38.413 §8.4.1.2: TNGRELOCprep guards
    /// it). A UE keeps reporting the better neighbour every report interval until
    /// it moves (#324), and each report used to send another HANDOVER REQUIRED.
    async fn handle_initiate_handover(&mut self, request: HandoverInitiation) {
        if self
            .guard_timers
            .is_pending(GuardTimer::HandoverPreparation {
                ue_id: request.ue_id,
            })
        {
            debug!(
                "UE[{}]: handover preparation already in progress; not repeated",
                request.ue_id
            );
            #[cfg(feature = "demo-d442s-sense-to-connect")]
            if let Some(obj) = &request.trigger.sensing_object_id {
                self.d442s_outcome_for(
                    request.ue_id,
                    obj.clone(),
                    crate::sensing_hints::Outcome::Superseded,
                );
            }
            return;
        }
        let ue_id = request.ue_id;
        let intent = request.trigger.agent_intent_id.clone();
        #[cfg(feature = "demo-d442s-sense-to-connect")]
        let hint = request.trigger.sensing_object_id.clone();
        if self.initiate_handover(request).await {
            if let Some(intent) = intent {
                self.agent_handover_intents.insert(ue_id, intent);
            }
            #[cfg(feature = "demo-d442s-sense-to-connect")]
            if let Some(obj) = hint {
                self.sensing_hint_handovers.insert(ue_id, obj);
            }
        } else {
            #[cfg(feature = "demo-d442s-sense-to-connect")]
            if let Some(obj) = hint {
                self.d442s_outcome_for(
                    ue_id,
                    obj,
                    crate::sensing_hints::Outcome::Failed("HANDOVER REQUIRED not sent".into()),
                );
            }
            // Reported rather than swallowed: a handover that did not start must
            // not look like one that did.
            warn!("Handover initiation did not send a HANDOVER REQUIRED");
            if let Some(intent) = intent {
                self.report_agent_actuation(
                    intent,
                    ue_id,
                    false,
                    false,
                    "no HANDOVER REQUIRED was sent".to_string(),
                );
            }
        }
    }

    /// Tells the Agent task how a handover its intent asked for ended
    /// (nextgsim#483). Never waits: a full or absent Agent inbox drops it.
    fn report_agent_actuation(
        &self,
        intent_id: String,
        ue_id: i32,
        success: bool,
        signalled: bool,
        detail: String,
    ) {
        let Some(sixg) = &self.task_base.sixg else {
            return;
        };
        if let Err(e) = sixg
            .agent_tx
            .try_send(crate::tasks::AgentMessage::ActuationResult {
                intent_id,
                ue_id,
                success,
                signalled,
                detail,
            })
        {
            warn!("NGAP: actuation result for UE[{ue_id}] not delivered to the Agent task: {e}");
        }
    }

    /// The next handover-in UE id: monotonic from [`FIRST_HANDOVER_UE_ID`],
    /// skipping any id a live context holds and any id whose C-RNTI
    /// (`handover_c_rnti`) a live handover-in context already holds, so neither
    /// the context nor the C-RNTI is shared (#355 review).
    fn allocate_handover_ue_id(&mut self) -> i32 {
        loop {
            let id = self.next_handover_ue_id;
            self.next_handover_ue_id = if id == i32::MAX {
                FIRST_HANDOVER_UE_ID
            } else {
                id + 1
            };
            let c_rnti = handover_c_rnti(id);
            if !self.ue_contexts.values().any(|c| {
                c.ue_id == id
                    || (c.ue_id >= FIRST_HANDOVER_UE_ID && handover_c_rnti(c.ue_id) == c_rnti)
            }) {
                return id;
            }
        }
    }

    /// The admission decision for an inbound handover (nextgsim#483).
    ///
    /// Asks the Agent task only when the D446A demo is compiled in and active and
    /// the Agent task runs; otherwise, and if the Agent task does not answer within
    /// [`INBOUND_ARBITRATION_TIMEOUT`], the request is admitted as before.
    async fn arbitrate_inbound_handover(
        &self,
        ho_req: &HandoverRequestData,
    ) -> crate::tasks::InboundHandoverVerdict {
        let admit = crate::tasks::InboundHandoverVerdict::Admit {
            handback_hold: None,
        };
        if !(self.inbound_arbitration)(&self.task_base.config) {
            return admit;
        }
        let Some(sixg) = &self.task_base.sixg else {
            return admit;
        };
        let container = nextgsim_ngap::procedures::handover::decode_source_to_target_container(
            &ho_req.source_to_target_transparent_container,
        )
        .ok();
        let source_cell = container
            .as_ref()
            .and_then(|c| c.visited_cells.first())
            .map(|c| c.nr_cell_identity & 0xF_FFFF_FFFF);
        let target_cell = container
            .as_ref()
            .map(|c| c.target_cell.nr_cell_identity & 0xF_FFFF_FFFF)
            .unwrap_or(self.task_base.config.nci & 0xF_FFFF_FFFF);
        // The source cell's gNB ID: its top bits, at this gNB's ID length (the
        // demo's two gNBs share it).
        let len = u32::from(self.task_base.config.gnb_id_length.clamp(22, 32));
        let source_gnb_id = source_cell.map(|nci| (nci >> (36 - len)) as u32);
        let load_balancing = matches!(
            ho_req.cause,
            NgSetupFailureCause::RadioNetwork(
                nextgsim_ngap::procedures::ng_setup::RadioNetworkCause::ReduceLoadInServingCell
            )
        );
        let (reply, verdict) = tokio::sync::oneshot::channel();
        let ask = crate::tasks::AgentMessage::InboundHandover {
            cause: format!("{:?}", ho_req.cause),
            load_balancing,
            source_cell,
            source_gnb_id,
            target_cell,
            reply,
        };
        // One bound for both the hand-off and the answer: a full Agent inbox
        // must not stall the NGAP task either.
        let asked = async {
            sixg.agent_tx.send(ask).await.ok()?;
            verdict.await.ok()
        };
        match tokio::time::timeout(INBOUND_ARBITRATION_TIMEOUT, asked).await {
            Ok(Some(v)) => v,
            _ => {
                warn!(
                    "NGAP: no arbitration verdict from the Agent task; inbound handover admitted"
                );
                admit
            }
        }
    }

    /// Sends HANDOVER FAILURE (TS 38.413 §8.4.2.3) for the AMF's `amf_ue_ngap_id`.
    async fn send_handover_failure(
        &mut self,
        client_id: i32,
        stream: u16,
        amf_ue_ngap_id: u64,
        cause: NgSetupFailureCause,
        criticality_diagnostics: Option<
            nextgsim_ngap::procedures::error_indication::CriticalityDiagnosticsInfo,
        >,
    ) {
        let failure = nextgsim_ngap::procedures::handover::build_handover_failure(
            &nextgsim_ngap::procedures::handover::HandoverFailureParams {
                amf_ue_ngap_id,
                cause,
                criticality_diagnostics,
            },
        )
        .ok()
        .and_then(|pdu| encode_ngap_pdu(&pdu).ok());
        match failure {
            Some(data) => {
                self.send_ngap_ue_associated(client_id, stream, data).await;
            }
            None => error!("Failed to encode HANDOVER FAILURE"),
        }
    }

    /// The DRBs of every session admitted on a handover-in, in PSI order, as
    /// the handover command states them (#626) and the RRC task's DRB mirror
    /// starts from them (#671).
    fn handover_bearer_sessions(
        &self,
        ue_id: i32,
    ) -> Vec<nextgsim_rrc::procedures::rrc_reconfiguration::HandoverBearerSession> {
        let mut sessions: Vec<_> = self
            .ue_contexts
            .get(&ue_id)
            .map(|c| {
                c.pdu_sessions
                    .values()
                    .filter(|s| !s.drb_specs.is_empty())
                    .map(
                        |s| nextgsim_rrc::procedures::rrc_reconfiguration::HandoverBearerSession {
                            pdu_session_id: s.psi,
                            specs: s.drb_specs.clone(),
                            rlc_mode: drb_rlc_mode(&self.task_base.config, s.psi),
                        },
                    )
                    .collect()
            })
            .unwrap_or_default();
        sessions.sort_by_key(|s| s.pdu_session_id);
        sessions
    }

    /// The Target-to-Source transparent container for a handover-in (#324): an
    /// RRC HandoverCommand wrapping the RRCReconfiguration with
    /// reconfigurationWithSync for this cell.
    ///
    /// `key_update` carries the NCC of the AMF's {NH, NCC}, from which
    /// `adopt_handover_security_context` derived this side's KgNB*. The UE advances its own NH
    /// chain to it (TS 33.501 §6.9.2.3.3; TS 38.331 §5.3.5.7): that of its KgNB, or with
    /// keySetChangeIndicator a new one from the K_AMF of the latest NAS security mode procedure.
    ///
    /// The `radioBearerConfig` states the DRBs of every session this target
    /// admitted, with their RLC bearers in the `masterCellGroup` (#626). With
    /// `fullConfig` the UE releases its DRBs and sets these up (TS 38.331
    /// §5.3.5.11), so it runs the target's bearer layout. Before, the command
    /// carried none and the DRB setup was sent to the RRC task before the UE
    /// arrived, where it could not reach it.
    fn build_target_to_source_container(
        &self,
        ue_id: i32,
        key_update: MasterKeyUpdateParams,
    ) -> Option<Vec<u8>> {
        use nextgsim_rrc::procedures::handover_preparation::encode_rrc_handover_command;
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            encode_handover_command_with_bearers, HandoverCommandParams,
        };
        let sessions = self.handover_bearer_sessions(ue_id);
        let reconfiguration = encode_handover_command_with_bearers(
            &HandoverCommandParams {
                rrc_transaction_id: 0,
                target_phys_cell_id: phys_cell_id_from_nci(self.task_base.config.nci),
                // The C-RNTI the UE uses on this cell; the arriving UE presents it
                // and the RRC task binds the arrival on it (#355 review).
                new_ue_identity: handover_c_rnti(ue_id),
                t304_ms: 1000,
                full_config: true,
                master_key_update: Some(key_update),
            },
            &sessions,
        )
        .map_err(|e| error!("UE[{ue_id}]: RRCReconfiguration for the handover command: {e}"))
        .ok()?;
        let command = encode_rrc_handover_command(&reconfiguration)
            .map_err(|e| error!("UE[{ue_id}]: RRC HandoverCommand: {e}"))
            .ok()?;
        nextgsim_ngap::procedures::handover::encode_target_to_source_container(&command)
            .map_err(|e| error!("UE[{ue_id}]: Target-to-Source container: {e}"))
            .ok()
    }

    /// Adopt the AMF-supplied `{NH, NCC}` and derive this target's `KgNB*`
    /// (TS 33.501 §6.9.2.3.1, Annex A.11; issue #39).
    ///
    /// Vertical when the AMF sent a context, horizontal from the UE's current `KgNB`
    /// when it did not — and the log says which, because only the vertical case gives
    /// forward security against a compromised source gNB, and a silent fallback would
    /// lose that with nothing to show.
    ///
    /// With neither a context nor an existing `KgNB` there is nothing to chain from, and
    /// this says so rather than deriving from zeros: a `KgNB*` built on an invented key
    /// would make every DRB on this cell fail its MAC with no indication that a key was
    /// the problem.
    fn adopt_handover_security_context(
        &mut self,
        ue_id: i32,
        context: Option<HandoverSecurityContext>,
    ) {
        use nextgsim_crypto::kdf::{derive_kgnb_star, KgnbStarChaining};

        let target_pci = phys_cell_id_from_nci(self.task_base.config.nci);
        let target_arfcn = self.task_base.config.dl_arfcn;
        let existing = self
            .ue_contexts
            .values()
            .find(|c| c.ue_id == ue_id)
            .and_then(|c| c.as_security.as_ref())
            .map(|s| s.kgnb);

        let (chaining, source_key) = match (context, existing) {
            (Some(ctx), _) => {
                info!("Handover for UE {ue_id}: adopting {ctx}");
                (KgnbStarChaining::Vertical, ctx.next_hop_nh)
            }
            (None, Some(kgnb)) => (KgnbStarChaining::Horizontal, kgnb),
            (None, None) => {
                warn!(
                    "Handover for UE {ue_id}: the AMF sent no SecurityContext and this \
                     target holds no KgNB, so no KgNB* can be derived. The admitted DRBs \
                     will be unprotected."
                );
                return;
            }
        };

        let kgnb_star = derive_kgnb_star(&source_key, target_pci, target_arfcn);
        info!(
            "Handover for UE {ue_id}: derived KgNB* {chaining:?} for PCI {target_pci}, \
             ARFCN-DL {target_arfcn}"
        );
        if chaining == KgnbStarChaining::Horizontal {
            warn!(
                "Handover for UE {ue_id}: KgNB* derived HORIZONTALLY -- the source gNB \
                 can compute this key, so forward security is not provided \
                 (TS 33.501 §6.9.2.3.1)"
            );
        }

        // Re-derive the AS keys from KgNB* and install them, which is what makes the
        // adoption real rather than a log line: the RRC and UP keys the target protects
        // with all hang off this KgNB.
        let Some(ctx) = self.ue_contexts.values().find(|c| c.ue_id == ue_id) else {
            return;
        };
        let (ciph_id, int_id) = if let Some(sec) = ctx.as_security.as_ref() {
            // Keep the algorithms the UE already negotiated: a handover re-keys, it does
            // not renegotiate (TS 33.501 §6.9.2.3.1).
            (sec.ciphering_alg_id, sec.integrity_alg_id)
        } else {
            // A fresh handover-in: select from the UE Security Capabilities the
            // Handover Request carried, as Initial Context Setup does (TS 33.501
            // §6.7.3.1, #325). A request without usable ones was refused.
            let caps = ctx.ue_security_capabilities.as_ref();
            let Some(selected) = caps.and_then(|caps| self.select_as_algorithms(caps)) else {
                error!("Handover for UE {ue_id}: no AS algorithms, so no AS security");
                return;
            };
            let (ciph, integ) = (selected.ciphering.0, selected.integrity.0);
            info!(
                "Handover for UE {ue_id}: NEA{ciph}/NIA{integ} selected from the \
                 Handover Request's UE Security Capabilities"
            );
            (ciph, integ)
        };
        let derived = AsSecurityContext::from_kgnb(kgnb_star, ciph_id, int_id);
        if let Some(ctx) = self.ue_contexts.values_mut().find(|c| c.ue_id == ue_id) {
            ctx.set_as_security(derived);
        }
    }

    /// The RRC plane re-keyed at re-establishment (TS 38.331 §5.3.7.5, #285
    /// review): the AS context takes the new KgNB*, the algorithms stay, and the
    /// DRBs that survive run on the new K_UPenc / K_UPint (TS 33.501 §6.11, #325),
    /// or every PDU on them fails at the UE, which re-keys its side.
    ///
    /// `reestablish_drbs`: it was a reconfiguration with sync, in which the UE
    /// re-establishes its DRBs.
    async fn rekey_as_context(&mut self, ue_id: i32, kgnb: [u8; 32], reestablish_drbs: bool) {
        if let Some(ctx) = self.ue_contexts.values_mut().find(|c| c.ue_id == ue_id) {
            if let Some(old) = ctx.as_security.as_ref() {
                let rekeyed =
                    AsSecurityContext::from_kgnb(kgnb, old.ciphering_alg_id, old.integrity_alg_id);
                ctx.set_as_security(rekeyed);
                info!("UE[{ue_id}]: AS context re-keyed by RRC");
            }
        }
        let sessions: Vec<(u8, Vec<u8>, DrbSecurityDecision)> = self
            .ue_contexts
            .values()
            .find(|c| c.ue_id == ue_id)
            .map(|c| {
                c.pdu_sessions
                    .iter()
                    .map(|(psi, s)| (*psi, s.drb_ids(), s.up_security))
                    .collect()
            })
            .unwrap_or_default();
        for (psi, drb_ids, decision) in sessions {
            self.install_drb_security(ue_id, psi, &drb_ids, decision, reestablish_drbs)
                .await;
        }
        if reestablish_drbs && !cfg!(feature = "up-security") {
            let msg = crate::tasks::RlsMessage::ReestablishUeDrbs { ue_id };
            if let Err(e) = self.task_base.rls_tx.send(msg).await {
                error!("UE[{ue_id}]: could not re-establish its DRBs: {e}");
            }
        }
    }

    /// The SRB keys the RRC task verifies and protects a handover arrival with
    /// (#325): the target's AS context, derived from `KgNB*` at admission, with
    /// the NCC of the AMF's {NH, NCC} and the C-RNTI the admission allocated.
    fn handover_arrival_security(
        &self,
        ue_id: i32,
        ncc: u8,
    ) -> Option<Box<crate::rrc::ue_context::ReestablishmentSecurity>> {
        let sec = self
            .ue_contexts
            .values()
            .find(|c| c.ue_id == ue_id)
            .and_then(|c| c.as_security.as_ref())?;
        Some(Box::new(crate::rrc::ue_context::ReestablishmentSecurity {
            k_rrc_int: sec.k_rrc_int,
            k_rrc_enc: sec.k_rrc_enc,
            integrity_alg_id: sec.integrity_alg_id,
            ciphering_alg_id: sec.ciphering_alg_id,
            c_rnti: handover_c_rnti(ue_id),
            phys_cell_id: phys_cell_id_from_nci(self.task_base.config.nci),
            next_hop_chaining_count: ncc,
            next_hop: None,
            kgnb: sec.kgnb,
        }))
    }

    /// Handles Handover Preparation Failure from AMF (source gNB side)
    /// AMF sends this when the target gNB rejected the handover.
    async fn handle_handover_preparation_failure(
        &mut self,
        _client_id: i32,
        _stream: u16,
        ho_fail: HandoverPreparationFailureData,
    ) {
        warn!(
            "Handover Preparation Failure: amf_ue_ngap_id={}, ran_ue_ngap_id={}, cause={:?}",
            ho_fail.amf_ue_ngap_id, ho_fail.ran_ue_ngap_id, ho_fail.cause
        );

        // Handover failed - UE stays on source gNB, no action needed beyond stopping
        // the guard timer: the AMF answered, so TNGRELOCprep must not also fire and
        // cancel a preparation that is already over.
        if let Some(ue_id) = self
            .find_ue_by_ran_id(ho_fail.ran_ue_ngap_id as i64)
            .map(|ctx| ctx.ue_id)
        {
            if !self
                .guard_timers
                .cancel(GuardTimer::HandoverPreparation { ue_id })
            {
                // §8.4.1.3, as for the HANDOVER COMMAND (#882)
                warn!("UE[{ue_id}]: ignored, no handover preparation is running");
                return;
            }
            info!("Handover preparation failed for UE[{ue_id}], staying on source cell");
            #[cfg(feature = "demo-d442s-sense-to-connect")]
            self.d442s_outcome(
                ue_id,
                crate::sensing_hints::Outcome::Failed(crate::sensing_hints::ngap_cause_name(
                    &ho_fail.cause,
                )),
            );
            self.end_failed_preparation(
                ue_id,
                &format!("HANDOVER PREPARATION FAILURE {:?}", ho_fail.cause),
            )
            .await;
        }
    }

    /// Initiates a handover by sending HANDOVER REQUIRED to the AMF (source gNB side,
    /// TS 38.413 §8.4.1.1).
    ///
    /// Reachable since issue #39: `NgapMessage::InitiateHandover` is what drives it, from
    /// the RRC plane's measurement-report and NWDAF paths. Before this it carried
    /// `#[allow(dead_code)]` and no caller.
    ///
    /// Returns `false` when nothing was sent, so a caller can report a handover that did
    /// not start rather than logging one that did.
    async fn initiate_handover(&mut self, request: HandoverInitiation) -> bool {
        let ue_id = request.ue_id;
        // A HANDOVER COMMAND that is still on its way for the cancelled handover would
        // be taken for the answer to a new one.
        if self
            .guard_timers
            .is_pending(GuardTimer::HandoverCancelAck { ue_id })
        {
            warn!("UE[{ue_id}]: its last handover is still being cancelled; no new one");
            return false;
        }
        let Some(ctx) = self.ue_contexts.values().find(|c| c.ue_id == ue_id) else {
            warn!("Cannot initiate handover for unknown UE[{ue_id}]");
            return false;
        };
        // The AMF keys the handover from the KgNB of before until it has the answer
        if ctx.open_modifications.iter().any(|m| m.waits_for.is_some()) {
            warn!("UE[{ue_id}]: its key is being changed; no handover before that has ended");
            return false;
        }
        let Some(amf_ue_ngap_id) = ctx.amf_ue_ngap_id.map(|id| id as u64) else {
            warn!("UE[{ue_id}] has no AMF UE NGAP ID, cannot hand over");
            return false;
        };
        let (amf_ctx_id, ran_ue_ngap_id) = (ctx.amf_ctx_id, ctx.ran_ue_ngap_id as u32);
        let stream = ctx.stream_id;

        let config = &self.task_base.config;
        let plmn_bytes = config.plmn.to_ran_octets();
        let target_plmn_bytes = request.target_plmn.unwrap_or(config.plmn).to_ran_octets();
        let target_tac_bytes = tac_octets(request.target_tac);
        // TS 23.501 §5.3.4.1: the node chooses the target cell with regard to the
        // restrictions. Checked here for every trigger; RRC leaves the forbidden
        // neighbours out of its choice before.
        if let Some(why) = ctx.handover_refusal(
            target_plmn_bytes,
            target_tac_bytes,
            config.emergency_arp_priority_level,
        ) {
            warn!(
                "UE[{ue_id}] is not handed over to cell {:#x}: {why} (Mobility Restriction List)",
                request.target_cell_identity
            );
            return false;
        }

        // A real source-to-target transparent container (TS 38.413 §9.3.1.20): the UE's
        // own capabilities in an RRC `HandoverPreparationInformation`, the cell the
        // source means as the target, and where the UE has been. The `vec![0x00]` this
        // replaces told the target nothing at all.
        let rrc_container =
            match encode_handover_preparation_information(&HandoverPreparationParams {
                nr_capability: request.ue_nr_capability.clone(),
            }) {
                Ok(bytes) => bytes,
                Err(e) => {
                    error!("UE[{ue_id}]: cannot build the HandoverPreparationInformation: {e}");
                    return false;
                }
            };
        let source_container =
            match encode_source_to_target_container(&SourceToTargetContainerParams {
                rrc_container,
                target_cell: HandoverNrCgiValue {
                    plmn_identity: target_plmn_bytes,
                    nr_cell_identity: request.target_cell_identity,
                },
                source_cell: HandoverNrCgiValue {
                    plmn_identity: plmn_bytes,
                    nr_cell_identity: config.nci & 0xF_FFFF_FFFF,
                },
                time_in_source_cell_s: request.time_in_source_cell_s,
                dl_forwarding_proposed: ctx
                    .pdu_sessions
                    .values()
                    .map(|session| (session.psi, session.qfis()))
                    .collect(),
            }) {
                Ok(bytes) => bytes,
                Err(e) => {
                    error!("UE[{ue_id}]: cannot build the source-to-target container: {e}");
                    return false;
                }
            };

        // Every session the UE actually has. An empty list means the UE has no user
        // plane to move, which is a real state -- the placeholder "default entry" this
        // replaces asked the target to admit a session that did not exist.
        let pdu_sessions: Vec<PduSessionResourceHoRequiredItem> = self
            .ue_contexts
            .values()
            .find(|c| c.ue_id == ue_id)
            .map(|ctx| {
                ctx.pdu_sessions
                    .values()
                    .map(|sess| PduSessionResourceHoRequiredItem {
                        pdu_session_id: sess.psi,
                        // No direct path: this gNB does not know whether it reaches the
                        // target's N3 address, but both reach the UPF. The SMF arranges
                        // the forwarding through it (TS 23.502 §4.9.1.3.2, #901).
                        handover_required_transfer: encode_handover_required_transfer(false)
                            .unwrap_or_default(),
                    })
                    .collect()
            })
            .unwrap_or_default();
        if pdu_sessions.is_empty() {
            // `PDUSessionResourceListHORqd` is `SIZE(1..maxnoofPDUSessions)`, so an empty
            // list is not encodable at all -- and refusing is the honest answer anyway: a
            // UE with no PDU session has no user plane to move, and the old code's "add at
            // least a default entry" asked the target to admit a session that did not
            // exist.
            //
            // Found by a test: the encoder failed silently and `initiate_handover` still
            // reported success, which is precisely the no-op-that-logs-success this issue
            // is about.
            warn!(
                "UE[{ue_id}] has no PDU session, so there is nothing to hand over; \
                 refusing rather than sending an unencodable HANDOVER REQUIRED"
            );
            return false;
        }

        info!(
            "Initiating handover for UE[{ue_id}] to gNB {} cell {:#x} ({} session(s))",
            request.target_gnb_id,
            request.target_cell_identity,
            pdu_sessions.len()
        );
        let sent = self
            .send_handover_required(
                request.trigger.cause.clone(),
                amf_ctx_id,
                stream,
                amf_ue_ngap_id,
                ran_ue_ngap_id,
                &target_plmn_bytes,
                request.target_gnb_id,
                &target_tac_bytes,
                &source_container,
                &pdu_sessions,
            )
            .await;
        #[cfg(feature = "nextgsim-nkef")]
        if sent {
            let target_nci = request.target_cell_identity;
            self.offer_to_nkef(
                ue_id,
                crate::nkef::live::Event::HandoverRequired { target_nci },
            );
        }
        sent
    }

    #[allow(clippy::too_many_arguments)]
    /// Returns whether the message actually reached the wire, so a caller cannot report
    /// a handover that never started (issue #39).
    async fn send_handover_required(
        &mut self,
        cause: HandoverCause,
        amf_client_id: i32,
        stream: u16,
        amf_ue_ngap_id: u64,
        ran_ue_ngap_id: u32,
        plmn_bytes: &[u8; 3],
        target_gnb_id: u32,
        target_tac_bytes: &[u8; 3],
        source_container: &[u8],
        pdu_sessions: &[PduSessionResourceHoRequiredItem],
    ) -> bool {
        let params = HandoverRequiredParams {
            amf_ue_ngap_id,
            ran_ue_ngap_id,
            handover_type: HandoverTypeValue::Intra5gs,
            // The trigger's cause (nextgsim#483): "Handover desirable for radio
            // reasons" for a measurement-driven handover, as before.
            cause,
            target_id: TargetIdValue::TargetRanNodeId {
                global_ran_node_id: target_gnb_id.to_be_bytes().to_vec(),
                selected_tai: TaiValue {
                    plmn_identity: *plmn_bytes,
                    tac: *target_tac_bytes,
                },
            },
            direct_forwarding_path_availability: None,
            pdu_session_resource_list: pdu_sessions.to_vec(),
            source_to_target_transparent_container: source_container.to_vec(),
        };

        let sent = match encode_handover_required(&params) {
            Ok(data) => {
                self.send_ngap_ue_associated(amf_client_id, stream, data)
                    .await;
                info!(
                    "Sent Handover Required: amf_ue_ngap_id={}, ran_ue_ngap_id={}",
                    amf_ue_ngap_id, ran_ue_ngap_id
                );
                // TNGRELOCprep starts when preparation is actually on the wire, not
                // when it was decided: an encode failure leaves nothing to supervise.
                if let Some(ue_id) = self
                    .find_ue_by_ran_id(ran_ue_ngap_id as i64)
                    .map(|ctx| ctx.ue_id)
                {
                    let prep = Duration::from_secs(self.task_base.config.ngap_tngreloc_prep_secs);
                    self.guard_timers.start(
                        Instant::now(),
                        prep,
                        GuardTimer::HandoverPreparation { ue_id },
                    );
                }
                true
            }
            Err(e) => {
                error!("Failed to encode Handover Required: {}", e);
                false
            }
        };
        sent
    }

    /// The UE has arrived on this cell, which TS 38.413 §8.4.3 has the target
    /// tell the AMF: that is what makes the AMF switch the user plane.
    async fn handle_handover_access_completed(&mut self, ue_id: i32) {
        let target = self
            .ue_contexts
            .values()
            .find(|c| c.ue_id == ue_id)
            .map(|c| {
                (
                    (c.amf_ctx_id, c.stream_id),
                    c.amf_ue_ngap_id,
                    c.ran_ue_ngap_id as u32,
                )
            });
        match target {
            Some(((amf_ctx_id, stream), Some(amf_ue_ngap_id), ran_ue_ngap_id)) => {
                // Before the AMF has the path switched (#901)
                let arrived = GtpMessage::HandoverArrived { ue_id };
                if let Err(e) = self.task_base.gtp_tx.send(arrived).await {
                    error!("GTP not told that UE[{ue_id}] has arrived: {e}");
                }
                self.send_handover_notify(
                    amf_ctx_id,
                    stream,
                    amf_ue_ngap_id as u64,
                    ran_ue_ngap_id,
                )
                .await;
                #[cfg(feature = "nextgsim-nkef")]
                self.offer_to_nkef(ue_id, crate::nkef::live::Event::Arrived);
                let due = self
                    .ue_contexts
                    .get_mut(&ue_id)
                    .map(|ctx| ctx.location_reporting.on_arrival())
                    .unwrap_or_default();
                for report in due {
                    self.send_location_report(ue_id, report).await;
                }
            }
            Some((_, None, _)) => warn!(
                "UE[{ue_id}] arrived on this cell but has no AMF UE NGAP ID, \
                 so no HANDOVER NOTIFY can be sent"
            ),
            None => warn!("Handover access completed for unknown UE[{ue_id}]"),
        }
    }

    /// Carries out a location request of the AMF (TS 38.413 §8.12.1.2).
    async fn request_location(&mut self, ue_id: i32, request: &LocationReportingRequest) {
        let Some(ctx) = self.ue_contexts.get_mut(&ue_id) else {
            return;
        };
        info!("UE[{ue_id}]: location request {:?}", request.event);
        match ctx.location_reporting.apply(request) {
            Ok(Some(report)) => self.send_location_report(ue_id, report).await,
            Ok(None) => {}
            Err(cause) => self.send_location_failure(ue_id, &cause).await,
        }
    }

    /// Keeps the location request of a HANDOVER REQUEST until the UE arrives.
    async fn keep_location_request(
        &mut self,
        ue_id: i32,
        request: Option<&LocationReportingRequest>,
    ) {
        let (Some(request), Some(ctx)) = (request, self.ue_contexts.get_mut(&ue_id)) else {
            return;
        };
        if let Err(cause) = ctx.location_reporting.apply_before_arrival(request) {
            self.send_location_failure(ue_id, &cause).await;
        }
    }

    /// Sends a LOCATION REPORT (TS 38.413 §8.12.3). In RRC_INACTIVE it has the last
    /// known location with its time stamp (TS 23.502 §4.10): the UE was suspended in
    /// this cell and its RAN notification area is this cell, so the presence in an
    /// area is known as well (Annex D.2).
    async fn send_location_report(&self, ue_id: i32, report: LocationReportDue) {
        let Some((ctx, amf_ue_ngap_id)) = self.ue_with_amf_id(ue_id) else {
            return;
        };
        let config = &self.task_base.config;
        let gnb = GnbId {
            plmn_identity: config.plmn.to_ran_octets(),
            gnb_id_value: config.gnb_id(),
            gnb_id_length: config.gnb_id_length,
        };
        let location = UserLocationInfoNr {
            time_stamp: ctx.inactive_since,
            ..cell_location(config)
        };
        let areas = report
            .areas
            .into_iter()
            .map(|area| {
                let presence = if area.contains(&gnb, &location) {
                    AreaPresence::In
                } else {
                    AreaPresence::Out
                };
                (area, presence)
            })
            .collect();
        let params = LocationReportParams {
            amf_ue_ngap_id,
            ran_ue_ngap_id: ctx.ran_ue_ngap_id as u32,
            location,
            event: report.event,
            areas,
        };
        match encode_location_report(&params) {
            Ok(data) => {
                self.send_ngap_ue_associated(ctx.amf_ctx_id, ctx.stream_id, data)
                    .await;
                info!("UE[{ue_id}]: sent Location Report for {:?}", report.event);
            }
            Err(e) => error!("Failed to encode Location Report: {e}"),
        }
    }

    /// Sends a LOCATION REPORTING FAILURE INDICATION (TS 38.413 §8.12.2).
    async fn send_location_failure(&self, ue_id: i32, cause: &NgSetupFailureCause) {
        let Some((ctx, amf_ue_ngap_id)) = self.ue_with_amf_id(ue_id) else {
            return;
        };
        warn!("UE[{ue_id}]: location request refused: {cause:?}");
        match encode_location_reporting_failure_indication(
            amf_ue_ngap_id,
            ctx.ran_ue_ngap_id as u32,
            cause,
        ) {
            Ok(data) => {
                self.send_ngap_ue_associated(ctx.amf_ctx_id, ctx.stream_id, data)
                    .await;
            }
            Err(e) => error!("Failed to encode Location Reporting Failure Indication: {e}"),
        }
    }

    /// The context and AMF UE NGAP ID of a UE the AMF knows.
    fn ue_with_amf_id(&self, ue_id: i32) -> Option<(&NgapUeContext, u64)> {
        let ctx = self.ue_contexts.get(&ue_id)?;
        Some((ctx, ctx.amf_ue_ngap_id? as u64))
    }

    /// Notes that a UE went to RRC_INACTIVE or came back.
    async fn handle_ue_inactivity(&mut self, ue_id: i32, inactive: bool) {
        if let Some(ctx) = self.ue_contexts.get_mut(&ue_id) {
            ctx.inactive_since = inactive.then(|| {
                let now = nextgsim_gtp::ntp_timestamp(std::time::SystemTime::now());
                ((now >> 32) as u32).to_be_bytes()
            });
        }
        if !inactive {
            // By way of NGAP, so that RLS has the new keys of the DRBs before.
            let msg = crate::tasks::RlsMessage::UeInactivity { ue_id, inactive };
            if let Err(e) = self.task_base.rls_tx.send(msg).await {
                error!("RLS not told that UE[{ue_id}] has resumed: {e}");
            }
        }
    }

    /// Sends Handover Notify to AMF (target gNB side)
    /// Called after UE has completed handover to target cell
    async fn send_handover_notify(
        &self,
        amf_client_id: i32,
        stream: u16,
        amf_ue_ngap_id: u64,
        ran_ue_ngap_id: u32,
    ) {
        let params = HandoverNotifyParams {
            amf_ue_ngap_id,
            ran_ue_ngap_id,
            user_location_info: cell_location(&self.task_base.config),
        };

        match encode_handover_notify(&params) {
            Ok(data) => {
                self.send_ngap_ue_associated(amf_client_id, stream, data)
                    .await;
                info!(
                    "Sent Handover Notify: amf_ue_ngap_id={}, ran_ue_ngap_id={}",
                    amf_ue_ngap_id, ran_ue_ngap_id
                );
            }
            Err(e) => {
                error!("Failed to encode Handover Notify: {}", e);
            }
        }
    }

    // ========================================================================
    // Path Switch Procedure (TS 38.413 Section 8.4.4)
    // ========================================================================

    /// Sends a Path Switch Request to the AMF (target gNB side, Xn handover).
    ///
    /// Requests the 5GC to switch the DL GTP-U termination point to this gNB
    /// for all PDU sessions of the given UE. The per-session
    /// `PathSwitchRequestTransfer` carries the real DL F-TEID allocated here.
    async fn send_path_switch_request(&mut self, ue_id: i32, source_amf_ue_ngap_id: u64) {
        let gnb_ip = self.task_base.config.n3_address();

        let (amf_ctx_id, ran_ue_ngap_id, stream, sessions, ue_security_capabilities) = {
            let ctx = match self.ue_contexts.get(&ue_id) {
                Some(c) => c,
                None => {
                    warn!("Cannot send Path Switch Request for unknown UE[{}]", ue_id);
                    return;
                }
            };
            let sessions: Vec<PathSwitchSessionItem> = ctx
                .pdu_sessions
                .values()
                .map(|sess| PathSwitchSessionItem {
                    pdu_session_id: sess.psi,
                    dl_tunnel: GtpTunnelInfo {
                        address: gnb_ip,
                        teid: sess.uplink_teid,
                    },
                    // Every flow that this gNB serves (TS 38.413 §9.3.4.8): the SMF
                    // takes the others as released (#953).
                    accepted_qfis: sess.qfis(),
                })
                .collect();
            // The AMF compares them with its own (TS 33.501 §6.7.3.1, #898)
            let Some(caps) = ctx.ue_security_capabilities.as_ref() else {
                error!(
                    "Cannot send Path Switch Request for UE[{ue_id}]: its security \
                     capabilities are not known"
                );
                return;
            };
            let caps = UeSecurityCapabilityBits {
                nr_encryption: caps.nr_encryption_algorithms,
                nr_integrity: caps.nr_integrity_algorithms,
                eutra_encryption: caps.eutra_encryption_algorithms.unwrap_or(0),
                eutra_integrity: caps.eutra_integrity_algorithms.unwrap_or(0),
            };
            (
                ctx.amf_ctx_id,
                ctx.ran_ue_ngap_id,
                ctx.stream_id,
                sessions,
                caps,
            )
        };

        if sessions.is_empty() {
            warn!(
                "Cannot send Path Switch Request for UE[{}]: no PDU sessions",
                ue_id
            );
            return;
        }

        let params = PathSwitchRequestParams {
            ran_ue_ngap_id: ran_ue_ngap_id as u32,
            source_amf_ue_ngap_id,
            user_location_info: cell_location(&self.task_base.config),
            ue_security_capabilities,
            sessions,
        };

        match encode_path_switch_request(&params) {
            Ok(bytes) => {
                self.send_ngap_ue_associated(amf_ctx_id, stream, bytes)
                    .await;
                info!(
                    "Sent Path Switch Request: ue_id={}, ran_ue_ngap_id={}, source_amf_ue_ngap_id={}",
                    ue_id, ran_ue_ngap_id, source_amf_ue_ngap_id
                );
            }
            Err(e) => {
                error!("Failed to encode Path Switch Request: {}", e);
            }
        }
    }

    /// Handles Path Switch Request Acknowledge from AMF.
    ///
    /// Switches the UL GTP-U tunnels to the (possibly new) UPF endpoints, re-resolves
    /// each session's user-plane security policy (issue #32), and hands the fresh
    /// `{NH, NCC}` to RRC, which stores it for the UE's next key (#897).
    async fn handle_path_switch_request_acknowledge(
        &mut self,
        _client_id: i32,
        _stream: u16,
        ack: PathSwitchRequestAcknowledgeData,
    ) {
        info!(
            "Path Switch Request Acknowledge: amf_ue_ngap_id={}, ran_ue_ngap_id={}, ncc={}, {} switched sessions",
            ack.amf_ue_ngap_id,
            ack.ran_ue_ngap_id,
            ack.next_hop_chaining_count,
            ack.switched_sessions.len()
        );

        let ue_id = match self.find_ue_by_ran_id(ack.ran_ue_ngap_id as i64) {
            Some(ctx) => ctx.ue_id,
            None => {
                warn!(
                    "Path Switch Request Acknowledge for unknown RAN-UE-NGAP-ID {}",
                    ack.ran_ue_ngap_id
                );
                return;
            }
        };

        // Adopt the AMF-assigned ID (it can change across the path switch)
        if let Some(ctx) = self.ue_contexts.get_mut(&ue_id) {
            ctx.amf_ue_ngap_id = Some(ack.amf_ue_ngap_id as i64);
        }

        // TS 23.502 §4.9.1.2.2 step 7 (RACS): with a UE Radio Capability ID in the
        // acknowledge and no capability set held for it, the target NG-RAN node
        // requests the mapping from the AMF.
        if ack.ue_radio_capability_id.is_some() {
            let amf_id = self
                .ue_contexts
                .get(&ue_id)
                .map(|c| c.amf_ctx_id)
                .unwrap_or(_client_id);
            self.resolve_ue_radio_capability(
                amf_id,
                ue_id,
                None,
                ack.ue_radio_capability_id.clone(),
                false,
                false,
            )
            .await;
        }
        // Republish to the CLI registry (issue #199). Not merely additive here: the
        // AMF UE NGAP ID can CHANGE across a path switch, so an entry left at the
        // old value would report an ID the AMF no longer answers to.
        self.sync_ue_context_to_app(ue_id).await;

        // The key in use stays: the pair is for the next one (TS 33.501 §6.9.2.3.2,
        // #897). With the New Security Context Indicator it is a new initial KgNB, and
        // the UE gets that at once, as after a UE CONTEXT MODIFICATION REQUEST (#994).
        if !ack.new_security_context {
            self.to_rrc.send(RrcMessage::StoreNextHop {
                ue_id,
                next_hop: crate::rrc::ue_context::NextHop {
                    nh: ack.next_hop_nh,
                    ncc: ack.next_hop_chaining_count,
                },
            });
        } else if self.task_base.config.as_security_enabled {
            self.last_key_change = self.last_key_change.wrapping_add(1);
            self.to_rrc.send(RrcMessage::ChangeKgnb {
                ue_id,
                change: self.last_key_change,
                kgnb: ack.next_hop_nh,
            });
        }

        // Update UL tunnels for switched sessions and notify the GTP task
        for session in &ack.switched_sessions {
            // TS 38.413 §9.3.4.10: the Acknowledge transfer restates the SMF's
            // user-plane security policy to the *new* serving node, which is this gNB
            // after an Xn handover. Re-resolved against this gNB's own negotiated
            // algorithms, because the source node's decision was made with keys and a
            // build this one does not necessarily share (issue #32).
            if let Some(policy) = session.security_indication {
                match self.resolve_up_security(ue_id, session.pdu_session_id, Some(policy)) {
                    Ok((policy, decision)) => {
                        let mut drb_ids = Vec::new();
                        if let Some(s) = self
                            .ue_contexts
                            .get_mut(&ue_id)
                            .and_then(|ctx| ctx.pdu_sessions.get_mut(&session.pdu_session_id))
                        {
                            s.up_security_policy = policy;
                            s.up_security = decision;
                            drb_ids = s.drb_ids();
                        }
                        if let Some(ctx) = self.ue_contexts.get_mut(&ue_id) {
                            if decision.any() {
                                ctx.drb_identities.used_with_key(session.pdu_session_id);
                            }
                        }
                        self.install_drb_security(
                            ue_id,
                            session.pdu_session_id,
                            &drb_ids,
                            decision,
                            false,
                        )
                        .await;
                    }
                    Err(refusal) => {
                        // The path switch has already been acknowledged, so there is
                        // no response left to refuse in. Warned and the session left
                        // as it was rather than protected on a policy this gNB cannot
                        // meet -- reporting success here would be the lie #32 is
                        // about, and silently downgrading is the other one.
                        warn!(
                            "Path switch for PSI {} carries a user-plane security policy \
                             this gNB cannot satisfy: {refusal}",
                            session.pdu_session_id
                        );
                    }
                }
            }

            let updated = self.ue_contexts.get_mut(&ue_id).and_then(|ctx| {
                ctx.pdu_sessions.get_mut(&session.pdu_session_id).map(|s| {
                    if let Some(tunnel) = session.ul_tunnel {
                        s.downlink_teid = tunnel.teid;
                        s.upf_address = tunnel.address;
                    }
                    s.clone()
                })
            });

            if let Some(s) = updated {
                let resource = PduSessionResource {
                    psi: s.psi as i32,
                    qfi: s.qfi,
                    // Empty, and that is the correct value here rather than a gap: a
                    // path switch moves the N3 tunnel and touches no QoS flow, and the
                    // GTP task treats a modify's flow list as a delta (issue #44), so
                    // an empty one leaves the session's SDAP mapping exactly as the
                    // setup built it.
                    qos_flows: Vec::new(),
                    session_ambr: None,
                    // A path switch touches no QoS flow; empty leaves monitoring as is.
                    qos_monitoring: Vec::new(),
                    // NgapPduSession stores UPF TEID in downlink_teid and gNB TEID in
                    // uplink_teid (internal convention); the GTP task expects the opposite
                    // (uplink_teid = UPF dest). Map across the boundary here.
                    qos_flows_to_release: Vec::new(),
                    uplink_teid: s.downlink_teid,
                    downlink_teid: s.uplink_teid,
                    upf_address: s.upf_address,
                };
                let msg = GtpMessage::SessionModify { ue_id, resource };
                if let Err(e) = self.task_base.gtp_tx.send(msg).await {
                    error!(
                        "Failed to send SessionModify after path switch for PSI {}: {}",
                        session.pdu_session_id, e
                    );
                }
            } else {
                warn!(
                    "Path switch acknowledged unknown PDU session {}",
                    session.pdu_session_id
                );
            }
        }

        info!("Path switch completed for UE[{}]", ue_id);
    }

    /// Handles Path Switch Request Failure from AMF.
    ///
    /// Per TS 38.413 §8.4.4.3 the gNB releases the UE-associated resources
    /// when the path switch is rejected.
    async fn handle_path_switch_request_failure(
        &mut self,
        _client_id: i32,
        _stream: u16,
        failure: PathSwitchRequestFailureData,
    ) {
        warn!(
            "Path Switch Request Failure: amf_ue_ngap_id={}, ran_ue_ngap_id={}, released sessions={:?}",
            failure.amf_ue_ngap_id, failure.ran_ue_ngap_id, failure.released_sessions
        );

        let ue_id = match self.find_ue_by_ran_id(failure.ran_ue_ngap_id as i64) {
            Some(ctx) => ctx.ue_id,
            None => {
                warn!(
                    "Path Switch Request Failure for unknown RAN-UE-NGAP-ID {}",
                    failure.ran_ue_ngap_id
                );
                return;
            }
        };

        // Release the sessions the 5GC reported as released (with cause)
        for (psi, cause) in &failure.released_sessions {
            info!(
                "Releasing PDU session {} after path switch failure (cause: {:?})",
                psi, cause
            );
            self.remove_session(ue_id, *psi).await;
            let msg = GtpMessage::SessionRelease {
                ue_id,
                psi: *psi as i32,
            };
            if let Err(e) = self.task_base.gtp_tx.send(msg).await {
                error!("Failed to send SessionRelease to GTP: {}", e);
            }
        }

        // The UE context at the target gNB is released after a failed switch
        self.handle_ue_context_release_request(ue_id, UeReleaseRequestCause::RanOriginated)
            .await;
    }

    // ========================================================================
    // Helper Methods
    // ========================================================================

    /// Handles an operational NGAP PDU that could not be routed to a handler.
    ///
    /// Per TS 38.413 §8.7.5 (Error Indication) and §10 (handling of
    /// unknown/erroneous messages) the NG-RAN node answers with an Error
    /// Indication. We distinguish two cases:
    ///   * the PDU did not APER-decode at all → transfer-syntax-error (no
    ///     CriticalityDiagnostics, since the procedure code is unknown);
    ///   * the PDU decoded but no handler exists for the procedure →
    ///     abstract-syntax-error (ignore-and-notify) with CriticalityDiagnostics
    ///     carrying the offending procedure code.
    async fn handle_unroutable_pdu(&self, amf_id: i32, pdu_bytes: &[u8]) {
        let params = unroutable_error_params(pdu_bytes);
        match decode_ngap_pdu(pdu_bytes) {
            Ok(_) => warn!(
                "Unsupported NGAP procedure from AMF[{}]; sending Error Indication \
                 (abstract syntax error)",
                amf_id
            ),
            Err(e) => warn!(
                "Undecodable NGAP PDU from AMF[{}] ({}); sending Error Indication \
                 (transfer syntax error)",
                amf_id, e
            ),
        }
        self.send_error_indication(amf_id, params).await;
    }

    /// Encodes and sends an NGAP Error Indication to the AMF.
    ///
    /// Error Indication is non-UE-associated here (the offending PDU could not
    /// be tied to a known UE context), so it is sent on stream 0.
    async fn send_error_indication(&self, amf_id: i32, params: ErrorIndicationParams) {
        match encode_error_indication(&params) {
            Ok(data) => {
                self.send_ngap_non_ue(amf_id, 0, data).await;
            }
            Err(e) => {
                error!("Failed to encode Error Indication: {}", e);
            }
        }
    }

    /// Sends an Error Indication on `stream`: UE-associated when non-zero, the
    /// Error Indication then being about a UE-associated message (§8.7.5.1).
    async fn send_error_indication_on(
        &self,
        amf_id: i32,
        stream: u16,
        params: ErrorIndicationParams,
    ) {
        match encode_error_indication(&params) {
            Ok(data) => self.send_ngap_on(amf_id, stream, data).await,
            Err(e) => error!("Failed to encode Error Indication: {}", e),
        }
    }

    /// Sends `data` UE-associated on `stream`, or non-UE-associated on stream 0.
    async fn send_ngap_on(&self, amf_id: i32, stream: u16, data: Vec<u8>) {
        if stream == 0 {
            self.send_ngap_non_ue(amf_id, 0, data).await;
        } else {
            self.send_ngap_ue_associated(amf_id, stream, data).await;
        }
    }

    /// The §10.3.4.2 report waiting on the current request's response.
    fn pending_notify_lock(&self) -> std::sync::MutexGuard<'_, Option<PendingNotify>> {
        self.pending_notify
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// `data` with the pending ignore-and-notify report attached, when `data` is
    /// the response to the request that carried it (TS 38.413 §10.3.4.2: "report
    /// in the response message of the procedure"); the report is then consumed.
    /// Every outbound PDU passes here, so no response encoder needs to know.
    fn with_pending_diagnostics(&self, data: Vec<u8>) -> Vec<u8> {
        let mut pending = self.pending_notify_lock();
        let Some(p) = pending.as_ref() else {
            return data;
        };
        match super::unknown_ies::with_criticality_diagnostics(
            &data,
            p.procedure_code,
            &p.diagnostics,
        ) {
            Some(reported) => {
                *pending = None;
                reported
            }
            None => data,
        }
    }

    /// [`Self::with_pending_diagnostics`] for PDUs of which one will be sent.
    fn with_pending_diagnostics_in<const N: usize>(&self, pdus: [Vec<u8>; N]) -> [Vec<u8>; N] {
        let pending = self.pending_notify_lock().take();
        let Some(p) = pending else {
            return pdus;
        };
        pdus.map(|pdu| {
            super::unknown_ies::with_criticality_diagnostics(&pdu, p.procedure_code, &p.diagnostics)
                .unwrap_or(pdu)
        })
    }

    /// Sends an NGAP PDU for non-UE-associated signaling (stream 0)
    async fn send_ngap_non_ue(&self, amf_id: i32, stream: u16, data: Vec<u8>) {
        let data = self.with_pending_diagnostics(data);
        let msg = SctpMessage::SendMessage {
            client_id: amf_id,
            stream,
            buffer: OctetString::from_slice(&data),
        };

        if let Err(e) = self.task_base.sctp_tx.send(msg).await {
            error!("Failed to send NGAP PDU to SCTP: {}", e);
        }
    }

    /// Sends an NGAP PDU for UE-associated signaling (stream > 0).
    ///
    /// Returns whether the PDU reached the SCTP task. Most callers have nothing to do
    /// differently either way and ignore it — but a caller that goes on to act as though
    /// the AMF has been told something does need to know, and used to have no way to ask
    /// (issue #169).
    async fn send_ngap_ue_associated(&self, amf_id: i32, stream: u16, data: Vec<u8>) -> bool {
        let data = self.with_pending_diagnostics(data);
        debug!(
            "Sending UE-associated NGAP PDU: amf_id={}, stream={}, len={}",
            amf_id,
            stream,
            data.len()
        );
        let msg = SctpMessage::SendMessage {
            client_id: amf_id,
            stream,
            buffer: OctetString::from_slice(&data),
        };

        if let Err(e) = self.task_base.sctp_tx.send(msg).await {
            error!("Failed to send NGAP PDU to SCTP: {}", e);
            return false;
        }
        true
    }

    /// Sends AN release to RRC
    async fn send_an_release(&mut self, ue_id: i32) {
        self.send_an_release_and_wait(ue_id, None).await;
    }

    /// Sends AN release to RRC, with the seconds that the UE has to wait before it
    /// tries again
    async fn send_an_release_and_wait(&mut self, ue_id: i32, wait_time: Option<u8>) {
        let msg = RrcMessage::AnRelease { ue_id, wait_time };
        self.to_rrc.send(msg);
    }

    /// Store the UE-AMBR of a message from the AMF, if it has one, and hand it to the
    /// GTP task, which uses it for the UE's non-GBR QoS flows (TS 38.413 §8.2.1.2,
    /// §8.3.1.2, §8.3.4.2, §8.6.2.2; TS 23.501 §5.7.2.6; #891).
    async fn use_ue_ambr(&mut self, ue_id: i32, ambr: Option<UeAggregateMaxBitRate>) {
        let Some(ambr) = ambr else {
            return;
        };
        if let Some(ctx) = self.ue_contexts.get_mut(&ue_id) {
            ctx.ue_ambr = Some(ambr);
            self.send_gtp_ue_context_update(ue_id, None).await;
        }
    }

    /// Stores the Mobility Restriction List of a UE (#1022).
    fn use_mobility_restrictions(&mut self, ue_id: i32, list: Option<MobilityRestrictions>) {
        if let Some(ctx) = self.ue_contexts.get_mut(&ue_id) {
            ctx.mobility_restrictions = list;
            self.tell_forbidden_neighbours(ue_id);
        }
    }

    /// Tells RRC which configured neighbours it must leave out when it chooses a target
    /// for `ue_id`, if they have changed: with the list, or with the QoS flows.
    fn tell_forbidden_neighbours(&mut self, ue_id: i32) {
        let config = &self.task_base.config;
        let Some(ctx) = self.ue_contexts.get_mut(&ue_id) else {
            return;
        };
        let cells: Vec<u64> = config
            .handover_neighbours
            .iter()
            .filter(|n| {
                ctx.handover_refusal(
                    n.plmn.unwrap_or(config.plmn).to_ran_octets(),
                    tac_octets(n.tac),
                    config.emergency_arp_priority_level,
                )
                .is_some()
            })
            .map(|n| n.nci)
            .collect();
        if cells != ctx.forbidden_neighbours {
            ctx.forbidden_neighbours.clone_from(&cells);
            self.to_rrc
                .send(RrcMessage::ForbiddenNeighbours { ue_id, cells });
        }
    }

    /// Sends GTP UE context update
    async fn send_gtp_ue_context_update(&self, ue_id: i32, amf_ue_ngap_id: Option<i64>) {
        let update = GtpUeContextUpdate {
            ue_id,
            amf_ue_ngap_id,
            ue_ambr: self
                .ue_contexts
                .get(&ue_id)
                .and_then(|ctx| ctx.ue_ambr.as_ref())
                .map(|ambr| BitRates {
                    dl: ambr.dl,
                    ul: ambr.ul,
                }),
        };
        let msg = GtpMessage::UeContextUpdate { ue_id, update };
        if let Err(e) = self.task_base.gtp_tx.send(msg).await {
            error!("Failed to send UE context update to GTP: {}", e);
        }
    }

    /// Gives the App task the AMFs with an NG interface, when they have changed (#1042).
    fn sync_amf_list_to_app(&mut self) {
        let mut amfs: Vec<_> = self
            .amf_contexts
            .values()
            .filter(|ctx| ctx.is_selectable())
            .map(|ctx| crate::app::AmfContext {
                amf_id: ctx.ctx_id,
                amf_name: ctx.amf_name.clone(),
            })
            .collect();
        amfs.sort_unstable_by_key(|amf| amf.amf_id);
        if amfs != self.shown_amfs {
            self.shown_amfs.clone_from(&amfs);
            self.to_app.send(AppMessage::AmfList(amfs));
        }
    }

    /// Updates initialization status and notifies App task
    async fn update_initialization_status(&mut self) {
        self.sync_amf_list_to_app();
        let any_ready = self
            .amf_contexts
            .values()
            .any(NgapAmfContext::is_selectable);

        if any_ready != self.is_initialized {
            self.is_initialized = any_ready;

            // Notify App task
            let msg = AppMessage::StatusUpdate(StatusUpdate {
                status_type: StatusType::NgapIsUp,
                value: any_ready,
            });
            self.to_app.send(msg);

            // If initialized, notify RRC to power on radio; when the last AMF goes,
            // power it off again, so the cell is barred instead of admitting RRC
            // connections nothing can serve (#336).
            if any_ready {
                let msg = RrcMessage::RadioPowerOn;
                self.to_rrc.send(msg);
                info!("NGAP initialized, radio powered on");
            } else {
                self.to_rrc.send(RrcMessage::RadioPowerOff);
                warn!("No AMF is ready: radio powered off, the cell is barred");
            }
        }
    }

    // ========================================================================
    // MBS (Multicast/Broadcast Service) Procedures (Rel-17)
    // ========================================================================

    /// Routes an inbound MBS session procedure into [`NgapMbsManager`]
    /// (TS 38.413 §9.2.9), returning whether this PDU was one.
    ///
    /// Called from `handle_ngap_pdu` after the UE-associated and NG-interface
    /// procedures and before `handle_unroutable_pdu`, so a PDU that is not an
    /// MBS procedure still earns its Error Indication. Returning `false` rather
    /// than sending one here keeps that single decision in one place.
    ///
    /// The three procedures handled are the AMF-initiated ones the RAN must
    /// answer or act on:
    ///
    /// - **71** `id-MulticastSessionActivation`: record the session and reply
    ///   `MulticastSessionActivationResponse` echoing `id-MBS-SessionID`.
    /// - **72** `id-MulticastSessionDeactivation`: tear the session down and
    ///   reply `MulticastSessionDeactivationResponse`.
    /// - **74** `id-MulticastGroupPaging`: page the group if this gNB serves one
    ///   of the TAIs named. Criticality is *ignore* for the area list, and the
    ///   procedure has **no** response message, so nothing is sent back.
    ///
    /// 73 `id-MulticastSessionUpdate` and 68 `id-BroadcastSessionSetup` are not
    /// handled: both carry `MBS-SessionTNLInfo5GC`, an MB-UPF shared-tunnel
    /// descriptor this node has no user-plane path for, so answering them
    /// successfully would claim a delivery capability that does not exist. They
    /// fall through to the Error Indication, which is the conformant reply to an
    /// unsupported procedure (TS 38.413 §8.7.5).
    async fn handle_mbs_pdu(&mut self, amf_id: i32, pdu_bytes: &[u8]) -> bool {
        let Ok(pdu) = decode_ngap_pdu(pdu_bytes) else {
            return false;
        };

        if let Ok(req) = parse_multicast_session_activation_request(&pdu) {
            self.handle_multicast_session_activation(amf_id, &req.mbs_session_id)
                .await;
            return true;
        }

        if let Ok(req) = parse_multicast_session_deactivation_request(&pdu) {
            self.handle_multicast_session_deactivation(amf_id, &req.mbs_session_id)
                .await;
            return true;
        }

        if let Ok(paging) = parse_multicast_group_paging(&pdu) {
            self.handle_ngap_multicast_group_paging(amf_id, &paging)
                .await;
            return true;
        }

        false
    }

    /// The cell identity `NgapMbsManager` tracks MBS activations against.
    ///
    /// The simulated gNB radiates exactly one cell, so the served cell is the
    /// one derived from the configured NCI — the same value the RRC layer uses
    /// as its `physCellId`, so "active in this cell" means the same thing on
    /// both sides of the stack.
    fn served_mbs_cell_id(&self) -> i32 {
        i32::from(phys_cell_id_from_nci(self.task_base.config.nci))
    }

    /// The gNB-side facts an NRPPa answer is built from (TS 38.455 §9.2.2).
    ///
    /// Everything here comes from this node's own configuration and the
    /// conventions the rest of the stack already uses: the PCI is
    /// `phys_cell_id_from_nci`, the same value the RRC layer presents, so an LMF
    /// correlating an NRPPa result against a UE's LPP report sees one cell rather
    /// than two.
    fn nrppa_cell_info(&self) -> NrppaCellInfo {
        let config = &self.task_base.config;

        // ValueRSRP-NR ::= INTEGER (0..127) maps -156..-31 dBm in 1 dB steps
        // (TS 38.133 §10.1.6). Clamp rather than wrap: a wrapped RSRP reports a
        // signal strength nobody configured.
        let ss_rsrp = config.nrppa_serving_rsrp_dbm.clamp(-156, -31) + 156;

        NrppaCellInfo {
            plmn_identity: config.plmn.to_ran_octets(),
            // NRCellIdentifier is BIT STRING (SIZE(36)), so only the low 36 bits
            // of the configured NCI are on the wire.
            nr_cell_identity: config.nci & 0xF_FFFF_FFFF,
            tac: [
                ((config.tac >> 16) & 0xFF) as u8,
                ((config.tac >> 8) & 0xFF) as u8,
                (config.tac & 0xFF) as u8,
            ],
            nr_pci: phys_cell_id_from_nci(config.nci),
            nr_arfcn: config.dl_arfcn,
            #[allow(clippy::cast_sign_loss)] // clamped to 0..=125 above
            ss_rsrp: ss_rsrp as u8,
            trp_ids: config.nrppa_trp_ids.clone(),
        }
    }

    /// Decodes an NGAP NRPPa transport, answers the tunnelled NRPPa procedure and
    /// sends the answer back on the matching uplink transport (TS 38.455 §8.2).
    ///
    /// Returns `true` when an NRPPa transport was recognised, so the dispatch
    /// chain stops; `false` leaves the PDU to the next arm and ultimately to
    /// `handle_unroutable_pdu`. As with `handle_mbs_pdu`, a recognised transport
    /// this node cannot answer is reported here and then falls through, so the
    /// single decision to emit an Error Indication stays in one place — which is
    /// the conformant reply to an unsupported procedure (TS 38.413 §8.7.5).
    ///
    /// The three procedures answered are the ones a positioning-capable NG-RAN
    /// node is obliged to answer:
    ///
    /// - **2** `id-e-CIDMeasurementInitiation` (§8.2.1): reply with an E-CID
    ///   MEASUREMENT INITIATION RESPONSE carrying the serving cell and SS-RSRP.
    /// - **9** `id-positioningInformationExchange` (§8.2.6): reply with the SFN
    ///   timing reference.
    /// - **16** `id-tRPInformationExchange` (§8.2.8): reply with this node's TRPs.
    ///
    /// And the gNB's half of Multi-RTT (#347), which depends on what this node
    /// configured for the UE ([`Self::nrppa_decision`]):
    ///
    /// - **9** with Requested SRS Transmission Characteristics: the UE's SRS
    ///   Configuration as well.
    /// - **17** `id-positioningActivation` (§8.2.9) and **18**
    ///   `id-positioningDeactivation` (§8.2.10).
    /// - **11** `id-Measurement` (§8.5.1): a gNB Rx-Tx time difference per TRP.
    async fn handle_nrppa_transport(&mut self, amf_id: i32, pdu_bytes: &[u8]) -> bool {
        let request = match parse_downlink_nrppa_transport(pdu_bytes) {
            Ok(request) => request,
            // Not an NRPPa transport at all: leave it to the rest of the chain.
            Err(NrppaError::NotNrppaTransport) => return false,
            Err(e) => {
                // It WAS an NRPPa transport, but this node cannot answer it.
                // Falling through earns the Error Indication.
                warn!("NRPPa transport from AMF[{amf_id}] could not be answered: {e}");
                return false;
            }
        };

        // The RAN's own handle for this measurement. Allocated per request so two
        // measurements for one UE are distinguishable, which is what the LMF pairs
        // its own id against (TS 38.455 §9.2.4).
        let ran_ue_measurement_id = self.next_nrppa_measurement_id();

        // RelativeTime1900: the NTP-format instant SFN 0 of this cell began. The
        // simulator has no frame clock reaching NGAP, so the cell's start time is
        // reported as the epoch this node counts SFNs from, which is 0 — an
        // honest "SFN 0 is my time origin" rather than a fabricated timestamp.
        let sfn_initialisation_time = 0;

        let procedure = request.procedure.clone();
        let decision = self.nrppa_decision(&request);
        let response = match build_nrppa_answer(
            &request,
            &self.nrppa_cell_info(),
            ran_ue_measurement_id,
            sfn_initialisation_time,
            &decision,
        ) {
            Ok(Some(response)) => response,
            Ok(None) => {
                info!(
                    "NRPPa {} from AMF[{}] applied",
                    nrppa_procedure_name(&procedure),
                    amf_id
                );
                return true;
            }
            Err(e) => {
                warn!("Failed to build the NRPPa response for AMF[{amf_id}]: {e}");
                return false;
            }
        };

        let data = match encode_uplink_nrppa_transport(&response) {
            Ok(data) => data,
            Err(e) => {
                error!("Failed to encode the uplink NRPPa transport: {e}");
                return false;
            }
        };

        match &response.association {
            NrppaAssociation::UeAssociated { ran_ue_ngap_id, .. } => {
                // UE-associated signalling rides the UE's own SCTP stream
                // (TS 38.412 §7). `check_ap_ids` has refused an unknown UE.
                let stream = self
                    .ue_contexts
                    .values()
                    .find(|ctx| ctx.ran_ue_ngap_id == i64::from(*ran_ue_ngap_id))
                    .map_or(0, |ctx| ctx.stream_id);

                info!(
                    "NRPPa {} from AMF[{}] answered for RAN-UE-NGAP-ID {} on stream {}",
                    nrppa_procedure_name(&procedure),
                    amf_id,
                    ran_ue_ngap_id,
                    stream
                );
                self.send_ngap_ue_associated(amf_id, stream, data).await;
            }
            NrppaAssociation::NonUeAssociated { routing_id } => {
                // Non-UE-associated signalling is stream 0 (TS 38.412 §7).
                info!(
                    "NRPPa {} from AMF[{}] answered for LMF routing id {:02x?}",
                    nrppa_procedure_name(&procedure),
                    amf_id,
                    routing_id
                );
                self.send_ngap_non_ue(amf_id, 0, data).await;
            }
        }

        true
    }

    /// Allocates the next `RAN-UE-Measurement-ID` (TS 38.455 §9.2.4,
    /// `UE-Measurement-ID ::= INTEGER (1..256, ...)`).
    ///
    /// Wraps at 256 back to 1 rather than to 0: the constraint's lower bound is 1,
    /// so 0 is not an encodable measurement id.
    /// What this node decides for an NRPPa request that depends on its state:
    /// the UE's positioning SRS, and the TRP measurement of the UE transmitting
    /// it (#347).
    fn nrppa_decision(&mut self, request: &NrppaRequest) -> NrppaDecision {
        // The NGAP UE id of a UE-associated request's target.
        let target = match &request.association {
            NrppaAssociation::UeAssociated { ran_ue_ngap_id, .. } => self
                .ue_contexts
                .values()
                .find(|ctx| ctx.ran_ue_ngap_id == i64::from(*ran_ue_ngap_id))
                .map(|ctx| ctx.ue_id),
            NrppaAssociation::NonUeAssociated { .. } => None,
        };
        let live: std::collections::HashSet<i32> =
            self.ue_contexts.values().map(|ctx| ctx.ue_id).collect();
        let cell = self.nrppa_cell_info();

        match &request.procedure {
            NrppaProcedure::PositioningInformationExchange {
                requested_srs: Some(resource_type),
            } => NrppaDecision::PositioningInformation(match target {
                Some(ue_id) => self.positioning_srs.configure(
                    ue_id,
                    *resource_type,
                    cell.nr_pci,
                    srs_point_a(cell.nr_arfcn),
                    |id| live.contains(&id),
                ),
                // An SRS is configured in a UE this node serves.
                None => Err(NrppaRadioCause::Unspecified),
            }),
            NrppaProcedure::PositioningActivation(activation) => {
                NrppaDecision::PositioningActivation(
                    target
                        .ok_or(NrppaRadioCause::Unspecified)
                        .and_then(|ue_id| self.positioning_srs.activate(ue_id, *activation))
                        .map(|()| nrppa_cell_time_now()),
                )
            }
            NrppaProcedure::PositioningDeactivation(deactivation) => {
                if let Some(ue_id) = target {
                    self.positioning_srs.deactivate(ue_id, *deactivation);
                }
                NrppaDecision::PositioningDeactivation
            }
            NrppaProcedure::Measurement(req) => {
                NrppaDecision::Measurement(self.measure_trps(req, &cell, &live))
            }
            _ => NrppaDecision::FromCell,
        }
    }

    /// The gNB Rx-Tx time difference (§8.5.1) of each requested TRP of this
    /// node, measured on the UE whose active SRS the request names.
    ///
    /// The simulated UE applies no timing advance: it transmits aligned to the
    /// downlink it receives, so the uplink reaches the TRP one round trip after
    /// the TRP's downlink went out, and the gNB Rx-Tx time difference is
    /// 2 d / c for the UE at distance d. Every TRP of this node is at the cell.
    fn measure_trps(
        &mut self,
        req: &nextgsim_ngap::procedures::nrppa::TrpMeasurementRequest,
        cell: &NrppaCellInfo,
        live: &std::collections::HashSet<i32>,
    ) -> Result<(u32, Vec<TrpRxTxMeasurement>), NrppaRadioCause> {
        // Periodic reporting (the Measurement Report procedure) is not
        // supported, and gNB Rx-Tx is the one quantity measured.
        if !req.on_demand
            || !req
                .quantities
                .contains(&TRP_MEASUREMENT_GNB_RX_TX_TIME_DIFF)
        {
            return Err(NrppaRadioCause::RequestedItemNotSupported);
        }
        let trps: Vec<u16> = req
            .trp_ids
            .iter()
            .copied()
            .filter(|id| *id >= 1 && cell.trp_ids.contains(id))
            .collect();
        if trps.is_empty() {
            return Err(NrppaRadioCause::RequestedItemNotSupported);
        }
        let ue_id = self
            .positioning_srs
            .measured_ue(&req.srs_resource_sets, |id| live.contains(&id))?;
        let metres = self
            .task_base
            .ue_distances
            .get(ue_id)
            .ok_or(NrppaRadioCause::RequestedItemTemporarilyNotAvailable)?;
        let rx_tx_seconds = 2.0 * metres / SPEED_OF_LIGHT_M_PER_S;
        let time = nrppa_cell_time_now();
        let ran_measurement_id = self.next_nrppa_ran_measurement_id;
        self.next_nrppa_ran_measurement_id = ran_measurement_id % 65_536 + 1;
        Ok((
            ran_measurement_id,
            trps.into_iter()
                .map(|trp_id| TrpRxTxMeasurement {
                    trp_id,
                    rx_tx_seconds,
                    time,
                })
                .collect(),
        ))
    }

    fn next_nrppa_measurement_id(&mut self) -> u16 {
        // UE-Measurement-ID is INTEGER (1..15, ..., 16..256) (TS 38.455 §9.2.4):
        // 16..256 are extension values, encodable since #231.
        let id = self.next_nrppa_measurement_id;
        self.next_nrppa_measurement_id = if id >= NRPPA_UE_MEASUREMENT_ID_MAX {
            1
        } else {
            id + 1
        };
        id
    }

    /// Applies a `MulticastSessionActivationRequest` and answers it
    /// (TS 38.413 §9.2.9.1 / §9.2.9.2).
    async fn handle_multicast_session_activation(
        &mut self,
        amf_id: i32,
        mbs_session_id: &MbsSessionId,
    ) {
        let cell_id = self.served_mbs_cell_id();

        // A multicast session, not broadcast: the activation procedures of
        // §9.2.9 are the multicast ones (broadcast uses 66-68), so per-UE
        // membership applies and `ue_join` must be accepted.
        let mut session =
            GnbMbsSession::new_multicast(mbs_session_id.tmgi_hex(), mbs_session_id.tmgi);
        session.activate_cell(cell_id);

        let session = self.mbs_ngap_sessions.start_session(session);
        info!(
            "MulticastSessionActivationRequest from AMF[{}]: TMGI={} activated in cell {} \
             ({} MBS session(s) now active)",
            amf_id,
            session.tmgi_hex(),
            cell_id,
            self.mbs_ngap_sessions.session_count()
        );

        match encode_multicast_session_activation_response(mbs_session_id) {
            Ok(data) => {
                // MBS session procedures are non-UE-associated, so stream 0
                // (TS 38.412 §7).
                self.send_ngap_non_ue(amf_id, 0, data).await;
            }
            Err(e) => {
                error!("Failed to encode MulticastSessionActivationResponse: {}", e);
            }
        }
    }

    /// Applies a `MulticastSessionDeactivationRequest` and answers it
    /// (TS 38.413 §9.2.9.3 / §9.2.9.4).
    ///
    /// A TMGI this gNB never activated is still answered with a successful
    /// outcome: the AMF's intent -- that the session not be delivered here --
    /// already holds, so a failure would tell it to retry a teardown that has
    /// nothing left to tear down.
    async fn handle_multicast_session_deactivation(
        &mut self,
        amf_id: i32,
        mbs_session_id: &MbsSessionId,
    ) {
        match self.mbs_ngap_sessions.stop_session(&mbs_session_id.tmgi) {
            Some(session) => info!(
                "MulticastSessionDeactivationRequest from AMF[{}]: TMGI={} deactivated \
                 ({} UE(s) had joined)",
                amf_id,
                session.tmgi_hex(),
                session.joined_ues.len()
            ),
            None => warn!(
                "MulticastSessionDeactivationRequest from AMF[{}] for TMGI={}, which is not \
                 active here; acknowledging anyway",
                amf_id,
                mbs_session_id.tmgi_hex()
            ),
        }

        match encode_multicast_session_deactivation_response(mbs_session_id) {
            Ok(data) => self.send_ngap_non_ue(amf_id, 0, data).await,
            Err(e) => {
                error!(
                    "Failed to encode MulticastSessionDeactivationResponse: {}",
                    e
                );
            }
        }
    }

    /// Applies a `MulticastGroupPaging` (TS 38.413 §9.2.9.5).
    ///
    /// The procedure has no response message. The gNB pages only if it serves
    /// one of the TAIs in `MulticastGroupPagingAreaList` and is actually
    /// radiating the paged session, since paging for a group this cell does not
    /// carry would wake UEs that have nothing to receive.
    async fn handle_ngap_multicast_group_paging(
        &mut self,
        amf_id: i32,
        paging: &nextgsim_ngap::procedures::mbs::MulticastGroupPagingData,
    ) {
        let config = &self.task_base.config;
        let served_plmn = config.plmn.to_ran_octets();
        let served_tac = [
            ((config.tac >> 16) & 0xFF) as u8,
            ((config.tac >> 8) & 0xFF) as u8,
            (config.tac & 0xFF) as u8,
        ];

        let serves_a_paged_tai = paging
            .paging_tais
            .iter()
            .any(|tai| tai.plmn_identity == served_plmn && tai.tac == served_tac);

        if !serves_a_paged_tai {
            debug!(
                "MulticastGroupPaging from AMF[{}] for TMGI={} names no served TAI \
                 (served plmn={:02x?} tac={:02x?}); ignoring",
                amf_id,
                paging.mbs_session_id.tmgi_hex(),
                served_plmn,
                served_tac
            );
            return;
        }

        let cell_id = self.served_mbs_cell_id();
        let is_radiating = self
            .mbs_ngap_sessions
            .sessions_for_cell(cell_id)
            .iter()
            .any(|s| s.tmgi == paging.mbs_session_id.tmgi);

        if !is_radiating {
            warn!(
                "MulticastGroupPaging from AMF[{}] for TMGI={}, which is not active in cell {}; \
                 nothing to page",
                amf_id,
                paging.mbs_session_id.tmgi_hex(),
                cell_id
            );
            return;
        }

        let joined = self
            .mbs_ngap_sessions
            .get(&paging.mbs_session_id.tmgi)
            .map_or(0, |s| s.joined_ues.len());

        info!(
            "MulticastGroupPaging from AMF[{}]: TMGI={} is active in cell {} with {} joined UE(s)",
            amf_id,
            paging.mbs_session_id.tmgi_hex(),
            cell_id,
            joined
        );
    }

    /// Applies the per-UE MBS membership changes carried on a PDU Session
    /// procedure, returning the per-session outcome for the response transfer.
    ///
    /// TS 23.247 delivers a multicast MBS session to a UE *through* a PDU
    /// session, so membership is UE-associated and travels on these procedures
    /// rather than on the non-UE-associated §9.2.9 ones:
    ///
    /// - `MBSSessionSetupRequestList` (318) on a Setup Request, and
    ///   `MBSSessionSetuporModifyRequestList` (319) on a Modify Request, join;
    /// - `MBSSessionToReleaseList` (317) on a Modify Request leaves.
    ///
    /// A join is admitted only for a TMGI this gNB is already radiating in the
    /// UE's serving cell. Refusing the rest is deliberate and matches why
    /// procedures 68 and 73 are left unrouted: bringing a new MBS session up here
    /// would require the Distribution Setup procedures (69/70) against the
    /// MB-UPF, which this node has no user-plane path for, so admitting the join
    /// would tell the AMF a UE is receiving traffic that cannot reach it.
    ///
    /// Leaves are not reported per session: TS 38.413 gives
    /// `MBSSessionToReleaseList` no response counterpart, so the Modify Response
    /// as a whole acknowledges them.
    ///
    /// Joins are applied before leaves, so a TMGI named in *both* lists of one
    /// Modify ends up **not** a member. The two lists are independent IEs and the
    /// spec does not order them, but a request that both adds and removes the same
    /// membership is contradictory, and dropping it is the safe reading: the gNB
    /// then delivers nothing rather than delivering traffic the AMF may have meant
    /// to stop.
    fn apply_mbs_membership_changes(
        &mut self,
        ue_id: i32,
        joins: &[MbsSessionJoinRequest],
        leaves: &[MbsSessionLeaveRequest],
    ) -> Vec<MbsSessionJoinOutcome> {
        let cell_id = self.served_mbs_cell_id();
        let mut outcomes = Vec::with_capacity(joins.len());

        for join in joins {
            let outcome = match self.mbs_ngap_sessions.join_ue(&join.tmgi, ue_id, cell_id) {
                Ok(accepted) => {
                    info!(
                        "UE {} joined MBS session TMGI={} in cell {} ({} member(s){}); \
                         {} associated flow(s)",
                        ue_id,
                        tmgi_hex(&join.tmgi),
                        cell_id,
                        accepted.member_count,
                        if accepted.newly_joined {
                            ""
                        } else {
                            ", already a member"
                        },
                        join.associated_qos_flows.len()
                    );
                    MbsSessionJoinOutcome {
                        tmgi: join.tmgi,
                        area_session_id: join.area_session_id,
                        refused_with: None,
                    }
                }
                Err(refusal) => {
                    warn!(
                        "UE {} cannot join MBS session TMGI={}: {}",
                        ue_id,
                        tmgi_hex(&join.tmgi),
                        refusal.reason()
                    );
                    MbsSessionJoinOutcome {
                        tmgi: join.tmgi,
                        area_session_id: join.area_session_id,
                        refused_with: Some(mbs_join_refusal_cause(refusal)),
                    }
                }
            };
            outcomes.push(outcome);
        }

        for leave in leaves {
            if self.mbs_ngap_sessions.leave_ue(&leave.tmgi, ue_id) {
                info!(
                    "UE {} left MBS session TMGI={} (cause {:?})",
                    ue_id,
                    tmgi_hex(&leave.tmgi),
                    leave.cause
                );
            } else {
                debug!(
                    "UE {} was not a member of MBS session TMGI={}; nothing to leave",
                    ue_id,
                    tmgi_hex(&leave.tmgi)
                );
            }
        }

        outcomes
    }
}

/// The changes a PDU Session Resource Modify makes to a session's QoS flow to
/// DRB mapping, and the mapping after them (TS 38.413 §8.2.3.2, TS 38.331
/// SDAP-Config; nextgsim #701).
///
/// `specs` is the mapping the UE was told. Each flow in `changed` comes with the
/// DRB that the QFI→DRB policy gives it, which is the one the gNB's own SDAP
/// entity takes for the same modify (`GtpMessage::SessionModify`), or `None` for
/// the session's first DRB `primary`. A flow in `released` is mapped to no DRB. So:
/// - a new flow is mapped to its DRB, which is set up when the session does not
///   have it yet (#952);
/// - a flow already on another DRB is remapped to it, listed only in the new DRB's
///   `mappedQoS-FlowsToAdd` ("the QFI value of the remapped QoS flow
///   is only included in mappedQoS-FlowsToAdd in sdap-Config corresponding to the
///   new DRB and not included in mappedQoS-FlowsToRelease in sdap-Config
///   corresponding to the old DRB");
/// - a released flow is released from the DRB it was on;
/// - a flow already on its DRB, or a released flow on no DRB, changes nothing.
///
/// Returns one [`DrbMappingUpdate`] per DRB whose mapping changed, in the
/// order of `specs`, the new DRBs, and the new mapping. No update when nothing
/// changed (the modify then has no AN resource change to signal), or when the
/// session has no DRB (none was set up, or none of its DRBs is `primary`).
fn drb_mapping_updates(
    specs: &[DrbSpec],
    primary: u8,
    changed: &[(u8, Option<DrbSpec>)],
    released: &[u8],
) -> DrbChange {
    let mut after = specs.to_vec();
    let Some(primary) = after.iter().position(|s| s.drb_id == primary) else {
        return DrbChange {
            after,
            ..DrbChange::default()
        };
    };
    let mut released_from: Vec<Vec<u8>> = vec![Vec::new(); after.len()];
    let mut touched = vec![false; after.len()];
    for &qfi in released {
        if let Some(i) = after.iter().position(|s| s.qfis.contains(&qfi)) {
            after[i].qfis.retain(|q| *q != qfi);
            released_from[i].push(qfi);
            touched[i] = true;
        }
    }
    for (qfi, drb) in changed {
        let target = match drb {
            None => primary,
            Some(drb) => match after.iter().position(|s| s.drb_id == drb.drb_id) {
                Some(i) => i,
                None => {
                    after.push(DrbSpec {
                        qfis: Vec::new(),
                        ..drb.clone()
                    });
                    after.len() - 1
                }
            },
        };
        let current = after.iter().position(|s| s.qfis.contains(qfi));
        if current == Some(target) {
            continue;
        }
        if let Some(i) = current {
            after[i].qfis.retain(|q| q != qfi);
        }
        after[target].qfis.push(*qfi);
        for i in current.into_iter().chain([target]) {
            if let Some(t) = touched.get_mut(i) {
                *t = true;
            }
        }
    }
    let updates = (0..specs.len())
        .filter(|&i| touched[i])
        .map(|i| DrbMappingUpdate {
            spec: after[i].clone(),
            released_qfis: std::mem::take(&mut released_from[i]),
        })
        .collect();
    DrbChange {
        updates,
        new_drbs: after[specs.len()..].to_vec(),
        after,
    }
}

/// What [`drb_mapping_updates`] makes of a modify.
#[derive(Debug, Default)]
struct DrbChange {
    /// The established DRBs whose mapping changes
    updates: Vec<DrbMappingUpdate>,
    /// The DRBs to set up
    new_drbs: Vec<DrbSpec>,
    /// Every DRB of the session after the change
    after: Vec<DrbSpec>,
}

/// The QFI→DRB policy (issue #44) on `flows`.
#[cfg(feature = "sdap-dataplane")]
fn qfi_drb_map(flows: &[QosFlow]) -> QfiDrbMap {
    let mut map = QfiDrbMap::new();
    for flow in flows {
        map.admit_flow(flow.qfi, flow.five_qi);
    }
    map
}

/// Whether one of `flows` goes on the GBR DRB of its session.
#[cfg_attr(not(feature = "sdap-dataplane"), allow(unused_variables))]
fn wants_gbr_drb(flows: &[QosFlow]) -> bool {
    #[cfg(feature = "sdap-dataplane")]
    return !qfi_drb_map(flows).qfis_for(DrbChoice::Gbr).is_empty();
    #[cfg(not(feature = "sdap-dataplane"))]
    false
}

/// A QoS flow of a setup request, as admitted: this gNB refuses none.
fn admitted_flow(flow: &nextgsim_ngap::procedures::transfer::QosFlowSetupInfo) -> QosFlow {
    QosFlow {
        qfi: flow.qfi,
        five_qi: flow.five_qi,
        gbr: flow.gbr,
        arp_priority_level: Some(flow.arp_priority_level),
    }
}

/// The Session-AMBR that an NGAP transfer states, if it does.
fn session_ambr(dl: Option<u64>, ul: Option<u64>) -> Option<BitRates> {
    Some(BitRates { dl: dl?, ul: ul? })
}

/// The TMGI as uppercase hex, for logging.
fn tmgi_hex(tmgi: &[u8; 6]) -> String {
    tmgi.iter().map(|b| format!("{b:02X}")).collect()
}

/// The NGAP cause for a refused MBS join.
///
/// TS 38.413 §9.3.1.2 defines `unknown-MBS-Session-ID` and
/// `indicated-MBS-session-area-information-not-served-by-the-gNB` for exactly
/// these two cases. Both are **extension additions** to `CauseRadioNetwork`
/// (whose extension root ends at 44), and the vendored APER codec rejects
/// extended enumerated values on encode
/// (asn1-codegen `asn1-codecs/src/per/common/encode/mod.rs`: "Encode of extended
/// enumerated not yet implemented"). Emitting the precise cause would therefore
/// fail to encode the whole response transfer and lose the unicast session with
/// it, so a refusal is reported as `radio-network/unspecified` and the precise
/// reason is logged by the caller. The refusal itself is faithful; only its cause
/// code is coarser than the spec allows.
fn mbs_join_refusal_cause(refusal: MbsJoinRefusal) -> NgSetupFailureCause {
    let _ = refusal;
    NgSetupFailureCause::RadioNetwork(RadioNetworkCause::Unspecified)
}

/// Builds the Error Indication parameters for an NGAP PDU that the gNB could
/// not route (TS 38.413 §8.7.5 / §10).
///
/// * undecodable PDU → transfer-syntax-error (no CriticalityDiagnostics);
/// * decoded but unsupported procedure → abstract-syntax-error
///   (ignore-and-notify) with CriticalityDiagnostics carrying the procedure
///   code and triggering-message kind.
fn unroutable_error_params(pdu_bytes: &[u8]) -> ErrorIndicationParams {
    match decode_ngap_pdu(pdu_bytes) {
        Ok(pdu) => {
            let (proc_code, trigger) = ngap_procedure_code(&pdu);
            let mut p = error_indication_abstract_syntax_error(None, None, false);
            p.criticality_diagnostics = Some(CriticalityDiagnosticsInfo {
                procedure_code: Some(proc_code),
                triggering_message: Some(trigger),
                procedure_criticality: None,
                ies_criticality_diagnostics: Vec::new(),
            });
            p
        }
        Err(_) => error_indication_transfer_syntax_error(None, None),
    }
}

/// Serializes a 5G-S-TMSI UE paging identity into the canonical 48-bit form
/// for an RRC Paging record (TS 23.003 §2.10.1): AMF Set ID (10 bits) +
/// AMF Pointer (6 bits) packed into 2 octets, followed by the 32-bit 5G-TMSI.
fn serialize_five_g_s_tmsi(identity: &UePagingIdentityValue) -> Vec<u8> {
    match identity {
        UePagingIdentityValue::FiveGSTmsi(tmsi) => {
            let mut out = Vec::with_capacity(6);
            // AMF Set ID is 10 bits, AMF Pointer is 6 bits -> 16 bits.
            let packed = ((tmsi.amf_set_id & 0x3FF) << 6) | (tmsi.amf_pointer as u16 & 0x3F);
            out.extend_from_slice(&packed.to_be_bytes());
            out.extend_from_slice(&tmsi.five_g_tmsi);
            out
        }
    }
}

/// The speed of light in vacuum, m/s.
const SPEED_OF_LIGHT_M_PER_S: f64 = 299_792_458.0;

/// Seconds from the NTP epoch (1900) to the Unix epoch (1970).
const NTP_TO_UNIX_SECONDS: u128 = 2_208_988_800;

/// This cell's SFN and 30 kHz slot now. The Positioning Information Response
/// gives SFN Initialisation Time 0, i.e. SFN 0 began at the NTP epoch, so the
/// cell clock is the wall clock counted from 1900.
fn nrppa_cell_time_now() -> CellTime {
    let since_unix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros();
    CellTime::from_micros_since_sfn0(since_unix + NTP_TO_UNIX_SECONDS * 1_000_000)
}

/// The spec name of an NRPPa procedure, for logging (TS 38.455 §8.2).
fn nrppa_procedure_name(procedure: &NrppaProcedure) -> &'static str {
    match procedure {
        NrppaProcedure::ECidMeasurementInitiation { .. } => "E-CID Measurement Initiation",
        NrppaProcedure::PositioningInformationExchange { .. } => "Positioning Information Exchange",
        NrppaProcedure::TrpInformationExchange { .. } => "TRP Information Exchange",
        NrppaProcedure::PositioningActivation(_) => "Positioning Activation",
        NrppaProcedure::PositioningDeactivation(_) => "Positioning Deactivation",
        NrppaProcedure::Measurement(_) => "Measurement",
    }
}

/// Extracts the NGAP procedure code and triggering-message kind from a decoded
/// PDU, for populating CriticalityDiagnostics in an Error Indication
/// (TS 38.413 §9.3.1.3).
fn ngap_procedure_code(pdu: &NGAP_PDU) -> (u8, TriggeringMessageValue) {
    match pdu {
        NGAP_PDU::InitiatingMessage(m) => (
            m.procedure_code.0,
            TriggeringMessageValue::InitiatingMessage,
        ),
        NGAP_PDU::SuccessfulOutcome(m) => (
            m.procedure_code.0,
            TriggeringMessageValue::SuccessfulOutcome,
        ),
        NGAP_PDU::UnsuccessfulOutcome(m) => (
            m.procedure_code.0,
            TriggeringMessageValue::UnsuccessfulOutcome,
        ),
    }
}

// ============================================================================
// Task Implementation
// ============================================================================

#[async_trait::async_trait]
impl Task for NgapTask {
    type Message = NgapMessage;

    async fn run(&mut self, mut rx: mpsc::Receiver<TaskMessage<Self::Message>>) {
        info!("NGAP task started");

        // Guard timers are polled rather than each armed as its own task: one tick
        // handles every pending timer, and the granularity bounds the overshoot (a
        // timer fires within one tick of its deadline, never before it -- `expired`
        // compares deadlines, so the tick rate cannot make one fire early).
        let mut guard_tick = tokio::time::interval(Duration::from_millis(500));
        guard_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

        loop {
            let msg = tokio::select! {
                // In this order: what waits for a task goes before the work that adds
                // to it. This task reads its own queue however much waits, because the
                // RRC and App tasks wait for room there (#902).
                biased;
                () = self.to_rrc.deliver_next() => continue,
                () = self.to_app.deliver_next() => continue,
                _ = guard_tick.tick() => {
                    self.process_expired_guard_timers(Instant::now()).await;
                    continue;
                }
                msg = rx.recv() => msg,
            };
            match msg {
                Some(TaskMessage::Message(msg)) => match msg {
                    NgapMessage::SctpAssociationUp {
                        client_id,
                        association_id,
                        in_streams,
                        out_streams,
                    } => {
                        self.handle_association_up(
                            client_id,
                            association_id,
                            in_streams,
                            out_streams,
                        )
                        .await;
                    }
                    NgapMessage::SctpAssociationDown { client_id } => {
                        self.handle_association_down(client_id).await;
                    }
                    NgapMessage::ReceiveNgapPdu {
                        client_id,
                        stream,
                        pdu,
                    } => {
                        self.handle_ngap_pdu(client_id, stream, pdu).await;
                    }
                    NgapMessage::InitialNasDelivery {
                        ue_id,
                        pdu,
                        redcap,
                        rrc_establishment_cause,
                        registered_amf,
                        s_nssai_list,
                    } => {
                        self.handle_initial_nas_delivery(
                            ue_id,
                            pdu,
                            redcap,
                            rrc_establishment_cause,
                            registered_amf,
                            s_nssai_list,
                        )
                        .await;
                    }
                    NgapMessage::UplinkNasDelivery { ue_id, pdu } => {
                        self.handle_uplink_nas_delivery(ue_id, pdu).await;
                    }
                    NgapMessage::RadioLinkFailure { ue_id } => {
                        self.handle_radio_link_failure(ue_id).await;
                    }
                    NgapMessage::AsKeyRefreshed { ue_id, kgnb } => {
                        self.rekey_as_context(ue_id, kgnb, false).await;
                    }
                    NgapMessage::KeyChangeEnded {
                        ue_id,
                        change,
                        kgnb,
                    } => {
                        self.handle_key_change_ended(ue_id, change, kgnb).await;
                    }
                    NgapMessage::WarningBroadcast {
                        amf_id,
                        id,
                        completed,
                    } => {
                        let response =
                            encode_write_replace_warning_response(id, completed.as_ref());
                        self.send_warning_response(amf_id, response).await;
                    }
                    NgapMessage::WarningCancelled {
                        amf_id,
                        id,
                        cancelled,
                    } => {
                        let response = encode_pws_cancel_response(id, cancelled.as_ref());
                        self.send_warning_response(amf_id, response).await;
                    }
                    NgapMessage::UeReestablished { ue_id } => {
                        self.handle_ue_reestablished(ue_id).await;
                    }
                    NgapMessage::UeInactivity { ue_id, inactive } => {
                        self.handle_ue_inactivity(ue_id, inactive).await;
                    }
                    NgapMessage::NasNotDelivered { ue_id, pdu, cause } => {
                        self.handle_nas_not_delivered(ue_id, &pdu, cause).await;
                    }
                    NgapMessage::InitiateHandover(request) => {
                        self.handle_initiate_handover(*request).await;
                    }
                    NgapMessage::DrbsFrozen { ue_id, drbs } => {
                        self.handle_drbs_frozen(ue_id, drbs).await;
                    }
                    NgapMessage::HandoverAccessCompleted { ue_id } => {
                        self.handle_handover_access_completed(ue_id).await;
                    }
                    NgapMessage::SendPathSwitchRequest {
                        ue_id,
                        source_amf_ue_ngap_id,
                    } => {
                        // TS 38.413 §8.4.4, the Xn counterpart. The production caller
                        // `send_path_switch_request` never had.
                        self.send_path_switch_request(ue_id, source_amf_ue_ngap_id)
                            .await;
                    }
                    NgapMessage::ArmUpSetupFault { psi } => {
                        self.arm_up_setup_fault(psi);
                    }
                    NgapMessage::SendNgRemovalRequest { amf_id } => {
                        self.send_ng_removal_request(amf_id).await;
                    }
                    NgapMessage::SendRanConfigurationUpdate { amf_id } => {
                        // Per-association: RAN CONFIGURATION UPDATE is sent on the
                        // NG-C interface instance whose configuration it describes,
                        // so `None` fans out to every Ready AMF rather than picking
                        // one arbitrarily.
                        let targets: Vec<i32> = match amf_id {
                            Some(id) => vec![id],
                            None => self
                                .amf_contexts
                                .values()
                                .filter(|c| c.is_selectable())
                                .map(|c| c.ctx_id)
                                .collect(),
                        };
                        for id in targets {
                            self.send_ran_configuration_update(id, false).await;
                        }
                    }
                    NgapMessage::UeRadioCapabilityInformation {
                        ue_id,
                        ue_radio_capability,
                    } => {
                        self.report_ue_radio_capability(ue_id, ue_radio_capability)
                            .await;
                    }
                    NgapMessage::PduSessionResourceNotify {
                        ue_id,
                        released_sessions,
                        notified_sessions,
                    } => {
                        self.release_lost_sessions(ue_id, &released_sessions).await;
                        self.send_pdu_session_resource_notify(
                            ue_id,
                            released_sessions,
                            notified_sessions,
                        )
                        .await;
                    }
                    NgapMessage::UeContextReleaseRequest { ue_id, cause } => {
                        self.handle_ue_context_release_request(ue_id, cause).await;
                    }
                },
                Some(TaskMessage::Shutdown) => {
                    info!("NGAP task received shutdown signal");
                    break;
                }
                None => {
                    info!("NGAP task channel closed");
                    break;
                }
            }
        }

        info!(
            "NGAP task stopped, {} AMF contexts, {} UE contexts",
            self.amf_contexts.len(),
            self.ue_contexts.len()
        );
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
#[path = "ap_id_tests.rs"]
mod ap_id_tests;

mod ng_removal;

#[cfg(test)]
pub(crate) mod tests {
    mod data_forwarding;
    mod drb_identities;
    mod location_reporting;
    mod plmn_octets;
    mod qos_flows;
    mod slice_groups;
    mod tnl_associations;

    use super::*;
    use crate::tasks::{GnbTaskBase, DEFAULT_CHANNEL_CAPACITY};
    use nextgsim_common::config::GnbConfig;
    use nextgsim_common::Plmn;
    use nextgsim_ngap::procedures::initial_context_setup::UeSecurityCapabilitiesValue;
    use nextgsim_ngap::procedures::initial_ue_message::{
        parse_initial_ue_message, InitialUeMessageData,
    };

    /// The DRBs of a UE's first session with this identity
    fn numbered(psi: u8) -> SessionDrbs {
        SessionDrbs {
            default_drb: psi,
            gbr_drb: Some(psi + 16),
        }
    }

    fn test_config() -> GnbConfig {
        GnbConfig {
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

    #[test]
    fn as_keys_of_one_kgnb_are_distinct() {
        use nextgsim_crypto::kdf::{derive_rrc_up_key, AlgorithmTypeDistinguisher};

        // AS keys derived from KgNB are distinct per algorithm-type distinguisher
        // and non-zero (TS 33.501 Annex A.8).
        let kgnb = [0x11u8; 32];
        let k_rrc_enc = derive_rrc_up_key(&kgnb, AlgorithmTypeDistinguisher::RrcEnc, 2);
        let k_rrc_int = derive_rrc_up_key(&kgnb, AlgorithmTypeDistinguisher::RrcInt, 2);
        let k_up_enc = derive_rrc_up_key(&kgnb, AlgorithmTypeDistinguisher::UpEnc, 2);
        assert_ne!(k_rrc_enc, [0u8; 16]);
        assert_ne!(k_rrc_enc, k_rrc_int);
        assert_ne!(k_rrc_enc, k_up_enc);
    }

    #[test]
    fn test_gnb_drb_reconfiguration_is_valid_and_carries_qfis() {
        use nextgsim_rrc::codec::decode_rrc;
        use nextgsim_rrc::codec::generated::DL_DCCH_Message;
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            build_drb_reconfiguration_params, is_rrc_reconfiguration, DrbRlcMode,
        };

        // The single-DRB shape `establish_drb` used before issue #44 and still produces
        // byte for byte without `sdap-dataplane`: PDU session 5, DRB 5, LCID 8, accepted
        // QFIs 1 & 9, and the A3 measConfig from THIS gNB's configuration (issue #170).
        // The result must be a decodable DL-DCCH RRCReconfiguration.
        let params = build_drb_reconfiguration_params(
            0,
            5,
            5,
            8,
            &[1, 9],
            true,
            DrbIntegrityProtection::Disabled,
            DrbRlcMode::Unacknowledged,
            a3_meas_config_params(&test_config()),
        )
        .unwrap();
        let bytes = encode_rrc_reconfiguration(&params).unwrap();
        assert!(!bytes.is_empty());
        let msg: DL_DCCH_Message = decode_rrc(&bytes).unwrap();
        assert!(is_rrc_reconfiguration(&msg));
    }

    /// `establish_drb`'s message must carry the gNB's A3 margin (issue #170).
    ///
    /// The PRODUCTION-caller assertion: `build_drb_reconfiguration_params` can take
    /// a measConfig, and this is what says the live path passes one. Without it the
    /// feature would be "correct but unreachable" — the gNB would still send a
    /// measConfig-less reconfiguration and every test above would pass.
    #[tokio::test]
    async fn establish_drb_configures_the_ues_a3_reporting_margin() {
        use nextgsim_rrc::procedures::meas_config::read_a3_meas_configs;
        use nextgsim_rrc::procedures::rrc_reconfiguration::decode_rrc_reconfiguration;

        let mut config = test_config();
        // A margin no default in this tree holds, so a reproduced default cannot
        // pass for a signalled one.
        config.cho_a3_offset_db = 11.0;
        config.cho_hysteresis_db = 3.5;
        let (task_base, _app_rx, _ngap_rx, mut rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);

        // One flow with no 5QI, so the QFI→DRB policy puts it on the default DRB and
        // this measConfig assertion sees one bearer with `sdap-dataplane` on or off.
        assert!(
            task.establish_drb(
                1,
                1,
                numbered(1),
                &[QosFlow::new(1, None)],
                DrbIntegrityProtection::Disabled,
                None
            )
            .await
        );

        let pdu = loop {
            match rrc_rx.try_recv() {
                Ok(TaskMessage::Message(RrcMessage::RrcReconfiguration { pdu, .. })) => break pdu,
                Ok(_) => continue,
                Err(_) => panic!("establish_drb must hand an RRCReconfiguration to the RRC task"),
            }
        };

        let data = decode_rrc_reconfiguration(pdu.data()).expect("a decodable reconfiguration");
        let signalled = data
            .meas_config
            .expect("the live DRB reconfiguration must carry a measConfig");
        let read = read_a3_meas_configs(&signalled);
        assert_eq!(read.len(), 1, "one A3 reporting binding");
        assert_eq!(
            read[0].meas_id, 1,
            "measId 1, which REPLACES the UE's pre-signalling default"
        );
        assert_eq!(
            read[0].a3_offset_half_db, 22,
            "the gNB's configured 11 dB, in 0.5 dB units"
        );
        assert_eq!(
            read[0].hysteresis_half_db, 7,
            "the gNB's configured 3.5 dB, in 0.5 dB units"
        );
    }

    /// And a margin TS 38.331 cannot carry costs the UE its measConfig and
    /// NOTHING else: the DRB half of the same message still goes out.
    #[tokio::test]
    async fn an_unsignallable_margin_still_establishes_the_drb() {
        use nextgsim_rrc::procedures::rrc_reconfiguration::decode_rrc_reconfiguration;

        let mut config = test_config();
        config.cho_a3_offset_db = 99.0;
        let (task_base, _app_rx, _ngap_rx, mut rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);

        // One flow with no 5QI, so the QFI→DRB policy puts it on the default DRB and
        // this measConfig assertion sees one bearer with `sdap-dataplane` on or off.
        assert!(
            task.establish_drb(
                1,
                1,
                numbered(1),
                &[QosFlow::new(1, None)],
                DrbIntegrityProtection::Disabled,
                None
            )
            .await
        );

        let pdu = loop {
            match rrc_rx.try_recv() {
                Ok(TaskMessage::Message(RrcMessage::RrcReconfiguration { pdu, .. })) => break pdu,
                Ok(_) => continue,
                Err(_) => {
                    panic!("the DRB must still be established when the margin is unsignallable")
                }
            }
        };
        let data = decode_rrc_reconfiguration(pdu.data()).expect("a decodable reconfiguration");
        assert!(
            data.meas_config.is_none(),
            "an unsignallable margin must be omitted, not clamped"
        );
        assert!(
            data.radio_bearer_config.is_some(),
            "and the DRB half must survive"
        );
    }

    /// The RRCReconfiguration `establish_drb` hands the RRC task for PDU session 1,
    /// decoded with the RRC crate's own codec: the bytes the UE receives.
    async fn drb_setup_on_the_wire(
        config: GnbConfig,
        accepted_flows: &[QosFlow],
        integrity_protection: DrbIntegrityProtection,
    ) -> nextgsim_rrc::procedures::rrc_reconfiguration::RrcReconfigurationData {
        use nextgsim_rrc::procedures::rrc_reconfiguration::decode_rrc_reconfiguration;

        let (task_base, _app_rx, _ngap_rx, mut rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        assert!(
            task.establish_drb(
                1,
                1,
                numbered(1),
                accepted_flows,
                integrity_protection,
                None
            )
            .await
        );
        let pdu = loop {
            match rrc_rx.try_recv() {
                Ok(TaskMessage::Message(RrcMessage::RrcReconfiguration { pdu, .. })) => break pdu,
                Ok(_) => continue,
                Err(_) => panic!("establish_drb must hand an RRCReconfiguration to the RRC task"),
            }
        };
        decode_rrc_reconfiguration(pdu.data()).expect("a decodable reconfiguration")
    }

    /// Issue #615: the gNB's DRB-setup RRCReconfiguration states every
    /// `PDCP-Config` field TS 38.331 makes mandatory at DRB setup, with the values
    /// the PDCP entity in a `drb-pdcp` build is created with (without `drb-pdcp`,
    /// the default build runs no PDCP entity and RLC carries IP packets directly).
    ///
    /// `drb` is `Cond DRB`, `discardTimer` is `Cond Setup`, `pdcp-SN-SizeUL` and
    /// `pdcp-SN-SizeDL` are `Cond Setup1` and `Cond Setup2` (TS 38.331 §6.3.2): all
    /// mandatory "in case of DRB setup". The message used to carry `drb` only when
    /// integrity protection was on, and then without any of the three. Asserted for
    /// both integrity settings, and for every DRB: one without `sdap-dataplane`, two
    /// with it (the GBR flow gets its own).
    #[tokio::test]
    async fn establish_drb_states_the_pdcp_config_of_the_gnbs_entity_615() {
        use nextgsim_pdcp::{PdcpConfig, PdcpSnSize};
        use nextgsim_rrc::codec::decode_rrc;
        use nextgsim_rrc::codec::generated::{
            PDCP_ConfigDrbDiscardTimer, PDCP_ConfigDrbHeaderCompression,
            PDCP_ConfigDrbPdcp_SN_SizeDL, PDCP_ConfigDrbPdcp_SN_SizeUL, PDCP_ConfigT_Reordering,
            RadioBearerConfig,
        };

        // The configuration the RLS task creates each DRB's PDCP entity with in a
        // `drb-pdcp` build (`pdcp_entity_for`). The wire values asserted below are
        // these three.
        let entity = PdcpConfig::default();
        assert_eq!(
            (
                entity.sn_size,
                entity.discard_timer_ms,
                entity.t_reordering_ms
            ),
            (PdcpSnSize::Sn12, Some(500), Some(1000)),
            "the entity this test was written against"
        );

        for integrity in [
            DrbIntegrityProtection::Disabled,
            DrbIntegrityProtection::Enabled,
        ] {
            let data = drb_setup_on_the_wire(
                test_config(),
                &[QosFlow::new(1, None), QosFlow::new(2, Some(1))],
                integrity,
            )
            .await;
            let rbc: RadioBearerConfig =
                decode_rrc(&data.radio_bearer_config.expect("a radioBearerConfig"))
                    .expect("a decodable RadioBearerConfig");
            let drbs = rbc.drb_to_add_mod_list.expect("a drb-ToAddModList").0;
            assert_eq!(
                drbs.len(),
                if cfg!(feature = "sdap-dataplane") {
                    2
                } else {
                    1
                }
            );
            for drb in &drbs {
                let id = drb.drb_identity.0;
                let pdcp = drb
                    .pdcp_config
                    .as_ref()
                    .unwrap_or_else(|| panic!("{integrity:?} DRB {id}: a pdcp-Config"));
                let fields = pdcp.drb.as_ref().unwrap_or_else(|| {
                    panic!("{integrity:?} DRB {id}: PDCP-Config.drb, mandatory at DRB setup")
                });
                assert_eq!(
                    fields.discard_timer.as_ref().map(|t| t.0),
                    Some(PDCP_ConfigDrbDiscardTimer::MS500),
                    "{integrity:?} DRB {id}: discardTimer, the entity's 500 ms"
                );
                assert_eq!(
                    fields.pdcp_sn_size_ul.as_ref().map(|s| s.0),
                    Some(PDCP_ConfigDrbPdcp_SN_SizeUL::LEN12BITS),
                    "{integrity:?} DRB {id}: pdcp-SN-SizeUL, the entity's 12-bit SN"
                );
                assert_eq!(
                    fields.pdcp_sn_size_dl.as_ref().map(|s| s.0),
                    Some(PDCP_ConfigDrbPdcp_SN_SizeDL::LEN12BITS),
                    "{integrity:?} DRB {id}: pdcp-SN-SizeDL, the entity's 12-bit SN"
                );
                assert!(
                    matches!(
                        fields.header_compression,
                        PDCP_ConfigDrbHeaderCompression::NotUsed(_)
                    ),
                    "{integrity:?} DRB {id}: no ROHC"
                );
                assert_eq!(
                    pdcp.t_reordering.as_ref().map(|t| t.0),
                    Some(PDCP_ConfigT_Reordering::MS1000),
                    "{integrity:?} DRB {id}: t-Reordering, the entity's 1000 ms (absent \
                     would tell the UE infinity)"
                );
                assert_eq!(
                    fields.integrity_protection.is_some(),
                    integrity == DrbIntegrityProtection::Enabled,
                    "{integrity:?} DRB {id}: integrityProtection as decided"
                );
            }
        }
    }

    /// Issue #616: every RLC bearer of the gNB's DRB-setup RRCReconfiguration is a
    /// new DRB logical channel, so it carries `rlc-Config` and
    /// `mac-LogicalChannelConfig` (both `Cond LCH-Setup`, TS 38.331 §6.3.2), and the
    /// `rlc-Config` states the RLC entity the gNB's RLS task creates for that
    /// session: UM by default, AM for a session in `rlc_am_psis`, with the SN length
    /// and timers of `nextgsim_rlc`.
    ///
    /// Decoded from the bytes `establish_drb` hands the RRC task. The message used
    /// to name only each bearer's LCID and DRB.
    #[tokio::test]
    async fn establish_drb_states_the_rlc_entity_and_logical_channel_616() {
        use std::time::Duration;

        use nextgsim_rlc::{
            RlcMode, SnSize, DEFAULT_T_POLL_RETRANSMIT, DEFAULT_T_REASSEMBLY,
            DEFAULT_T_STATUS_PROHIBIT,
        };
        use nextgsim_rrc::codec::decode_rrc;
        use nextgsim_rrc::codec::generated::{
            CellGroupConfig, LogicalChannelConfigUl_SpecificParametersBucketSizeDuration,
            LogicalChannelConfigUl_SpecificParametersPrioritisedBitRate, PollByte, PollPDU,
            RLC_Config, SN_FieldLengthAM, SN_FieldLengthUM, T_PollRetransmit, T_Reassembly,
            T_StatusProhibit, UL_AM_RLCMaxRetxThreshold,
        };
        use nextgsim_rrc::procedures::drb_l2_config::DRB_RLC_SN_SIZE;

        // The RLC entity this test was written against: the SN length the RLS task
        // creates DRB entities with, and the `nextgsim_rlc` timer defaults.
        assert_eq!(DRB_RLC_SN_SIZE, SnSize::Sn12);
        assert_eq!(DEFAULT_T_REASSEMBLY, Duration::from_millis(50));
        assert_eq!(DEFAULT_T_POLL_RETRANSMIT, Duration::from_millis(45));
        assert_eq!(DEFAULT_T_STATUS_PROHIBIT, Duration::from_millis(10));

        for (rlc_am_psis, mode) in [
            (vec![], RlcMode::UnacknowledgedMode),
            (vec![1], RlcMode::AcknowledgedMode),
        ] {
            let config = GnbConfig {
                rlc_am_psis,
                ..test_config()
            };
            // The mode the RLS task's entity for PDU session 1 runs under `config`.
            assert_eq!(
                RlcMode::from(drb_rlc_mode(&config, 1)),
                mode,
                "the RLS task's decision"
            );
            let data = drb_setup_on_the_wire(
                config,
                &[QosFlow::new(1, None), QosFlow::new(2, Some(1))],
                DrbIntegrityProtection::Disabled,
            )
            .await;
            let cgc: CellGroupConfig =
                decode_rrc(&data.master_cell_group.expect("a masterCellGroup"))
                    .expect("a decodable CellGroupConfig");
            let bearers = cgc
                .rlc_bearer_to_add_mod_list
                .expect("an rlc-BearerToAddModList")
                .0;
            assert_eq!(
                bearers.len(),
                if cfg!(feature = "sdap-dataplane") {
                    2
                } else {
                    1
                }
            );
            for bearer in &bearers {
                let lcid = bearer.logical_channel_identity.0;
                match (bearer.rlc_config.as_ref(), mode) {
                    (Some(RLC_Config::Um_Bi_Directional(um)), RlcMode::UnacknowledgedMode) => {
                        assert_eq!(
                            um.ul_um_rlc.sn_field_length.as_ref().map(|l| l.0),
                            Some(SN_FieldLengthUM::SIZE12),
                            "LCID {lcid}: UL sn-FieldLength, the entity's 12 bits"
                        );
                        assert_eq!(
                            um.dl_um_rlc.sn_field_length.as_ref().map(|l| l.0),
                            Some(SN_FieldLengthUM::SIZE12),
                            "LCID {lcid}: DL sn-FieldLength"
                        );
                        assert_eq!(
                            um.dl_um_rlc.t_reassembly.0,
                            T_Reassembly::MS50,
                            "LCID {lcid}: t-Reassembly, the entity's 50 ms"
                        );
                    }
                    (Some(RLC_Config::Am(am)), RlcMode::AcknowledgedMode) => {
                        let (ul, dl) = (&am.ul_am_rlc, &am.dl_am_rlc);
                        assert_eq!(
                            ul.sn_field_length.as_ref().map(|l| l.0),
                            Some(SN_FieldLengthAM::SIZE12),
                            "LCID {lcid}: UL sn-FieldLength"
                        );
                        assert_eq!(
                            ul.t_poll_retransmit.0,
                            T_PollRetransmit::MS45,
                            "LCID {lcid}: t-PollRetransmit, the entity's 45 ms"
                        );
                        assert_eq!(ul.poll_pdu.0, PollPDU::P4, "LCID {lcid}: pollPDU");
                        assert_eq!(ul.poll_byte.0, PollByte::K_B1, "LCID {lcid}: pollByte");
                        assert_eq!(
                            ul.max_retx_threshold.0,
                            UL_AM_RLCMaxRetxThreshold::T32,
                            "LCID {lcid}: maxRetxThreshold"
                        );
                        assert_eq!(
                            dl.sn_field_length.as_ref().map(|l| l.0),
                            Some(SN_FieldLengthAM::SIZE12),
                            "LCID {lcid}: DL sn-FieldLength"
                        );
                        assert_eq!(
                            dl.t_reassembly.0,
                            T_Reassembly::MS50,
                            "LCID {lcid}: t-Reassembly"
                        );
                        assert_eq!(
                            dl.t_status_prohibit.0,
                            T_StatusProhibit::MS10,
                            "LCID {lcid}: t-StatusProhibit, the entity's 10 ms"
                        );
                    }
                    (other, mode) => panic!(
                        "LCID {lcid}: a {mode:?} entity must be stated as such, not {other:?}"
                    ),
                }
                let ul = bearer
                    .mac_logical_channel_config
                    .as_ref()
                    .unwrap_or_else(|| panic!("LCID {lcid}: a mac-LogicalChannelConfig"))
                    .ul_specific_parameters
                    .as_ref()
                    .unwrap_or_else(|| panic!("LCID {lcid}: ul-SpecificParameters (Cond UL)"));
                assert_eq!(ul.priority.0, 13, "LCID {lcid}: priority");
                assert_eq!(
                    ul.prioritised_bit_rate.0,
                    LogicalChannelConfigUl_SpecificParametersPrioritisedBitRate::K_BPS8,
                    "LCID {lcid}: prioritisedBitRate"
                );
                assert_eq!(
                    ul.bucket_size_duration.0,
                    LogicalChannelConfigUl_SpecificParametersBucketSizeDuration::MS100,
                    "LCID {lcid}: bucketSizeDuration"
                );
                assert_eq!(
                    ul.logical_channel_group.as_ref().map(|g| g.0),
                    Some(3),
                    "LCID {lcid}: logicalChannelGroup"
                );
                assert!(!ul.logical_channel_sr_mask.0, "LCID {lcid}");
                assert!(!ul.logical_channel_sr_delay_timer_applied.0, "LCID {lcid}");
            }
        }
    }

    #[test]
    fn test_ngap_task_creation() {
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);

        let task = NgapTask::new(task_base);
        assert!(task.amf_contexts.is_empty());
        assert!(task.ue_contexts.is_empty());
        assert!(!task.is_initialized);
    }

    #[test]
    fn test_ngap_task_amf_context_creation() {
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);

        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);

        assert!(task.amf_contexts.contains_key(&1));
        let ctx = task.find_amf_context(1).unwrap();
        assert_eq!(ctx.ctx_id, 1);
        assert_eq!(ctx.state, AmfState::NotConnected);
    }

    #[tokio::test]
    async fn test_ngap_task_ue_context_creation() {
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);

        let mut task = NgapTask::new(task_base);

        // Create AMF context first
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 4, 4);
            ctx.state = AmfState::Ready;
        }

        // Create UE context
        let ran_id = task.create_ue_context(10, 1).await;
        assert!(ran_id.is_some());
        assert_eq!(ran_id.unwrap(), 1); // First RAN UE NGAP ID

        let ue_ctx = task.find_ue_context(10).unwrap();
        assert_eq!(ue_ctx.ue_id, 10);
        assert_eq!(ue_ctx.amf_ctx_id, 1);
    }

    impl NgapTask {
        /// The AMF for a new UE that is not registered.
        fn select_amf(&mut self, plmn: &[u8; 3], requested: &[SNssai]) -> Option<i32> {
            match self.choose_amf(&NewUe {
                plmn: *plmn,
                requested,
                registered: None,
                cause: RrcEstablishmentCauseValue::MoSignalling,
            }) {
                AmfChoice::Selected(id) => Some(id),
                AmfChoice::Overloaded | AmfChoice::NoAmf => None,
            }
        }
    }

    /// An OVERLOAD START that asks for `percentage` less traffic
    fn reduction(percentage: u8) -> OverloadData {
        OverloadData {
            traffic_load_reduction: Some(percentage),
            ..Default::default()
        }
    }

    fn admit(ctx: &mut NgapAmfContext) -> bool {
        ctx.admit_initial_ue_message(RrcEstablishmentCauseValue::MoSignalling, &[])
    }

    fn served_guami(
        amf_set_id: u16,
        amf_pointer: u8,
    ) -> nextgsim_ngap::procedures::ServedGuamiItem {
        nextgsim_ngap::procedures::ServedGuamiItem {
            guami: nextgsim_ngap::procedures::Guami {
                plmn_identity: [0x00, 0xf1, 0x10],
                amf_region_id: 1,
                amf_set_id,
                amf_pointer,
            },
            backup_amf_name: None,
        }
    }

    /// An AMF that is ready, with one association.
    fn add_amf(task: &mut NgapTask, id: i32, amf_set_id: u16, amf_pointer: u8, capacity: u8) {
        task.create_amf_context(id);
        let ctx = task.find_amf_context_mut(id).expect("context");
        ctx.on_association_up(100 + id, 4, 4);
        ctx.state = AmfState::Ready;
        ctx.relative_capacity = capacity;
        ctx.set_served_guamis(vec![served_guami(amf_set_id, amf_pointer)]);
    }

    /// Decodes the INITIAL UE MESSAGE that went to SCTP: its association, the
    /// message, and whether it has an Allowed NSSAI.
    fn sent_initial_ue_message(
        sctp_rx: &mut mpsc::Receiver<TaskMessage<SctpMessage>>,
    ) -> Option<(i32, (InitialUeMessageData, bool))> {
        while let Ok(msg) = sctp_rx.try_recv() {
            if let TaskMessage::Message(SctpMessage::SendMessage {
                client_id, buffer, ..
            }) = msg
            {
                let pdu = nextgsim_ngap::codec::decode_ngap_pdu(buffer.data()).expect("NGAP");
                if let Ok(data) = parse_initial_ue_message(&pdu) {
                    let allowed_nssai = format!("{pdu:?}").contains("Id_AllowedNSSAI");
                    return Some((client_id, (data, allowed_nssai)));
                }
            }
        }
        None
    }

    /// #871, #872, #873: a registered UE goes back to its AMF although another has
    /// more capacity, its 5G-S-TMSI is in the INITIAL UE MESSAGE, and there is no
    /// Allowed NSSAI in it.
    #[tokio::test]
    async fn a_registered_ue_goes_back_to_its_amf_871() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, mut sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        add_amf(&mut task, 1, 5, 1, 255);
        add_amf(&mut task, 2, 5, 2, 1);
        let s_tmsi = (5 << 38) | (2 << 32) | 0xc0a8_0001;

        for ue in 0..4 {
            task.handle_initial_nas_delivery(
                ue,
                OctetString::from_slice(&[0x7e, 0x00, 0x4c]),
                false,
                3,
                Some(RegisteredAmf::from_s_tmsi(s_tmsi)),
                vec![nextgsim_common::SNssai::new(1)],
            )
            .await;
            let (amf, message) = sent_initial_ue_message(&mut sctp_rx).expect("sent");
            let (message, has_allowed_nssai) = message;
            assert_eq!(amf, 2);
            assert_eq!(
                message.five_g_s_tmsi,
                Some(FiveGSTmsi {
                    amf_set_id: 5,
                    amf_pointer: 2,
                    five_g_tmsi: [0xc0, 0xa8, 0x00, 0x01],
                })
            );
            assert!(!has_allowed_nssai);
        }
    }

    /// #874: the RRC connection of a UE that is refused because of overload is
    /// released with a wait time, and nothing is left of the UE.
    #[tokio::test]
    async fn a_refused_ue_is_released_with_a_wait_time_874() {
        let (task_base, _app_rx, _ngap_rx, mut rrc_rx, _gtp_rx, _rls_rx, mut sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        add_amf(&mut task, 1, 5, 1, 100);
        task.handle_overload_start(1, reduction(99)).await;

        for ue in [7, 8] {
            task.handle_initial_nas_delivery(
                ue,
                OctetString::from_slice(&[0x7e, 0x00, 0x41]),
                false,
                3,
                None,
                Vec::new(),
            )
            .await;
        }

        // The first adds 99 and passes; the second is refused
        assert!(task.find_ue_context(7).is_some());
        assert!(sent_initial_ue_message(&mut sctp_rx).is_some());
        assert!(task.find_ue_context(8).is_none());
        assert!(sent_initial_ue_message(&mut sctp_rx).is_none());
        let released = std::iter::from_fn(|| rrc_rx.try_recv().ok()).find_map(|msg| match msg {
            TaskMessage::Message(RrcMessage::AnRelease { ue_id, wait_time }) => {
                Some((ue_id, wait_time))
            }
            _ => None,
        });
        assert_eq!(released, Some((8, Some(OVERLOAD_WAIT_TIME_S))));
        assert!((1..=16).contains(&OVERLOAD_WAIT_TIME_S));
    }

    /// #875: an overload holds for all associations of the AMF, and so does its end.
    #[tokio::test]
    async fn an_overload_holds_for_all_associations_of_the_amf_875() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        add_amf(&mut task, 1, 5, 1, 100);
        add_amf(&mut task, 2, 5, 1, 100);
        add_amf(&mut task, 3, 5, 9, 100);
        let state = |task: &NgapTask| [1, 2, 3].map(|id| task.find_amf_context(id).unwrap().state);

        task.handle_overload_start(2, reduction(50)).await;
        assert_eq!(
            state(&task),
            [AmfState::Overloaded, AmfState::Overloaded, AmfState::Ready]
        );
        task.handle_overload_stop(1).await;
        assert_eq!(state(&task), [AmfState::Ready; 3]);
    }

    /// #876: an overloaded AMF serves the cell. The radio stays on when the other
    /// AMF is lost, and goes off with the last one.
    #[tokio::test]
    async fn an_overloaded_amf_keeps_the_radio_on_876() {
        let (task_base, _app_rx, _ngap_rx, mut rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        add_amf(&mut task, 1, 5, 1, 100);
        add_amf(&mut task, 2, 5, 2, 100);
        task.update_initialization_status().await;
        assert!(matches!(
            rrc_rx.try_recv(),
            Ok(TaskMessage::Message(RrcMessage::RadioPowerOn))
        ));

        task.handle_overload_start(1, reduction(50)).await;
        task.find_amf_context_mut(2).unwrap().on_association_down();
        task.update_initialization_status().await;
        assert!(rrc_rx.try_recv().is_err(), "the radio stays on");
        assert!(task.is_initialized);

        task.find_amf_context_mut(1).unwrap().on_association_down();
        task.update_initialization_status().await;
        assert!(matches!(
            rrc_rx.try_recv(),
            Ok(TaskMessage::Message(RrcMessage::RadioPowerOff))
        ));
    }

    /// #877: an AMF that loses one of its two GUAMIs still gets new UEs, without
    /// both it gets none, and a configuration update brings it back.
    #[tokio::test]
    async fn an_amf_is_available_while_one_guami_is_877() {
        use nextgsim_ngap::procedures::amf_status_indication::UnavailableGuamiItem;
        use nextgsim_ngap::procedures::ng_reset::AmfConfigurationUpdateData;

        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        let plmn = [0x00, 0xf1, 0x10];
        add_amf(&mut task, 1, 5, 1, 100);
        let guamis = vec![served_guami(5, 1), served_guami(5, 2)];
        let ctx = task.find_amf_context_mut(1).unwrap();
        ctx.set_served_guamis(guamis.clone());
        let lost = |pointer| AmfStatusIndicationData {
            unavailable_guami_list: vec![UnavailableGuamiItem {
                guami: nextgsim_ngap::procedures::initial_context_setup::GuamiValue {
                    plmn_identity: [0x00, 0xf1, 0x10],
                    amf_region_id: 1,
                    amf_set_id: 5,
                    amf_pointer: pointer,
                },
                backup_amf_name: None,
            }],
        };

        task.handle_amf_status_indication(1, lost(1)).await;
        assert_eq!(task.select_amf(&plmn, &[]), Some(1));
        let registered = |pointer: u64| RegisteredAmf::from_s_tmsi((5 << 38) | (pointer << 32));
        let ctx = task.find_amf_context(1).unwrap();
        assert!(!ctx.serves(&registered(1)));
        assert!(ctx.serves(&registered(2)));

        task.handle_amf_status_indication(1, lost(2)).await;
        assert_eq!(task.select_amf(&plmn, &[]), None);

        task.handle_amf_configuration_update(
            1,
            0,
            AmfConfigurationUpdateData {
                served_guami_list: guamis,
                ..Default::default()
            },
        )
        .await;
        assert_eq!(task.select_amf(&plmn, &[]), Some(1));
    }

    #[test]
    fn test_ngap_task_select_amf() {
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);

        let mut task = NgapTask::new(task_base);
        let plmn = [0x00, 0xf1, 0x10];

        // No AMF available
        assert!(task.select_amf(&plmn, &[]).is_none());

        // Add AMF but not ready
        task.create_amf_context(1);
        assert!(task.select_amf(&plmn, &[]).is_none());

        // Make AMF ready
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 4, 4);
            ctx.state = AmfState::Ready;
            ctx.relative_capacity = 100;
        }
        assert_eq!(task.select_amf(&plmn, &[]), Some(1));
    }

    /// Slice-aware AMF selection (TS 38.413 §8.6.1.2, issue #41): a UE that
    /// requests S-NSSAI X is routed to an AMF serving X even when another AMF
    /// has higher capacity, and an empty request falls back to capacity.
    #[test]
    fn test_select_amf_slice_aware() {
        use nextgsim_ngap::procedures::{PlmnSupportItem, SNssai};

        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        let plmn = [0x00, 0xf1, 0x10];

        // AMF 1: higher capacity, serves only SST=1.
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 4, 4);
            ctx.state = AmfState::Ready;
            ctx.relative_capacity = 200;
            ctx.plmn_support_list = vec![PlmnSupportItem {
                plmn_identity: plmn,
                slice_support_list: vec![SNssai { sst: 1, sd: None }],
            }];
        }
        // AMF 2: lower capacity, serves only SST=2.
        task.create_amf_context(2);
        if let Some(ctx) = task.find_amf_context_mut(2) {
            ctx.on_association_up(101, 4, 4);
            ctx.state = AmfState::Ready;
            ctx.relative_capacity = 100;
            ctx.plmn_support_list = vec![PlmnSupportItem {
                plmn_identity: plmn,
                slice_support_list: vec![SNssai { sst: 2, sd: None }],
            }];
        }

        // Requesting SST=2 must route to AMF 2 despite AMF 1's higher capacity.
        assert_eq!(
            task.select_amf(&plmn, &[SNssai { sst: 2, sd: None }]),
            Some(2)
        );
        // Requesting SST=1 routes to AMF 1.
        assert_eq!(
            task.select_amf(&plmn, &[SNssai { sst: 1, sd: None }]),
            Some(1)
        );
        // No slice constraint → highest capacity (AMF 1).
        assert_eq!(task.select_amf(&plmn, &[]), Some(1));
        // A slice no AMF serves: the UE can still attach.
        assert!(task
            .select_amf(&plmn, &[SNssai { sst: 9, sd: None }])
            .is_some());
    }

    /// AMF identity by GUAMI (TS 38.412 §7, issue #41 criterion 8): two SCTP
    /// associations advertising the same GUAMI are one AMF reached over two
    /// TNLAs; a distinct GUAMI is a separate AMF.
    #[test]
    fn test_amf_instances_group_tnlas_by_guami() {
        use nextgsim_ngap::procedures::{Guami, ServedGuamiItem};

        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        let plmn = [0x00, 0xf1, 0x10];

        // Two associations (TNLAs) advertising the SAME GUAMI = one AMF.
        for client in [1, 2] {
            task.create_amf_context(client);
            if let Some(ctx) = task.find_amf_context_mut(client) {
                ctx.on_association_up(100 + client, 4, 4);
                ctx.state = AmfState::Ready;
                ctx.served_guami_list = vec![ServedGuamiItem {
                    guami: Guami {
                        plmn_identity: plmn,
                        amf_region_id: 1,
                        amf_set_id: 2,
                        amf_pointer: 3,
                    },
                    backup_amf_name: None,
                }];
            }
        }
        // A third association for a DIFFERENT AMF (different AMF Pointer).
        task.create_amf_context(3);
        if let Some(ctx) = task.find_amf_context_mut(3) {
            ctx.on_association_up(103, 4, 4);
            ctx.state = AmfState::Ready;
            ctx.served_guami_list = vec![ServedGuamiItem {
                guami: Guami {
                    plmn_identity: plmn,
                    amf_region_id: 1,
                    amf_set_id: 2,
                    amf_pointer: 9,
                },
                backup_amf_name: None,
            }];
        }

        let instances = task.amf_instances();
        assert_eq!(instances.len(), 2, "two GUAMIs => two logical AMFs");
        let (id0, tnlas0) = &instances[0];
        assert_eq!(id0.amf_pointer, 3);
        assert_eq!(
            tnlas0,
            &vec![1, 2],
            "same-GUAMI associations collapse to one AMF with two TNLAs"
        );
        let (id1, tnlas1) = &instances[1];
        assert_eq!(id1.amf_pointer, 9);
        assert_eq!(tnlas1, &vec![3]);
    }

    /// Multiple-TNLA load balancing (TS 38.412 §7, issue #41 criterion 8):
    /// new UEs spread across the TNLAs of one AMF instead of piling on one.
    #[tokio::test]
    async fn test_select_amf_load_balances_across_tnlas() {
        use nextgsim_ngap::procedures::{Guami, ServedGuamiItem};

        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        let plmn = [0x00, 0xf1, 0x10];

        // Two TNLAs of the SAME AMF (same GUAMI), equal capacity.
        for client in [1, 2] {
            task.create_amf_context(client);
            if let Some(ctx) = task.find_amf_context_mut(client) {
                ctx.on_association_up(100 + client, 4, 4);
                ctx.state = AmfState::Ready;
                ctx.relative_capacity = 100;
                ctx.served_guami_list = vec![ServedGuamiItem {
                    guami: Guami {
                        plmn_identity: plmn,
                        amf_region_id: 1,
                        amf_set_id: 2,
                        amf_pointer: 3,
                    },
                    backup_amf_name: None,
                }];
            }
        }

        // First UE lands on the lower TNLA id (both idle).
        let first = task.select_amf(&plmn, &[]).unwrap();
        assert_eq!(first, 1);
        task.create_ue_context(10, first).await;
        // Next selection load-balances onto the other TNLA of the same AMF.
        let second = task.select_amf(&plmn, &[]).unwrap();
        assert_eq!(
            second, 2,
            "second UE load-balanced onto the other TNLA of the same AMF"
        );
        task.create_ue_context(11, second).await;
        // Both TNLAs now at load 1 → tie breaks back to the lower id.
        assert_eq!(task.select_amf(&plmn, &[]).unwrap(), 1);
    }

    #[test]
    fn test_ngap_task_ran_ue_ngap_id_generation() {
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);

        let mut task = NgapTask::new(task_base);

        let id1 = task.next_ran_ue_ngap_id();
        let id2 = task.next_ran_ue_ngap_id();
        let id3 = task.next_ran_ue_ngap_id();

        assert_eq!(id1, 1);
        assert_eq!(id2, 2);
        assert_eq!(id3, 3);
    }

    #[tokio::test]
    async fn test_ngap_task_ue_context_deletion() {
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);

        let mut task = NgapTask::new(task_base);

        // Setup
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 4, 4);
            ctx.state = AmfState::Ready;
        }
        task.create_ue_context(10, 1).await;

        assert!(task.find_ue_context(10).is_some());

        // Delete
        task.delete_ue_context(10).await;
        assert!(task.find_ue_context(10).is_none());
    }

    // ------------------------------------------------------------------
    // amfg-06: inbound Paging
    // ------------------------------------------------------------------

    use nextgsim_ngap::procedures::initial_ue_message::{FiveGSTmsi as PagingTmsi, Tai};
    use nextgsim_ngap::procedures::paging::PagingData;

    fn sample_tmsi() -> PagingTmsi {
        PagingTmsi {
            amf_set_id: 0x155,
            amf_pointer: 0x2A,
            five_g_tmsi: [0xDE, 0xAD, 0xBE, 0xEF],
        }
    }

    #[test]
    fn test_serialize_five_g_s_tmsi_packing() {
        let id = UePagingIdentityValue::FiveGSTmsi(sample_tmsi());
        let bytes = serialize_five_g_s_tmsi(&id);
        assert_eq!(bytes.len(), 6);
        // packed = (0x155 << 6) | 0x2A = 0x556A
        assert_eq!(&bytes[0..2], &[0x55, 0x6A]);
        assert_eq!(&bytes[2..6], &[0xDE, 0xAD, 0xBE, 0xEF]);
    }

    #[tokio::test]
    async fn test_paging_matching_tai_triggers_rrc() {
        let config = test_config();
        let served_plmn = config.plmn.to_ran_octets();
        let served_tac = [
            ((config.tac >> 16) & 0xFF) as u8,
            ((config.tac >> 8) & 0xFF) as u8,
            (config.tac & 0xFF) as u8,
        ];
        let (task_base, _app_rx, _ngap_rx, mut rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);

        let paging = PagingData {
            ue_paging_identity: UePagingIdentityValue::FiveGSTmsi(sample_tmsi()),
            tai_list_for_paging: vec![Tai {
                plmn_identity: served_plmn,
                tac: served_tac,
            }],
            paging_drx: None,
            paging_priority: None,
            paging_origin: None,
            assistance_data: None,
            nr_extended_drx: Some(nextgsim_ngap::procedures::paging::NrPagingExtendedDrx {
                cycle: 5,
                paging_time_window: Some(15),
            }),
        };
        task.handle_paging(1, paging).await;
        assert_eq!(
            task.paging_lines,
            ["PAGING from AMF[1]: matched 1 served TAI(s); triggering RRC Paging"]
        );

        match rrc_rx.try_recv() {
            Ok(TaskMessage::Message(RrcMessage::Paging {
                ue_paging_tmsi,
                tai_list_for_paging,
                drx_cycle_frames,
                extended_drx,
            })) => {
                assert_eq!(ue_paging_tmsi.len(), 6);
                assert_eq!(tai_list_for_paging.len(), 6); // one matching TAI
                assert_eq!(&tai_list_for_paging[0..3], &served_plmn);
                assert_eq!(&tai_list_for_paging[3..6], &served_tac);
                // The AMF's (default)PagingDRX must REACH the RRC layer -- it was
                // decoded and dropped before issue #99. This fixture sends none,
                // so the absence is what carries through.
                assert_eq!(drx_cycle_frames, None);
                assert_eq!(extended_drx, Some(ExtendedDrx::new(5, Some(15))));
            }
            other => panic!("expected RRC Paging, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn test_paging_non_matching_tai_is_ignored() {
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, mut rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);

        let paging = PagingData {
            ue_paging_identity: UePagingIdentityValue::FiveGSTmsi(sample_tmsi()),
            // A TAI this gNB does not serve.
            tai_list_for_paging: vec![Tai {
                plmn_identity: [0x99, 0x99, 0x99],
                tac: [0x12, 0x34, 0x56],
            }],
            paging_drx: None,
            paging_priority: None,
            paging_origin: None,
            assistance_data: None,
            nr_extended_drx: None,
        };
        task.handle_paging(1, paging).await;

        assert!(
            rrc_rx.try_recv().is_err(),
            "no RRC Paging should be emitted for an unserved TAI"
        );
    }

    /// nextgsim#464 review: a PAGING whose Assistance Data for Paging bytes do
    /// not decode is a transfer syntax error (TS 38.413 §10.2). The gNB does not
    /// page on it, and answers with an Error Indication, cause
    /// transfer-syntax-error, through the unroutable-PDU path.
    #[tokio::test]
    async fn an_undecodable_assistance_ie_is_a_transfer_syntax_error_indication() {
        let (mut task, mut sctp_rx, _ran) = seed_task_with_ue().await;
        while sctp_rx.try_recv().is_ok() {}
        // amfd's attempt-2 PAGING with the IE value replaced by 0xffffff.
        let hex = "001840200000030073400700080000000001006740070099f907000001000b4003ffffff";
        let bytes: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        task.handle_ngap_pdu(1, 0, OctetString::from_slice(&bytes))
            .await;
        match sctp_rx.try_recv() {
            Ok(TaskMessage::Message(SctpMessage::SendMessage { buffer, .. })) => {
                let ei = decode_error_indication(buffer.data()).expect("an Error Indication");
                assert!(
                    matches!(
                        ei.cause,
                        Some(NgSetupFailureCause::Protocol(
                            ProtocolCause::TransferSyntaxError
                        ))
                    ),
                    "{:?}",
                    ei.cause
                );
            }
            other => panic!("expected an Error Indication, got {other:?}"),
        }
    }

    /// Demo d440c-nwdaf-paging (nextgsim#464): the gNB end of the chain, on the
    /// bytes amfd sends.
    #[cfg(feature = "demo-d440c-nwdaf-paging")]
    mod d440c_paging_assistance {
        use super::*;
        use nextgsim_ngap::procedures::paging::decode_paging;

        /// amfd's NWDAF-steered attempt 1 of 5 (next scope `changed`) to TAI
        /// 999-70 TAC 1, Recommended Cells [NCI 0x10, NCI 0x20]: the vector the
        /// nextgsim-ngap paging tests decode, captured from nextgcore `9e3d841a`.
        const AMFD_PAGING_CELLS_ATTEMPT_1: &str = "001840330000030073400700080000000001006740070099f907000001000b401660100099f90700000001000099f90700000002040220";
        const MATCHED: &str = "PAGING from AMF[1]: matched 1 served TAI(s); triggering RRC Paging";
        const LINE: &str = "[demo:d440c-nwdaf-paging] PAGING assistance: cells=[0x10,0x20] attempt 1/5 next-scope=changed";

        fn unhex(s: &str) -> Vec<u8> {
            (0..s.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
                .collect()
        }

        /// One amfd PAGING through `handle_paging` with D440C's mode as given:
        /// the lines the gNB logged, and whether it still paged over RRC.
        async fn page(mode: fn() -> Option<String>) -> (Vec<String>, bool) {
            let config = GnbConfig {
                plmn: Plmn::new(999, 70, false),
                ..test_config()
            };
            let (task_base, _app_rx, _ngap_rx, mut rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
                GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
            let mut task = NgapTask::new(task_base);
            task.create_amf_context(1);
            task.d440c_mode = mode;
            let paging = decode_paging(&unhex(AMFD_PAGING_CELLS_ATTEMPT_1)).expect("amfd PAGING");
            task.handle_paging(1, paging).await;
            let paged = matches!(
                rrc_rx.try_recv(),
                Ok(TaskMessage::Message(RrcMessage::Paging { .. }))
            );
            (task.paging_lines, paged)
        }

        /// Demo on: the gNB logs the cells amfd recommended, in amfd's order,
        /// and the attempt, then pages exactly as without the IE.
        #[tokio::test]
        async fn demo_on_logs_amfds_cells_and_attempt_and_still_pages() {
            let (logs, paged) = page(|| Some("nwdaf-mobility".into())).await;
            assert_eq!(logs, [MATCHED, LINE]);
            assert!(paged, "the PAGING must still reach RRC");
        }

        /// Demo off (feature built, block inactive): the same PAGING logs no
        /// assistance line and no demo line, and still pages.
        #[tokio::test]
        async fn demo_off_logs_no_assistance_line_and_still_pages() {
            let (logs, paged) = page(|| None).await;
            assert_eq!(logs, [MATCHED]);
            assert!(paged);
        }
    }

    // ------------------------------------------------------------------
    // amfg-07: NG Reset handler clears exactly the listed UE contexts
    // ------------------------------------------------------------------

    use nextgsim_ngap::procedures::ng_reset::NgResetData;

    #[tokio::test]
    async fn test_ng_reset_partial_clears_listed_contexts() {
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);

        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 8, 8);
            ctx.state = AmfState::Ready;
        }

        // Two UE contexts on AMF[1]; give them distinct RAN UE NGAP IDs.
        let ran1 = task.create_ue_context(10, 1).await.expect("ue1");
        let ran2 = task.create_ue_context(20, 1).await.expect("ue2");
        assert_ne!(ran1, ran2);

        // Reset only UE[10] by its RAN UE NGAP ID.
        let reset = NgResetData {
            cause: None,
            scope: NgResetScope::Part(vec![UeAssociation {
                amf_ue_ngap_id: None,
                ran_ue_ngap_id: Some(ran1 as u32),
            }]),
        };
        task.handle_ng_reset(1, 0, reset).await;

        assert!(
            task.find_ue_context(10).is_none(),
            "UE[10] should be cleared"
        );
        assert!(task.find_ue_context(20).is_some(), "UE[20] must remain");
    }

    #[tokio::test]
    async fn test_ng_reset_all_clears_all_contexts_for_amf() {
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);

        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 8, 8);
            ctx.state = AmfState::Ready;
        }
        task.create_ue_context(10, 1).await.expect("ue1");
        task.create_ue_context(20, 1).await.expect("ue2");

        let reset = NgResetData {
            cause: None,
            scope: NgResetScope::All,
        };
        task.handle_ng_reset(1, 0, reset).await;

        assert!(task.find_ue_context(10).is_none());
        assert!(task.find_ue_context(20).is_none());
    }

    // ------------------------------------------------------------------
    // amfg-05: Error Indication generation for unroutable PDUs
    // ------------------------------------------------------------------

    use nextgsim_ngap::codec::ID_ERROR_INDICATION;
    use nextgsim_ngap::procedures::error_indication::decode_error_indication;
    use nextgsim_ngap::procedures::ng_setup::{NgSetupFailureCause, ProtocolCause};

    /// A garbage byte stream that does not APER-decode as an NGAP PDU must
    /// yield a transfer-syntax-error Error Indication with no
    /// CriticalityDiagnostics (the procedure code is unknown).
    #[test]
    fn test_unroutable_undecodable_yields_transfer_syntax_error() {
        let garbage = [0xFFu8, 0xFE, 0xAB, 0xCD, 0x12, 0x34];
        let params = unroutable_error_params(&garbage);
        assert!(matches!(
            params.cause,
            Some(NgSetupFailureCause::Protocol(
                ProtocolCause::TransferSyntaxError
            ))
        ));
        assert!(params.criticality_diagnostics.is_none());

        // Round-trip: the produced Error Indication encodes and decodes.
        let bytes = encode_error_indication(&params).expect("encode");
        let decoded = decode_error_indication(&bytes).expect("decode");
        assert!(matches!(
            decoded.cause,
            Some(NgSetupFailureCause::Protocol(
                ProtocolCause::TransferSyntaxError
            ))
        ));
    }

    /// A well-formed-but-unhandled NGAP PDU must yield an
    /// abstract-syntax-error (ignore-and-notify) Error Indication whose
    /// CriticalityDiagnostics carries the offending procedure code.
    #[test]
    fn test_unroutable_decodable_yields_abstract_syntax_error_with_proc_code() {
        // Use an Error Indication PDU (procedure code 9) as a stand-in for a
        // valid-but-unhandled inbound procedure: it decodes cleanly yet has no
        // gNB inbound handler.
        let valid_pdu_bytes =
            encode_error_indication(&ErrorIndicationParams::default()).expect("encode sample pdu");

        let params = unroutable_error_params(&valid_pdu_bytes);
        assert!(matches!(
            params.cause,
            Some(NgSetupFailureCause::Protocol(
                ProtocolCause::AbstractSyntaxErrorIgnoreAndNotify
            ))
        ));
        let diag = params
            .criticality_diagnostics
            .as_ref()
            .expect("criticality diagnostics present");
        assert_eq!(diag.procedure_code, Some(ID_ERROR_INDICATION));
        assert_eq!(
            diag.triggering_message,
            Some(TriggeringMessageValue::InitiatingMessage)
        );

        // Strict APER round-trip of the generated Error Indication.
        let bytes = encode_error_indication(&params).expect("encode");
        let decoded = decode_error_indication(&bytes).expect("decode");
        assert_eq!(
            decoded
                .criticality_diagnostics
                .and_then(|d| d.procedure_code),
            Some(ID_ERROR_INDICATION)
        );
    }

    /// ngap_procedure_code reports the correct triggering-message kind.
    #[test]
    fn test_ngap_procedure_code_initiating() {
        let bytes = encode_error_indication(&ErrorIndicationParams::default()).expect("encode");
        let pdu = decode_ngap_pdu(&bytes).expect("decode");
        let (code, trigger) = ngap_procedure_code(&pdu);
        assert_eq!(code, ID_ERROR_INDICATION);
        assert_eq!(trigger, TriggeringMessageValue::InitiatingMessage);
    }

    // ---- UE Context Modification (issue #40) --------------------------------

    /// Procedure code for UE Context Modification (TS 38.413).
    const ID_UE_CONTEXT_MODIFICATION: u8 = 40;

    /// Seed an NGAP task with a Ready AMF and one UE context; returns the task
    /// (with `sctp_rx` bound to observe replies) and the UE's RAN-UE-NGAP-ID.
    async fn seed_task_with_ue() -> (
        NgapTask,
        tokio::sync::mpsc::Receiver<TaskMessage<SctpMessage>>,
        i64,
    ) {
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 8, 8);
            ctx.state = AmfState::Ready;
        }
        let ran = task.create_ue_context(10, 1).await.expect("ue context");
        (task, sctp_rx, ran)
    }

    fn caps(nea: u16, nia: u16) -> UeSecurityCapabilitiesValue {
        UeSecurityCapabilitiesValue {
            nr_encryption_algorithms: nea,
            nr_integrity_algorithms: nia,
            eutra_encryption_algorithms: None,
            eutra_integrity_algorithms: None,
        }
    }

    fn encode_ucm_request(data: &UeContextModificationRequestData) -> Vec<u8> {
        nextgsim_ngap::procedures::ue_context_modification::encode_ue_context_modification_request(
            data,
        )
        .expect("encode inbound request")
    }

    /// Decode a UE Context Modification RESPONSE and return the echoed
    /// (AMF-UE-NGAP-ID, RAN-UE-NGAP-ID).
    fn response_ids(bytes: &[u8]) -> (u64, u32) {
        use nextgsim_ngap::codec::generated::{
            SuccessfulOutcomeValue, UEContextModificationResponseProtocolIEs_EntryValue as RespIe,
        };
        match decode_ngap_pdu(bytes).expect("decode response") {
            NGAP_PDU::SuccessfulOutcome(o) => match o.value {
                SuccessfulOutcomeValue::Id_UEContextModification(r) => {
                    let mut amf = None;
                    let mut ran = None;
                    for ie in &r.protocol_i_es.0 {
                        match &ie.value {
                            RespIe::Id_AMF_UE_NGAP_ID(id) => amf = Some(id.0),
                            RespIe::Id_RAN_UE_NGAP_ID(id) => ran = Some(id.0),
                            _ => {}
                        }
                    }
                    (amf.expect("amf id"), ran.expect("ran id"))
                }
                other => panic!("expected UEContextModification response, got {other:?}"),
            },
            other => panic!("expected SuccessfulOutcome, got {other:?}"),
        }
    }

    /// Decode a UE Context Modification FAILURE and return its Cause.
    fn failure_cause(bytes: &[u8]) -> NgSetupFailureCause {
        use nextgsim_ngap::codec::generated::{
            UEContextModificationFailureProtocolIEs_EntryValue as FailIe, UnsuccessfulOutcomeValue,
        };
        use nextgsim_ngap::procedures::ue_context_release::parse_cause;
        match decode_ngap_pdu(bytes).expect("decode failure") {
            NGAP_PDU::UnsuccessfulOutcome(o) => match o.value {
                UnsuccessfulOutcomeValue::Id_UEContextModification(f) => {
                    for ie in &f.protocol_i_es.0 {
                        if let FailIe::Id_Cause(c) = &ie.value {
                            return parse_cause(c);
                        }
                    }
                    panic!("no Cause IE in failure");
                }
                other => panic!("expected UEContextModification failure, got {other:?}"),
            },
            other => panic!("expected UnsuccessfulOutcome, got {other:?}"),
        }
    }

    /// #284: with `as_security_enabled` on, the SecurityModeCommand that
    /// Initial Context Setup triggers reaches the UE integrity protected. Driven
    /// through the REAL NGAP -> RRC channel and the RRC task's own loop, which
    /// is where the defect lived: the command used to be queued ahead of the
    /// keys, so the RRC task protected it with no keys and sent it bare.
    #[tokio::test]
    async fn the_security_mode_command_from_initial_context_setup_carries_a_mac_i() {
        use crate::rrc::RrcTask;
        use crate::tasks::{RlsMessage, Task};
        use nextgsim_pdcp::srb_security::SrbSecurity;
        use nextgsim_rls::RrcChannel;
        use nextgsim_rrc::procedures::rrc_setup::{
            encode_rrc_setup_request, RrcEstablishmentCause, RrcSetupRequestParams, UeIdentity,
        };
        use nextgsim_rrc::procedures::security_mode::decode_security_mode_command;

        let config = GnbConfig {
            as_security_enabled: true,
            ..test_config()
        };
        let (task_base, _app_rx, _ngap_rx, rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);

        // The RRC side: UE 10 has an RRC connection being set up.
        let mut rrc = RrcTask::new(task_base.clone());
        rrc.handle_radio_power_on();
        let req = encode_rrc_setup_request(&RrcSetupRequestParams {
            ue_identity: UeIdentity::RandomValue(0x12345),
            establishment_cause: RrcEstablishmentCause::MoSignalling,
        })
        .expect("encode RRCSetupRequest");
        rrc.handle_uplink_rrc(10, RrcChannel::UlCcch, OctetString::from_slice(&req))
            .await;
        while rls_rx.try_recv().is_ok() {}

        // The NGAP side: Initial Context Setup activates AS security.
        let mut ngap = NgapTask::new(task_base);
        ngap.create_amf_context(1);
        ngap.create_ue_context(10, 1).await.expect("ue context");
        ngap.activate_as_security(10, [0x11u8; 32], &caps(0x4000, 0x4000))
            .await;
        let k_rrc_int = ngap
            .find_ue_context(10)
            .unwrap()
            .as_security
            .as_ref()
            .unwrap()
            .k_rrc_int;

        // Run the RRC task over exactly what NGAP queued, in queue order.
        let rrc_handle = tokio::spawn(async move { rrc.run(rrc_rx).await });
        let smc = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                match rls_rx.recv().await {
                    Some(TaskMessage::Message(RlsMessage::DownlinkRrc {
                        ue_id: 10,
                        rrc_channel: RrcChannel::DlDcch,
                        data,
                        ..
                    })) => break data,
                    Some(_) => continue,
                    None => panic!("RLS channel closed before the SecurityModeCommand"),
                }
            }
        })
        .await
        .expect("the SecurityModeCommand reaches RLS");
        rrc_handle.abort();

        let bytes = smc.data();
        // NIA2, COUNT 0, SRB1 bearer 0, downlink (TS 38.331 §5.3.4.2).
        let verifier = SrbSecurity::new([0u8; 16], k_rrc_int, 0, 2).expect("NIA2");
        let body = verifier
            .verify_integrity_only(0, 0, 1, bytes)
            .expect("the SecurityModeCommand must carry a MAC-I computed with K_RRCint");
        decode_security_mode_command(body).expect("the body is the plain (unciphered) command");
    }

    /// A UE CONTEXT MODIFICATION REQUEST carrying a new Security Key re-derives
    /// the AS keys and the gNB replies with a RESPONSE (not an Error Indication).
    #[tokio::test]
    async fn test_ue_context_modification_rekeys_and_responds() {
        let (mut task, mut sctp_rx, ran) = seed_task_with_ue().await;

        // Establish a baseline AS security context.
        task.activate_as_security(10, [0x11u8; 32], &caps(0xC000, 0xC000))
            .await;
        let old = task
            .find_ue_context(10)
            .unwrap()
            .as_security
            .clone()
            .unwrap();

        // Inbound request with a *new* KgNB and updated capabilities.
        let data = UeContextModificationRequestData {
            new_amf_ue_ngap_id: None,
            new_guami: None,
            amf_ue_ngap_id: 555,
            ran_ue_ngap_id: ran as u32,
            ue_aggregate_max_bit_rate: None,
            ue_security_capabilities: Some(caps(0xC000, 0xC000)),
            security_key: Some([0x22u8; 32]),

            ue_radio_capability_id: None,
        };
        let inbound = encode_ucm_request(&data);

        task.handle_ngap_pdu(1, 2, OctetString::from_slice(&inbound))
            .await;

        // The answer waits for the UE (#994), and so do the keys.
        assert!(sctp_rx.try_recv().is_err(), "no answer yet");
        let now = task.find_ue_context(10).unwrap().as_security.clone();
        assert_eq!(now.unwrap().kgnb, old.kgnb);
        let change = Some(task.last_key_change);
        task.handle_key_change_ended(10, change, Some([0x33; 32]))
            .await;

        // (1) The reply is a UE CONTEXT MODIFICATION RESPONSE, not an Error
        // Indication, and it echoes the request's AMF/RAN IDs.
        match sctp_rx.try_recv() {
            Ok(TaskMessage::Message(SctpMessage::SendMessage { buffer, stream, .. })) => {
                assert_ne!(stream, 0, "UE-associated reply must not use stream 0");
                let bytes = buffer.data();
                match decode_ngap_pdu(bytes).expect("decode reply") {
                    NGAP_PDU::SuccessfulOutcome(o) => {
                        assert_eq!(o.procedure_code.0, ID_UE_CONTEXT_MODIFICATION);
                    }
                    other => panic!("expected UE Ctx Mod Response, got {other:?}"),
                }
                assert_eq!(response_ids(bytes), (555, ran as u32));
            }
            other => panic!("expected an outbound SCTP SendMessage, got {other:?}"),
        }

        // (2) The keys are of the KgNB* that the UE has.
        let now = task.find_ue_context(10).unwrap().as_security.clone();
        assert_eq!(now.unwrap().kgnb, [0x33; 32]);
    }

    /// #886, TS 38.413 §8.3.4.2: the AMF UE NGAP ID and the GUAMI of a UE CONTEXT
    /// MODIFICATION REQUEST replace the ones before, for the answer and all after it. A
    /// request that is refused changes neither.
    #[tokio::test]
    async fn a_new_amf_ue_ngap_id_is_used_from_the_answer_on_886() {
        use nextgsim_ngap::procedures::initial_context_setup::GuamiValue;
        let (mut task, mut sctp_rx, ran) = seed_task_with_ue().await;
        let guami = GuamiValue {
            plmn_identity: [0x99, 0xF9, 0x07],
            amf_region_id: 2,
            amf_set_id: 1,
            amf_pointer: 4,
        };
        let request = |security_key| {
            OctetString::from_slice(&encode_ucm_request(&UeContextModificationRequestData {
                amf_ue_ngap_id: 555,
                ran_ue_ngap_id: ran as u32,
                ue_aggregate_max_bit_rate: None,
                ue_security_capabilities: None,
                security_key,
                ue_radio_capability_id: None,
                new_amf_ue_ngap_id: Some(777),
                new_guami: Some(guami.clone()),
            }))
        };
        // A key without security capabilities
        task.handle_ngap_pdu(1, 2, request(Some([0x22; 32]))).await;
        assert_eq!(modification_answers(&mut sctp_rx), [false]);
        let ctx = task.find_ue_context(10).unwrap();
        assert_eq!((ctx.amf_ue_ngap_id, ctx.guami), (None, None));

        task.handle_ngap_pdu(1, 2, request(None)).await;
        let sent = drain_sctp(&mut sctp_rx);
        assert_eq!(response_ids(&sent[0]), (777, ran as u32));
        let ctx = task.find_ue_context(10).unwrap();
        assert_eq!(ctx.amf_ue_ngap_id, Some(777));
        assert_eq!(ctx.guami, Some(AmfIdentity::from(&guami)));

        let nas = OctetString::from_slice(&[0x7e, 0, 0x41]);
        task.handle_uplink_nas_delivery(10, nas).await;
        let sent = drain_sctp(&mut sctp_rx);
        let ids = crate::ngap::unknown_ies::ue_ngap_ids(&sent[0]);
        assert_eq!(ids, (Some(777), Some(ran as u32)));
        assert!(task.ue_of_ap_ids(1, 777, ran as u32).is_ok());
        assert!(task.ue_of_ap_ids(1, 555, ran as u32).is_err());
    }

    /// #994, TS 33.501 §6.9.4.4: a new K_gNB for a UE with AS security goes to RRC, and
    /// no second SecurityModeCommand is sent.
    #[tokio::test]
    async fn a_new_security_key_goes_to_rrc_994() {
        let (mut task, mut rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(10).await;
        let ran = task.find_ue_context(10).unwrap().ran_ue_ngap_id;
        task.activate_as_security(10, [0x11; 32], &caps(0xC000, 0xC000))
            .await;
        while rrc_rx.try_recv().is_ok() {}
        let request = encode_ucm_request(&UeContextModificationRequestData {
            new_amf_ue_ngap_id: None,
            new_guami: None,
            amf_ue_ngap_id: 4242,
            ran_ue_ngap_id: ran as u32,
            ue_aggregate_max_bit_rate: None,
            ue_security_capabilities: Some(caps(0xC000, 0xC000)),
            security_key: Some([0x22; 32]),
            ue_radio_capability_id: None,
        });
        task.handle_ngap_pdu(1, 2, OctetString::from_slice(&request))
            .await;
        let mut changes = 0;
        while let Ok(TaskMessage::Message(msg)) = rrc_rx.try_recv() {
            match msg {
                RrcMessage::ChangeKgnb {
                    ue_id: 10, kgnb, ..
                } => {
                    assert_eq!(kgnb, [0x22; 32]);
                    changes += 1;
                }
                RrcMessage::SecurityModeCommand { .. } => panic!("a second activation"),
                _ => {}
            }
        }
        assert_eq!(changes, 1);
    }

    /// The UE CONTEXT MODIFICATION answers sent since the last call: `true` for a
    /// RESPONSE.
    fn modification_answers(
        sctp_rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<SctpMessage>>,
    ) -> Vec<bool> {
        let mut answers = Vec::new();
        while let Ok(TaskMessage::Message(SctpMessage::SendMessage { buffer, .. })) =
            sctp_rx.try_recv()
        {
            match decode_ngap_pdu(buffer.data()).expect("decode") {
                NGAP_PDU::SuccessfulOutcome(o) if o.procedure_code.0 == 40 => answers.push(true),
                NGAP_PDU::UnsuccessfulOutcome(o) if o.procedure_code.0 == 40 => {
                    answers.push(false);
                }
                other => panic!("not a UE CONTEXT MODIFICATION answer: {other:?}"),
            }
        }
        answers
    }

    /// #994, TS 38.413 §8.3.4.2, §8.3.4.3: a request with a new key is answered when the
    /// change with the UE has ended, with a FAILURE when the UE did not take the key.
    /// The answers have the order of the requests, as the AMF cannot tell them apart.
    #[tokio::test]
    async fn the_answer_to_a_new_key_says_whether_the_ue_took_it_994() {
        let (mut task, mut sctp_rx, ran) = seed_task_with_ue().await;
        task.activate_as_security(10, [0x11; 32], &caps(0xC000, 0xC000))
            .await;
        let request = |security_key| {
            OctetString::from_slice(&encode_ucm_request(&UeContextModificationRequestData {
                new_amf_ue_ngap_id: None,
                new_guami: None,
                amf_ue_ngap_id: 555,
                ran_ue_ngap_id: ran as u32,
                ue_aggregate_max_bit_rate: None,
                ue_security_capabilities: Some(caps(0xC000, 0xC000)),
                security_key,
                ue_radio_capability_id: None,
            }))
        };
        let kgnb = |task: &NgapTask| {
            let ctx = task.ue_contexts.get(&10).unwrap();
            ctx.as_security.as_ref().unwrap().kgnb
        };
        for pdu in [
            request(Some([0x22; 32])),
            request(None),
            request(Some([0x23; 32])),
        ] {
            task.handle_ngap_pdu(1, 2, pdu).await;
        }
        assert!(modification_answers(&mut sctp_rx).is_empty());
        let last = task.last_key_change;

        // The second ends first
        task.handle_key_change_ended(10, Some(last), None).await;
        assert!(modification_answers(&mut sctp_rx).is_empty());
        // A handover of this gNB is not a change of the AMF
        task.handle_key_change_ended(10, None, Some([0x44; 32]))
            .await;
        assert!(modification_answers(&mut sctp_rx).is_empty());
        assert_eq!(kgnb(&task), [0x44; 32]);
        task.handle_key_change_ended(10, Some(last - 1), Some([0x33; 32]))
            .await;
        assert_eq!(modification_answers(&mut sctp_rx), [true, true, false]);
        assert_eq!(kgnb(&task), [0x33; 32]);

        // No handover while a key is being changed
        let handover = || crate::tasks::HandoverInitiation {
            ue_id: 10,
            target_gnb_id: 2,
            target_tac: 1,
            target_plmn: None,
            target_cell_identity: 0x20,
            ue_nr_capability: None,
            time_in_source_cell_s: 1,
            trigger: Default::default(),
        };
        task.handle_ngap_pdu(1, 2, request(Some([0x24; 32]))).await;
        assert!(!task.initiate_handover(handover()).await);
        let last = task.last_key_change;
        task.handle_key_change_ended(10, Some(last), None).await;
        assert_eq!(modification_answers(&mut sctp_rx), [false]);
        assert_eq!(kgnb(&task), [0x33; 32], "the key of before");

        // And no new key while a handover runs
        for timer in [
            GuardTimer::HandoverPreparation { ue_id: 10 },
            GuardTimer::HandoverOverall { ue_id: 10 },
        ] {
            let wait = std::time::Duration::from_secs(5);
            task.guard_timers.start(Instant::now(), wait, timer);
            task.handle_ngap_pdu(1, 2, request(Some([0x25; 32]))).await;
            assert_eq!(modification_answers(&mut sctp_rx), [false]);
            task.guard_timers.cancel(timer);
        }
        assert_eq!(task.last_key_change, last, "RRC was not asked");
        assert!(task.ue_contexts[&10].open_modifications.is_empty());
    }

    /// A UE CONTEXT MODIFICATION REQUEST without a Security Key applies the
    /// replaced UE-AMBR, replies with a RESPONSE, and does not touch AS keys.
    #[tokio::test]
    async fn test_ue_context_modification_updates_ambr_without_rekey() {
        let (mut task, mut sctp_rx, ran) = seed_task_with_ue().await;
        task.activate_as_security(10, [0x11u8; 32], &caps(0xC000, 0xC000))
            .await;
        let old = task
            .find_ue_context(10)
            .unwrap()
            .as_security
            .clone()
            .unwrap();

        let data = UeContextModificationRequestData {
            new_amf_ue_ngap_id: None,
            new_guami: None,
            amf_ue_ngap_id: 555,
            ran_ue_ngap_id: ran as u32,
            ue_aggregate_max_bit_rate: Some(
                nextgsim_ngap::procedures::initial_context_setup::UeAggregateMaxBitRate {
                    dl: 300_000_000,
                    ul: 100_000_000,
                },
            ),
            ue_security_capabilities: None,
            security_key: None,
            ue_radio_capability_id: None,
        };
        let inbound = encode_ucm_request(&data);

        task.handle_ngap_pdu(1, 2, OctetString::from_slice(&inbound))
            .await;

        match sctp_rx.try_recv() {
            Ok(TaskMessage::Message(SctpMessage::SendMessage { buffer, .. })) => {
                let pdu = decode_ngap_pdu(buffer.data()).expect("decode reply");
                assert!(matches!(pdu, NGAP_PDU::SuccessfulOutcome(_)));
            }
            other => panic!("expected a Response, got {other:?}"),
        }

        let ctx = task.find_ue_context(10).unwrap();
        let ambr = ctx.ue_ambr.clone().expect("UE-AMBR applied");
        assert_eq!(ambr.dl, 300_000_000);
        assert_eq!(ambr.ul, 100_000_000);
        // No re-key requested → AS keys unchanged.
        let new = ctx.as_security.clone().unwrap();
        assert_eq!(new.kgnb, old.kgnb);
        assert_eq!(new.k_rrc_enc, old.k_rrc_enc);
    }

    /// A Security Key with no resolvable UE Security Capabilities is answered
    /// with a FAILURE (Protocol/SemanticError), and — crucially — the procedure
    /// is atomic: a co-carried UE-AMBR is NOT applied and AS keys are untouched.
    #[tokio::test]
    async fn test_ue_context_modification_no_caps_rekey_fails_atomically() {
        // A freshly-created UE context has no stored UE Security Capabilities
        // (they are set at Initial Context Setup, which we deliberately skip).
        let (mut task, mut sctp_rx, ran) = seed_task_with_ue().await;
        assert!(task
            .find_ue_context(10)
            .unwrap()
            .ue_security_capabilities
            .is_none());

        let data = UeContextModificationRequestData {
            new_amf_ue_ngap_id: None,
            new_guami: None,
            amf_ue_ngap_id: 555,
            ran_ue_ngap_id: ran as u32,
            // Co-carried UE-AMBR must NOT be committed when the procedure fails.
            ue_aggregate_max_bit_rate: Some(
                nextgsim_ngap::procedures::initial_context_setup::UeAggregateMaxBitRate {
                    dl: 1,
                    ul: 1,
                },
            ),
            ue_security_capabilities: None,
            security_key: Some([0x22u8; 32]),
            ue_radio_capability_id: None,
        };
        task.handle_ngap_pdu(1, 2, OctetString::from_slice(&encode_ucm_request(&data)))
            .await;

        match sctp_rx.try_recv() {
            Ok(TaskMessage::Message(SctpMessage::SendMessage { buffer, .. })) => {
                let bytes = buffer.data();
                assert!(matches!(
                    decode_ngap_pdu(bytes).expect("decode reply"),
                    NGAP_PDU::UnsuccessfulOutcome(_)
                ));
                assert_eq!(
                    failure_cause(bytes),
                    NgSetupFailureCause::Protocol(ProtocolCause::SemanticError)
                );
            }
            other => panic!("expected a Failure, got {other:?}"),
        }

        // Atomicity: nothing was applied on the failed procedure.
        let ctx = task.find_ue_context(10).unwrap();
        assert!(
            ctx.ue_ambr.is_none(),
            "UE-AMBR must not be applied on failure"
        );
        assert!(
            ctx.as_security.is_none(),
            "AS keys must be untouched on failure"
        );
    }

    /// #1080, TS 33.501 §6.7.3.6: a request that leaves no algorithm, or that would take a UE
    /// from the null algorithms to others or back, is refused and changes nothing.
    #[tokio::test]
    async fn a_modification_that_leaves_no_as_algorithms_is_refused_1080() {
        let null = caps(0, 0);
        let real = caps(0xC000, 0xC000);
        // NIA0 enabled, the capabilities of the UE, those of the request, a new key, accepted
        for (nia0_enabled, before, asked, key, accepted) in [
            (true, &real, &null, false, true),
            (false, &real, &null, false, false),
            (true, &real, &caps(0, 0x1000), false, false),
            (true, &real, &null, true, false),
            (true, &null, &real, true, false),
            (true, &null, &real, false, true),
        ] {
            let (mut task, mut sctp_rx, ran) = seed_task_with_ue().await;
            std::sync::Arc::make_mut(&mut task.task_base.config).nia0_enabled = nia0_enabled;
            task.activate_as_security(10, [0x11; 32], before).await;
            let request = UeContextModificationRequestData {
                new_amf_ue_ngap_id: None,
                new_guami: None,
                amf_ue_ngap_id: 555,
                ran_ue_ngap_id: ran as u32,
                ue_aggregate_max_bit_rate: None,
                ue_security_capabilities: Some(asked.clone()),
                security_key: key.then_some([0x22; 32]),
                ue_radio_capability_id: None,
            };
            let request = OctetString::from_slice(&encode_ucm_request(&request));
            task.handle_ngap_pdu(1, 2, request).await;

            let what = format!("{nia0_enabled} {before:?} -> {asked:?}, key {key}");
            let sent = drain_sctp(&mut sctp_rx);
            let ctx = task.find_ue_context(10).unwrap();
            assert_eq!(ctx.ue_security_capabilities.is_some(), accepted, "{what}");
            assert_eq!(ctx.as_security.as_ref().unwrap().kgnb, [0x11; 32], "{what}");
            if accepted {
                let answer = decode_ngap_pdu(&sent[0]).expect("decode");
                assert!(matches!(answer, NGAP_PDU::SuccessfulOutcome(_)), "{what}");
            } else {
                let cause = NgSetupFailureCause::RadioNetwork(as_algorithms::NOT_SUPPORTED);
                assert_eq!(failure_cause(&sent[0]), cause, "{what}");
            }
        }
    }

    /// Updated UE Security Capabilities carried by the request are stored on the
    /// UE context (TS 38.413 §8.3.4.2).
    #[tokio::test]
    async fn test_ue_context_modification_stores_updated_caps() {
        let (mut task, mut sctp_rx, ran) = seed_task_with_ue().await;

        let data = UeContextModificationRequestData {
            new_amf_ue_ngap_id: None,
            new_guami: None,
            amf_ue_ngap_id: 555,
            ran_ue_ngap_id: ran as u32,
            ue_aggregate_max_bit_rate: None,
            ue_security_capabilities: Some(caps(0xA000, 0x8000)),
            security_key: None,

            ue_radio_capability_id: None,
        };
        task.handle_ngap_pdu(1, 2, OctetString::from_slice(&encode_ucm_request(&data)))
            .await;

        match sctp_rx.try_recv() {
            Ok(TaskMessage::Message(SctpMessage::SendMessage { buffer, .. })) => {
                assert!(matches!(
                    decode_ngap_pdu(buffer.data()).expect("decode reply"),
                    NGAP_PDU::SuccessfulOutcome(_)
                ));
            }
            other => panic!("expected a Response, got {other:?}"),
        }

        let stored = task
            .find_ue_context(10)
            .unwrap()
            .ue_security_capabilities
            .clone()
            .expect("UE Security Capabilities applied");
        // Assert the NR fields specifically (parse always fills the E-UTRA
        // fields, so full-struct equality would be brittle).
        assert_eq!(stored.nr_encryption_algorithms, 0xA000);
        assert_eq!(stored.nr_integrity_algorithms, 0x8000);
    }

    // ---- Error Indication + NAS Non Delivery (issue #42) --------------------

    /// A received ERROR INDICATION referencing a known UE locally releases that
    /// UE's NG connection and does NOT echo another Error Indication back to the
    /// AMF (TS 38.413 §8.7.5 / §10.6).
    #[tokio::test]
    async fn test_error_indication_releases_ue_and_does_not_echo() {
        let (mut task, mut sctp_rx, ran) = seed_task_with_ue().await;
        assert!(task.find_ue_context(10).is_some());

        let params = ErrorIndicationParams {
            amf_ue_ngap_id: None,
            ran_ue_ngap_id: Some(ran as u32),
            cause: Some(NgSetupFailureCause::RadioNetwork(
                RadioNetworkCause::UnknownLocalUeNgapId,
            )),
            criticality_diagnostics: None,
        };
        let inbound = encode_error_indication(&params).expect("encode error indication");

        task.handle_ngap_pdu(1, 2, OctetString::from_slice(&inbound))
            .await;

        // The UE context was locally released ...
        assert!(
            task.find_ue_context(10).is_none(),
            "UE context must be locally released on Error Indication"
        );
        // ... and NO Error Indication (or any NGAP PDU) was echoed to the AMF.
        assert!(
            sctp_rx.try_recv().is_err(),
            "must not reply to a received Error Indication (ping-pong)"
        );
    }

    /// A received ERROR INDICATION whose AP IDs match no UE is processed with no
    /// local release and, crucially, no reply.
    #[tokio::test]
    async fn test_error_indication_unknown_ue_is_silently_processed() {
        let (mut task, mut sctp_rx, _ran) = seed_task_with_ue().await;

        let params = ErrorIndicationParams {
            amf_ue_ngap_id: None,
            ran_ue_ngap_id: Some(4242), // matches no UE
            cause: Some(NgSetupFailureCause::Protocol(ProtocolCause::SemanticError)),
            criticality_diagnostics: None,
        };
        let inbound = encode_error_indication(&params).expect("encode");

        task.handle_ngap_pdu(1, 2, OctetString::from_slice(&inbound))
            .await;

        assert!(task.find_ue_context(10).is_some(), "unrelated UE untouched");
        assert!(sctp_rx.try_recv().is_err(), "no reply to Error Indication");
    }

    /// When RRC cannot accept the NAS-PDU for delivery to the UE (send failure),
    /// the gNB still reports a NAS NON DELIVERY INDICATION (TS 38.413 §8.6.4).
    #[tokio::test]
    async fn test_downlink_nas_rrc_failure_emits_non_delivery() {
        // `seed_task_with_ue` drops the RRC receiver, so `rrc_tx.send` fails —
        // exercising the RRC-send-failure non-delivery path for a *known* UE.
        let (mut task, mut sctp_rx, ran) = seed_task_with_ue().await;
        let nas_pdu = vec![0x7e, 0x00, 0x55];
        let dl_nas = DownlinkNasTransportData {
            mobility_restrictions: None,
            ue_aggregate_max_bit_rate: None,
            amf_ue_ngap_id: 555,
            ran_ue_ngap_id: ran as u32, // matches the seeded UE
            nas_pdu: nas_pdu.clone(),
            old_amf: None,
            ran_paging_priority: None,
            index_to_rfsp: None,
            allowed_nssai: None,
            ue_radio_capability: None,
            ue_radio_capability_id: None,
            ue_capability_info_requested: false,
        };

        task.handle_downlink_nas_transport(1, 3, dl_nas).await;

        match sctp_rx.try_recv() {
            Ok(TaskMessage::Message(SctpMessage::SendMessage { buffer, .. })) => {
                assert_eq!(nas_non_delivery_pdu(buffer.data()), nas_pdu);
            }
            other => panic!("expected NAS Non Delivery on RRC failure, got {other:?}"),
        }
    }

    /// Extract the NAS-PDU IE from a NAS Non Delivery Indication's bytes.
    fn nas_non_delivery_pdu(bytes: &[u8]) -> Vec<u8> {
        use nextgsim_ngap::codec::generated::{
            InitiatingMessageValue, NASNonDeliveryIndicationProtocolIEs_EntryValue as Ie,
        };
        match decode_ngap_pdu(bytes).expect("decode") {
            NGAP_PDU::InitiatingMessage(m) => match m.value {
                InitiatingMessageValue::Id_NASNonDeliveryIndication(x) => x
                    .protocol_i_es
                    .0
                    .iter()
                    .find_map(|ie| match &ie.value {
                        Ie::Id_NAS_PDU(p) => Some(p.0.clone()),
                        _ => None,
                    })
                    .expect("NAS-PDU IE present"),
                other => panic!("wrong variant: {other:?}"),
            },
            other => panic!("expected InitiatingMessage, got {other:?}"),
        }
    }

    // ---- Overload Start / Stop (issue #41) ----------------------------------

    /// OVERLOAD START drives the AMF context into `Overloaded` and records what the
    /// AMF asks for; OVERLOAD STOP clears it. Neither is echoed with an Error Indication (TS 38.413 §8.7.7/8).
    #[tokio::test]
    async fn test_overload_start_stop_marks_amf_without_echo() {
        use nextgsim_ngap::procedures::overload::{encode_overload_start, encode_overload_stop};

        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, mut sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 4, 4);
            ctx.state = AmfState::Ready;
        }

        // OVERLOAD START → Overloaded + reduction stored, no reply.
        let start = encode_overload_start(&reduction(75)).expect("encode start");
        task.handle_ngap_pdu(1, 0, OctetString::from_slice(&start))
            .await;
        {
            let ctx = task.find_amf_context_mut(1).unwrap();
            assert_eq!(ctx.state, AmfState::Overloaded);
            assert_eq!(ctx.overload(), Some(&reduction(75)));
        }
        assert!(
            sctp_rx.try_recv().is_err(),
            "Overload Start must not be answered with an Error Indication"
        );

        // OVERLOAD STOP → Ready, reduction cleared, no reply.
        let stop = encode_overload_stop().expect("encode stop");
        task.handle_ngap_pdu(1, 0, OctetString::from_slice(&stop))
            .await;
        {
            let ctx = task.find_amf_context_mut(1).unwrap();
            assert_eq!(ctx.state, AmfState::Ready);
            assert_eq!(ctx.overload(), None);
        }
        assert!(
            sctp_rx.try_recv().is_err(),
            "Overload Stop must not be answered with an Error Indication"
        );
    }

    /// AMF STATUS INDICATION marking a served GUAMI unavailable excludes that AMF
    /// from `select_amf`, with no Error Indication echo (TS 38.413 §8.7.6).
    #[tokio::test]
    async fn test_amf_status_indication_excludes_amf_from_selection() {
        use nextgsim_ngap::procedures::amf_status_indication::{
            encode_amf_status_indication, AmfStatusIndicationParams, UnavailableGuamiItem,
        };
        use nextgsim_ngap::procedures::initial_context_setup::GuamiValue;
        use nextgsim_ngap::procedures::{Guami, ServedGuamiItem};

        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, mut sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 4, 4);
            ctx.state = AmfState::Ready;
            ctx.relative_capacity = 100;
            ctx.served_guami_list = vec![ServedGuamiItem {
                guami: Guami {
                    plmn_identity: [0x00, 0xf1, 0x10],
                    amf_region_id: 1,
                    amf_set_id: 2,
                    amf_pointer: 3,
                },
                backup_amf_name: None,
            }];
        }
        // Ready + available → this AMF is selectable.
        assert_eq!(task.select_amf(&[0x00, 0xf1, 0x10], &[]), Some(1));

        // AMF Status Indication marks that GUAMI unavailable.
        let params = AmfStatusIndicationParams {
            unavailable_guami_list: vec![UnavailableGuamiItem {
                guami: GuamiValue {
                    plmn_identity: [0x00, 0xf1, 0x10],
                    amf_region_id: 1,
                    amf_set_id: 2,
                    amf_pointer: 3,
                },
                backup_amf_name: Some("backup-amf".into()),
            }],
        };
        let inbound = encode_amf_status_indication(&params).expect("encode");
        task.handle_ngap_pdu(1, 0, OctetString::from_slice(&inbound))
            .await;

        // The AMF is excluded from selection, and nothing was echoed.
        assert!(!task.find_amf_context(1).unwrap().takes_new_ues());
        assert_eq!(
            task.select_amf(&[0x00, 0xf1, 0x10], &[]),
            None,
            "an AMF with an unavailable GUAMI must not be selected"
        );
        assert!(
            sctp_rx.try_recv().is_err(),
            "AMF Status Indication must not be answered with an Error Indication"
        );
    }

    /// AMF CONFIGURATION UPDATE applies the served-GUAMI and PLMN-support lists
    /// (not just their counts) to the stored AMF context and is acknowledged
    /// (TS 38.413 §8.7.3).
    #[tokio::test]
    async fn test_amf_configuration_update_applies_guami_and_plmn_lists() {
        use nextgsim_ngap::procedures::ng_reset::AmfConfigurationUpdateData;
        use nextgsim_ngap::procedures::{Guami, PlmnSupportItem, SNssai, ServedGuamiItem};

        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, mut sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 4, 4);
            ctx.state = AmfState::Ready;
        }

        let update = AmfConfigurationUpdateData {
            amf_name: Some("amf-new".into()),
            served_guami_list: vec![ServedGuamiItem {
                guami: Guami {
                    plmn_identity: [0x00, 0xf1, 0x10],
                    amf_region_id: 1,
                    amf_set_id: 2,
                    amf_pointer: 3,
                },
                backup_amf_name: None,
            }],
            relative_amf_capacity: Some(200),
            plmn_support_list: vec![PlmnSupportItem {
                plmn_identity: [0x00, 0xf1, 0x10],
                slice_support_list: vec![SNssai { sst: 1, sd: None }],
            }],
            // No TNLA change: this test is about the GUAMI/PLMN/capacity half.
            tnla_to_add: Vec::new(),
            tnla_to_remove: Vec::new(),
            tnla_to_update: Vec::new(),
        };
        task.handle_amf_configuration_update(1, 0, update).await;

        let ctx = task.find_amf_context_mut(1).unwrap();
        assert_eq!(ctx.amf_name.as_deref(), Some("amf-new"));
        assert_eq!(ctx.relative_capacity, 200);
        assert_eq!(ctx.served_guami_list.len(), 1);
        assert_eq!(ctx.served_guami_list[0].guami.amf_set_id, 2);
        assert_eq!(ctx.plmn_support_list.len(), 1);
        assert_eq!(ctx.plmn_support_list[0].slice_support_list[0].sst, 1);

        // An AMF Configuration Update Acknowledge was sent.
        assert!(
            sctp_rx.try_recv().is_ok(),
            "must reply with an AMF Configuration Update Acknowledge"
        );
    }

    /// The gNB can initiate a RAN CONFIGURATION UPDATE (TS 38.413 §8.7.2): the
    /// send path emits a well-formed RAN Configuration Update PDU on stream 0.
    #[tokio::test]
    async fn test_send_ran_configuration_update_emits_pdu() {
        use nextgsim_ngap::procedures::ran_configuration_update::is_ran_configuration_update;

        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, mut sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);

        task.send_ran_configuration_update(1, false).await;

        match sctp_rx.try_recv() {
            Ok(TaskMessage::Message(SctpMessage::SendMessage { buffer, stream, .. })) => {
                assert_eq!(
                    stream, 0,
                    "RAN Config Update is non-UE-associated (stream 0)"
                );
                let pdu = decode_ngap_pdu(buffer.data()).expect("decode");
                assert!(
                    is_ran_configuration_update(&pdu),
                    "expected a RAN Configuration Update, got {pdu:?}"
                );
            }
            other => panic!("expected a RAN Configuration Update PDU, got {other:?}"),
        }
    }

    // ------------------------------------------------------------------
    // #42 criteria 4-6: NGAP guard timers
    // (TS 38.413 §8.3.3.4 TNGRELOCoverall, §8.4.1.2 TNGRELOCprep,
    //  §8.7.1.3 NG Setup Failure Time to Wait)
    //
    // Every expiry is driven by passing an explicit `now` to
    // `process_expired_guard_timers`, so these tests neither sleep nor depend on
    // how promptly the host schedules a timer -- the "controllable clock"
    // criterion 7(c) asks for.
    // ------------------------------------------------------------------

    use crate::ngap::timers::GuardTimer;
    use crate::ngap::UeState;
    use nextgsim_ngap::procedures::ng_setup::TimeToWaitValue;
    use std::time::{Duration, Instant};

    /// A task with one ready AMF and one UE context that has an AMF UE NGAP ID, i.e.
    /// a UE whose UE-associated signalling connection is usable.
    async fn task_with_ue(
        ue_id: i32,
    ) -> (
        NgapTask,
        tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::SctpMessage>>,
    ) {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 8, 8);
            ctx.state = AmfState::Ready;
        }
        task.create_ue_context(ue_id, 1).await.expect("ue context");
        if let Some(ctx) = task.find_ue_context_mut(ue_id) {
            ctx.amf_ue_ngap_id = Some(4242);
        }
        (task, sctp_rx)
    }

    // ========================================================================
    // Inter-gNB handover (issue #39)
    // ========================================================================

    /// A task with every receiver alive, including the SCTP one the handover tests read.
    ///
    /// Separate from `task_with_live_receivers` rather than replacing it: that helper's
    /// four-tuple is destructured by the issue #32 tests, and widening it there would be
    /// churn for no gain.
    #[allow(clippy::type_complexity)]
    async fn task_with_sctp(
        ue_id: i32,
    ) -> (
        NgapTask,
        tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::RrcMessage>>,
        tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::GtpMessage>>,
        tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::SctpMessage>>,
    ) {
        let (task, rrc_rx, gtp_rx, sctp_rx, _rls_rx) = task_with_sctp_and_rls(ue_id).await;
        (task, rrc_rx, gtp_rx, sctp_rx)
    }

    /// [`task_with_sctp`], keeping the RLS task's receiver too (#683).
    async fn task_with_sctp_and_rls(
        ue_id: i32,
    ) -> (
        NgapTask,
        tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::RrcMessage>>,
        tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::GtpMessage>>,
        tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::SctpMessage>>,
        tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::RlsMessage>>,
    ) {
        let (task_base, _app_rx, _ngap_rx, rrc_rx, gtp_rx, rls_rx, sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 8, 8);
            ctx.state = AmfState::Ready;
        }
        task.create_ue_context(ue_id, 1).await.expect("ue context");
        if let Some(ctx) = task.find_ue_context_mut(ue_id) {
            ctx.amf_ue_ngap_id = Some(7777);
        }
        (task, rrc_rx, gtp_rx, sctp_rx, rls_rx)
    }

    /// #310: losing the AMF association releases every one of that AMF's UEs
    /// locally INCLUDING its GTP-U tunnels -- one `GtpMessage::UeContextRelease`
    /// per UE -- the way the Error Indication and NG Reset routes already did. A
    /// UE on another AMF is untouched.
    #[tokio::test]
    async fn association_down_releases_each_ues_gtp_tunnels() {
        let (mut task, mut rrc_rx, mut gtp_rx, _sctp_rx) = task_with_sctp(1).await;
        task.create_ue_context(2, 1).await.expect("ue 2");
        // A UE on a second AMF, which must survive AMF 1's association loss.
        task.create_amf_context(2);
        if let Some(ctx) = task.find_amf_context_mut(2) {
            ctx.on_association_up(200, 8, 8);
            ctx.state = AmfState::Ready;
        }
        task.create_ue_context(3, 2).await.expect("ue 3");

        task.handle_association_down(1).await;

        let mut released = Vec::new();
        while let Ok(msg) = gtp_rx.try_recv() {
            if let TaskMessage::Message(GtpMessage::UeContextRelease { ue_id }) = msg {
                released.push(ue_id);
            }
        }
        released.sort_unstable();
        assert_eq!(
            released,
            vec![1, 2],
            "one GTP release per UE of the lost AMF"
        );

        let mut an_released = Vec::new();
        while let Ok(msg) = rrc_rx.try_recv() {
            if let TaskMessage::Message(RrcMessage::AnRelease { ue_id, .. }) = msg {
                an_released.push(ue_id);
            }
        }
        an_released.sort_unstable();
        assert_eq!(an_released, vec![1, 2]);
        assert!(task.find_ue_context(1).is_none());
        assert!(task.find_ue_context(2).is_none());
        assert!(
            task.find_ue_context(3).is_some(),
            "the other AMF's UE stays"
        );
    }

    /// #336: when the last AMF goes the RRC task is told to power the radio off
    /// (bar the cell), and an Initial UE Message that no AMF can take releases the
    /// RRC connection it came on instead of being dropped silently.
    #[tokio::test]
    async fn with_no_amf_ready_the_cell_is_barred_and_an_initial_ue_is_released() {
        let (mut task, mut rrc_rx, _gtp_rx, _sctp_rx) = task_with_sctp(1).await;
        task.update_initialization_status().await; // AMF 1 is Ready: power on
        task.handle_association_down(1).await;
        let mut power_off = false;
        while let Ok(msg) = rrc_rx.try_recv() {
            if let TaskMessage::Message(RrcMessage::RadioPowerOff) = msg {
                power_off = true;
            }
        }
        assert!(power_off, "the last AMF going powers the radio off");

        task.handle_initial_nas_delivery(
            42,
            OctetString::from_slice(&[0x7e, 0x00, 0x41]),
            false,
            3,
            None,
            Vec::new(),
        )
        .await;
        let mut released = false;
        while let Ok(msg) = rrc_rx.try_recv() {
            if let TaskMessage::Message(RrcMessage::AnRelease { ue_id: 42, .. }) = msg {
                released = true;
            }
        }
        assert!(released, "the unroutable UE's RRC connection is released");
    }

    /// Every NGAP PDU the task put on the SCTP channel.
    fn drain_sctp(
        rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::SctpMessage>>,
    ) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            if let TaskMessage::Message(SctpMessage::SendMessage { buffer, .. }) = msg {
                out.push(buffer.data().to_vec());
            }
        }
        out
    }

    /// The HANDOVER REQUIREDs NGAP sends on the wire for `initiations`, each
    /// handled in order by `handle_initiate_handover`, the `InitiateHandover`
    /// handler. The task has a ready AMF and a context for `ue_id` with one PDU
    /// session, so each initiation is one NGAP could send. RRC's tests take
    /// what RRC asked of NGAP through it (D441D, nextgsim#467): two triggers
    /// for one UE inside its preparation are one HANDOVER REQUIRED (TS 38.413
    /// §8.4.1.1).
    pub(crate) async fn handover_required_on_the_wire(
        ue_id: i32,
        initiations: Vec<HandoverInitiation>,
    ) -> Vec<nextgsim_ngap::procedures::handover::HandoverRequiredData> {
        let (mut task, _rrc_rx, _gtp_rx, mut sctp_rx) = task_with_sctp(ue_id).await;
        if let Some(ctx) = task.find_ue_context_mut(ue_id) {
            ctx.add_pdu_session(NgapPduSession {
                qos_flows: Vec::new(),
                psi: 5,
                qfi: Some(9),
                uplink_teid: 1,
                downlink_teid: 2,
                upf_address: "10.45.0.1".parse().unwrap(),
                up_security_policy: UpSecurityPolicy::locally_configured_default(),
                up_security: DrbSecurityDecision::default(),
                drbs: Vec::new(),
                drb_specs: Vec::new(),
            });
        }
        for initiation in initiations {
            assert_eq!(initiation.ue_id, ue_id, "one UE's initiations");
            task.handle_initiate_handover(initiation).await;
        }
        drain_sctp(&mut sctp_rx)
            .iter()
            .filter_map(|bytes| {
                nextgsim_ngap::codec::decode_ngap_pdu(bytes)
                    .ok()
                    .and_then(|pdu| {
                        nextgsim_ngap::procedures::handover::parse_handover_required(&pdu).ok()
                    })
            })
            .collect()
    }

    /// The {NH, NCC} a HANDOVER REQUEST carries (the IE is mandatory).
    fn test_security_context() -> HandoverSecurityContext {
        HandoverSecurityContext {
            next_hop_chaining_count: 1,
            next_hop_nh: [0xA5; 32],
        }
    }

    /// A HANDOVER REQUEST asking this target to admit `psis`, with a security context.
    /// The `RegisterSessionDrbs` messages queued for the RLS task, as
    /// `(ue_id, psi, drb_ids)` (#683).
    fn registered_drbs_683(
        rls_rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::RlsMessage>>,
    ) -> Vec<(i32, i32, Vec<i32>)> {
        let mut out = Vec::new();
        while let Ok(msg) = rls_rx.try_recv() {
            if let TaskMessage::Message(crate::tasks::RlsMessage::RegisterSessionDrbs {
                ue_id,
                psi,
                drb_ids,
            }) = msg
            {
                out.push((ue_id, psi, drb_ids));
            }
        }
        out
    }

    /// **#683**: a PDU session's DRB setup registers every DRB it states with the
    /// RLS task, with the session, so an uplink SDU on any of them reaches that
    /// session whichever direction carries the first packet. With
    /// `sdap-dataplane` the GBR flow gets its own DRB, which is not the PSI.
    /// Before, nothing was sent: the RLS task learnt a bearer's session from its
    /// first downlink SDU (or, with `up-security`, from the default DRB's keys).
    #[tokio::test]
    async fn a_drb_setup_registers_the_sessions_drbs_with_rls_683() {
        let (task_base, _app_rx, _ngap_rx, mut rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        // A non-GBR flow (5QI 9) and a GBR one (5QI 1).
        let flows = [QosFlow::new(1, Some(9)), QosFlow::new(2, Some(1))];
        assert!(
            task.key_and_establish_drb(
                1,
                1,
                numbered(1),
                &flows,
                DrbSecurityDecision::default(),
                None
            )
            .await
        );
        let stated: Vec<i32> =
            NgapTask::session_drb_layout(numbered(1), &flows, DrbIntegrityProtection::Disabled)
                .iter()
                .map(|s| i32::from(s.drb_id))
                .collect();
        #[cfg(feature = "sdap-dataplane")]
        assert_eq!(
            stated.len(),
            2,
            "precondition: the GBR flow has its own DRB"
        );
        assert_eq!(
            registered_drbs_683(&mut rls_rx),
            vec![(1, 1, stated)],
            "every DRB the setup states, registered for its session"
        );
        assert!(
            matches!(
                rrc_rx.try_recv(),
                Ok(TaskMessage::Message(RrcMessage::RrcReconfiguration { .. }))
            ),
            "and the setup still goes to the RRC task"
        );
    }

    /// **#683**: a handover-in admission registers the DRBs its command states,
    /// for each session, before the UE arrives and can send on them.
    #[tokio::test]
    async fn a_handover_admission_registers_the_sessions_drbs_with_rls_683() {
        let (mut task, _rrc_rx, _gtp_rx, _sctp_rx, mut rls_rx) = task_with_sctp_and_rls(1).await;
        let pdu = handover_request(
            &[5, 6],
            Some(HandoverSecurityContext {
                next_hop_chaining_count: 2,
                next_hop_nh: [0xA5; 32],
            }),
        );
        let ho_req = nextgsim_ngap::procedures::handover::parse_handover_request(&pdu)
            .expect("parse the request");
        task.handle_handover_request(1, 8, ho_req).await;

        let registered = registered_drbs_683(&mut rls_rx);
        let psis: Vec<i32> = registered.iter().map(|(_, psi, _)| *psi).collect();
        assert_eq!(psis, vec![5, 6], "one registration per admitted session");
        for (ue_id, psi, drb_ids) in registered {
            let session = task
                .ue_contexts
                .get(&ue_id)
                .and_then(|c| c.pdu_sessions.get(&(psi as u8)))
                .expect("the admitted session, on the UE the registration names");
            let stated: Vec<i32> = session.drbs.iter().map(|(d, _)| i32::from(*d)).collect();
            assert_eq!(drb_ids, stated, "PSI {psi}: the DRBs the command states");
        }
    }

    fn handover_request(psis: &[u8], security: Option<HandoverSecurityContext>) -> NGAP_PDU {
        nextgsim_ngap::procedures::handover::build_handover_request(&handover_request_params(
            psis, security,
        ))
        .expect("build the handover request")
    }

    pub(super) fn handover_request_params(
        psis: &[u8],
        security: Option<HandoverSecurityContext>,
    ) -> nextgsim_ngap::procedures::handover::HandoverRequestParams {
        use nextgsim_ngap::procedures::handover::{
            HandoverRequestParams, HandoverRequestSetupItem,
        };
        use nextgsim_ngap::procedures::pdu_session_resource::SnssaiValue;
        use nextgsim_ngap::procedures::transfer::{
            encode_setup_request_transfer, QosFlowSetupInfo, SetupRequestTransferData,
        };
        let pdu_sessions = psis
            .iter()
            .map(|&psi| HandoverRequestSetupItem {
                pdu_session_id: psi,
                s_nssai: SnssaiValue { sst: 1, sd: None },
                transfer: encode_setup_request_transfer(&SetupRequestTransferData {
                    ambr_dl: Some(1_000_000),
                    ambr_ul: Some(1_000_000),
                    ul_tunnel: GtpTunnelInfo {
                        address: "10.45.0.1".parse().unwrap(),
                        // A per-session UPF TEID, so a handler that admitted one session
                        // and reused its tunnel for the rest would be visible.
                        teid: 0x1000 + u32::from(psi),
                    },
                    pdu_session_type: 0,
                    qos_flows: vec![QosFlowSetupInfo {
                        qfi: psi,
                        five_qi: Some(9),
                        gbr: false,
                        arp_priority_level: 8,
                        qos_monitoring_request: None,
                    }],
                    security_indication: None,
                    mbs_sessions_to_join: Vec::new(),
                    data_forwarding_not_possible: false,
                })
                .expect("encode the inner transfer"),
            })
            .collect();
        HandoverRequestParams {
            new_security_context: false,
            nasc: None,
            mobility_restrictions: None,
            ue_aggregate_max_bit_rate: None,
            amf_ue_ngap_id: 7777,
            handover_type: HandoverTypeValue::Intra5gs,
            cause: HandoverCause::RadioNetwork(RadioNetworkCause::HandoverDesirableForRadioReason),
            source_to_target_transparent_container: vec![0x11, 0x22],
            pdu_sessions,
            security_context: security,
            // NEA2 + NIA2 (bits 2 of the NR masks, TS 38.413 §9.3.1.86)
            ue_security_capabilities: Some(
                nextgsim_ngap::procedures::initial_context_setup::UeSecurityCapabilitiesValue {
                    nr_encryption_algorithms: 0x4000,
                    nr_integrity_algorithms: 0x4000,
                    eutra_encryption_algorithms: Some(0),
                    eutra_integrity_algorithms: Some(0),
                },
            ),
        }
    }

    /// #483: with D446A arbitrating, a refused load-balancing HANDOVER REQUEST is
    /// answered with HANDOVER FAILURE "Cell not available" and allocates no UE
    /// context; the Agent task is asked with the request's cause.
    #[tokio::test]
    async fn a_refused_inbound_handover_gets_cell_not_available_and_no_context() {
        use nextgsim_ngap::procedures::handover::parse_handover_failure;
        let (mut task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, mut sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut sixg = task_base.init_6g_tasks(DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.inbound_arbitration = |_| true;
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 8, 8);
            ctx.state = AmfState::Ready;
        }
        let asked = tokio::spawn(async move {
            match sixg.agent_rx.recv().await {
                Some(TaskMessage::Message(crate::tasks::AgentMessage::InboundHandover {
                    load_balancing,
                    reply,
                    ..
                })) => {
                    let _ = reply.send(crate::tasks::InboundHandoverVerdict::Refuse);
                    load_balancing
                }
                _ => panic!("expected InboundHandover"),
            }
        });
        let pdu = handover_request(
            &[5],
            Some(HandoverSecurityContext {
                next_hop_chaining_count: 1,
                next_hop_nh: [0xA5; 32],
            }),
        );
        let mut ho_req = nextgsim_ngap::procedures::handover::parse_handover_request(&pdu)
            .expect("parse the request");
        ho_req.cause = HandoverCause::RadioNetwork(RadioNetworkCause::ReduceLoadInServingCell);
        let before = task.ue_contexts.len();

        task.handle_handover_request(1, 8, ho_req).await;

        let asked = tokio::time::timeout(std::time::Duration::from_secs(5), asked)
            .await
            .expect("NGAP must ask the Agent task before admitting")
            .unwrap();
        assert!(asked, "asked as a load-balancing request");
        let failure = drain_sctp(&mut sctp_rx)
            .iter()
            .find_map(|b| {
                nextgsim_ngap::codec::decode_ngap_pdu(b)
                    .ok()
                    .and_then(|pdu| parse_handover_failure(&pdu).ok())
            })
            .expect("a HANDOVER FAILURE");
        assert_eq!(
            failure.cause,
            HandoverCause::RadioNetwork(RadioNetworkCause::CellNotAvailable)
        );
        assert_eq!(task.ue_contexts.len(), before, "nothing allocated");
    }

    /// #39, criteria 1 and 2: the target admits **each** requested session, allocating a
    /// real DL F-TEID and a GTP-U tunnel per session, and answers with a decodable
    /// Handover Request Acknowledge Transfer — not the hardcoded session 1 with
    /// `vec![0x00]`.
    #[tokio::test]
    async fn the_target_admits_every_requested_session_with_a_real_ack_transfer() {
        use nextgsim_ngap::procedures::handover::parse_handover_request_acknowledge;
        use nextgsim_ngap::procedures::transfer::decode_handover_ack_transfer;

        let (mut task, _rrc_rx, mut gtp_rx, mut sctp_rx) = task_with_sctp(1).await;
        // Two sessions with different ids, because a handler that admitted the first
        // twice -- or a hardcoded 1 -- would satisfy a single-session test.
        let pdu = handover_request(
            &[5, 6],
            Some(HandoverSecurityContext {
                next_hop_chaining_count: 1,
                next_hop_nh: [0xA5; 32],
            }),
        );
        let ho_req = nextgsim_ngap::procedures::handover::parse_handover_request(&pdu)
            .expect("parse the request");

        task.handle_handover_request(1, 8, ho_req).await;

        // The Acknowledge admits both, each with a real transfer naming its own tunnel.
        let sent = drain_sctp(&mut sctp_rx);
        let ack = sent
            .iter()
            .find_map(|bytes| {
                nextgsim_ngap::codec::decode_ngap_pdu(bytes)
                    .ok()
                    .and_then(|pdu| parse_handover_request_acknowledge(&pdu).ok())
            })
            .expect("a Handover Request Acknowledge must be sent");
        assert_eq!(ack.pdu_session_resource_admitted_list.len(), 2);
        let mut teids = Vec::new();
        for item in &ack.pdu_session_resource_admitted_list {
            assert!(
                [5u8, 6].contains(&item.pdu_session_id),
                "admitted {} which was never requested",
                item.pdu_session_id
            );
            let data = decode_handover_ack_transfer(&item.handover_request_ack_transfer)
                .unwrap_or_else(|e| {
                    panic!(
                        "session {}'s ack transfer must be a real transfer, not vec![0x00]: {e}",
                        item.pdu_session_id
                    )
                });
            teids.push(data.dl_tunnel.teid);
        }
        assert_eq!(teids.len(), 2);
        assert_ne!(
            teids[0], teids[1],
            "each admitted session needs its OWN DL F-TEID, or the UPF sends both \
             sessions' downlink to one tunnel"
        );

        // And GTP was told to create a session for each -- the allocation the old handler
        // performed for none of them.
        let mut created: Vec<i32> = Vec::new();
        while let Ok(msg) = gtp_rx.try_recv() {
            if let TaskMessage::Message(GtpMessage::SessionCreate { resource, .. }) = msg {
                created.push(resource.psi);
            }
        }
        created.sort_unstable();
        assert_eq!(
            created,
            vec![5, 6],
            "a handover-in must allocate a data plane, or the UE arrives with none"
        );
    }

    /// #509: a HANDOVER REQUEST's per-flow QoS Monitoring Request reaches the GTP
    /// task with the admitted session, so the target keeps monitoring the flow
    /// (TS 38.413 §8.4.2.2).
    #[tokio::test]
    async fn a_handover_requests_qos_monitoring_request_reaches_the_gtp_task() {
        use nextgsim_ngap::procedures::transfer::{
            decode_setup_request_transfer, encode_setup_request_transfer, QosMonitoringRequest,
        };
        let (mut task, _rrc_rx, mut gtp_rx, _sctp_rx) = task_with_sctp(1).await;
        let pdu = handover_request(
            &[5],
            Some(HandoverSecurityContext {
                next_hop_chaining_count: 1,
                next_hop_nh: [0xA5; 32],
            }),
        );
        let mut ho_req = nextgsim_ngap::procedures::handover::parse_handover_request(&pdu)
            .expect("parse the request");
        let mut transfer = decode_setup_request_transfer(&ho_req.pdu_sessions[0].transfer).unwrap();
        transfer.qos_flows[0].qos_monitoring_request = Some(QosMonitoringRequest::Ul);
        ho_req.pdu_sessions[0].transfer = encode_setup_request_transfer(&transfer).unwrap();

        task.handle_handover_request(1, 8, ho_req).await;

        let mut created = None;
        while let Ok(msg) = gtp_rx.try_recv() {
            if let TaskMessage::Message(GtpMessage::SessionCreate { resource, .. }) = msg {
                created = Some(resource);
            }
        }
        let resource = created.expect("the admitted session reaches the GTP task");
        // The handover helper uses the PSI as the flow's QFI.
        assert_eq!(resource.qos_monitoring, vec![(5, QosMonitoringRequest::Ul)]);
    }

    /// #324, TS 38.413 §9.3.1.21 / TS 38.331 §11.2.2: the Target-to-Source container
    /// is an RRC HandoverCommand whose RRCReconfiguration sends the UE to THIS cell,
    /// with the AMF's NCC in the masterKeyUpdate and keySetChangeIndicator false.
    /// Before, the container echoed the Source-to-Target one back.
    #[tokio::test]
    async fn the_target_to_source_container_is_a_handover_command_to_this_cell() {
        use nextgsim_ngap::procedures::handover::{
            decode_target_to_source_container, parse_handover_request_acknowledge,
        };
        use nextgsim_rrc::procedures::handover_preparation::decode_rrc_handover_command;
        use nextgsim_rrc::procedures::rrc_reconfiguration::decode_handover_command;

        let (mut task, _rrc_rx, _gtp_rx, mut sctp_rx) = task_with_sctp(1).await;
        let pdu = handover_request(
            &[5],
            Some(HandoverSecurityContext {
                next_hop_chaining_count: 2,
                next_hop_nh: [0xA5; 32],
            }),
        );
        let ho_req = nextgsim_ngap::procedures::handover::parse_handover_request(&pdu)
            .expect("parse the request");
        task.handle_handover_request(1, 8, ho_req).await;

        let ack = drain_sctp(&mut sctp_rx)
            .iter()
            .find_map(|bytes| {
                nextgsim_ngap::codec::decode_ngap_pdu(bytes)
                    .ok()
                    .and_then(|pdu| parse_handover_request_acknowledge(&pdu).ok())
            })
            .expect("a Handover Request Acknowledge must be sent");
        let rrc_container =
            decode_target_to_source_container(&ack.target_to_source_transparent_container)
                .expect("a TargetNGRANNode-ToSourceNGRANNode-TransparentContainer");
        let reconfiguration = decode_rrc_handover_command(&rrc_container)
            .expect("an RRC HandoverCommand")
            .expect("its handoverCommandMessage");
        let command = decode_handover_command(&reconfiguration)
            .expect("an RRCReconfiguration with reconfigurationWithSync");
        assert_eq!(
            command.target_phys_cell_id,
            phys_cell_id_from_nci(task.task_base.config.nci),
            "the UE is sent to the target's own cell"
        );
        let update = command.master_key_update.expect("a masterKeyUpdate");
        assert_eq!(update.next_hop_chaining_count, 2, "the AMF's NCC");
        assert!(
            !update.key_set_change_indicator,
            "KgNB* comes from the NH, not a new K_AMF"
        );
        assert_eq!(update.nas_container, None);
    }

    /// #1001, TS 33.501 §6.9.2.3.3: with the New Security Context Indicator the command has
    /// keySetChangeIndicator true, and it passes the NASC on. The target's key is the one that
    /// the UE derives then: from the KgNB of the new K_AMF, NCC 0.
    #[tokio::test]
    async fn a_new_security_context_reaches_the_handover_command_1001() {
        use nextgsim_crypto::kdf::derive_kgnb_star;
        use nextgsim_ngap::procedures::handover as ho;
        use nextgsim_rrc::procedures::handover_preparation::decode_rrc_handover_command;
        use nextgsim_rrc::procedures::rrc_reconfiguration::decode_handover_command;

        for nasc in [None, Some(vec![0x5A; 8])] {
            let (mut task, mut rrc_rx, _gtp_rx, mut sctp_rx) = task_with_sctp(1).await;
            let kgnb = [0xA5; 32];
            let mut params = handover_request_params(
                &[5],
                Some(HandoverSecurityContext {
                    next_hop_chaining_count: 0,
                    next_hop_nh: kgnb,
                }),
            );
            params.new_security_context = true;
            params.nasc.clone_from(&nasc);
            let pdu = ho::build_handover_request(&params).unwrap();
            let request = ho::parse_handover_request(&pdu).unwrap();
            task.handle_handover_request(1, 8, request).await;

            let ack = drain_sctp(&mut sctp_rx)
                .iter()
                .find_map(|bytes| ho::decode_handover_request_acknowledge(bytes).ok())
                .expect("a Handover Request Acknowledge");
            let container =
                ho::decode_target_to_source_container(&ack.target_to_source_transparent_container)
                    .unwrap();
            let command = decode_rrc_handover_command(&container).unwrap().unwrap();
            let update = decode_handover_command(&command)
                .unwrap()
                .master_key_update
                .expect("a masterKeyUpdate");
            assert!(update.key_set_change_indicator);
            assert_eq!(update.next_hop_chaining_count, 0);
            assert_eq!(update.nas_container, nasc);

            let config = &task.task_base.config;
            let pci = phys_cell_id_from_nci(config.nci);
            let expected = derive_kgnb_star(&kgnb, pci, config.dl_arfcn);
            let armed = std::iter::from_fn(|| rrc_rx.try_recv().ok()).find_map(|m| match m {
                TaskMessage::Message(RrcMessage::ExpectHandoverArrival { security, .. }) => {
                    security
                }
                _ => None,
            });
            assert_eq!(armed.expect("the arrival has keys").kgnb, expected);
        }
    }

    /// #626, TS 38.331 §5.3.5.11 / §5.3.5.6.5: the handover command the target
    /// builds states the DRBs of every session it admitted, with their RLC
    /// bearers, as the target recorded them; and no RRCReconfiguration
    /// establishing them goes to the RRC task before the UE has arrived. Before,
    /// the command carried no `radioBearerConfig` and one such reconfiguration
    /// per session went to the RRC task, which could not deliver it.
    #[tokio::test]
    async fn the_handover_command_states_the_targets_drbs_626() {
        use nextgsim_ngap::procedures::handover::{
            decode_target_to_source_container, parse_handover_request_acknowledge,
        };
        use nextgsim_rrc::codec::decode_rrc;
        use nextgsim_rrc::codec::generated::{CellGroupConfig, RadioBearerConfig};
        use nextgsim_rrc::procedures::handover_preparation::decode_rrc_handover_command;
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            decode_handover_command, decode_rrc_reconfiguration, lcid_for_drb, read_drb_specs,
        };

        let (mut task, mut rrc_rx, _gtp_rx, mut sctp_rx) = task_with_sctp(1).await;
        let pdu = handover_request(
            &[5, 6],
            Some(HandoverSecurityContext {
                next_hop_chaining_count: 2,
                next_hop_nh: [0xA5; 32],
            }),
        );
        let ho_req = nextgsim_ngap::procedures::handover::parse_handover_request(&pdu)
            .expect("parse the request");
        task.handle_handover_request(1, 8, ho_req).await;

        let ack = drain_sctp(&mut sctp_rx)
            .iter()
            .find_map(|bytes| {
                nextgsim_ngap::codec::decode_ngap_pdu(bytes)
                    .ok()
                    .and_then(|pdu| parse_handover_request_acknowledge(&pdu).ok())
            })
            .expect("a Handover Request Acknowledge must be sent");
        let reconfiguration = decode_rrc_handover_command(
            &decode_target_to_source_container(&ack.target_to_source_transparent_container)
                .expect("container"),
        )
        .expect("an RRC HandoverCommand")
        .expect("its handoverCommandMessage");
        assert!(
            decode_handover_command(&reconfiguration).is_some(),
            "still a reconfigurationWithSync"
        );
        let data = decode_rrc_reconfiguration(&reconfiguration).expect("decode");
        let rbc: RadioBearerConfig =
            decode_rrc(&data.radio_bearer_config.expect("a radioBearerConfig")).expect("rbc");
        let cgc: CellGroupConfig =
            decode_rrc(&data.master_cell_group.expect("a masterCellGroup")).expect("cgc");

        let ue_id = task
            .ue_contexts
            .values()
            .find(|c| c.pdu_sessions.contains_key(&5))
            .map(|c| c.ue_id)
            .expect("the admitted context");
        for psi in [5u8, 6] {
            let recorded = task.ue_contexts[&ue_id].pdu_sessions[&psi]
                .drb_specs
                .clone();
            assert!(!recorded.is_empty(), "PSI {psi}'s DRBs are recorded");
            let stated = read_drb_specs(&rbc, psi);
            assert_eq!(
                stated
                    .iter()
                    .map(|s| (s.drb_id, &s.qfis))
                    .collect::<Vec<_>>(),
                recorded
                    .iter()
                    .map(|s| (s.drb_id, &s.qfis))
                    .collect::<Vec<_>>(),
                "PSI {psi}"
            );
            for spec in &recorded {
                assert_eq!(lcid_for_drb(&cgc, spec.drb_id), Some(spec.lcid));
            }
        }
        let mut armed_drbs = None;
        while let Ok(msg) = rrc_rx.try_recv() {
            assert!(
                !matches!(
                    msg,
                    TaskMessage::Message(RrcMessage::RrcReconfiguration { .. })
                ),
                "no DRB setup is sent before the UE arrives"
            );
            if let TaskMessage::Message(RrcMessage::ExpectHandoverArrival { drbs, .. }) = msg {
                armed_drbs = Some(drbs);
            }
        }
        // #671: the RRC task learns the same layout, for a later resume to restate.
        let armed_drbs = armed_drbs.expect("the arrival is armed");
        assert_eq!(
            armed_drbs
                .iter()
                .map(|s| (s.pdu_session_id, s.specs.clone()))
                .collect::<Vec<_>>(),
            [5u8, 6]
                .iter()
                .map(|psi| (
                    *psi,
                    task.ue_contexts[&ue_id].pdu_sessions[psi].drb_specs.clone()
                ))
                .collect::<Vec<_>>()
        );
    }

    /// #355 review, TS 38.413 §9.2.3.4 / §10.3.5: the Security Context IE is
    /// mandatory with criticality reject. A HANDOVER REQUEST without it is
    /// answered with HANDOVER FAILURE (abstract-syntax-error-reject) and admits
    /// nothing. It used to proceed and signal NCC 0.
    #[tokio::test]
    async fn a_handover_request_without_a_security_context_is_rejected() {
        use nextgsim_ngap::codec::generated::{UnsuccessfulOutcomeValue, NGAP_PDU};

        let (mut task, mut rrc_rx, mut gtp_rx, mut sctp_rx) = task_with_sctp(1).await;
        while gtp_rx.try_recv().is_ok() {}
        let before = task.ue_contexts.len();
        let pdu = handover_request(&[5], None);
        let ho_req = nextgsim_ngap::procedures::handover::parse_handover_request(&pdu)
            .expect("parse the request");
        task.handle_handover_request(1, 8, ho_req).await;

        let drain_sctp_kept = drain_sctp(&mut sctp_rx);
        let failure = drain_sctp_kept.iter().any(|bytes| {
            matches!(
                nextgsim_ngap::codec::decode_ngap_pdu(bytes),
                Ok(NGAP_PDU::UnsuccessfulOutcome(o))
                    if matches!(o.value, UnsuccessfulOutcomeValue::Id_HandoverResourceAllocation(_))
            )
        });
        assert!(failure, "HANDOVER FAILURE");
        // §10.3.5: the missing IE is reported in Criticality Diagnostics.
        let diagnostics = drain_sctp_kept.iter().find_map(|bytes| {
            let Ok(NGAP_PDU::UnsuccessfulOutcome(o)) = nextgsim_ngap::codec::decode_ngap_pdu(bytes)
            else {
                return None;
            };
            let UnsuccessfulOutcomeValue::Id_HandoverResourceAllocation(f) = o.value else {
                return None;
            };
            f.protocol_i_es.0.into_iter().find_map(|ie| match ie.value {
                nextgsim_ngap::codec::generated::HandoverFailureProtocolIEs_EntryValue::Id_CriticalityDiagnostics(d) => Some(d),
                _ => None,
            })
        });
        let diagnostics = diagnostics.expect("Criticality Diagnostics");
        let ie = &diagnostics
            .i_es_criticality_diagnostics
            .expect("the IEs at fault")
            .0[0];
        assert_eq!(
            ie.ie_id.0,
            nextgsim_ngap::codec::generated::ID_SECURITY_CONTEXT
        );
        assert_eq!(
            ie.type_of_error.0,
            nextgsim_ngap::codec::generated::TypeOfError::MISSING
        );
        assert_eq!(task.ue_contexts.len(), before, "no UE context admitted");
        assert!(gtp_rx.try_recv().is_err(), "no session created");
        assert!(armed_arrivals(&mut rrc_rx).is_empty(), "no arrival armed");
    }

    /// #1080, TS 33.501 §6.7.3.6: a handover-in with the null algorithms only runs with NIA0,
    /// and is refused where NIA0 is disabled. One without capabilities does not get NIA0.
    #[tokio::test]
    async fn a_handover_in_gets_nia0_only_from_null_capabilities_1080() {
        use nextgsim_ngap::procedures::handover::{
            build_handover_request, decode_handover_failure, parse_handover_request,
        };
        let not_supported = NgSetupFailureCause::RadioNetwork(as_algorithms::NOT_SUPPORTED);
        let missing = NgSetupFailureCause::Protocol(ProtocolCause::AbstractSyntaxErrorReject);
        for (capabilities, nia0_enabled, refusal) in [
            (Some(caps(0, 0)), true, None),
            (Some(caps(0, 0)), false, Some(not_supported.clone())),
            (Some(caps(0xC000, 0x0800)), true, Some(not_supported)),
            (None, true, Some(missing)),
        ] {
            let (mut task, _rrc_rx, _gtp_rx, mut sctp_rx) = task_with_sctp(1).await;
            std::sync::Arc::make_mut(&mut task.task_base.config).nia0_enabled = nia0_enabled;
            let mut params = handover_request_params(&[5], Some(test_security_context()));
            params.ue_security_capabilities = capabilities;
            let request = parse_handover_request(&build_handover_request(&params).unwrap());
            task.handle_handover_request(1, 8, request.unwrap()).await;

            let sent = drain_sctp(&mut sctp_rx);
            let failure = sent.iter().find_map(|p| decode_handover_failure(p).ok());
            assert_eq!(failure.map(|f| f.cause), refusal);
            let mut keys = task
                .ue_contexts
                .values()
                .filter_map(|c| c.as_security.as_ref());
            let algorithms = keys
                .next()
                .map(|k| (k.ciphering_alg_id, k.integrity_alg_id));
            assert_eq!(algorithms, refusal.is_none().then_some((0, 0)));
        }
    }

    /// #355 review (BLOCKER): handover-in ids are never reused while their
    /// context lives. With `ue_contexts.len() + 1000`, admitting 1000 and 1001 and
    /// releasing 1000 made the next admission 1001 again, which overwrote the live
    /// context, and its C-RNTI with it.
    #[tokio::test]
    async fn a_handover_in_id_is_not_reused_while_its_context_lives() {
        let (mut task, _rrc_rx, _gtp_rx, _sctp_rx) = task_with_sctp(1).await;
        let admit = |_: &mut NgapTask| {
            let pdu = handover_request(&[5], Some(test_security_context()));
            nextgsim_ngap::procedures::handover::parse_handover_request(&pdu).unwrap()
        };
        let before: std::collections::BTreeSet<i32> = task.ue_contexts.keys().copied().collect();
        let req = admit(&mut task);
        task.handle_handover_request(1, 8, req).await;
        let req = admit(&mut task);
        task.handle_handover_request(1, 8, req).await;
        let ids: Vec<i32> = task
            .ue_contexts
            .keys()
            .copied()
            .filter(|id| !before.contains(id))
            .collect();
        assert_eq!(ids.len(), 2, "two admissions: {ids:?}");
        let (first, second) = (
            ids.iter().min().copied().unwrap(),
            ids.iter().max().copied().unwrap(),
        );
        let second_ran = task.ue_contexts[&second].ran_ue_ngap_id;
        task.local_release_ue(first).await;
        let req = admit(&mut task);
        task.handle_handover_request(1, 8, req).await;
        assert_eq!(
            task.ue_contexts[&second].ran_ue_ngap_id, second_ran,
            "the live context is untouched"
        );
        let third: Vec<i32> = task
            .ue_contexts
            .keys()
            .copied()
            .filter(|id| !before.contains(id) && *id != second)
            .collect();
        assert_eq!(third.len(), 1);
        assert_ne!(third[0], second);
        assert_ne!(
            handover_c_rnti(third[0]),
            handover_c_rnti(second),
            "C-RNTIs differ"
        );
    }

    /// A UE context is never overwritten (#355 review).
    #[tokio::test]
    async fn an_existing_ue_context_is_not_overwritten() {
        let (mut task, _rrc_rx, _gtp_rx, _sctp_rx) = task_with_sctp(1).await;
        let ran = task.ue_contexts[&1].ran_ue_ngap_id;
        assert!(task.create_ue_context(1, 1).await.is_none());
        assert_eq!(task.ue_contexts[&1].ran_ue_ngap_id, ran);
    }

    /// TS 38.321 §7.1 Table 7.1-1: a C-RNTI is 0x0001-0xFFEF. 0x0000 and
    /// 0xFFF0-0xFFFF (reserved, P-RNTI, SI-RNTI) are never allocated (#355 review).
    #[test]
    fn handover_c_rntis_stay_in_the_c_rnti_range() {
        assert_eq!(handover_c_rnti(FIRST_HANDOVER_UE_ID), 0x0001);
        assert_eq!(handover_c_rnti(FIRST_HANDOVER_UE_ID + 0xFFEE), 0xFFEF);
        assert_eq!(
            handover_c_rnti(FIRST_HANDOVER_UE_ID + 0xFFEF),
            0x0001,
            "wraps"
        );
        for id in FIRST_HANDOVER_UE_ID..FIRST_HANDOVER_UE_ID + 0x2_0000 {
            let c = handover_c_rnti(id);
            assert!((0x0001..=0xFFEF).contains(&c), "{id} -> {c:#06x}");
        }
    }

    /// #355 review, round 3: handover-in ids and the RLS's detected-UE ids are
    /// disjoint. Before, admissions started at 1000 and a long-running cell's
    /// 1000th detected UE was refused a context while that admission lived.
    #[tokio::test]
    async fn a_detected_ue_never_shares_an_id_with_a_handover_admission() {
        let (mut task, _rrc_rx, _gtp_rx, _sctp_rx) = task_with_sctp(1).await;
        let pdu = handover_request(&[5], Some(test_security_context()));
        let req = nextgsim_ngap::procedures::handover::parse_handover_request(&pdu).unwrap();
        task.handle_handover_request(1, 8, req).await;
        let admitted: Vec<i32> = task
            .ue_contexts
            .keys()
            .copied()
            .filter(|id| *id != 1)
            .collect();
        assert_eq!(admitted.len(), 1);
        assert!(admitted[0] >= nextgsim_rls::DETECTED_UE_ID_LIMIT as i32);
        // Every id the RLS can hand a detected UE still gets its own context.
        for id in [2, 1000, nextgsim_rls::DETECTED_UE_ID_LIMIT as i32 - 1] {
            assert!(task.create_ue_context(id, 1).await.is_some(), "{id}");
        }
    }

    /// #355 review, round 3: an admission's C-RNTI is unique among the live
    /// handover-in contexts, even after the id counter has gone 0xFFEF past it.
    #[tokio::test]
    async fn a_handover_in_c_rnti_is_not_shared_with_a_live_admission() {
        let (mut task, _rrc_rx, _gtp_rx, _sctp_rx) = task_with_sctp(1).await;
        let first = task.allocate_handover_ue_id();
        assert!(task.create_ue_context(first, 1).await.is_some());
        task.next_handover_ue_id = first + 0xFFEF;
        assert_eq!(handover_c_rnti(first + 0xFFEF), handover_c_rnti(first));
        let next = task.allocate_handover_ue_id();
        assert_eq!(
            next,
            first + 0xFFF0,
            "the id sharing a live C-RNTI is skipped"
        );
        assert_ne!(handover_c_rnti(next), handover_c_rnti(first));
    }

    /// #324 (nextgcore #978 run): the GTP task learns of a handover-in UE BEFORE
    /// its sessions are created, as on the Initial UE Message path. Before, the
    /// target's GTP task had no UE context, every `SessionCreate` failed, and all
    /// user-plane traffic after the handover was dropped.
    #[tokio::test]
    async fn a_handover_in_creates_the_gtp_ue_context_before_its_sessions() {
        let (mut task, _rrc_rx, mut gtp_rx, _sctp_rx) = task_with_sctp(1).await;
        while gtp_rx.try_recv().is_ok() {}
        let pdu = handover_request(
            &[5],
            Some(HandoverSecurityContext {
                next_hop_chaining_count: 1,
                next_hop_nh: [0xA5; 32],
            }),
        );
        let ho_req = nextgsim_ngap::procedures::handover::parse_handover_request(&pdu)
            .expect("parse the request");
        task.handle_handover_request(1, 8, ho_req).await;

        let ue_id = handover_ue_id(&task);
        let mut order = Vec::new();
        while let Ok(msg) = gtp_rx.try_recv() {
            match msg {
                TaskMessage::Message(GtpMessage::UeContextUpdate { ue_id: u, update }) => {
                    assert_eq!(update.amf_ue_ngap_id, Some(7777));
                    order.push(("context", u));
                }
                TaskMessage::Message(GtpMessage::SessionCreate { ue_id: u, .. }) => {
                    order.push(("session", u));
                }
                _ => {}
            }
        }
        assert_eq!(order, vec![("context", ue_id), ("session", ue_id)]);
    }

    /// Demo D442S (nextgsim#451): UE `ue_id` with a PDU session (a HANDOVER
    /// REQUIRED needs one), and RRC's side of a HINT for object `obj`: the
    /// ledger entry and the hold-off.
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    async fn d442s_task(
        ue_id: i32,
        obj: &str,
    ) -> (
        NgapTask,
        tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::SctpMessage>>,
        crate::sensing_hints::SensingHints,
    ) {
        let (mut task, rrc_rx, _gtp_rx, sctp_rx) = task_with_sctp(ue_id).await;
        std::mem::forget(rrc_rx);
        if let Some(ctx) = task.find_ue_context_mut(ue_id) {
            ctx.add_pdu_session(NgapPduSession {
                qos_flows: Vec::new(),
                psi: 5,
                qfi: Some(9),
                uplink_teid: 1,
                downlink_teid: 2,
                upf_address: "10.45.0.1".parse().unwrap(),
                up_security_policy: UpSecurityPolicy::locally_configured_default(),
                up_security: DrbSecurityDecision::default(),
                drbs: Vec::new(),
                drb_specs: Vec::new(),
            });
        }
        let hints = task.task_base.sensing_hints.clone();
        hints.note(
            obj,
            Some(ue_id),
            Some(0x20),
            Some(850),
            crate::sensing_hints::Decision::Sent,
        );
        hints.start_holdoff(ue_id, obj, tokio::time::Instant::now());
        (task, sctp_rx, hints)
    }

    /// Demo D442S: the `InitiateHandover` RRC sends for UE `ue_id` (a HINT's
    /// for object `obj`, or an A3's).
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    fn d442s_initiation(ue_id: i32, obj: Option<&str>) -> HandoverInitiation {
        HandoverInitiation {
            ue_id,
            target_gnb_id: 0x2,
            target_tac: 1,
            target_plmn: None,
            target_cell_identity: 0x20,
            ue_nr_capability: None,
            time_in_source_cell_s: 1,
            trigger: crate::tasks::HandoverTrigger {
                sensing_object_id: obj.map(str::to_string),
                ..Default::default()
            },
        }
    }

    /// How many HANDOVER REQUIRED went to the SCTP task since the last drain.
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    fn handovers_required(
        sctp_rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::SctpMessage>>,
    ) -> usize {
        drain_sctp(sctp_rx)
            .iter()
            .filter(|bytes| {
                nextgsim_ngap::codec::decode_ngap_pdu(bytes)
                    .ok()
                    .is_some_and(|pdu| {
                        nextgsim_ngap::procedures::handover::parse_handover_required(&pdu).is_ok()
                    })
            })
            .count()
    }

    /// Demo D442S: a hinted preparation answered with an executable HANDOVER
    /// COMMAND is `acted`, and the UE's hold-off stands.
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    #[tokio::test]
    async fn a_hinted_handover_command_is_acted() {
        use crate::sensing_hints::Outcome;
        let (mut task, mut sctp_rx, hints) = d442s_task(3, "42").await;
        task.handle_initiate_handover(d442s_initiation(3, Some("42")))
            .await;
        assert_eq!(handovers_required(&mut sctp_rx), 1);
        let ran_ue_ngap_id = task.find_ue_context(3).unwrap().ran_ue_ngap_id as u32;
        task.handle_handover_command(
            1,
            0,
            HandoverCommandData {
                amf_ue_ngap_id: 7777,
                ran_ue_ngap_id,
                handover_type: HandoverTypeValue::Intra5gs,
                target_to_source_transparent_container: executable_container(),
                pdu_session_resource_handover_list: None,
                pdu_session_resource_to_release_list: None,
            },
        )
        .await;
        assert_eq!(hints.record("42").unwrap().outcome, Some(Outcome::Acted));
        assert_eq!(hints.counters().acted, 1);
        assert!(hints.holdoff(3, tokio::time::Instant::now()).is_some());
        assert!(task.sensing_hint_handovers.is_empty());
    }

    /// Demo D442S: a HANDOVER PREPARATION FAILURE fails the hinted handover
    /// with the AMF's cause and ends the hold-off; the UE's next A3 starts a
    /// new preparation, which is no hint's.
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    #[tokio::test]
    async fn a_failed_hinted_preparation_clears_the_hold_off() {
        use crate::sensing_hints::Outcome;
        use nextgsim_ngap::procedures::handover::HandoverCause;
        use nextgsim_ngap::procedures::ng_setup::RadioNetworkCause;
        let (mut task, mut sctp_rx, hints) = d442s_task(3, "42").await;
        task.handle_initiate_handover(d442s_initiation(3, Some("42")))
            .await;
        assert_eq!(handovers_required(&mut sctp_rx), 1);
        let ran_ue_ngap_id = task.find_ue_context(3).unwrap().ran_ue_ngap_id as u32;
        task.handle_handover_preparation_failure(
            1,
            0,
            HandoverPreparationFailureData {
                amf_ue_ngap_id: 7777,
                ran_ue_ngap_id,
                cause: HandoverCause::RadioNetwork(RadioNetworkCause::UnknownTargetId),
            },
        )
        .await;
        assert_eq!(
            hints.record("42").unwrap().outcome,
            Some(Outcome::Failed("unknown-targetID".into()))
        );
        assert_eq!(hints.holdoff(3, tokio::time::Instant::now()), None);

        task.handle_initiate_handover(d442s_initiation(3, None))
            .await;
        assert_eq!(handovers_required(&mut sctp_rx), 1, "the A3 prepares again");
        assert!(task.sensing_hint_handovers.is_empty());
        assert_eq!(hints.counters().failed, 1);
    }

    /// Demo D442S: an unanswered hinted preparation (TNGRELOCprep expiry) fails
    /// with that cause and ends the hold-off.
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    #[tokio::test]
    async fn an_unanswered_hinted_preparation_fails_at_tngreloc_prep() {
        use crate::sensing_hints::Outcome;
        let (mut task, mut sctp_rx, hints) = d442s_task(3, "42").await;
        task.handle_initiate_handover(d442s_initiation(3, Some("42")))
            .await;
        assert_eq!(handovers_required(&mut sctp_rx), 1);
        let deadline = task
            .guard_timers
            .deadline(GuardTimer::HandoverPreparation { ue_id: 3 })
            .expect("TNGRELOCprep is armed");
        task.process_expired_guard_timers(deadline).await;
        assert_eq!(
            hints.record("42").unwrap().outcome,
            Some(Outcome::Failed("tngrelocprep-expiry".into()))
        );
        assert_eq!(hints.holdoff(3, tokio::time::Instant::now()), None);
    }

    /// Demo D442S: a HINT for a UE whose A3 preparation is already running
    /// starts none: it is `superseded`, and its hold-off ends so a later HINT
    /// or A3 is not blocked by a handover that never started. The running
    /// preparation's answer is no hint's.
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    #[tokio::test]
    async fn a_hint_during_a_running_preparation_is_superseded() {
        use crate::sensing_hints::Outcome;
        let (mut task, mut sctp_rx, hints) = d442s_task(3, "42").await;
        task.handle_initiate_handover(d442s_initiation(3, None))
            .await;
        task.handle_initiate_handover(d442s_initiation(3, Some("42")))
            .await;
        assert_eq!(handovers_required(&mut sctp_rx), 1);
        assert_eq!(
            hints.record("42").unwrap().outcome,
            Some(Outcome::Superseded)
        );
        assert_eq!(hints.holdoff(3, tokio::time::Instant::now()), None);
        assert!(task.sensing_hint_handovers.is_empty());
        assert_eq!(hints.counters().superseded, 1);
    }

    /// Demo D442S: a UE released mid-preparation takes its pending hint, its
    /// hold-off and its consent override with it, so a reused id inherits
    /// none of them, and a late answer for the old preparation records no
    /// outcome.
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    #[tokio::test]
    async fn a_release_mid_preparation_forgets_the_hint() {
        let (mut task, mut sctp_rx, hints) = d442s_task(3, "42").await;
        hints.set_consent(3, true);
        task.handle_initiate_handover(d442s_initiation(3, Some("42")))
            .await;
        assert_eq!(handovers_required(&mut sctp_rx), 1);
        assert_eq!(
            task.sensing_hint_handovers.get(&3).map(String::as_str),
            Some("42")
        );
        task.delete_ue_context(3).await;
        assert!(task.sensing_hint_handovers.is_empty());
        assert!(!hints.holds_anything_for(3));
        assert_eq!(hints.record("42").unwrap().ue_id, None);

        task.create_ue_context(3, 1).await.expect("the id reused");
        task.d442s_outcome(3, crate::sensing_hints::Outcome::Acted);
        assert_eq!(hints.record("42").unwrap().outcome, None);
        assert_eq!(hints.counters().acted, 0);
    }

    /// #324, TS 38.413 §8.4.1.2: one HANDOVER REQUIRED per UE while TNGRELOCprep
    /// runs. The UE reports the better neighbour every interval until it moves, and
    /// each report used to start another preparation.
    #[tokio::test]
    async fn a_second_handover_trigger_during_preparation_sends_nothing() {
        use nextgsim_ngap::procedures::handover::parse_handover_required;

        let (mut task, _rrc_rx, _gtp_rx, mut sctp_rx) = task_with_sctp(3).await;
        if let Some(ctx) = task.find_ue_context_mut(3) {
            ctx.add_pdu_session(NgapPduSession {
                qos_flows: Vec::new(),
                psi: 5,
                qfi: Some(9),
                uplink_teid: 1,
                downlink_teid: 2,
                upf_address: "10.45.0.1".parse().unwrap(),
                up_security_policy: UpSecurityPolicy::locally_configured_default(),
                up_security: DrbSecurityDecision::default(),
                drbs: Vec::new(),
                drb_specs: Vec::new(),
            });
        }
        let trigger = || HandoverInitiation {
            ue_id: 3,
            target_gnb_id: 0x2,
            target_tac: 1,
            target_plmn: None,
            target_cell_identity: 0x20,
            ue_nr_capability: None,
            time_in_source_cell_s: 1,
            trigger: Default::default(),
        };
        task.handle_initiate_handover(trigger()).await;
        task.handle_initiate_handover(trigger()).await;
        let required = drain_sctp(&mut sctp_rx)
            .iter()
            .filter(|bytes| {
                nextgsim_ngap::codec::decode_ngap_pdu(bytes)
                    .ok()
                    .is_some_and(|pdu| parse_handover_required(&pdu).is_ok())
            })
            .count();
        assert_eq!(required, 1, "one preparation at a time");
    }

    /// #324, TS 38.300 §9.2.3.2.1 step 8: the source unwraps the HANDOVER COMMAND's
    /// container and sends the RRCReconfiguration inside it to the UE. It used to
    /// forward the whole container as a NAS PDU. A container with no RRC
    /// HandoverCommand in it sends the UE nothing.
    #[tokio::test]
    async fn the_source_sends_the_ue_the_reconfiguration_inside_the_handover_command() {
        use nextgsim_ngap::procedures::handover::encode_target_to_source_container;
        use nextgsim_rrc::procedures::handover_preparation::encode_rrc_handover_command;

        let reconfiguration = vec![0x08, 0x10, 0x20, 0x30];
        let container = encode_target_to_source_container(
            &encode_rrc_handover_command(&reconfiguration).expect("encode the command"),
        )
        .expect("encode the container");
        for (container, expected) in [
            (container, Some(reconfiguration.clone())),
            (vec![0x01, 0x02], None),
        ] {
            let (mut task, mut rrc_rx, _gtp_rx, _sctp_rx) = task_with_sctp(14).await;
            let ran_ue_ngap_id = task
                .find_ue_context(14)
                .map(|c| c.ran_ue_ngap_id)
                .expect("ue context") as u32;
            task.guard_timers.start(
                Instant::now(),
                Duration::from_secs(10),
                GuardTimer::HandoverPreparation { ue_id: 14 },
            );
            task.handle_handover_command(
                1,
                0,
                HandoverCommandData {
                    amf_ue_ngap_id: 7777,
                    ran_ue_ngap_id,
                    handover_type: HandoverTypeValue::Intra5gs,
                    target_to_source_transparent_container: container,
                    pdu_session_resource_handover_list: None,
                    pdu_session_resource_to_release_list: None,
                },
            )
            .await;
            let mut sent = None;
            while let Ok(msg) = rrc_rx.try_recv() {
                match msg {
                    TaskMessage::Message(RrcMessage::SendHandoverCommand { ue_id, pdu }) => {
                        assert_eq!(ue_id, 14);
                        sent = Some(pdu.data().to_vec());
                    }
                    TaskMessage::Message(RrcMessage::NasDelivery { .. }) => {
                        panic!("the container must not reach the UE as a NAS PDU")
                    }
                    _ => {}
                }
            }
            assert_eq!(sent, expected);
        }
    }

    // ------------------------------------------------------------------
    // #169: the handover-arrival arming, over the channel
    // ------------------------------------------------------------------

    /// The `ue_id` of the UE a handover-in created, found by the AMF id the request carried.
    ///
    /// Not the pre-existing fixture UE: `handle_handover_request` allocates ids from
    /// `FIRST_HANDOVER_UE_ID` up.
    fn handover_ue_id(task: &NgapTask) -> i32 {
        task.ue_contexts
            .values()
            .find(|ctx| ctx.amf_ue_ngap_id == Some(7777) && ctx.ue_id >= FIRST_HANDOVER_UE_ID)
            .map(|ctx| ctx.ue_id)
            .expect("the handover-in must have created a UE context")
    }

    /// Every `ExpectHandoverArrival` on the RRC channel.
    fn armed_arrivals(
        rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::RrcMessage>>,
    ) -> Vec<i32> {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            if let TaskMessage::Message(RrcMessage::ExpectHandoverArrival { ue_id, .. }) = msg {
                out.push(ue_id);
            }
        }
        out
    }

    /// #169: the arming reaches the RRC task **over the channel**, for the right UE.
    ///
    /// #156 gave the target an arrival report and every test of it drove the RRC half by
    /// calling the handler. Nothing asserted the NGAP task sends anything at all, so
    /// deleting the send left the suite green — the same class as #151's R12/R13 and #158's
    /// R4, both recorded in LEARNINGS: the helper is tested and the wiring is not.
    #[tokio::test]
    async fn the_target_arms_arrival_detection_over_the_channel() {
        use nextgsim_ngap::procedures::handover::parse_handover_request_acknowledge;

        let (mut task, mut rrc_rx, _gtp_rx, mut sctp_rx) = task_with_sctp(1).await;
        let pdu = handover_request(&[5], Some(test_security_context()));
        let ho_req =
            nextgsim_ngap::procedures::handover::parse_handover_request(&pdu).expect("parse");

        task.handle_handover_request(1, 8, ho_req).await;

        // POSITIVE CONTROL: the acknowledge really went out. Without it, "arrival was
        // armed" says nothing about the order it was armed in.
        let sent = drain_sctp(&mut sctp_rx);
        assert!(
            sent.iter()
                .any(|bytes| nextgsim_ngap::codec::decode_ngap_pdu(bytes)
                    .ok()
                    .and_then(|pdu| parse_handover_request_acknowledge(&pdu).ok())
                    .is_some()),
            "precondition: the Handover Request Acknowledge must have been sent"
        );

        assert_eq!(
            armed_arrivals(&mut rrc_rx),
            vec![handover_ue_id(&task)],
            "the NGAP task must arm arrival detection for the handover UE on the RRC \
             channel; nothing asserted this send existed before #169"
        );
    }

    /// #325, TS 33.501 §6.9.2.3.3 / §6.7.3.1: a handover-in selects its AS
    /// algorithms from the Handover Request's UE Security Capabilities (NEA2/NIA2
    /// here), keys from KgNB* = KDF(NH, PCI, ARFCN-DL) (vertical, from the AMF's
    /// {NH, NCC}), and hands the RRC task those SRB keys with the arrival arming.
    /// Before, a fresh handover-in ran NEA0/NIA0 and the RRC task got no keys.
    #[tokio::test]
    async fn the_arrival_arming_carries_the_kgnb_star_keys_and_selected_algorithms() {
        use nextgsim_crypto::kdf::{
            derive_kgnb_star, derive_rrc_up_key, AlgorithmTypeDistinguisher,
        };

        let (mut task, mut rrc_rx, _gtp_rx, _sctp_rx) = task_with_sctp(1).await;
        let pdu = handover_request(&[5], Some(test_security_context()));
        let ho_req =
            nextgsim_ngap::procedures::handover::parse_handover_request(&pdu).expect("parse");
        task.handle_handover_request(1, 8, ho_req).await;

        let mut armed = None;
        while let Ok(msg) = rrc_rx.try_recv() {
            if let TaskMessage::Message(RrcMessage::ExpectHandoverArrival {
                ue_id,
                c_rnti,
                security,
                ..
            }) = msg
            {
                armed = Some((ue_id, c_rnti, security));
            }
        }
        let (ue_id, c_rnti, security) = armed.expect("the arrival is armed");
        let sec = security.expect("with the SRB keys");
        let kgnb_star = derive_kgnb_star(
            &test_security_context().next_hop_nh,
            phys_cell_id_from_nci(task.task_base.config.nci),
            task.task_base.config.dl_arfcn,
        );
        assert_eq!(
            (sec.ciphering_alg_id, sec.integrity_alg_id),
            (2, 2),
            "NEA2/NIA2"
        );
        assert_eq!(sec.kgnb, kgnb_star, "KgNB* vertical from the AMF's NH");
        assert_eq!(
            sec.k_rrc_int,
            derive_rrc_up_key(&kgnb_star, AlgorithmTypeDistinguisher::RrcInt, 2)
        );
        assert_eq!(
            sec.k_rrc_enc,
            derive_rrc_up_key(&kgnb_star, AlgorithmTypeDistinguisher::RrcEnc, 2)
        );
        assert_eq!(sec.next_hop_chaining_count, 1, "the AMF's NCC");
        assert_eq!(sec.c_rnti, c_rnti);
        assert_eq!(c_rnti, handover_c_rnti(ue_id));
    }

    /// #169: an acknowledge that could not be DELIVERED arms nothing.
    ///
    /// This is the half that was broken rather than merely untested. The comment at the
    /// arming site says "an admission the AMF was never told about must not have the target
    /// report an arrival for it", but the guard covered only the ENCODE, and
    /// `send_ngap_ue_associated` swallowed its own send error — so a target whose
    /// acknowledge never left still armed, and would later report a HANDOVER NOTIFY for a
    /// handover the AMF has no record of.
    ///
    /// The SCTP receiver is dropped to make the send fail, which is the only way this
    /// branch is reachable from outside: `build_handover_request_acknowledge` cannot fail
    /// (it returns `Ok` unconditionally) and both transparent containers are unconstrained
    /// OCTET STRINGs, so the `Err(e)` encode arm cannot be provoked through the handler.
    /// That is stated here rather than asserted around, because a test that claimed to
    /// cover the encode arm would be claiming something untrue.
    #[tokio::test]
    async fn an_acknowledge_that_could_not_be_delivered_arms_nothing() {
        let (mut task, mut rrc_rx, _gtp_rx, sctp_rx) = task_with_sctp(1).await;
        // The SCTP task is gone: `sctp_tx.send` now fails, so the AMF is never told.
        drop(sctp_rx);

        let pdu = handover_request(&[5], Some(test_security_context()));
        let ho_req =
            nextgsim_ngap::procedures::handover::parse_handover_request(&pdu).expect("parse");

        task.handle_handover_request(1, 8, ho_req).await;

        // POSITIVE CONTROL first: the handler really ran the admission, so an empty RRC
        // channel means "deliberately not armed" and not "never got there". LEARNINGS: a
        // negative assertion is satisfied by every path that never arrives.
        let ue_id = handover_ue_id(&task);
        assert!(
            task.ue_contexts
                .get(&ue_id)
                .is_some_and(|ctx| ctx.amf_ue_ngap_id == Some(7777)),
            "precondition: the handover-in must have been processed as far as the acknowledge"
        );

        assert!(
            armed_arrivals(&mut rrc_rx).is_empty(),
            "an acknowledge the AMF never received must not arm arrival detection: the \
             target would report a HANDOVER NOTIFY for a handover nobody asked it to admit"
        );
    }

    /// #324, TS 38.413 §8.4.2.3: a target that admits none of the requested
    /// sessions answers HANDOVER FAILURE and drops the UE context it created.
    /// Here the only session's transfer is undecodable -- what amfd sent in the
    /// two-gNB run, the source's Handover Required Transfer passed through. Before,
    /// the target tried an acknowledge with an empty admitted list, which cannot
    /// be encoded, so the AMF heard nothing until TNGRELOCprep ran out.
    #[tokio::test]
    async fn a_target_that_admits_no_session_answers_handover_failure() {
        use nextgsim_ngap::codec::generated::{UnsuccessfulOutcomeValue, NGAP_PDU};

        let (mut task, _rrc_rx, _gtp_rx, mut sctp_rx) = task_with_sctp(1).await;
        let before = task.ue_contexts.len();
        let pdu = handover_request(&[5], Some(test_security_context()));
        let mut ho_req = nextgsim_ngap::procedures::handover::parse_handover_request(&pdu)
            .expect("parse the request");
        ho_req.pdu_sessions[0].transfer = vec![0x00];

        task.handle_handover_request(1, 8, ho_req).await;

        let failure = drain_sctp(&mut sctp_rx).iter().any(|bytes| {
            matches!(
                nextgsim_ngap::codec::decode_ngap_pdu(bytes),
                Ok(NGAP_PDU::UnsuccessfulOutcome(o))
                    if matches!(o.value, UnsuccessfulOutcomeValue::Id_HandoverResourceAllocation(_))
            )
        });
        assert!(failure, "a HANDOVER FAILURE must reach the AMF");
        assert_eq!(
            task.ue_contexts.len(),
            before,
            "the handover-in UE context is released again"
        );
    }

    /// #39: the target derives its `KgNB*` from the AMF's `{NH, NCC}` — vertically — and
    /// the resulting AS keys differ from the source's.
    #[tokio::test]
    async fn the_target_re_keys_vertically_from_the_amfs_next_hop() {
        use nextgsim_crypto::kdf::derive_kgnb_star;

        let (mut task, _rrc_rx, _gtp_rx, _sctp_rx) = task_with_sctp(1).await;
        let nh = [0xA5u8; 32];
        let pdu = handover_request(
            &[5],
            Some(HandoverSecurityContext {
                next_hop_chaining_count: 3,
                next_hop_nh: nh,
            }),
        );
        let ho_req = nextgsim_ngap::procedures::handover::parse_handover_request(&pdu).unwrap();
        task.handle_handover_request(1, 8, ho_req).await;

        // The handover UE is the one with the AMF id from the request.
        // The handover UE, not the pre-existing one: `handle_handover_request` allocates
        // ids from 1000 up.
        let ctx = task
            .ue_contexts
            .values()
            .find(|c| c.ue_id >= FIRST_HANDOVER_UE_ID)
            .expect("the handover UE context must exist");
        let sec = ctx
            .as_security
            .as_ref()
            .expect("the target must hold an AS security context after re-keying");

        let expected_kgnb = derive_kgnb_star(
            &nh,
            phys_cell_id_from_nci(test_config().nci),
            test_config().dl_arfcn,
        );
        assert_eq!(
            sec.kgnb, expected_kgnb,
            "KgNB* must be derived from the AMF's NH, bound to this cell's PCI and \
             ARFCN-DL (TS 33.501 Annex A.11)"
        );
        assert_ne!(
            sec.kgnb, nh,
            "and it must not be the NH used unchanged: that is not a derivation"
        );
        // The four AS keys hang off it, which is what makes the adoption real.
        assert_eq!(
            sec.k_rrc_int,
            AsSecurityContext::from_kgnb(expected_kgnb, sec.ciphering_alg_id, sec.integrity_alg_id)
                .k_rrc_int
        );
    }

    /// #39, criterion 3: `NgapMessage::InitiateHandover` drives a HANDOVER REQUIRED whose
    /// source-to-target container is a real one, carrying the UE's capabilities and the
    /// target cell — not `vec![0x00]`.
    #[tokio::test]
    async fn initiate_handover_sends_a_handover_required_with_a_real_container() {
        use nextgsim_ngap::procedures::handover::{
            decode_source_to_target_container, parse_handover_required,
        };
        use nextgsim_rrc::procedures::handover_preparation::decode_handover_preparation_information;

        let (mut task, _rrc_rx, _gtp_rx, mut sctp_rx) = task_with_sctp(3).await;
        // A PDU session, because `PDUSessionResourceListHORqd` is `SIZE(1..)` and a UE
        // with none has no user plane to move.
        if let Some(ctx) = task.find_ue_context_mut(3) {
            ctx.add_pdu_session(NgapPduSession {
                qos_flows: Vec::new(),
                psi: 5,
                qfi: Some(9),
                uplink_teid: 1,
                downlink_teid: 2,
                upf_address: "10.45.0.1".parse().unwrap(),
                up_security_policy: UpSecurityPolicy::locally_configured_default(),
                up_security: DrbSecurityDecision::default(),
                drbs: Vec::new(),
                drb_specs: Vec::new(),
            });
        }
        let capability = vec![0xCA, 0xFE, 0xBA, 0xBE];
        assert!(
            task.initiate_handover(HandoverInitiation {
                ue_id: 3,
                target_gnb_id: 0x99,
                target_tac: 7,
                target_plmn: None,
                target_cell_identity: 0x0001_2345_6789,
                ue_nr_capability: Some(capability.clone()),
                time_in_source_cell_s: 42,
                trigger: Default::default(),
            })
            .await,
            "a connected UE with an AMF id must produce a HANDOVER REQUIRED"
        );

        let sent = drain_sctp(&mut sctp_rx);
        let required = sent
            .iter()
            .find_map(|bytes| {
                nextgsim_ngap::codec::decode_ngap_pdu(bytes)
                    .ok()
                    .and_then(|pdu| parse_handover_required(&pdu).ok())
            })
            .expect("a HANDOVER REQUIRED must be sent");

        let container =
            decode_source_to_target_container(&required.source_to_target_transparent_container)
                .expect("the container must be a real one, not vec![0x00]");
        assert_eq!(
            container.target_cell.nr_cell_identity, 0x0001_2345_6789,
            "the target must be told which cell the source meant"
        );
        assert_eq!(
            container.visited_cells.first().map(|c| c.nr_cell_identity),
            Some(test_config().nci & 0xF_FFFF_FFFF),
            "and where the UE has been"
        );
        assert_eq!(
            decode_handover_preparation_information(&container.rrc_container)
                .expect("the RRCContainer must be a real HandoverPreparationInformation")
                .nr_capability,
            Some(capability),
            "the target needs the UE's capabilities before it can configure anything"
        );
        // #483 baseline: a measurement-driven handover still says "desirable for
        // radio reasons".
        assert_eq!(
            required.cause,
            HandoverCause::RadioNetwork(
                nextgsim_ngap::procedures::ng_setup::RadioNetworkCause::HandoverDesirableForRadioReason
            )
        );

        // #483: an agent's load-balancing trigger carries its own cause.
        assert!(
            task.initiate_handover(HandoverInitiation {
                ue_id: 3,
                target_gnb_id: 0x99,
                target_tac: 7,
                target_plmn: None,
                target_cell_identity: 0x0001_2345_6789,
                ue_nr_capability: None,
                time_in_source_cell_s: 0,
                trigger: crate::tasks::HandoverTrigger {
                    cause: HandoverCause::RadioNetwork(
                        nextgsim_ngap::procedures::ng_setup::RadioNetworkCause::ReduceLoadInServingCell,
                    ),
                    agent_intent_id: Some("i-1".into()),
                    sensing_object_id: None,
                },
            })
            .await
        );
        let again = drain_sctp(&mut sctp_rx)
            .iter()
            .find_map(|bytes| {
                nextgsim_ngap::codec::decode_ngap_pdu(bytes)
                    .ok()
                    .and_then(|pdu| parse_handover_required(&pdu).ok())
            })
            .expect("a second HANDOVER REQUIRED");
        assert_eq!(
            again.cause,
            HandoverCause::RadioNetwork(
                nextgsim_ngap::procedures::ng_setup::RadioNetworkCause::ReduceLoadInServingCell
            ),
            "the trigger's cause, not the hard-coded radio reason"
        );
    }

    /// A UE with **no PDU session** is refused, because
    /// `PDUSessionResourceListHORqd` is `SIZE(1..maxnoofPDUSessions)` and an empty list is
    /// not encodable.
    ///
    /// Found by a test failing for the wrong reason: the encoder failed silently and
    /// `initiate_handover` reported success anyway — the no-op-that-logs-success this
    /// issue is about. The old code went further and invented a "default entry" for
    /// session 1.
    #[tokio::test]
    async fn initiate_handover_refuses_a_ue_with_no_pdu_session() {
        let (mut task, _rrc_rx, _gtp_rx, mut sctp_rx) = task_with_sctp(4).await;
        assert!(
            task.find_ue_context(4)
                .is_some_and(|c| c.pdu_session_count() == 0),
            "precondition: the UE has no PDU session"
        );
        assert!(
            !task
                .initiate_handover(HandoverInitiation {
                    ue_id: 4,
                    target_gnb_id: 1,
                    target_tac: 1,
                    target_plmn: None,
                    target_cell_identity: 1,
                    ue_nr_capability: None,
                    time_in_source_cell_s: 0,
                    trigger: Default::default(),
                })
                .await,
            "a UE with no session has nothing to hand over"
        );
        assert!(
            drain_sctp(&mut sctp_rx).is_empty(),
            "and nothing must go on the wire, least of all an unencodable message"
        );
    }

    /// #897, TS 33.501 §6.9.2.3.2: the pair of the Path Switch Request Acknowledge goes
    /// to RRC as the unused one, and the keys that the UE has stay. With the New Security
    /// Context Indicator it is a new K_gNB, which RRC gives to the UE.
    #[tokio::test]
    async fn a_path_switch_acknowledge_keeps_the_key_in_use_897() {
        for new_security_context in [false, true] {
            let (mut task, mut rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(25).await;
            task.activate_as_security(25, [0x11; 32], &caps(0xC000, 0xC000))
                .await;
            while rrc_rx.try_recv().is_ok() {}
            let ran_ue_ngap_id = task.find_ue_context(25).unwrap().ran_ue_ngap_id as u32;
            let nh = [0x77; 32];
            let ncc = if new_security_context { 0 } else { 4 };
            let ack = PathSwitchRequestAcknowledgeData {
                amf_ue_ngap_id: 4242,
                ran_ue_ngap_id,
                next_hop_chaining_count: ncc,
                next_hop_nh: nh,
                new_security_context,
                switched_sessions: Vec::new(),
                ue_radio_capability_id: None,
            };
            assert!(task.task_base.config.as_security_enabled);
            task.handle_path_switch_request_acknowledge(1, 8, ack).await;

            let ctx = task.find_ue_context(25).unwrap();
            assert_eq!(ctx.as_security.as_ref().unwrap().kgnb, [0x11; 32]);
            let mut told = Vec::new();
            while let Ok(TaskMessage::Message(msg)) = rrc_rx.try_recv() {
                match msg {
                    RrcMessage::StoreNextHop {
                        ue_id: 25,
                        next_hop,
                    } => told.push((Some(next_hop.ncc), next_hop.nh)),
                    RrcMessage::ChangeKgnb {
                        ue_id: 25, kgnb, ..
                    } => told.push((None, kgnb)),
                    other => panic!("not expected: {other:?}"),
                }
            }
            let expected = (!new_security_context).then_some(ncc);
            assert_eq!(told, [(expected, nh)]);
        }
    }

    /// A UE with no AMF UE NGAP ID cannot be handed over, and that is reported rather
    /// than logged as a handover that started.
    #[tokio::test]
    async fn initiate_handover_reports_a_ue_it_cannot_hand_over() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);
        task.create_ue_context(5, 1).await.expect("ue context");
        // No `amf_ue_ngap_id`.
        assert!(
            !task
                .initiate_handover(HandoverInitiation {
                    ue_id: 5,
                    target_gnb_id: 1,
                    target_tac: 1,
                    target_plmn: None,
                    target_cell_identity: 1,
                    ue_nr_capability: None,
                    time_in_source_cell_s: 0,
                    trigger: Default::default(),
                })
                .await,
            "a UE the AMF does not know cannot be handed over"
        );
        assert!(
            !task
                .initiate_handover(HandoverInitiation {
                    ue_id: 999,
                    target_gnb_id: 1,
                    target_tac: 1,
                    target_plmn: None,
                    target_cell_identity: 1,
                    ue_nr_capability: None,
                    time_in_source_cell_s: 0,
                    trigger: Default::default(),
                })
                .await,
            "nor an unknown one"
        );
    }

    // ========================================================================
    // User-plane security wiring (issue #32)
    // ========================================================================

    /// An NGAP task whose GTP, RRC and RLS receivers stay alive.
    ///
    /// `task_with_ue` drops them, which makes every `send` fail — and
    /// `setup_one_pdu_session` reports a send failure as
    /// `RadioResourcesNotAvailable`, so a security test built on it would see the
    /// wrong refusal and pass for the wrong reason. Found exactly that way.
    #[allow(clippy::type_complexity)]
    async fn task_with_live_receivers(
        ue_id: i32,
    ) -> (
        NgapTask,
        tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::RrcMessage>>,
        tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::GtpMessage>>,
        tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::RlsMessage>>,
    ) {
        let (task_base, _app_rx, _ngap_rx, rrc_rx, gtp_rx, rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 8, 8);
            ctx.state = AmfState::Ready;
        }
        task.create_ue_context(ue_id, 1).await.expect("ue context");
        if let Some(ctx) = task.find_ue_context_mut(ue_id) {
            ctx.amf_ue_ngap_id = Some(4242);
        }
        (task, rrc_rx, gtp_rx, rls_rx)
    }

    use nextgsim_ngap::procedures::transfer::MaxIntegrityProtectedDataRate;

    /// A Setup Request item whose transfer carries `policy`.
    fn setup_item_with_policy(
        psi: u8,
        policy: Option<nextgsim_ngap::procedures::transfer::UpSecurityPolicy>,
    ) -> nextgsim_ngap::procedures::pdu_session_resource::PduSessionResourceSetupItem {
        setup_item_with_policy_and_mbs(psi, policy, Vec::new())
    }

    /// A Setup Request item carrying `policy` and an `MBSSessionSetupRequestList`.
    fn setup_item_with_policy_and_mbs(
        psi: u8,
        policy: Option<nextgsim_ngap::procedures::transfer::UpSecurityPolicy>,
        mbs_sessions_to_join: Vec<MbsSessionJoinRequest>,
    ) -> nextgsim_ngap::procedures::pdu_session_resource::PduSessionResourceSetupItem {
        use nextgsim_ngap::procedures::pdu_session_resource::{
            PduSessionResourceSetupItem, SnssaiValue,
        };
        use nextgsim_ngap::procedures::transfer::{
            encode_setup_request_transfer, QosFlowSetupInfo, SetupRequestTransferData,
        };
        let transfer = encode_setup_request_transfer(&SetupRequestTransferData {
            ambr_dl: Some(1_000_000),
            ambr_ul: Some(1_000_000),
            ul_tunnel: GtpTunnelInfo {
                address: "10.45.0.1".parse().unwrap(),
                teid: 0x1234,
            },
            pdu_session_type: 0,
            qos_flows: vec![QosFlowSetupInfo {
                qfi: 1,
                five_qi: Some(9),
                gbr: false,
                arp_priority_level: 8,
                qos_monitoring_request: None,
            }],
            security_indication: policy,
            mbs_sessions_to_join,
            data_forwarding_not_possible: false,
        })
        .expect("encode the setup transfer");
        PduSessionResourceSetupItem {
            pdu_session_id: psi,
            nas_pdu: None,
            s_nssai: SnssaiValue { sst: 1, sd: None },
            transfer,
        }
    }

    /// The message-level NAS-PDU of a PDU SESSION RESOURCE SETUP REQUEST (the
    /// AMF's SERVICE ACCEPT for a connected-mode Service Request) reaches the UE,
    /// and only AFTER the DRB's RRCReconfiguration, so the UE does not resume
    /// uplink before the gNB has the session. It used to be dropped.
    #[tokio::test]
    async fn the_setup_requests_message_level_nas_pdu_reaches_the_ue_after_the_drb() {
        use nextgsim_ngap::procedures::pdu_session_resource::PduSessionResourceSetupRequestData;
        let (mut task, mut rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(31).await;
        key_ue(&mut task, 31, 2, 2);
        let ran = task.find_ue_context(31).unwrap().ran_ue_ngap_id as u32;
        let service_accept = vec![0x7E, 0x02, 0xAA, 0xBB, 0xCC, 0xDD, 0x01, 0x7E, 0x00, 0x4E];
        task.handle_pdu_session_resource_setup(
            1,
            1,
            PduSessionResourceSetupRequestData {
                ue_aggregate_max_bit_rate: None,
                amf_ue_ngap_id: 4242,
                ran_ue_ngap_id: ran,
                nas_pdu: Some(service_accept.clone()),
                pdu_session_resource_setup_list: vec![setup_item_with_policy(1, None)],
            },
        )
        .await;

        let mut order = Vec::new();
        while let Ok(TaskMessage::Message(msg)) = rrc_rx.try_recv() {
            match msg {
                RrcMessage::RrcReconfiguration { .. } => order.push("drb"),
                RrcMessage::NasDelivery { pdu, .. } if pdu.data() == service_accept.as_slice() => {
                    order.push("nas")
                }
                _ => {}
            }
        }
        assert_eq!(
            order,
            vec!["drb", "nas"],
            "the NAS-PDU must be delivered, after the DRB setup"
        );
    }

    /// The DRB identities and LCIDs an RRCReconfiguration adds (with the PDU
    /// session of each DRB) and releases (#605).
    fn drb_changes_605(pdu: &OctetString) -> (Vec<(u8, u8)>, Vec<u8>, Vec<u8>) {
        use nextgsim_rrc::codec::generated::DRB_ToAddModCnAssociation;
        use nextgsim_rrc::codec::{decode_rrc, CellGroupConfig, RadioBearerConfig};
        use nextgsim_rrc::procedures::rrc_reconfiguration::decode_rrc_reconfiguration;
        let data = decode_rrc_reconfiguration(pdu.data()).expect("a reconfiguration");
        let rbc: RadioBearerConfig =
            decode_rrc(&data.radio_bearer_config.expect("a RadioBearerConfig")).expect("decode");
        let added = rbc
            .drb_to_add_mod_list
            .map(|l| {
                l.0.iter()
                    .filter_map(|d| match d.cn_association.as_ref() {
                        Some(DRB_ToAddModCnAssociation::Sdap_Config(sdap)) => {
                            Some((d.drb_identity.0, sdap.pdu_session.0))
                        }
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        let released = rbc
            .drb_to_release_list
            .map(|l| l.0.iter().map(|d| d.0).collect())
            .unwrap_or_default();
        let cgc: CellGroupConfig =
            decode_rrc(&data.master_cell_group.expect("a CellGroupConfig")).expect("decode");
        let released_lcids = cgc
            .rlc_bearer_to_release_list
            .map(|l| l.0.iter().map(|c| c.0).collect())
            .unwrap_or_default();
        (added, released, released_lcids)
    }

    /// **#605**, TS 38.413 §8.2.2.2: a PDU SESSION RESOURCE RELEASE COMMAND
    /// releases the session's resources "over Uu" too. The gNB sends the UE an
    /// RRCReconfiguration releasing exactly the DRBs and RLC bearers the session's
    /// setup established, adding nothing (TS 38.331 §5.3.5.6.4), which is how the
    /// UE's RRC tells its NAS the session's user plane is gone. Here the command
    /// carries no NAS-PDU, as when the SMF deactivates the user plane (TS 23.502
    /// §4.3.7). The session it does not name keeps its DRB, and a release of a
    /// session the UE does not have sends nothing. Before #605 only the GTP tunnel
    /// went.
    #[tokio::test]
    async fn a_released_sessions_drbs_are_released_at_the_ue_605() {
        use nextgsim_ngap::procedures::pdu_session_resource::{
            PduSessionResourceReleaseCommandData, PduSessionResourceSetupRequestData,
            PduSessionResourceToReleaseItem,
        };
        let (mut task, mut rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(33).await;
        key_ue(&mut task, 33, 2, 2);
        let ran = task.find_ue_context(33).unwrap().ran_ue_ngap_id as u32;
        task.handle_pdu_session_resource_setup(
            1,
            1,
            PduSessionResourceSetupRequestData {
                ue_aggregate_max_bit_rate: None,
                amf_ue_ngap_id: 4242,
                ran_ue_ngap_id: ran,
                nas_pdu: None,
                pdu_session_resource_setup_list: vec![
                    setup_item_with_policy(1, None),
                    setup_item_with_policy(2, None),
                ],
            },
        )
        .await;
        let mut added = Vec::new();
        while let Ok(TaskMessage::Message(msg)) = rrc_rx.try_recv() {
            if let RrcMessage::RrcReconfiguration { pdu, .. } = msg {
                added.extend(drb_changes_605(&pdu).0);
            }
        }
        let psi2_drbs = task.find_ue_context(33).unwrap().pdu_sessions[&2]
            .drbs
            .clone();
        assert!(!psi2_drbs.is_empty(), "PSI 2's setup recorded its DRBs");
        assert_eq!(
            added
                .iter()
                .filter(|(_, psi)| *psi == 2)
                .map(|(drb, _)| *drb)
                .collect::<Vec<_>>(),
            psi2_drbs.iter().map(|(drb, _)| *drb).collect::<Vec<_>>(),
            "the DRBs recorded are the ones the UE was given"
        );

        let release = |psi| PduSessionResourceReleaseCommandData {
            amf_ue_ngap_id: 4242,
            ran_ue_ngap_id: ran,
            nas_pdu: None,
            pdu_session_resource_to_release_list: vec![PduSessionResourceToReleaseItem {
                pdu_session_id: psi,
                transfer: vec![0x00],
            }],
        };
        task.handle_pdu_session_resource_release(1, 1, release(2))
            .await;

        let reconfigurations: Vec<_> = std::iter::from_fn(|| rrc_rx.try_recv().ok())
            .filter_map(|m| match m {
                TaskMessage::Message(RrcMessage::RrcReconfiguration { pdu, .. }) => Some(pdu),
                _ => None,
            })
            .collect();
        assert_eq!(reconfigurations.len(), 1, "one DRB release for the UE");
        let (added, released, released_lcids) = drb_changes_605(&reconfigurations[0]);
        assert!(added.is_empty(), "nothing is added");
        assert_eq!(
            released,
            psi2_drbs.iter().map(|(d, _)| *d).collect::<Vec<_>>()
        );
        assert_eq!(
            released_lcids,
            psi2_drbs.iter().map(|(_, l)| *l).collect::<Vec<_>>()
        );
        let ctx = task.find_ue_context(33).unwrap();
        assert!(!ctx.pdu_sessions.contains_key(&2));
        assert!(!ctx.pdu_sessions[&1].drbs.is_empty(), "PSI 1 keeps its DRB");

        task.handle_pdu_session_resource_release(1, 1, release(7))
            .await;
        assert!(
            !std::iter::from_fn(|| rrc_rx.try_recv().ok()).any(|m| matches!(
                m,
                TaskMessage::Message(RrcMessage::RrcReconfiguration { .. })
            )),
            "no DRB to release for a session the UE does not have"
        );
    }

    /// **#696**: the DRB setup's SDAP-Config states what this build's user plane
    /// does (TS 38.331 §6.3.2 SDAP-Config, TS 37.324 §6.2.2). Without
    /// `sdap-dataplane` no SDAP header goes on the wire, so `sdap-HeaderDL` and
    /// `sdap-HeaderUL` are absent, and the bearer is not the default DRB (a default
    /// DRB has the UL header); both QFIs are mapped to it. With the feature, the
    /// header is present and the default DRB is marked. Before #696 every build
    /// said `present`.
    #[tokio::test]
    async fn the_drb_setup_states_the_builds_sdap_header_696() {
        use nextgsim_rrc::codec::generated::{
            DRB_ToAddModCnAssociation, SDAP_ConfigSdap_HeaderDL, SDAP_ConfigSdap_HeaderUL,
        };
        use nextgsim_rrc::codec::{decode_rrc, RadioBearerConfig};
        use nextgsim_rrc::procedures::rrc_reconfiguration::decode_rrc_reconfiguration;
        let (mut task, mut rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(40).await;
        assert!(
            task.establish_drb(
                40,
                5,
                numbered(5),
                &[QosFlow::new(5, Some(9)), QosFlow::new(6, Some(8))],
                DrbIntegrityProtection::Disabled,
                None
            )
            .await
        );
        let pdu = loop {
            match rrc_rx.try_recv() {
                Ok(TaskMessage::Message(RrcMessage::RrcReconfiguration { pdu, .. })) => break pdu,
                Ok(_) => continue,
                Err(e) => panic!("no RRCReconfiguration: {e}"),
            }
        };
        let data = decode_rrc_reconfiguration(pdu.data()).expect("decode");
        let rbc: RadioBearerConfig =
            decode_rrc(&data.radio_bearer_config.expect("a RadioBearerConfig")).expect("decode");
        let sdap: Vec<_> = rbc
            .drb_to_add_mod_list
            .expect("DRBs")
            .0
            .into_iter()
            .map(|d| match d.cn_association {
                Some(DRB_ToAddModCnAssociation::Sdap_Config(sdap)) => (
                    sdap.sdap_header_dl.0,
                    sdap.sdap_header_ul.0,
                    sdap.default_drb.0,
                    sdap.mapped_qo_s_flows_to_add
                        .map(|m| m.0.iter().map(|q| q.0).collect::<Vec<_>>())
                        .unwrap_or_default(),
                ),
                other => panic!("an SDAP-Config, not {other:?}"),
            })
            .collect();
        #[cfg(not(feature = "sdap-dataplane"))]
        assert_eq!(
            sdap,
            vec![(
                SDAP_ConfigSdap_HeaderDL::ABSENT,
                SDAP_ConfigSdap_HeaderUL::ABSENT,
                false,
                vec![5, 6]
            )],
            "no header either way, not the default DRB, both flows mapped"
        );
        #[cfg(feature = "sdap-dataplane")]
        {
            assert!(sdap
                .iter()
                .all(|(dl, ul, _, _)| *dl == SDAP_ConfigSdap_HeaderDL::PRESENT
                    && *ul == SDAP_ConfigSdap_HeaderUL::PRESENT));
            assert_eq!(
                sdap.iter().filter(|(_, _, default, _)| *default).count(),
                1,
                "one default DRB"
            );
        }
    }

    /// **#690**: a PDU SESSION RESOURCE SETUP item's NAS-PDU (the PDU SESSION
    /// ESTABLISHMENT ACCEPT) rides the RRCReconfiguration that adds the session's
    /// DRB, in its `dedicatedNAS-MessageList` (TS 23.502 §4.3.2.2.1 step 13: the
    /// (R)AN "shall only provide the NAS message to the UE if the AN specific
    /// signalling exchange with the UE includes the (R)AN resource additions"),
    /// and is not sent alone as well. The message-level NAS-PDU still goes after
    /// it, alone. Before #690 the item's NAS-PDU went first, alone, in a
    /// DLInformationTransfer.
    #[tokio::test]
    async fn a_setup_items_nas_pdu_rides_the_drb_setup_690() {
        use nextgsim_ngap::procedures::pdu_session_resource::PduSessionResourceSetupRequestData;
        use nextgsim_rrc::procedures::rrc_reconfiguration::decode_rrc_reconfiguration;
        let (mut task, mut rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(37).await;
        key_ue(&mut task, 37, 2, 2);
        let ran = task.find_ue_context(37).unwrap().ran_ue_ngap_id as u32;
        // A 5GSM PDU SESSION ESTABLISHMENT ACCEPT header (TS 24.501 §8.3.2): EPD,
        // PSI 5, PTI 1, message type 0xC2; the rest is opaque to the gNB.
        let accept = vec![0x2E, 0x05, 0x01, 0xC2, 0x11, 0x00];
        let message_level = vec![0x7E, 0x00, 0x4F];
        let mut item = setup_item_with_policy(5, None);
        item.nas_pdu = Some(accept.clone());
        task.handle_pdu_session_resource_setup(
            1,
            1,
            PduSessionResourceSetupRequestData {
                ue_aggregate_max_bit_rate: None,
                amf_ue_ngap_id: 4243,
                ran_ue_ngap_id: ran,
                nas_pdu: Some(message_level.clone()),
                pdu_session_resource_setup_list: vec![item],
            },
        )
        .await;

        let mut sent = Vec::new();
        while let Ok(TaskMessage::Message(m)) = rrc_rx.try_recv() {
            match m {
                RrcMessage::RrcReconfiguration { pdu, .. } => {
                    sent.push(("reconfiguration", pdu.data().to_vec()))
                }
                RrcMessage::NasDelivery { pdu, .. } => sent.push(("nas", pdu.data().to_vec())),
                _ => {}
            }
        }
        assert_eq!(
            sent.iter().map(|(kind, _)| *kind).collect::<Vec<_>>(),
            vec!["reconfiguration", "nas"],
            "the DRB setup, then the message-level NAS-PDU alone; nothing else"
        );
        let data = decode_rrc_reconfiguration(&sent[0].1).expect("decode");
        assert_eq!(
            data.dedicated_nas_message_list,
            vec![accept],
            "the item's NAS-PDU, byte for byte, in the DRB setup"
        );
        let (added, released, _) = drb_changes_605(&OctetString::from_slice(&sent[0].1));
        assert!(!added.is_empty(), "the same message adds the session's DRB");
        assert!(released.is_empty());
        assert_eq!(sent[1].1, message_level);
    }

    /// **#690**: a session whose DRB setup is not handed to the RRC task (here the
    /// RRC task has gone) is failed, not reported set up: TS 38.413 §8.2.1.2 has
    /// the NG-RAN node "establish at least one DRB", and "not send to the UE the
    /// PDU Session NAS PDUs associated to the failed PDU sessions". Its GTP
    /// session and context entry go with it. Before #690 the result of the DRB
    /// setup was ignored and the session reported set up.
    #[tokio::test]
    async fn a_session_whose_drb_setup_fails_is_failed_690() {
        use nextgsim_ngap::procedures::transfer::decode_setup_unsuccessful_transfer;
        let (mut task, rrc_rx, mut gtp_rx, _rls_rx) = task_with_live_receivers(38).await;
        key_ue(&mut task, 38, 2, 2);
        drop(rrc_rx);
        let mut item = setup_item_with_policy(6, None);
        item.nas_pdu = Some(vec![0x2E, 0x06, 0x01, 0xC2]);
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();

        let failed = task
            .setup_one_pdu_session(38, &item, gnb_ip)
            .await
            .expect_err("no DRB, so the session failed");
        assert_eq!(failed.pdu_session_id, 6);
        assert!(
            decode_setup_unsuccessful_transfer(&failed.transfer).is_ok(),
            "with a PDU Session Resource Setup Unsuccessful Transfer"
        );
        assert!(
            !task
                .find_ue_context(38)
                .unwrap()
                .pdu_sessions
                .contains_key(&6),
            "the session is not kept"
        );
        let mut gtp = Vec::new();
        while let Ok(TaskMessage::Message(m)) = gtp_rx.try_recv() {
            gtp.push(match m {
                GtpMessage::SessionCreate { .. } => "create",
                GtpMessage::SessionRelease { psi: 6, .. } => "release",
                _ => "other",
            });
        }
        assert_eq!(
            gtp.into_iter()
                .filter(|k| *k != "other")
                .collect::<Vec<_>>(),
            vec!["create", "release"],
            "the tunnel made for it is released"
        );
    }

    /// **#690**, TS 38.413 §8.2.3.2: a PDU SESSION RESOURCE MODIFY item's NAS-PDU
    /// is passed to the UE "only if ... the PDU session is included in the PDU
    /// Session Resource Modify Response Item IE". A modify of a session the gNB
    /// does not hold fails, and its NAS-PDU is not sent; the established
    /// session's is, alone: the modify changes no QoS flow mapping, so there is
    /// no RRCReconfiguration for it to ride (TS 23.502 §4.3.3.2 step 5, #701).
    #[tokio::test]
    async fn a_modify_nas_pdu_goes_only_for_a_modified_session_690() {
        use nextgsim_ngap::codec::generated::*;
        use nextgsim_ngap::procedures::pdu_session_resource::{
            PduSessionResourceModifyRequestData, PduSessionResourceModifyRequestItem,
        };
        let (mut task, mut rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(39).await;
        key_ue(&mut task, 39, 2, 2);
        let ran = task.find_ue_context(39).unwrap().ran_ue_ngap_id as u32;
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();
        task.setup_one_pdu_session(39, &setup_item_with_policy(3, None), gnb_ip)
            .await
            .expect("PSI 3 set up");
        while rrc_rx.try_recv().is_ok() {}

        // A transfer with no change in it: the session is still "modified".
        let transfer =
            nextgsim_ngap::codec::encode_aper(&PDUSessionResourceModifyRequestTransfer {
                protocol_i_es: PDUSessionResourceModifyRequestTransferProtocolIEs(vec![]),
            })
            .expect("encode");
        let command = |psi: u8| vec![0x2E, psi, 0x01, 0xCB];
        task.handle_pdu_session_resource_modify(
            1,
            1,
            PduSessionResourceModifyRequestData {
                amf_ue_ngap_id: 4242,
                ran_ue_ngap_id: ran,
                pdu_session_resource_modify_list: [9, 3]
                    .into_iter()
                    .map(|psi| PduSessionResourceModifyRequestItem {
                        pdu_session_id: psi,
                        nas_pdu: Some(command(psi)),
                        transfer: transfer.clone(),
                    })
                    .collect(),
            },
        )
        .await;
        let mut nas = Vec::new();
        while let Ok(TaskMessage::Message(m)) = rrc_rx.try_recv() {
            if let RrcMessage::NasDelivery { pdu, .. } = m {
                nas.push(pdu.data().to_vec());
            }
        }
        assert_eq!(nas, vec![command(3)], "PSI 3's only; PSI 9 failed");
    }

    /// #701: a PDU Session Resource Modify Request Transfer that adds the QoS
    /// flows `add` and releases `release` (cause NAS normal release).
    fn modify_transfer_701(add: &[u8], release: &[u8]) -> Vec<u8> {
        use nextgsim_ngap::codec::generated::*;
        // QoS parameters taken from an encoded setup transfer, so they are built
        // by the real encoder.
        let setup: PDUSessionResourceSetupRequestTransfer =
            nextgsim_ngap::codec::decode_aper(&setup_item_with_policy(1, None).transfer).unwrap();
        let params = setup
            .protocol_i_es
            .0
            .iter()
            .find_map(|e| match &e.value {
                PDUSessionResourceSetupRequestTransferProtocolIEs_EntryValue::Id_QosFlowSetupRequestList(l) => {
                    Some(l.0[0].qos_flow_level_qos_parameters.clone())
                }
                _ => None,
            })
            .unwrap();
        let mut ies = Vec::new();
        if !add.is_empty() {
            ies.push(PDUSessionResourceModifyRequestTransferProtocolIEs_Entry {
                id: ProtocolIE_ID(ID_QOS_FLOW_ADD_OR_MODIFY_REQUEST_LIST),
                criticality: Criticality(Criticality::REJECT),
                value: PDUSessionResourceModifyRequestTransferProtocolIEs_EntryValue::Id_QosFlowAddOrModifyRequestList(
                    QosFlowAddOrModifyRequestList(
                        add.iter()
                            .map(|&qfi| QosFlowAddOrModifyRequestItem {
                                qos_flow_identifier: QosFlowIdentifier(qfi),
                                qos_flow_level_qos_parameters: Some(params.clone()),
                                e_rab_id: None,
                                ie_extensions: None,
                            })
                            .collect(),
                    ),
                ),
            });
        }
        if !release.is_empty() {
            ies.push(PDUSessionResourceModifyRequestTransferProtocolIEs_Entry {
                id: ProtocolIE_ID(ID_QOS_FLOW_TO_RELEASE_LIST),
                criticality: Criticality(Criticality::REJECT),
                value: PDUSessionResourceModifyRequestTransferProtocolIEs_EntryValue::Id_QosFlowToReleaseList(
                    QosFlowListWithCause(
                        release
                            .iter()
                            .map(|&qfi| QosFlowWithCauseItem {
                                qos_flow_identifier: QosFlowIdentifier(qfi),
                                cause: Cause::Nas(CauseNas(CauseNas::NORMAL_RELEASE)),
                                ie_extensions: None,
                            })
                            .collect(),
                    ),
                ),
            });
        }
        nextgsim_ngap::codec::encode_aper(&PDUSessionResourceModifyRequestTransfer {
            protocol_i_es: PDUSessionResourceModifyRequestTransferProtocolIEs(ies),
        })
        .expect("encode the modify transfer")
    }

    /// #701: one modify item for `psi`, with `nas` and a transfer adding `add`
    /// and releasing `release`, handled by `task` for UE `ue_id`.
    async fn modify_701(
        task: &mut NgapTask,
        ue_id: i32,
        psi: u8,
        add: &[u8],
        release: &[u8],
        nas: Vec<u8>,
    ) {
        use nextgsim_ngap::procedures::pdu_session_resource::{
            PduSessionResourceModifyRequestData, PduSessionResourceModifyRequestItem,
        };
        let ran = task.find_ue_context(ue_id).unwrap().ran_ue_ngap_id as u32;
        task.handle_pdu_session_resource_modify(
            1,
            1,
            PduSessionResourceModifyRequestData {
                amf_ue_ngap_id: 4242,
                ran_ue_ngap_id: ran,
                pdu_session_resource_modify_list: vec![PduSessionResourceModifyRequestItem {
                    pdu_session_id: psi,
                    nas_pdu: Some(nas),
                    transfer: modify_transfer_701(add, release),
                }],
            },
        )
        .await;
    }

    /// #701: what `drb_mapping_updates` makes of a modify: a new flow mapped to
    /// the session's first DRB, a flow on another DRB remapped to it (listed in
    /// the new DRB's mappedQoS-FlowsToAdd only), a released flow released from
    /// the DRB it was on, and nothing for a flow already in place or a released
    /// flow on no DRB. No update when nothing changes, or when the session has
    /// no DRB to map onto.
    #[test]
    fn the_mapping_a_modify_changes_701() {
        let spec = |drb_id: u8, qfis: Vec<u8>, default_drb: bool| DrbSpec {
            drb_id,
            lcid: drb_id + 3,
            qfis,
            default_drb,
            sdap_header: true,
            integrity_protection: DrbIntegrityProtection::Disabled,
        };
        let before = vec![spec(3, vec![1], true), spec(4, vec![5, 6], false)];
        let on_first = |qfis: &[u8]| qfis.iter().map(|q| (*q, None)).collect::<Vec<_>>();
        let DrbChange {
            updates,
            after,
            new_drbs,
        } = drb_mapping_updates(&before, 3, &on_first(&[1, 7, 5]), &[6, 9]);
        assert!(new_drbs.is_empty());
        assert_eq!(
            after,
            vec![spec(3, vec![1, 7, 5], true), spec(4, vec![], false)]
        );
        assert_eq!(
            updates,
            vec![
                DrbMappingUpdate {
                    spec: spec(3, vec![1, 7, 5], true),
                    released_qfis: vec![],
                },
                DrbMappingUpdate {
                    spec: spec(4, vec![], false),
                    released_qfis: vec![6],
                },
            ],
            "QFI 5 is remapped, not released from DRB 4"
        );

        let DrbChange { updates, after, .. } =
            drb_mapping_updates(&before, 3, &on_first(&[1]), &[9]);
        assert!(
            updates.is_empty(),
            "a modify of a flow in place changes nothing"
        );
        assert_eq!(after, before);
        assert!(
            drb_mapping_updates(&[], 3, &on_first(&[2]), &[])
                .updates
                .is_empty(),
            "no DRB"
        );
        assert!(
            drb_mapping_updates(&before[1..], 3, &on_first(&[2]), &[])
                .updates
                .is_empty(),
            "no first DRB to map onto"
        );
    }

    /// #701, TS 23.502 §4.3.3.2 step 5 / TS 38.331 §5.3.5.6.5: a modify that adds
    /// a QoS flow changes the QoS flow to DRB mapping, and the UE is told in an
    /// RRCReconfiguration that carries the PDU SESSION MODIFICATION COMMAND in its
    /// dedicatedNAS-MessageList; the command is not also sent alone. A later
    /// modify that releases the session's first flow releases its mapping. The
    /// gNB keeps the mapping it told the UE. Before, a modify sent only the NAS-PDU.
    #[tokio::test]
    async fn a_modify_that_changes_the_mapping_carries_its_nas_pdu_701() {
        use nextgsim_rrc::codec::{decode_rrc, RadioBearerConfig};
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            decode_rrc_reconfiguration, read_drb_released_qfis, read_drb_specs,
        };
        let (mut task, mut rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(41).await;
        key_ue(&mut task, 41, 2, 2);
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();
        task.setup_one_pdu_session(41, &setup_item_with_policy(3, None), gnb_ip)
            .await
            .expect("PSI 3 set up with QFI 1");
        while rrc_rx.try_recv().is_ok() {}

        let command = |n: u8| vec![0x2E, 0x03, n, 0xCB];
        let sent = |rrc_rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<RrcMessage>>| {
            let (mut reconfigurations, mut alone) = (Vec::new(), Vec::new());
            while let Ok(TaskMessage::Message(m)) = rrc_rx.try_recv() {
                match m {
                    RrcMessage::RrcReconfiguration { pdu, .. } => reconfigurations.push(pdu),
                    RrcMessage::NasDelivery { pdu, .. } => alone.push(pdu.data().to_vec()),
                    _ => {}
                }
            }
            (reconfigurations, alone)
        };
        let read = |pdu: &OctetString| {
            let data = decode_rrc_reconfiguration(pdu.data()).expect("a reconfiguration");
            assert!(data.master_cell_group.is_none(), "no RLC bearer change");
            let rbc: RadioBearerConfig =
                decode_rrc(&data.radio_bearer_config.expect("a RadioBearerConfig"))
                    .expect("decode");
            let specs = read_drb_specs(&rbc, 3);
            assert_eq!(specs.len(), 1);
            (
                specs[0].drb_id,
                specs[0].qfis.clone(),
                read_drb_released_qfis(&rbc, 3),
                data.dedicated_nas_message_list,
            )
        };

        modify_701(&mut task, 41, 3, &[2], &[], command(1)).await;
        let (reconfigurations, alone) = sent(&mut rrc_rx);
        assert!(alone.is_empty(), "the command is not also sent alone");
        assert_eq!(reconfigurations.len(), 1);
        assert_eq!(
            read(&reconfigurations[0]),
            (3, vec![1, 2], vec![], vec![command(1)]),
            "QFI 2 mapped to DRB 3 (QFI 1 restated), with the command"
        );
        assert_eq!(
            task.find_ue_context(41).unwrap().pdu_sessions[&3].drb_specs[0].qfis,
            vec![1, 2]
        );

        modify_701(&mut task, 41, 3, &[], &[1], command(2)).await;
        let (reconfigurations, alone) = sent(&mut rrc_rx);
        assert!(alone.is_empty());
        assert_eq!(
            read(&reconfigurations[0]),
            (3, vec![2], vec![(3, vec![1])], vec![command(2)]),
            "QFI 1's mapping released"
        );
        assert_eq!(
            task.find_ue_context(41).unwrap().pdu_sessions[&3].drb_specs[0].qfis,
            vec![2]
        );
    }

    /// #696 with #701: without `sdap-dataplane` the session's DRB is not the
    /// default DRB (no SDAP header, so it cannot be; TS 37.324 §5.2.1 NOTE 2),
    /// so a standard UE has no default DRB to put an unmapped QoS flow on. A
    /// flow a modify adds later therefore needs its own mapping. The modify's
    /// RRCReconfiguration names the new QFI in the DRB's `mappedQoS-FlowsToAdd`,
    /// and keeps the header and `defaultDRB` as set up (they "cannot be changed
    /// after a DRB is established", TS 38.331 SDAP-Config). With the feature,
    /// the DRB is the default DRB and the QFI is still mapped explicitly.
    #[tokio::test]
    async fn a_flow_a_modify_adds_is_mapped_on_a_drb_that_is_not_the_default_696() {
        use nextgsim_rrc::codec::generated::{
            DRB_ToAddModCnAssociation, SDAP_ConfigSdap_HeaderDL, SDAP_ConfigSdap_HeaderUL,
        };
        use nextgsim_rrc::codec::{decode_rrc, RadioBearerConfig};
        use nextgsim_rrc::procedures::rrc_reconfiguration::decode_rrc_reconfiguration;
        let (mut task, mut rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(43).await;
        key_ue(&mut task, 43, 2, 2);
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();
        let reconfiguration = |rrc_rx: &mut tokio::sync::mpsc::Receiver<
            TaskMessage<RrcMessage>,
        >| loop {
            match rrc_rx.try_recv() {
                Ok(TaskMessage::Message(RrcMessage::RrcReconfiguration { pdu, .. })) => break pdu,
                Ok(_) => continue,
                Err(e) => panic!("no RRCReconfiguration: {e}"),
            }
        };
        // (header DL, header UL, defaultDRB, mappedQoS-FlowsToAdd) of each DRB.
        let sdap = |pdu: &OctetString| -> Vec<_> {
            let data = decode_rrc_reconfiguration(pdu.data()).expect("decode");
            let rbc: RadioBearerConfig =
                decode_rrc(&data.radio_bearer_config.expect("a RadioBearerConfig"))
                    .expect("decode");
            rbc.drb_to_add_mod_list
                .expect("DRBs")
                .0
                .into_iter()
                .map(|d| match d.cn_association {
                    Some(DRB_ToAddModCnAssociation::Sdap_Config(sdap)) => (
                        sdap.sdap_header_dl.0,
                        sdap.sdap_header_ul.0,
                        sdap.default_drb.0,
                        sdap.mapped_qo_s_flows_to_add
                            .map(|m| m.0.iter().map(|q| q.0).collect::<Vec<_>>())
                            .unwrap_or_default(),
                    ),
                    other => panic!("an SDAP-Config, not {other:?}"),
                })
                .collect()
        };
        let (dl, ul, default_drb) = if cfg!(feature = "sdap-dataplane") {
            (
                SDAP_ConfigSdap_HeaderDL::PRESENT,
                SDAP_ConfigSdap_HeaderUL::PRESENT,
                true,
            )
        } else {
            (
                SDAP_ConfigSdap_HeaderDL::ABSENT,
                SDAP_ConfigSdap_HeaderUL::ABSENT,
                false,
            )
        };

        task.setup_one_pdu_session(43, &setup_item_with_policy(3, None), gnb_ip)
            .await
            .expect("PSI 3 set up with QFI 1");
        assert_eq!(
            sdap(&reconfiguration(&mut rrc_rx)),
            vec![(dl, ul, default_drb, vec![1])],
            "the setup maps QFI 1"
        );
        while rrc_rx.try_recv().is_ok() {}

        modify_701(&mut task, 43, 3, &[2], &[], vec![0x2E, 0x03, 0x01, 0xCB]).await;
        assert_eq!(
            sdap(&reconfiguration(&mut rrc_rx)),
            vec![(dl, ul, default_drb, vec![1, 2])],
            "the modify maps the new QFI 2 to the DRB, header and defaultDRB unchanged"
        );
    }

    /// #701: a mapping update that cannot be handed to the RRC task leaves the
    /// mapping the gNB holds as the UE has it, so a later modify is computed
    /// against what the UE was told.
    #[tokio::test]
    async fn a_mapping_update_that_is_not_sent_leaves_the_mapping_701() {
        let (mut task, rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(42).await;
        key_ue(&mut task, 42, 2, 2);
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();
        task.setup_one_pdu_session(42, &setup_item_with_policy(3, None), gnb_ip)
            .await
            .expect("PSI 3 set up with QFI 1");
        drop(rrc_rx);
        modify_701(&mut task, 42, 3, &[2], &[], vec![0x2E, 0x03, 0x01, 0xCB]).await;
        assert_eq!(
            task.find_ue_context(42).unwrap().pdu_sessions[&3].drb_specs[0].qfis,
            vec![1]
        );
    }

    /// **#627**: a PDU SESSION RESOURCE RELEASE COMMAND's NAS-PDU (TS 38.413
    /// §8.2.2.2 "shall pass it to the UE") rides the RRCReconfiguration that
    /// releases the session's DRBs, in its `dedicatedNAS-MessageList` (TS 23.502
    /// §4.3.4.2 step 5; TS 38.331 §5.3.5.3), and is not sent on its own as well.
    /// With no DRB to release it goes alone, in a DLInformationTransfer. Before
    /// #627 it always went alone, ahead of the DRB release.
    #[tokio::test]
    async fn a_release_commands_nas_pdu_rides_the_drb_release_627() {
        use nextgsim_ngap::procedures::pdu_session_resource::{
            PduSessionResourceReleaseCommandData, PduSessionResourceSetupRequestData,
            PduSessionResourceToReleaseItem,
        };
        use nextgsim_rrc::procedures::rrc_reconfiguration::decode_rrc_reconfiguration;
        let (mut task, mut rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(34).await;
        key_ue(&mut task, 34, 2, 2);
        let ran = task.find_ue_context(34).unwrap().ran_ue_ngap_id as u32;
        task.handle_pdu_session_resource_setup(
            1,
            1,
            PduSessionResourceSetupRequestData {
                ue_aggregate_max_bit_rate: None,
                amf_ue_ngap_id: 4243,
                ran_ue_ngap_id: ran,
                nas_pdu: None,
                pdu_session_resource_setup_list: vec![
                    setup_item_with_policy(1, None),
                    setup_item_with_policy(2, None),
                ],
            },
        )
        .await;
        while rrc_rx.try_recv().is_ok() {}
        let psi2_drbs = task.find_ue_context(34).unwrap().pdu_sessions[&2]
            .drbs
            .clone();
        assert!(!psi2_drbs.is_empty(), "precondition: PSI 2 has DRBs");

        // A 5GSM PDU SESSION RELEASE COMMAND (TS 24.501 §8.3.14), cause #36.
        let release_command = |psi: u8| vec![0x2E, psi, 0x01, 0xD3, 0x24];
        let release = |psi: u8| PduSessionResourceReleaseCommandData {
            amf_ue_ngap_id: 4243,
            ran_ue_ngap_id: ran,
            nas_pdu: Some(release_command(psi)),
            pdu_session_resource_to_release_list: vec![PduSessionResourceToReleaseItem {
                pdu_session_id: psi,
                transfer: vec![0x00],
            }],
        };
        let drain = |rrc_rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<RrcMessage>>| {
            let (mut reconfigurations, mut nas) = (Vec::new(), Vec::new());
            while let Ok(TaskMessage::Message(m)) = rrc_rx.try_recv() {
                match m {
                    RrcMessage::RrcReconfiguration { pdu, .. } => reconfigurations.push(pdu),
                    RrcMessage::NasDelivery { pdu, .. } => nas.push(pdu.data().to_vec()),
                    _ => {}
                }
            }
            (reconfigurations, nas)
        };

        task.handle_pdu_session_resource_release(1, 1, release(2))
            .await;
        let (reconfigurations, nas) = drain(&mut rrc_rx);
        assert_eq!(reconfigurations.len(), 1, "one RRCReconfiguration");
        assert!(
            nas.is_empty(),
            "the NAS-PDU is not sent on its own as well: {nas:02x?}"
        );
        let data = decode_rrc_reconfiguration(reconfigurations[0].data()).expect("decode");
        assert_eq!(
            data.dedicated_nas_message_list,
            vec![release_command(2)],
            "the NAS-PDU, byte for byte, in dedicatedNAS-MessageList"
        );
        let (added, released, released_lcids) = drb_changes_605(&reconfigurations[0]);
        assert!(added.is_empty());
        assert_eq!(
            released,
            psi2_drbs.iter().map(|(d, _)| *d).collect::<Vec<_>>(),
            "the same message releases PSI 2's DRBs"
        );
        assert_eq!(
            released_lcids,
            psi2_drbs.iter().map(|(_, l)| *l).collect::<Vec<_>>()
        );

        // A session with no DRB here: the NAS-PDU goes alone.
        task.handle_pdu_session_resource_release(1, 1, release(7))
            .await;
        let (reconfigurations, nas) = drain(&mut rrc_rx);
        assert!(reconfigurations.is_empty(), "no DRB to release");
        assert_eq!(
            nas,
            vec![release_command(7)],
            "the NAS-PDU still reaches the UE"
        );
    }

    /// #627 round 2: `send_drb_release` answers whether the message, and the
    /// NAS-PDU in it, was handed to the RRC task. With the RRC task gone the
    /// hand-off fails, and the answer is `false`, so the caller does not count the
    /// PDU SESSION RELEASE COMMAND as passed to the UE (TS 38.413 §8.2.2.2) and
    /// tries it in a DLInformationTransfer. Before, the answer was `true` whenever
    /// the message was built.
    #[tokio::test]
    async fn a_drb_release_not_handed_to_rrc_is_not_counted_as_carried_627() {
        let nas = [0x2E, 0x02, 0x01, 0xD3, 0x24];
        let (mut task, rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(35).await;
        assert!(
            task.send_drb_release(35, &[(1, 4)], Some(&nas)).await,
            "control: handed to a live RRC task"
        );
        drop(rrc_rx);
        assert!(
            !task.send_drb_release(35, &[(1, 4)], Some(&nas)).await,
            "the RRC task is gone: the NAS-PDU was not handed over"
        );
    }

    /// #627 round 2: a DRB release that cannot be built does not take the
    /// release's NAS-PDU with it. `build_drb_release_reconfiguration_params`
    /// refuses more than maxDRB (29) bearers; a session recorded with 30 (test-only
    /// setup) is released with a NAS-PDU, and the NAS-PDU goes once, alone, in a
    /// NasDelivery (DLInformationTransfer), with no RRCReconfiguration.
    #[tokio::test]
    async fn a_drb_release_that_fails_to_build_still_passes_the_nas_pdu_627() {
        use nextgsim_ngap::procedures::pdu_session_resource::{
            PduSessionResourceReleaseCommandData, PduSessionResourceSetupRequestData,
            PduSessionResourceToReleaseItem,
        };
        let (mut task, mut rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(36).await;
        key_ue(&mut task, 36, 2, 2);
        let ran = task.find_ue_context(36).unwrap().ran_ue_ngap_id as u32;
        task.handle_pdu_session_resource_setup(
            1,
            1,
            PduSessionResourceSetupRequestData {
                ue_aggregate_max_bit_rate: None,
                amf_ue_ngap_id: 4243,
                ran_ue_ngap_id: ran,
                nas_pdu: None,
                pdu_session_resource_setup_list: vec![setup_item_with_policy(2, None)],
            },
        )
        .await;
        while rrc_rx.try_recv().is_ok() {}
        // More bearers than one DRB release may name: the build is refused.
        task.find_ue_context_mut(36)
            .unwrap()
            .pdu_sessions
            .get_mut(&2)
            .expect("PSI 2 set up")
            .drbs = (1..=30).map(|d| (d, d + 3)).collect();

        let release_command = vec![0x2E, 0x02, 0x01, 0xD3, 0x24];
        task.handle_pdu_session_resource_release(
            1,
            1,
            PduSessionResourceReleaseCommandData {
                amf_ue_ngap_id: 4243,
                ran_ue_ngap_id: ran,
                nas_pdu: Some(release_command.clone()),
                pdu_session_resource_to_release_list: vec![PduSessionResourceToReleaseItem {
                    pdu_session_id: 2,
                    transfer: vec![0x00],
                }],
            },
        )
        .await;
        let (mut reconfigurations, mut nas) = (0, Vec::new());
        while let Ok(TaskMessage::Message(m)) = rrc_rx.try_recv() {
            match m {
                RrcMessage::RrcReconfiguration { .. } => reconfigurations += 1,
                RrcMessage::NasDelivery { pdu, .. } => nas.push(pdu.data().to_vec()),
                _ => {}
            }
        }
        assert_eq!(reconfigurations, 0, "no DRB release was built");
        assert_eq!(
            nas,
            vec![release_command],
            "the NAS-PDU goes once, alone, in a NasDelivery"
        );
    }

    /// #509: a QoS Monitoring Request on a flow of a PDU SESSION RESOURCE SETUP
    /// REQUEST reaches the GTP task with the session, so the gNB can "store this
    /// information" (TS 38.413 §8.2.1.2).
    #[tokio::test]
    async fn a_setup_requests_qos_monitoring_request_reaches_the_gtp_task() {
        use nextgsim_ngap::procedures::pdu_session_resource::PduSessionResourceSetupRequestData;
        use nextgsim_ngap::procedures::transfer::{
            decode_setup_request_transfer, encode_setup_request_transfer, QosMonitoringRequest,
        };
        let (mut task, _rrc_rx, mut gtp_rx, _rls_rx) = task_with_live_receivers(32).await;
        key_ue(&mut task, 32, 2, 2);
        let ran = task.find_ue_context(32).unwrap().ran_ue_ngap_id as u32;
        let mut item = setup_item_with_policy(1, None);
        let mut transfer = decode_setup_request_transfer(&item.transfer).unwrap();
        transfer.qos_flows[0].qos_monitoring_request = Some(QosMonitoringRequest::Both);
        item.transfer = encode_setup_request_transfer(&transfer).unwrap();
        task.handle_pdu_session_resource_setup(
            1,
            1,
            PduSessionResourceSetupRequestData {
                ue_aggregate_max_bit_rate: None,
                amf_ue_ngap_id: 4242,
                ran_ue_ngap_id: ran,
                nas_pdu: None,
                pdu_session_resource_setup_list: vec![item],
            },
        )
        .await;

        let mut created = None;
        while let Ok(TaskMessage::Message(msg)) = gtp_rx.try_recv() {
            if let GtpMessage::SessionCreate { resource, .. } = msg {
                created = Some(resource);
            }
        }
        let resource = created.expect("the session reaches the GTP task");
        assert_eq!(
            resource.qos_monitoring,
            vec![(1, QosMonitoringRequest::Both)]
        );
    }

    /// #509: a Modify Request's QoS Monitoring Requests reach the GTP task, and a
    /// flow in its `qosFlowToReleaseList` is carried as `stop` so its monitoring
    /// ends with it (TS 38.413 §8.2.3.2).
    #[tokio::test]
    async fn a_modify_requests_qos_monitoring_and_released_flows_reach_the_gtp_task() {
        use nextgsim_ngap::procedures::transfer::QosMonitoringRequest as QmReq;
        let resource = modify_adding_qfi_2_and_releasing(33, &[1]).await;
        assert_eq!(
            resource.qos_monitoring,
            vec![(2, QmReq::Dl), (1, QmReq::Stop)]
        );
        // #522, §8.2.3.2: the released flow is de-associated from its DRB.
        assert_eq!(resource.qos_flows_to_release, vec![1]);
    }

    /// #522, TS 38.413 §8.2.3.2: a flow in both the add-or-modify and the release
    /// list is reported in the QoS Flow Failed to Add or Modify List and "shall
    /// not" be released when it exists. So QFI 2 is neither added (no monitoring
    /// request, not a modified QFI) nor released; QFI 1 is released.
    #[tokio::test]
    async fn a_flow_both_added_and_released_is_failed_and_not_released() {
        use nextgsim_ngap::procedures::transfer::{
            decode_modify_response_transfer, QosMonitoringRequest as QmReq,
        };
        let (resource, response) =
            modify_adding_qfi_2_and_releasing_with_response(34, &[1, 2]).await;
        assert_eq!(resource.qos_flows_to_release, vec![1]);
        assert!(resource.qos_flows.is_empty(), "QFI 2 is not added");
        assert_eq!(resource.qos_monitoring, vec![(1, QmReq::Stop)]);

        let response = response.expect("a PDU Session Resource Modify Response");
        let item = &response.modify_list.expect("PSI 12 modified")[0];
        assert_eq!(item.pdu_session_id, 12);
        let transfer = decode_modify_response_transfer(&item.transfer).expect("decode");
        assert!(
            transfer.modified_qfis.is_empty(),
            "QFI 2 is not reported modified"
        );
        assert_eq!(
            transfer
                .failed_qos_flows
                .iter()
                .map(|f| f.qfi)
                .collect::<Vec<_>>(),
            vec![2],
            "QFI 2 is in the QoS Flow Failed to Add or Modify List"
        );
    }

    async fn modify_adding_qfi_2_and_releasing(ue_id: i32, release: &[u8]) -> PduSessionResource {
        modify_adding_qfi_2_and_releasing_with_response(ue_id, release)
            .await
            .0
    }

    /// A PDU Session Resource Modify of UE `ue_id`'s session 12 whose transfer adds
    /// QFI 2 (with a `dl` QoS Monitoring Request) and releases `release`; the
    /// `SessionModify` resource it hands the GTP task.
    async fn modify_adding_qfi_2_and_releasing_with_response(
        ue_id: i32,
        release: &[u8],
    ) -> (
        PduSessionResource,
        Option<
            nextgsim_ngap::procedures::pdu_session_resource::PduSessionResourceModifyResponseData,
        >,
    ) {
        use nextgsim_ngap::codec::generated::*;
        use nextgsim_ngap::procedures::pdu_session_resource::{
            PduSessionResourceModifyRequestData, PduSessionResourceModifyRequestItem,
        };
        use nextgsim_ngap::procedures::transfer::{
            decode_setup_request_transfer, encode_setup_request_transfer,
            QosMonitoringRequest as QmReq,
        };

        let (task_base, _app_rx, _ngap_rx, _rrc_rx, mut gtp_rx, _rls_rx, mut sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 8, 8);
            ctx.state = AmfState::Ready;
        }
        task.create_ue_context(ue_id, 1).await.expect("ue context");
        if let Some(ctx) = task.find_ue_context_mut(ue_id) {
            ctx.amf_ue_ngap_id = Some(4242);
        }
        key_ue(&mut task, ue_id, 2, 2);
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();
        task.setup_one_pdu_session(ue_id, &setup_item_with_policy(12, None), gnb_ip)
            .await
            .expect("setup");
        while gtp_rx.try_recv().is_ok() {}
        let drbs = task.find_ue_context(ue_id).unwrap().pdu_sessions[&12]
            .drbs
            .clone();
        assert!(
            !drbs.is_empty(),
            "#605: the setup recorded the session's DRBs"
        );
        let ran_ue_ngap_id = task
            .find_ue_context(ue_id)
            .map(|c| c.ran_ue_ngap_id as u32)
            .expect("ran id");

        // QoS parameters carrying a `dl` QoS Monitoring Request, taken from an
        // encoded setup transfer so the extension is built by the real encoder.
        let mut setup =
            decode_setup_request_transfer(&setup_item_with_policy(12, None).transfer).unwrap();
        setup.qos_flows[0].qos_monitoring_request = Some(QmReq::Dl);
        let setup_asn: PDUSessionResourceSetupRequestTransfer =
            nextgsim_ngap::codec::decode_aper(&encode_setup_request_transfer(&setup).unwrap())
                .unwrap();
        let params = setup_asn
            .protocol_i_es
            .0
            .iter()
            .find_map(|e| match &e.value {
                PDUSessionResourceSetupRequestTransferProtocolIEs_EntryValue::Id_QosFlowSetupRequestList(l) => {
                    Some(l.0[0].qos_flow_level_qos_parameters.clone())
                }
                _ => None,
            })
            .unwrap();
        let transfer = nextgsim_ngap::codec::encode_aper(&PDUSessionResourceModifyRequestTransfer {
            protocol_i_es: PDUSessionResourceModifyRequestTransferProtocolIEs(vec![
                PDUSessionResourceModifyRequestTransferProtocolIEs_Entry {
                    id: ProtocolIE_ID(ID_QOS_FLOW_ADD_OR_MODIFY_REQUEST_LIST),
                    criticality: Criticality(Criticality::REJECT),
                    value: PDUSessionResourceModifyRequestTransferProtocolIEs_EntryValue::Id_QosFlowAddOrModifyRequestList(
                        QosFlowAddOrModifyRequestList(vec![QosFlowAddOrModifyRequestItem {
                            qos_flow_identifier: QosFlowIdentifier(2),
                            qos_flow_level_qos_parameters: Some(params),
                            e_rab_id: None,
                            ie_extensions: None,
                        }]),
                    ),
                },
                PDUSessionResourceModifyRequestTransferProtocolIEs_Entry {
                    id: ProtocolIE_ID(ID_QOS_FLOW_TO_RELEASE_LIST),
                    criticality: Criticality(Criticality::REJECT),
                    value: PDUSessionResourceModifyRequestTransferProtocolIEs_EntryValue::Id_QosFlowToReleaseList(
                        QosFlowListWithCause(
                            release
                                .iter()
                                .map(|&qfi| QosFlowWithCauseItem {
                                    qos_flow_identifier: QosFlowIdentifier(qfi),
                                    cause: Cause::Nas(CauseNas(CauseNas::NORMAL_RELEASE)),
                                    ie_extensions: None,
                                })
                                .collect(),
                        ),
                    ),
                },
            ]),
        })
        .expect("encode the modify transfer");

        task.handle_pdu_session_resource_modify(
            1,
            8,
            PduSessionResourceModifyRequestData {
                amf_ue_ngap_id: 4242,
                ran_ue_ngap_id,
                pdu_session_resource_modify_list: vec![PduSessionResourceModifyRequestItem {
                    pdu_session_id: 12,
                    nas_pdu: None,
                    transfer,
                }],
            },
        )
        .await;
        // #605: a modify rebuilds the session; its DRBs, which a later release
        // releases at the UE, are kept.
        assert_eq!(
            task.find_ue_context(ue_id).unwrap().pdu_sessions[&12].drbs,
            drbs
        );

        let mut modified = None;
        while let Ok(TaskMessage::Message(msg)) = gtp_rx.try_recv() {
            if let GtpMessage::SessionModify { resource, .. } = msg {
                modified = Some(resource);
            }
        }
        let mut response = None;
        while let Ok(msg) = sctp_rx.try_recv() {
            if let TaskMessage::Message(crate::tasks::SctpMessage::SendMessage { buffer, .. }) = msg
            {
                if let Ok(r) =
                    nextgsim_ngap::procedures::pdu_session_resource::decode_pdu_session_resource_modify_response(
                        buffer.data(),
                    )
                {
                    response = Some(r);
                }
            }
        }
        (modified.expect("the modify reaches the GTP task"), response)
    }

    /// Give a UE the AS security context an Initial Context Setup would install.
    fn key_ue(task: &mut NgapTask, ue_id: i32, ciphering_alg_id: u8, integrity_alg_id: u8) {
        let ctx = task.find_ue_context_mut(ue_id).expect("ue context");
        ctx.as_security = Some(AsSecurityContext {
            kgnb: [0x33; 32],
            k_rrc_enc: [0x01; 16],
            k_rrc_int: [0x02; 16],
            k_up_enc: [0x03; 16],
            k_up_int: [0x04; 16],
            ciphering_alg_id,
            integrity_alg_id,
        });
    }

    fn policy(
        integrity: nextgsim_ngap::procedures::transfer::UpProtectionPolicy,
        confidentiality: nextgsim_ngap::procedures::transfer::UpProtectionPolicy,
    ) -> nextgsim_ngap::procedures::transfer::UpSecurityPolicy {
        UpSecurityPolicy {
            integrity,
            confidentiality,
            max_integrity_protected_data_rate: None,
        }
    }

    /// #32, criterion 4: a `required` policy the gNB cannot satisfy fails the PDU
    /// session, with the cause TS 38.413 §9.3.1.2 gives for it — and it fails
    /// *before* any state is created.
    #[tokio::test]
    async fn a_required_up_policy_the_gnb_cannot_satisfy_refuses_the_session() {
        use nextgsim_ngap::procedures::transfer::{
            decode_setup_unsuccessful_transfer, UpProtectionPolicy,
        };
        let (mut task, _rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(21).await;
        // NIA0/NEA0 selected: neither protection is possible whatever the build.
        key_ue(&mut task, 21, 0, 0);
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();

        let item = setup_item_with_policy(
            1,
            Some(policy(
                UpProtectionPolicy::Required,
                UpProtectionPolicy::Preferred,
            )),
        );
        let err = task
            .setup_one_pdu_session(21, &item, gnb_ip)
            .await
            .expect_err("a required integrity policy with NIA0 must fail the session");
        assert_eq!(err.pdu_session_id, 1);
        assert_eq!(
            decode_setup_unsuccessful_transfer(&err.transfer).expect("a real cause"),
            NgSetupFailureCause::RadioNetwork(RadioNetworkCause::UpIntegrityProtectionNotPossible),
            "the SMF must be told WHICH protection was impossible, or it cannot relax \
             the right half of its policy"
        );
        assert!(
            task.find_ue_context(21)
                .is_some_and(|c| c.pdu_session_count() == 0),
            "a refused session must leave no PDU session behind"
        );

        // The confidentiality half yields the other cause.
        let item = setup_item_with_policy(
            2,
            Some(policy(
                UpProtectionPolicy::Preferred,
                UpProtectionPolicy::Required,
            )),
        );
        let err = task
            .setup_one_pdu_session(21, &item, gnb_ip)
            .await
            .expect_err("a required confidentiality policy with NEA0 must fail");
        assert_eq!(
            decode_setup_unsuccessful_transfer(&err.transfer).expect("a real cause"),
            NgSetupFailureCause::RadioNetwork(
                RadioNetworkCause::UpConfidentialityProtectionNotPossible
            )
        );
    }

    /// The positive control for the refusal above: a session the gNB CAN satisfy is
    /// established, and the SMF's policy is stored on it.
    ///
    /// Without this, a `setup_one_pdu_session` that refused every session carrying a
    /// `SecurityIndication` would pass the test above. `preferred` deliberately,
    /// because it is satisfiable in **both** feature arms — see
    /// `without_the_feature_a_required_policy_is_refused` for the other half.
    #[tokio::test]
    async fn a_satisfiable_policy_establishes_the_session_and_is_stored_on_it() {
        use nextgsim_ngap::procedures::transfer::UpProtectionPolicy;
        let (mut task, _rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(22).await;
        key_ue(&mut task, 22, 2, 2);
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();

        let requested = policy(UpProtectionPolicy::Preferred, UpProtectionPolicy::Preferred);
        let item = setup_item_with_policy(3, Some(requested));
        task.setup_one_pdu_session(22, &item, gnb_ip)
            .await
            .expect("a preferred policy never refuses");

        let session = task
            .find_ue_context(22)
            .and_then(|c| c.get_pdu_session(3).cloned())
            .expect("the session must be established");
        assert_eq!(
            (
                session.up_security_policy.integrity,
                session.up_security_policy.confidentiality
            ),
            (requested.integrity, requested.confidentiality),
            "the SMF's policy must reach the session context, not be discarded"
        );
        assert_eq!(
            session.up_security_policy.max_integrity_protected_data_rate,
            Some(MaxIntegrityProtectedDataRate::MaximumUeRate),
            "the conditional rate IE is present whenever integrity is wanted, and an \
             unsupplied one encodes as maximum-UE-rate rather than vanishing"
        );
        // Whether it is *applied* depends on the build; whether it was *asked for*
        // does not, which is why the two are separate fields.
        assert_eq!(
            session.up_security.integrity,
            cfg!(feature = "up-security"),
            "the decision must follow this build's capability"
        );
        assert_eq!(session.up_security.ciphering, cfg!(feature = "up-security"));
    }

    /// Without the `up-security` feature the gNB cannot protect a DRB, so a
    /// `required` policy is **refused** (TS 33.501 §6.6.1) rather than established
    /// unprotected.
    ///
    /// This does not take the default build's user plane down: `nextgcore`'s SMF
    /// sends `security_indication: None`, so the local `preferred` default applies
    /// and nothing is refused. Pinned here so that stays a checked fact rather than
    /// an assumption — if a core starts sending `required`, this is the test that
    /// says what happens.
    #[cfg(not(feature = "up-security"))]
    #[tokio::test]
    async fn without_the_feature_a_required_policy_is_refused() {
        use nextgsim_ngap::procedures::transfer::{
            decode_setup_unsuccessful_transfer, UpProtectionPolicy,
        };
        let (mut task, _rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(26).await;
        // Real algorithms: the only reason protection is impossible is the build.
        key_ue(&mut task, 26, 2, 2);
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();
        let item = setup_item_with_policy(
            7,
            Some(policy(
                UpProtectionPolicy::Required,
                UpProtectionPolicy::Preferred,
            )),
        );
        let err = task
            .setup_one_pdu_session(26, &item, gnb_ip)
            .await
            .expect_err("a build that cannot protect must not claim it did");
        assert_eq!(
            decode_setup_unsuccessful_transfer(&err.transfer).expect("a real cause"),
            NgSetupFailureCause::RadioNetwork(RadioNetworkCause::UpIntegrityProtectionNotPossible)
        );
    }

    /// With the feature on, the same `required` policy is satisfied and both
    /// protections are applied. The other half of the pair above: together they show
    /// the refusal follows the *capability* and not the policy.
    #[cfg(feature = "up-security")]
    #[tokio::test]
    async fn with_the_feature_a_required_policy_is_satisfied_and_both_protections_apply() {
        use nextgsim_ngap::procedures::transfer::UpProtectionPolicy;
        let (mut task, _rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(27).await;
        key_ue(&mut task, 27, 2, 2);
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();
        let item = setup_item_with_policy(
            8,
            Some(policy(
                UpProtectionPolicy::Required,
                UpProtectionPolicy::Required,
            )),
        );
        task.setup_one_pdu_session(27, &item, gnb_ip)
            .await
            .expect("NEA2/NIA2 with the feature on can satisfy a required policy");
        assert_eq!(
            task.find_ue_context(27)
                .and_then(|c| c.get_pdu_session(8))
                .map(|s| s.up_security),
            Some(DrbSecurityDecision {
                integrity: true,
                ciphering: true
            })
        );
    }

    /// A session the SMF sent no `SecurityIndication` for gets the locally configured
    /// policy, and is still established.
    #[tokio::test]
    async fn a_session_with_no_security_indication_gets_the_local_default() {
        let (mut task, _rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(23).await;
        key_ue(&mut task, 23, 2, 2);
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();

        task.setup_one_pdu_session(23, &setup_item_with_policy(4, None), gnb_ip)
            .await
            .expect("a session with no policy must still come up");
        assert_eq!(
            task.find_ue_context(23)
                .and_then(|c| c.get_pdu_session(4))
                .map(|s| s.up_security_policy),
            Some(UpSecurityPolicy::locally_configured_default()),
            "no SecurityIndication means the local policy, not an unprotected session"
        );
    }

    /// A `not-needed` integrity policy is honoured: nothing is protected, and the
    /// session comes up. Pinned separately from the resolver's own unit test because
    /// this is the path that reaches the RRC reconfiguration.
    #[tokio::test]
    async fn a_not_needed_integrity_policy_leaves_the_drb_without_a_mac_i() {
        use nextgsim_ngap::procedures::transfer::UpProtectionPolicy;
        let (mut task, _rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(24).await;
        key_ue(&mut task, 24, 2, 2);
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();

        let item = setup_item_with_policy(
            5,
            Some(policy(
                UpProtectionPolicy::NotNeeded,
                UpProtectionPolicy::Preferred,
            )),
        );
        task.setup_one_pdu_session(24, &item, gnb_ip)
            .await
            .expect("not-needed never refuses");
        let decision = task
            .find_ue_context(24)
            .and_then(|c| c.get_pdu_session(5))
            .map(|s| s.up_security)
            .expect("the session must exist");
        assert!(
            !decision.integrity,
            "a `not-needed` integrity policy must not append a MAC-I"
        );
    }

    /// A PDU Session Modify keeps the session's user-plane security policy.
    ///
    /// The Modify Request Transfer has no `SecurityIndication` (TS 38.413 §9.3.4.3),
    /// and the modify path rebuilds the session record — so without carrying the
    /// policy across, any QoS change would silently downgrade a protected session to
    /// the local default.
    #[tokio::test]
    async fn a_pdu_session_modify_keeps_the_sessions_security_policy() {
        use nextgsim_ngap::codec::generated::{
            PDUSessionResourceModifyRequestTransfer,
            PDUSessionResourceModifyRequestTransferProtocolIEs,
        };
        use nextgsim_ngap::procedures::pdu_session_resource::{
            PduSessionResourceModifyRequestData, PduSessionResourceModifyRequestItem,
        };
        use nextgsim_ngap::procedures::transfer::UpProtectionPolicy;

        let (mut task, _rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(30).await;
        key_ue(&mut task, 30, 2, 2);
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();
        // `not-needed` integrity: distinguishable from the local `preferred` default
        // in BOTH feature arms, which a `required` policy would not be.
        let requested = policy(UpProtectionPolicy::NotNeeded, UpProtectionPolicy::Preferred);
        task.setup_one_pdu_session(30, &setup_item_with_policy(11, Some(requested)), gnb_ip)
            .await
            .expect("setup");
        let ran_ue_ngap_id = task
            .find_ue_context(30)
            .map(|c| c.ran_ue_ngap_id as u32)
            .expect("ran id");

        // An empty container: every IE in the Modify Request Transfer is optional, so
        // this is a legal "nothing to change" modify and it still rebuilds the record.
        let transfer =
            nextgsim_ngap::codec::encode_aper(&PDUSessionResourceModifyRequestTransfer {
                protocol_i_es: PDUSessionResourceModifyRequestTransferProtocolIEs(vec![]),
            })
            .expect("encode an empty modify transfer");

        task.handle_pdu_session_resource_modify(
            1,
            8,
            PduSessionResourceModifyRequestData {
                amf_ue_ngap_id: 4242,
                ran_ue_ngap_id,
                pdu_session_resource_modify_list: vec![PduSessionResourceModifyRequestItem {
                    pdu_session_id: 11,
                    nas_pdu: None,
                    transfer,
                }],
            },
        )
        .await;

        let after = task
            .find_ue_context(30)
            .and_then(|c| c.get_pdu_session(11))
            .map(|s| s.up_security_policy)
            .expect("the session must survive the modify");
        assert_eq!(
            after.integrity,
            UpProtectionPolicy::NotNeeded,
            "a modify must not reset the session's policy to the local default"
        );
        assert_ne!(
            after.integrity,
            UpSecurityPolicy::locally_configured_default().integrity,
            "and the test must be able to tell the two apart"
        );
    }

    /// The Path Switch Request Acknowledge's policy is applied to the session, not
    /// only logged (TS 38.413 §9.3.4.10).
    #[tokio::test]
    async fn the_path_switch_acknowledges_policy_reaches_the_session() {
        use nextgsim_ngap::procedures::path_switch::SwitchedSessionItem;
        use nextgsim_ngap::procedures::transfer::UpProtectionPolicy;
        let (mut task, _rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(25).await;
        key_ue(&mut task, 25, 2, 2);
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();
        // Establish a session with NO policy, so the Acknowledge is the only source.
        task.setup_one_pdu_session(25, &setup_item_with_policy(6, None), gnb_ip)
            .await
            .expect("setup");
        let ran_ue_ngap_id = task
            .find_ue_context(25)
            .map(|c| c.ran_ue_ngap_id as u32)
            .expect("ran id");

        // `preferred`/`not-needed` so the Acknowledge is adopted in both feature arms;
        // the refusal path a `required` policy would take is covered separately.
        let switched = policy(UpProtectionPolicy::Preferred, UpProtectionPolicy::NotNeeded);
        task.handle_path_switch_request_acknowledge(
            1,
            8,
            PathSwitchRequestAcknowledgeData {
                ue_radio_capability_id: None,
                amf_ue_ngap_id: 4242,
                ran_ue_ngap_id,
                next_hop_chaining_count: 1,
                next_hop_nh: [0x77; 32],
                new_security_context: false,
                switched_sessions: vec![SwitchedSessionItem {
                    pdu_session_id: 6,
                    ul_tunnel: None,
                    security_indication: Some(switched),
                }],
            },
        )
        .await;

        let adopted = task
            .find_ue_context(25)
            .and_then(|c| c.get_pdu_session(6))
            .map(|s| s.up_security_policy)
            .expect("the session must still exist");
        assert_eq!(
            (adopted.integrity, adopted.confidentiality),
            (switched.integrity, switched.confidentiality),
            "the target gNB must adopt the policy the 5GC restated, or an Xn handover \
             silently drops user-plane protection"
        );
        assert_ne!(
            (adopted.integrity, adopted.confidentiality),
            (
                UpSecurityPolicy::locally_configured_default().integrity,
                UpSecurityPolicy::locally_configured_default().confidentiality
            ),
            "and the adopted policy must differ from the local default the session \
             started with, or this test could not tell the two apart"
        );
    }

    /// #32, criterion 3 and 6 on the gNB side: setting up a protected session both
    /// hands the RLS task the `K_UPenc`/`K_UPint` binding **and** tells the UE to
    /// protect, in the same procedure.
    ///
    /// Reads what the task actually sent on both channels rather than the decision it
    /// recorded: a `up_security` field set to `true` with nothing on either channel is
    /// exactly the failure this issue is about.
    #[cfg(feature = "up-security")]
    #[tokio::test]
    async fn a_protected_session_keys_the_rls_entity_and_signals_the_ue() {
        use nextgsim_ngap::procedures::transfer::UpProtectionPolicy;
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            decode_rrc_reconfiguration, drb_integrity_protection, DrbIntegrityProtection,
        };
        let (mut task, mut rrc_rx, _gtp_rx, mut rls_rx) = task_with_live_receivers(28).await;
        key_ue(&mut task, 28, 2, 2);
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();
        let item = setup_item_with_policy(
            9,
            Some(policy(
                UpProtectionPolicy::Required,
                UpProtectionPolicy::Required,
            )),
        );
        task.setup_one_pdu_session(28, &item, gnb_ip)
            .await
            .expect("setup");

        // 1. The RLS task was handed a binding for this DRB.
        let mut installed = None;
        while let Ok(msg) = rls_rx.try_recv() {
            if let TaskMessage::Message(crate::tasks::RlsMessage::InstallDrbSecurity {
                ue_id,
                psi,
                drb_id,
                security,
                reestablish,
            }) = msg
            {
                assert!(!reestablish);
                installed = Some((ue_id, psi, drb_id, security));
            }
        }
        let (ue_id, psi, drb_id, security) =
            installed.expect("the RLS task must be handed the DRB's user-plane keys");
        assert_eq!((ue_id, psi), (28, 9));
        assert_eq!(
            drb_id, 9,
            "the keys must name the DRB whose identity BEARER was derived from \
             (issue #44), not merely the session"
        );
        let security = security.expect("a protected DRB must carry a real binding");
        assert!(
            security.security.integrity_protected(),
            "a `required` integrity policy must install a MAC-I"
        );
        assert_eq!(
            security.security.ciphering_alg_id(),
            2,
            "and the negotiated NEA, not the null one"
        );
        assert_eq!(
            security.bearer, 8,
            "BEARER is the radio bearer identity minus one (TS 33.501 Annex D.3.1.2)"
        );
        assert_eq!(
            security.tx_direction,
            nextgsim_pdcp::DIRECTION_DOWNLINK,
            "a gNB transmits downlink; the wrong bit fails every MAC with no other symptom"
        );

        // 2. The RRCReconfiguration told the UE to protect the same DRB.
        let mut reconfig = None;
        while let Ok(msg) = rrc_rx.try_recv() {
            if let TaskMessage::Message(crate::tasks::RrcMessage::RrcReconfiguration {
                pdu, ..
            }) = msg
            {
                reconfig = Some(pdu);
            }
        }
        let pdu = reconfig.expect("the UE must be sent an RRCReconfiguration");
        let data = decode_rrc_reconfiguration(pdu.data()).expect("real UPER");
        let rbc: nextgsim_rrc::codec::generated::RadioBearerConfig =
            nextgsim_rrc::codec::decode_rrc(
                &data.radio_bearer_config.expect("a radio bearer config"),
            )
            .expect("decode the radio bearer config");
        assert_eq!(
            drb_integrity_protection(&rbc, 9),
            DrbIntegrityProtection::Enabled,
            "the UE must be TOLD to integrity-protect, or it never will"
        );
    }

    /// #325, TS 33.501 §6.11: after a re-establishment re-key the DRB that
    /// survives is re-keyed too. The RLS task is handed a binding on the new
    /// K_UPenc / K_UPint (derived from the new KgNB*), not left on the old keys
    /// the UE no longer uses.
    #[cfg(feature = "up-security")]
    #[tokio::test]
    async fn a_re_key_re_installs_the_surviving_drbs_keys() {
        use nextgsim_ngap::procedures::transfer::UpProtectionPolicy;
        let (mut task, _rrc_rx, _gtp_rx, mut rls_rx) = task_with_live_receivers(28).await;
        key_ue(&mut task, 28, 2, 2);
        let item = setup_item_with_policy(
            9,
            Some(policy(
                UpProtectionPolicy::Required,
                UpProtectionPolicy::Required,
            )),
        );
        task.setup_one_pdu_session(28, &item, "10.0.0.1".parse().unwrap())
            .await
            .expect("setup");
        while rls_rx.try_recv().is_ok() {}

        let new_kgnb = [0x5A; 32];
        task.rekey_as_context(28, new_kgnb, true).await;

        let mut installed = None;
        while let Ok(msg) = rls_rx.try_recv() {
            if let TaskMessage::Message(crate::tasks::RlsMessage::InstallDrbSecurity {
                ue_id: 28,
                psi: 9,
                security,
                reestablish,
                ..
            }) = msg
            {
                assert!(reestablish);
                installed = security;
            }
        }
        let installed = installed.expect("the surviving DRB is re-keyed");
        let fresh = AsSecurityContext::from_kgnb(new_kgnb, 2, 2);
        let expected = nextgsim_pdcp::UpSecurity::new(fresh.k_up_enc, fresh.k_up_int, 2, Some(2))
            .expect("legal ids");
        let (hdr, data) = ([0x80, 0x01], b"user plane");
        assert_eq!(
            installed
                .security
                .protect(1, 8, nextgsim_pdcp::DIRECTION_DOWNLINK, &hdr, data),
            expected.protect(1, 8, nextgsim_pdcp::DIRECTION_DOWNLINK, &hdr, data),
            "the binding runs on the K_UP keys of the new KgNB*"
        );
    }

    /// The negative half: an unprotected session installs nothing and signals
    /// nothing. Without this, a gNB that keyed and signalled unconditionally would
    /// pass the test above.
    #[cfg(feature = "up-security")]
    #[tokio::test]
    async fn a_not_needed_policy_neither_keys_integrity_nor_signals_it() {
        use nextgsim_ngap::procedures::transfer::UpProtectionPolicy;
        use nextgsim_rrc::procedures::rrc_reconfiguration::{
            decode_rrc_reconfiguration, drb_integrity_protection, DrbIntegrityProtection,
        };
        let (mut task, mut rrc_rx, _gtp_rx, mut rls_rx) = task_with_live_receivers(29).await;
        key_ue(&mut task, 29, 2, 2);
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();
        let item = setup_item_with_policy(
            10,
            Some(policy(
                UpProtectionPolicy::NotNeeded,
                UpProtectionPolicy::NotNeeded,
            )),
        );
        task.setup_one_pdu_session(29, &item, gnb_ip)
            .await
            .expect("setup");

        let mut integrity_installed = None;
        while let Ok(msg) = rls_rx.try_recv() {
            if let TaskMessage::Message(crate::tasks::RlsMessage::InstallDrbSecurity {
                security,
                ..
            }) = msg
            {
                integrity_installed =
                    Some(security.is_some_and(|s| s.security.integrity_protected()));
            }
        }
        assert_eq!(
            integrity_installed,
            Some(false),
            "a `not-needed` integrity policy must not install a MAC-I -- ciphering is \
             still installed, which is the stated cipheringDisabled ceiling"
        );

        let mut reconfig = None;
        while let Ok(msg) = rrc_rx.try_recv() {
            if let TaskMessage::Message(crate::tasks::RrcMessage::RrcReconfiguration {
                pdu, ..
            }) = msg
            {
                reconfig = Some(pdu);
            }
        }
        let data = decode_rrc_reconfiguration(reconfig.expect("a reconfiguration").data())
            .expect("real UPER");
        let rbc: nextgsim_rrc::codec::generated::RadioBearerConfig =
            nextgsim_rrc::codec::decode_rrc(
                &data.radio_bearer_config.expect("a radio bearer config"),
            )
            .expect("decode");
        assert_eq!(
            drb_integrity_protection(&rbc, 10),
            DrbIntegrityProtection::Disabled,
            "and the UE must not be told to protect a DRB the gNB will not verify"
        );
    }

    /// Criterion 4: a UE Context Release Request with no Command in reply must not leave
    /// the context in `Releasing` forever.
    #[tokio::test]
    async fn tngreloc_overall_expiry_releases_a_stuck_ue_context() {
        let (mut task, _sctp_rx) = task_with_ue(11).await;

        task.handle_ue_context_release_request(11, UeReleaseRequestCause::UserTriggered)
            .await;
        assert!(
            task.guard_timers
                .is_pending(GuardTimer::UeContextRelease { ue_id: 11 }),
            "sending the request must arm TNGRELOCoverall"
        );
        assert_eq!(
            task.find_ue_context(11).map(|c| c.state),
            Some(UeState::Releasing),
            "precondition: the context is waiting on the AMF"
        );

        let overall = Duration::from_secs(test_config().ngap_tngreloc_overall_secs);
        let base = Instant::now();
        task.process_expired_guard_timers(base).await;
        assert!(
            task.find_ue_context(11).is_some(),
            "it must not be released before the timer expires"
        );

        task.process_expired_guard_timers(base + overall).await;
        assert!(
            task.find_ue_context(11).is_none(),
            "on expiry the context is released locally, or it holds a RAN-UE-NGAP-ID \
             forever and the id space is finite"
        );
    }

    /// D440A (nextgsim#462): a task for UE `ue_id` whose config has the D440A
    /// paging grid (gNB 2's cell 0x20 at x = 120), its 6G channels in place, and
    /// `mode` as the D440A mode.
    #[cfg(feature = "demo-d440a-ai-paging")]
    #[allow(clippy::type_complexity)]
    async fn d440a_task(
        ue_id: i32,
        mode: fn() -> Option<String>,
    ) -> (
        NgapTask,
        GnbTaskBase,
        crate::tasks::GnbSixgReceivers,
        tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::SctpMessage>>,
    ) {
        let mut config = test_config();
        config.nwdaf_enabled = true;
        config.paging_grid = vec![nextgsim_common::config::PagingGridEntry {
            nci: 0x20,
            gnb_id_length: None,
            position: nextgsim_common::config::SimPosition { x: 120, y: 0, z: 0 },
        }];
        let (mut task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
        let sixg = task_base.init_6g_tasks(DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base.clone());
        task.d440a_mode = mode;
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 8, 8);
            ctx.state = AmfState::Ready;
        }
        task.create_ue_context(ue_id, 1).await.expect("ue context");
        if let Some(ctx) = task.find_ue_context_mut(ue_id) {
            ctx.amf_ue_ngap_id = Some(4242);
        }
        (task, task_base, sixg, sctp_rx)
    }

    /// The UE CONTEXT RELEASE COMMAND for `ue_id`, handled, and the Release
    /// Complete it put on the wire, decoded.
    #[cfg(feature = "demo-d440a-ai-paging")]
    async fn d440a_release(
        task: &mut NgapTask,
        ue_id: i32,
        sctp_rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::SctpMessage>>,
    ) -> (
        Vec<u8>,
        nextgsim_ngap::procedures::ue_context_release::UeContextReleaseCompleteData,
    ) {
        d440a_release_with(
            task,
            ue_id,
            sctp_rx,
            NgSetupFailureCause::Nas(NasCause::NormalRelease),
        )
        .await
    }

    /// [`d440a_release`] with the Release Command's `cause`.
    #[cfg(feature = "demo-d440a-ai-paging")]
    async fn d440a_release_with(
        task: &mut NgapTask,
        ue_id: i32,
        sctp_rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::SctpMessage>>,
        cause: NgSetupFailureCause,
    ) -> (
        Vec<u8>,
        nextgsim_ngap::procedures::ue_context_release::UeContextReleaseCompleteData,
    ) {
        use nextgsim_ngap::procedures::ue_context_release::{
            decode_ue_context_release_complete, UeContextReleaseCommandData, UeNgapIds,
        };
        let ctx = task.find_ue_context(ue_id).expect("ue");
        let ran_ue_ngap_id = ctx.ran_ue_ngap_id as u32;
        let amf_ue_ngap_id = ctx.amf_ue_ngap_id.expect("AMF UE NGAP ID") as u64;
        task.handle_ue_context_release_command(
            1,
            0,
            UeContextReleaseCommandData {
                ue_ngap_ids: UeNgapIds::Pair {
                    amf_ue_ngap_id,
                    ran_ue_ngap_id,
                },
                cause,
            },
        )
        .await;
        drain_sctp(sctp_rx)
            .into_iter()
            .find_map(|b| decode_ue_context_release_complete(&b).ok().map(|d| (b, d)))
            .expect("a UE CONTEXT RELEASE COMPLETE")
    }

    /// #462: in mode `ct` the release asks the real NWDAF task, which has the
    /// UE walking east from x = 20 at 5 m/s, and the Release Complete carries
    /// Information on Recommended Cells and RAN Nodes for Paging: this cell
    /// (visited, with its time stayed) then cell 0x20, this gNB (visited) then
    /// gNB 2 (TS 38.413 §9.3.1.71, §9.3.1.101).
    #[cfg(feature = "demo-d440a-ai-paging")]
    #[tokio::test]
    async fn a_predictor_mode_release_complete_carries_the_recommendation() {
        use crate::tasks::{NwdafMessage, Task};
        use nextgsim_ngap::procedures::ue_context_release::{
            RecommendedCell, RecommendedPagingInfo, RecommendedRanNode,
        };
        let (mut task, task_base, sixg, mut sctp_rx) = d440a_task(21, || Some("ct".into())).await;
        let mut nwdaf = crate::nwdaf::NwdafTask::new(task_base.clone());
        let nwdaf_rx = sixg.nwdaf_rx;
        let nwdaf_run = tokio::spawn(async move { nwdaf.run(nwdaf_rx).await });
        let tx = task_base.sixg.as_ref().unwrap().nwdaf_tx.clone();
        for i in 0..10 {
            tx.send(NwdafMessage::UeMeasurement {
                ue_id: 21,
                rsrp: Some(-40.0),
                rsrq: None,
                position: (20.0 + 5.0 * i as f32, 0.0, 0.0),
            })
            .await
            .unwrap();
            // Distinct record times: the NWDAF stamps each with the wall clock.
            tokio::time::sleep(Duration::from_millis(3)).await;
        }

        let (_, complete) = d440a_release(&mut task, 21, &mut sctp_rx).await;

        const PLMN: [u8; 3] = [0x00, 0xF1, 0x10];
        let info = complete.recommended_paging.expect("the IE");
        assert_eq!(
            info,
            RecommendedPagingInfo {
                cells: vec![
                    RecommendedCell {
                        plmn: PLMN,
                        nci: 0x10,
                        time_stayed_s: info.cells[0].time_stayed_s,
                    },
                    RecommendedCell {
                        plmn: PLMN,
                        nci: 0x20,
                        time_stayed_s: None,
                    },
                ],
                ran_nodes: vec![
                    RecommendedRanNode {
                        plmn: PLMN,
                        gnb_id: 1,
                        gnb_id_len: 32,
                    },
                    RecommendedRanNode {
                        plmn: PLMN,
                        gnb_id: 2,
                        gnb_id_len: 32,
                    },
                ],
            }
        );
        assert!(
            info.cells[0].time_stayed_s.is_some(),
            "visited: time stayed"
        );
        assert!(task.find_ue_context(21).is_none(), "released");
        nwdaf_run.abort();
    }

    /// #462: with the demo off and in mode `page-all` the NWDAF is not asked
    /// and the Release Complete is the two IDs only, byte for byte what it was
    /// before the IE was supported.
    #[cfg(feature = "demo-d440a-ai-paging")]
    #[tokio::test]
    async fn page_all_and_demo_off_send_the_release_complete_unchanged() {
        use nextgsim_ngap::procedures::ue_context_release::{
            encode_ue_context_release_complete, UeContextReleaseCompleteParams,
        };
        let modes: [fn() -> Option<String>; 2] = [|| None, || Some("page-all".into())];
        for (i, mode) in modes.into_iter().enumerate() {
            let ue = 30 + i as i32;
            let (mut task, _base, mut sixg, mut sctp_rx) = d440a_task(ue, mode).await;
            let ran = task.find_ue_context(ue).unwrap().ran_ue_ngap_id as u32;
            let (bytes, complete) = d440a_release(&mut task, ue, &mut sctp_rx).await;
            assert_eq!(complete.recommended_paging, None);
            let ids_only = encode_ue_context_release_complete(&UeContextReleaseCompleteParams {
                amf_ue_ngap_id: 4242,
                ran_ue_ngap_id: ran,
                recommended_paging: None,
            })
            .unwrap();
            assert_eq!(bytes, ids_only, "mode {i}");
            assert!(sixg.nwdaf_rx.try_recv().is_err(), "the NWDAF was not asked");
        }
    }

    /// #462: an NWDAF task that does not answer (here: not running) costs the
    /// release at most the timeout, and the Release Complete goes out without
    /// the IE, so the AMF pages as with no recommendation.
    #[cfg(feature = "demo-d440a-ai-paging")]
    #[tokio::test]
    async fn an_unanswered_recommendation_still_sends_the_release_complete() {
        let (mut task, _base, _sixg, mut sctp_rx) = d440a_task(40, || Some("lsq".into())).await;
        let bound = crate::nwdaf::d440a::RECOMMEND_TIMEOUT + Duration::from_secs(2);
        let (_, complete) = tokio::time::timeout(bound, d440a_release(&mut task, 40, &mut sctp_rx))
            .await
            .expect("the release is bounded by the recommendation timeout");
        assert_eq!(complete.recommended_paging, None);
    }

    /// #462 (#535 review): the source gNB's release after a handover (cause
    /// "successful handover" or "handover cancelled"), and a target's release
    /// after its preparation failed, are not a UE going idle,
    /// so the NWDAF is not asked and the Release Complete carries no IE.
    #[cfg(feature = "demo-d440a-ai-paging")]
    #[tokio::test]
    async fn a_release_after_a_handover_asks_for_no_recommendation() {
        use nextgsim_ngap::procedures::ng_setup::RadioNetworkCause;
        for (i, rn) in [
            RadioNetworkCause::SuccessfulHandover,
            RadioNetworkCause::HandoverCancelled,
            RadioNetworkCause::HoFailureInTarget5gcNgranNodeOrTargetSystem,
            RadioNetworkCause::TngrelocPrepExpiry,
        ]
        .into_iter()
        .enumerate()
        {
            let ue = 60 + i as i32;
            let (mut task, _base, mut sixg, mut sctp_rx) =
                d440a_task(ue, || Some("ct".into())).await;
            let (_, complete) = d440a_release_with(
                &mut task,
                ue,
                &mut sctp_rx,
                NgSetupFailureCause::RadioNetwork(rn),
            )
            .await;
            assert_eq!(complete.recommended_paging, None, "{rn:?}");
            assert!(
                sixg.nwdaf_rx.try_recv().is_err(),
                "{rn:?}: the NWDAF was not asked"
            );
        }
    }

    /// The D440A mode [`a_mode_switch_applies_from_the_next_release`] reads.
    /// Only that test touches it.
    #[cfg(feature = "demo-d440a-ai-paging")]
    static D440A_SWITCH_TEST_MODE: std::sync::Mutex<&str> = std::sync::Mutex::new("page-all");

    /// #462: the mode is read at every release, as `nr-cli ... demo
    /// d440a-ai-paging set mode=` needs: a release in `page-all` carries no IE,
    /// and after a switch to `last-served` the next release carries this gNB.
    #[cfg(feature = "demo-d440a-ai-paging")]
    #[tokio::test]
    async fn a_mode_switch_applies_from_the_next_release() {
        use crate::tasks::Task;
        let mode: fn() -> Option<String> =
            || Some(D440A_SWITCH_TEST_MODE.lock().unwrap().to_string());
        let (mut task, task_base, sixg, mut sctp_rx) = d440a_task(50, mode).await;
        let mut nwdaf = crate::nwdaf::NwdafTask::new(task_base.clone());
        let nwdaf_rx = sixg.nwdaf_rx;
        let nwdaf_run = tokio::spawn(async move { nwdaf.run(nwdaf_rx).await });
        task.create_ue_context(51, 1).await.expect("second ue");
        if let Some(ctx) = task.find_ue_context_mut(51) {
            ctx.amf_ue_ngap_id = Some(4243);
        }
        let (_, first) = d440a_release(&mut task, 50, &mut sctp_rx).await;
        assert_eq!(first.recommended_paging, None, "page-all");
        *D440A_SWITCH_TEST_MODE.lock().unwrap() = "last-served";
        let (_, second) = d440a_release(&mut task, 51, &mut sctp_rx).await;
        let info = second.recommended_paging.expect("the IE after the switch");
        assert_eq!(
            info.ran_nodes.iter().map(|n| n.gnb_id).collect::<Vec<_>>(),
            vec![1]
        );
        *D440A_SWITCH_TEST_MODE.lock().unwrap() = "page-all";
        nwdaf_run.abort();
    }

    /// The AMF answering must disarm the timer, or the expiry would later act on a
    /// ue_id that has been freed and possibly reused.
    #[tokio::test]
    async fn a_release_command_cancels_tngreloc_overall() {
        use nextgsim_ngap::procedures::ue_context_release::{
            UeContextReleaseCommandData, UeNgapIds,
        };
        let (mut task, _sctp_rx) = task_with_ue(12).await;

        task.handle_ue_context_release_request(12, UeReleaseRequestCause::UserTriggered)
            .await;
        assert!(task
            .guard_timers
            .is_pending(GuardTimer::UeContextRelease { ue_id: 12 }));

        let ran_ue_ngap_id = task
            .find_ue_context(12)
            .map(|c| c.ran_ue_ngap_id)
            .expect("ue context");
        task.handle_ue_context_release_command(
            1,
            0,
            UeContextReleaseCommandData {
                ue_ngap_ids: UeNgapIds::Pair {
                    amf_ue_ngap_id: 4242,
                    ran_ue_ngap_id: ran_ue_ngap_id as u32,
                },
                cause: NgSetupFailureCause::Nas(NasCause::NormalRelease),
            },
        )
        .await;
        assert!(
            !task
                .guard_timers
                .is_pending(GuardTimer::UeContextRelease { ue_id: 12 }),
            "the AMF answered, so the guard timer must be cancelled"
        );
    }

    /// Criterion 5: handover preparation that is never answered is cancelled, and
    /// cancelling means SENDING Handover Cancel (TS 38.413 §8.4.5) -- the AMF and target
    /// may hold resources that only the cancel releases.
    #[tokio::test]
    async fn tngreloc_prep_expiry_cancels_the_handover() {
        let (mut task, mut sctp_rx) = task_with_ue(13).await;
        let ran_ue_ngap_id = task
            .find_ue_context(13)
            .map(|c| c.ran_ue_ngap_id)
            .expect("ue context") as u32;

        let before = Instant::now();
        task.send_handover_required(
            crate::tasks::HandoverTrigger::default().cause,
            1,
            1,
            4242,
            ran_ue_ngap_id,
            &[0x00, 0xf1, 0x10],
            0x1234,
            &[0x00, 0x00, 0x01],
            &[0x00],
            // One session: PDUSessionResourceListHORqd is SIZE (1..256), so an empty
            // list is refused by the encoder since #212 -- this fixture used to put
            // exactly that undecodable message on the wire.
            &[PduSessionResourceHoRequiredItem {
                pdu_session_id: 5,
                handover_required_transfer: vec![0x00],
            }],
        )
        .await;
        assert!(
            task.guard_timers
                .is_pending(GuardTimer::HandoverPreparation { ue_id: 13 }),
            "sending Handover Required must arm TNGRELOCprep"
        );
        // Drain the Handover Required so the assertion below is about the cancel.
        while sctp_rx.try_recv().is_ok() {}

        let after = Instant::now();
        let prep = Duration::from_secs(test_config().ngap_tngreloc_prep_secs);
        // Timing from the timer's own deadline, not a later `Instant::now()`
        // (see `an_unanswered_ng_setup_is_reinitiated`).
        let deadline = task
            .guard_timers
            .deadline(GuardTimer::HandoverPreparation { ue_id: 13 })
            .expect("TNGRELOCprep is armed");
        assert!(
            deadline >= before + prep && deadline <= after + prep,
            "armed for TNGRELOCprep"
        );
        let base = deadline - prep;
        task.process_expired_guard_timers(base + prep - Duration::from_millis(1))
            .await;
        assert!(
            sctp_rx.try_recv().is_err(),
            "nothing may be sent before the timer expires"
        );

        task.process_expired_guard_timers(base + prep).await;
        let sent = sctp_rx.try_recv().expect("a Handover Cancel must be sent");
        let bytes = match sent {
            TaskMessage::Message(crate::tasks::SctpMessage::SendMessage { buffer, .. }) => {
                buffer.data().to_vec()
            }
            other => panic!("expected an NGAP PDU to the SCTP task, got {other:?}"),
        };
        let cancel = nextgsim_ngap::procedures::handover::decode_handover_cancel(&bytes)
            .expect("the PDU must decode as Handover Cancel");
        assert_eq!(cancel.amf_ue_ngap_id, 4242);
        assert_eq!(cancel.ran_ue_ngap_id, ran_ue_ngap_id);
        assert!(
            task.find_ue_context(13).is_some(),
            "the UE stays on the source cell: cancelling a handover does not release it"
        );
    }

    /// A Target-to-Source container carrying a decodable RRC HandoverCommand.
    fn executable_container() -> Vec<u8> {
        nextgsim_ngap::procedures::handover::encode_target_to_source_container(
            &nextgsim_rrc::procedures::handover_preparation::encode_rrc_handover_command(&[
                0x08, 0x10, 0x20, 0x30,
            ])
            .expect("encode the command"),
        )
        .expect("encode the container")
    }

    /// nextgsim#491: a source gNB whose UE 21 is on its way to cell 0x20, with
    /// the NKEF task beside it. Every way that handover can end must take the
    /// waiting entry with it.
    #[cfg(feature = "nextgsim-nkef")]
    struct OnItsWay {
        task: NgapTask,
        ran_ue_ngap_id: u32,
        _mode: crate::nkef::live::KnowledgeModeInTest,
    }

    #[cfg(feature = "nextgsim-nkef")]
    impl OnItsWay {
        const UE: i32 = 21;

        async fn new() -> Self {
            use crate::nkef::live;
            let mode = live::KnowledgeModeInTest::new("on");
            let config = GnbConfig {
                nkef_enabled: true,
                ..test_config()
            };
            let mut wiring = crate::wiring::GnbWiring::new(config, DEFAULT_CHANNEL_CAPACITY);
            let base = wiring.task_base();
            let sixg = wiring.sixg.take().expect("6G receivers");
            // Nobody reads the core inboxes; they only have to stay open.
            std::mem::forget(wiring);
            let mut nkef = crate::nkef::NkefTask::new(base.clone());
            tokio::spawn(async move { nkef.run(sixg.nkef_rx).await });

            let mut task = NgapTask::new(base);
            task.create_amf_context(1);
            if let Some(ctx) = task.find_amf_context_mut(1) {
                ctx.on_association_up(100, 8, 8);
                ctx.state = AmfState::Ready;
            }
            task.create_ue_context(Self::UE, 1)
                .await
                .expect("ue context");
            let ctx = task.find_ue_context_mut(Self::UE).unwrap();
            ctx.amf_ue_ngap_id = Some(4242);
            ctx.add_pdu_session(NgapPduSession {
                qos_flows: Vec::new(),
                psi: 5,
                qfi: Some(9),
                uplink_teid: 1,
                downlink_teid: 2,
                upf_address: "10.45.0.1".parse().unwrap(),
                up_security_policy: UpSecurityPolicy::locally_configured_default(),
                up_security: DrbSecurityDecision::default(),
                drbs: Vec::new(),
                drb_specs: Vec::new(),
            });
            let ran_ue_ngap_id = ctx.ran_ue_ngap_id as u32;
            let heartbeat = nextgsim_rls::RlsHeartbeat::with_position_m(0xAB, [70.0, 0.0, 0.0]);
            live::offer_heartbeat(&task.task_base, Self::UE, &heartbeat, -70);
            live::offer_event(
                &task.task_base,
                Self::UE,
                live::Event::A3Report {
                    serving_dbm: -70,
                    neighbours: vec![(32, -50)],
                },
            );
            let mut this = Self {
                task,
                ran_ue_ngap_id,
                _mode: mode,
            };
            this.prepare().await;
            this.command(executable_container()).await;
            this.boundary("count=0 pending=1 not_derived=0 last_reason=none")
                .await;
            this
        }

        async fn prepare(&mut self) {
            assert!(
                self.task
                    .initiate_handover(HandoverInitiation {
                        ue_id: Self::UE,
                        target_gnb_id: 2,
                        target_tac: 1,
                        target_plmn: None,
                        target_cell_identity: 0x20,
                        ue_nr_capability: Some(vec![0xCA]),
                        time_in_source_cell_s: 1,
                        trigger: Default::default(),
                    })
                    .await
            );
        }

        async fn command(&mut self, container: Vec<u8>) {
            let command = HandoverCommandData {
                amf_ue_ngap_id: 4242,
                ran_ue_ngap_id: self.ran_ue_ngap_id,
                handover_type: HandoverTypeValue::Intra5gs,
                target_to_source_transparent_container: container,
                pdu_session_resource_handover_list: None,
                pdu_session_resource_to_release_list: None,
            };
            self.task.handle_handover_command(1, 0, command).await;
        }

        async fn release(&mut self, cause: NgSetupFailureCause) {
            use nextgsim_ngap::procedures::ue_context_release::{
                UeContextReleaseCommandData, UeNgapIds,
            };
            let command = UeContextReleaseCommandData {
                ue_ngap_ids: UeNgapIds::Pair {
                    amf_ue_ngap_id: 4242,
                    ran_ue_ngap_id: self.ran_ue_ngap_id,
                },
                cause,
            };
            self.task
                .handle_ue_context_release_command(1, 0, command)
                .await;
        }

        /// `nkef-boundary` now, which has to begin with `wanted`.
        async fn boundary(&self, wanted: &str) -> String {
            let (reply, answer) = tokio::sync::oneshot::channel();
            let ask = crate::nkef::cli::Ask::Boundary;
            let sixg = self.task.task_base.sixg.as_ref().unwrap();
            sixg.nkef_tx
                .send(crate::tasks::NkefMessage::Knowledge { ask, reply })
                .await
                .unwrap();
            let told = answer.await.unwrap().unwrap();
            assert!(
                told.starts_with(&format!("NKEF boundary {wanted} ")),
                "{told}"
            );
            told
        }
    }

    #[cfg(feature = "nextgsim-nkef")]
    #[tokio::test]
    async fn a_successful_handover_gives_its_boundary() {
        let mut h = OnItsWay::new().await;
        h.release(NgSetupFailureCause::RadioNetwork(
            RadioNetworkCause::SuccessfulHandover,
        ))
        .await;
        let told = h
            .boundary("count=1 pending=0 not_derived=0 last_reason=none")
            .await;
        assert!(told.contains(" ue=21 x=70.000 "), "{told}");
    }

    #[cfg(feature = "nextgsim-nkef")]
    #[tokio::test]
    async fn a_handover_that_ends_another_way_leaves_nothing_waiting() {
        let ended = |reason: &str| format!("count=0 pending=0 not_derived=1 last_reason={reason}");

        // Released for another reason.
        let mut h = OnItsWay::new().await;
        h.release(NgSetupFailureCause::Nas(NasCause::NormalRelease))
            .await;
        h.boundary(&ended("other-cause")).await;

        // NG Reset.
        let mut h = OnItsWay::new().await;
        let reset = nextgsim_ngap::procedures::ng_reset::NgResetData {
            cause: None,
            scope: NgResetScope::All,
        };
        h.task.handle_ng_reset(1, 0, reset).await;
        h.boundary(&ended("other-cause")).await;

        // The association with the AMF is lost.
        let mut h = OnItsWay::new().await;
        h.task.handle_association_down(1).await;
        h.boundary(&ended("other-cause")).await;

        // The UE comes back.
        let mut h = OnItsWay::new().await;
        h.task.handle_ue_reestablished(OnItsWay::UE).await;
        h.boundary(&ended("cancelled")).await;

        // TNGRELOCoverall expires, and the AMF releases the UE for it.
        let mut h = OnItsWay::new().await;
        let later = Instant::now() + Duration::from_secs(3_600);
        h.task.process_expired_guard_timers(later).await;
        h.release(NgSetupFailureCause::RadioNetwork(
            RadioNetworkCause::TngrelocOverallExpiry,
        ))
        .await;
        h.boundary(&ended("other-cause")).await;

        // It expires, and the AMF does not answer either.
        let mut h = OnItsWay::new().await;
        for hours in [1, 2] {
            let later = Instant::now() + Duration::from_secs(3_600 * hours);
            h.task.process_expired_guard_timers(later).await;
        }
        h.boundary(&ended("other-cause")).await;
    }

    /// A second handover of a UE whose first one still waits: one entry, and it
    /// ends like any other.
    #[cfg(feature = "nextgsim-nkef")]
    #[tokio::test]
    async fn a_second_handover_command_replaces_the_first() {
        let mut h = OnItsWay::new().await;
        h.prepare().await;
        h.command(executable_container()).await;
        h.boundary("count=0 pending=1 not_derived=1 last_reason=replaced")
            .await;
        // The third cannot be executed: HANDOVER CANCEL takes it back.
        h.prepare().await;
        h.command(vec![0x00]).await;
        h.boundary("count=0 pending=0 not_derived=3 last_reason=cancelled")
            .await;
    }

    /// nextgsim#491: the target tells NKEF of an arrival it told the AMF of, and
    /// of no other.
    #[cfg(feature = "nextgsim-nkef")]
    #[tokio::test]
    async fn an_arrival_reaches_the_knowledge_demo() {
        use crate::nkef::live;
        let _mode = live::KnowledgeModeInTest::new("on");
        let config = GnbConfig {
            nkef_enabled: true,
            ..test_config()
        };
        let mut wiring = crate::wiring::GnbWiring::new(config, DEFAULT_CHANNEL_CAPACITY);
        let mut sixg = wiring.sixg.take().expect("6G receivers");
        let mut task = NgapTask::new(wiring.task_base());
        task.create_amf_context(1);
        for ue_id in [1, 2] {
            task.create_ue_context(ue_id, 1).await.expect("ue context");
        }
        task.find_ue_context_mut(1).unwrap().amf_ue_ngap_id = Some(4242);
        for ue_id in [1, 2, 3] {
            task.handle_handover_access_completed(ue_id).await;
        }
        let mut arrived = Vec::new();
        while let Ok(TaskMessage::Message(message)) = sixg.nkef_rx.try_recv() {
            if let crate::tasks::NkefMessage::Saw {
                ue_id,
                event: live::Event::Arrived,
                ..
            } = message
            {
                arrived.push(ue_id);
            }
        }
        assert_eq!(arrived, [1]);
    }

    /// The receivers a [`handed_over`] task keeps alive.
    struct HandedOver {
        sctp_rx: tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::SctpMessage>>,
        rrc_rx: tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::RrcMessage>>,
        ran_ue_ngap_id: u32,
        before: Instant,
        after: Instant,
    }

    /// A task with UE `ue_id` whose handover preparation was answered by a
    /// HANDOVER COMMAND carrying `container`, the SCTP queue drained, and the
    /// instants bracketing the command. The RRC receiver stays alive, so the
    /// command can be forwarded to the UE.
    async fn handed_over_with(ue_id: i32, container: Vec<u8>) -> (NgapTask, HandedOver) {
        let (task_base, _app_rx, _ngap_rx, rrc_rx, _gtp_rx, _rls_rx, mut sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 8, 8);
            ctx.state = AmfState::Ready;
        }
        task.create_ue_context(ue_id, 1).await.expect("ue context");
        if let Some(ctx) = task.find_ue_context_mut(ue_id) {
            ctx.amf_ue_ngap_id = Some(4242);
        }
        let ran_ue_ngap_id = task
            .find_ue_context(ue_id)
            .map(|c| c.ran_ue_ngap_id)
            .expect("ue context") as u32;
        task.send_handover_required(
            crate::tasks::HandoverTrigger::default().cause,
            1,
            1,
            4242,
            ran_ue_ngap_id,
            &[0x00, 0xf1, 0x10],
            0x1234,
            &[0x00, 0x00, 0x01],
            &[0x00],
            &[PduSessionResourceHoRequiredItem {
                pdu_session_id: 5,
                handover_required_transfer: vec![0x00],
            }],
        )
        .await;
        while sctp_rx.try_recv().is_ok() {}

        let before = Instant::now();
        task.handle_handover_command(
            1,
            0,
            HandoverCommandData {
                amf_ue_ngap_id: 4242,
                ran_ue_ngap_id,
                handover_type: HandoverTypeValue::Intra5gs,
                target_to_source_transparent_container: container,
                pdu_session_resource_handover_list: None,
                pdu_session_resource_to_release_list: None,
            },
        )
        .await;
        let after = Instant::now();
        (
            task,
            HandedOver {
                sctp_rx,
                rrc_rx,
                ran_ue_ngap_id,
                before,
                after,
            },
        )
    }

    /// [`handed_over_with`] an executable command, the SCTP queue drained.
    async fn handed_over(
        ue_id: i32,
    ) -> (
        NgapTask,
        tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::SctpMessage>>,
        u32,
        Instant,
        Instant,
    ) {
        let (task, mut h) = handed_over_with(ue_id, executable_container()).await;
        while h.sctp_rx.try_recv().is_ok() {}
        // The RRC receiver is leaked so the channel stays open for the test's
        // life: a closed RRC channel is itself a command that could not be
        // forwarded.
        std::mem::forget(h.rrc_rx);
        (task, h.sctp_rx, h.ran_ue_ngap_id, h.before, h.after)
    }

    /// The NGAP PDU bytes of the next message to the SCTP task, if any.
    fn next_sctp_pdu(
        sctp_rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::SctpMessage>>,
    ) -> Option<Vec<u8>> {
        match sctp_rx.try_recv().ok()? {
            TaskMessage::Message(crate::tasks::SctpMessage::SendMessage { buffer, .. }) => {
                Some(buffer.data().to_vec())
            }
            other => panic!("expected an NGAP PDU to the SCTP task, got {other:?}"),
        }
    }

    /// A Handover Command disarms TNGRELOCprep, so a completed handover cannot later be
    /// cancelled by its own guard timer.
    #[tokio::test]
    async fn a_handover_command_cancels_tngreloc_prep() {
        let (mut task, mut sctp_rx, _, _, _) = handed_over(14).await;
        assert!(
            !task
                .guard_timers
                .is_pending(GuardTimer::HandoverPreparation { ue_id: 14 }),
            "preparation completed, so its guard timer must be cancelled"
        );

        // And no Handover Cancel is produced later (TNGRELOCoverall does fire;
        // what it sends is a UE Context Release Request, not a cancel).
        task.process_expired_guard_timers(Instant::now() + Duration::from_secs(3600))
            .await;
        while let Some(bytes) = next_sctp_pdu(&mut sctp_rx) {
            assert!(
                nextgsim_ngap::procedures::handover::decode_handover_cancel(&bytes).is_err(),
                "a completed handover must never be cancelled by its own guard timer"
            );
        }
    }

    /// #538, TS 38.413 §8.4.1.2: the HANDOVER COMMAND starts TNGRELOCoverall at the
    /// source. When it expires with no UE Context Release Command, §8.3.3.4: the
    /// source requests the AMF to release the UE context, cause "TNGRELOCoverall
    /// expiry", and not before.
    #[tokio::test]
    async fn tngreloc_overall_from_the_handover_command_requests_the_release() {
        let (mut task, mut sctp_rx, ran_ue_ngap_id, before, after) = handed_over(15).await;
        let overall = Duration::from_secs(test_config().ngap_tngreloc_overall_secs);
        let deadline = task
            .guard_timers
            .deadline(GuardTimer::HandoverOverall { ue_id: 15 })
            .expect("the HANDOVER COMMAND must start TNGRELOCoverall");
        assert!(
            deadline >= before + overall && deadline <= after + overall,
            "armed for TNGRELOCoverall from the command"
        );

        task.process_expired_guard_timers(deadline - Duration::from_millis(1))
            .await;
        assert!(
            next_sctp_pdu(&mut sctp_rx).is_none(),
            "nothing may be sent before TNGRELOCoverall expires"
        );

        task.process_expired_guard_timers(deadline).await;
        let bytes = next_sctp_pdu(&mut sctp_rx).expect("a UE Context Release Request");
        let req = nextgsim_ngap::procedures::ue_context_release::decode_ue_context_release_request(
            &bytes,
        )
        .expect("the PDU must decode as UE Context Release Request");
        assert_eq!(req.amf_ue_ngap_id, 4242);
        assert_eq!(req.ran_ue_ngap_id, ran_ue_ngap_id);
        assert!(
            matches!(
                req.cause,
                NgSetupFailureCause::RadioNetwork(RadioNetworkCause::TngrelocOverallExpiry)
            ),
            "cause must be tNGRELOCoverall-expiry, got {:?}",
            req.cause
        );
        assert_eq!(
            task.find_ue_context(15).map(|c| c.state),
            Some(crate::ngap::UeState::Releasing),
            "the context now waits on the AMF's UE Context Release Command"
        );
        assert!(
            task.guard_timers
                .is_pending(GuardTimer::UeContextRelease { ue_id: 15 }),
            "and that wait is itself guarded"
        );
    }

    /// #538, §8.3.3.4: the AMF's UE Context Release Command (the handover
    /// completed at the target) stops TNGRELOCoverall, so nothing more is asked.
    #[tokio::test]
    async fn a_release_command_after_the_handover_stops_tngreloc_overall() {
        use nextgsim_ngap::procedures::ue_context_release::{
            UeContextReleaseCommandData, UeNgapIds,
        };
        let (mut task, mut sctp_rx, ran_ue_ngap_id, _, _) = handed_over(16).await;
        assert!(task
            .guard_timers
            .is_pending(GuardTimer::HandoverOverall { ue_id: 16 }));
        task.handle_ue_context_release_command(
            1,
            0,
            UeContextReleaseCommandData {
                ue_ngap_ids: UeNgapIds::Pair {
                    amf_ue_ngap_id: 4242,
                    ran_ue_ngap_id,
                },
                cause: NgSetupFailureCause::RadioNetwork(RadioNetworkCause::SuccessfulHandover),
            },
        )
        .await;
        assert!(!task
            .guard_timers
            .is_pending(GuardTimer::HandoverOverall { ue_id: 16 }));
        while sctp_rx.try_recv().is_ok() {}
        task.process_expired_guard_timers(Instant::now() + Duration::from_secs(3600))
            .await;
        while let Some(bytes) = next_sctp_pdu(&mut sctp_rx) {
            assert!(
                nextgsim_ngap::procedures::ue_context_release::decode_ue_context_release_request(
                    &bytes
                )
                .is_err(),
                "a released UE must not be asked to be released again"
            );
        }
    }

    /// #538, §8.3.3.4: a UE that returns to the source (RRC re-establishment
    /// committed here) stops TNGRELOCoverall and stays served. The handover is
    /// cancelled, once (#1073, TS 23.502 §4.11.1.2.3).
    #[tokio::test]
    async fn a_ue_returning_by_reestablishment_stops_tngreloc_overall() {
        let (mut task, mut sctp_rx, ran_ue_ngap_id, _, _) = handed_over(17).await;
        task.handle_ue_reestablished(17).await;
        assert!(!task
            .guard_timers
            .is_pending(GuardTimer::HandoverOverall { ue_id: 17 }));
        let bytes = next_sctp_pdu(&mut sctp_rx).expect("a Handover Cancel");
        let cancel = nextgsim_ngap::procedures::handover::decode_handover_cancel(&bytes)
            .expect("the PDU must decode as Handover Cancel");
        assert_eq!(cancel.amf_ue_ngap_id, 4242);
        assert_eq!(cancel.ran_ue_ngap_id, ran_ue_ngap_id);
        assert!(
            matches!(
                cancel.cause,
                NgSetupFailureCause::RadioNetwork(RadioNetworkCause::HandoverCancelled)
            ),
            "{:?}",
            cancel.cause
        );
        // A PDU session request of the AMF waits for the acknowledge, as after any cancel.
        assert!(task
            .guard_timers
            .is_pending(GuardTimer::HandoverCancelAck { ue_id: 17 }));
        // The next re-establishment is of no handover.
        task.handle_ue_reestablished(17).await;
        assert!(next_sctp_pdu(&mut sctp_rx).is_none());
        task.process_expired_guard_timers(Instant::now() + Duration::from_secs(3600))
            .await;
        assert!(
            next_sctp_pdu(&mut sctp_rx).is_none(),
            "a UE served here again is not released"
        );
        assert!(task.find_ue_context(17).is_some());
    }

    /// #560 review, MAJOR 1: a HANDOVER COMMAND whose container holds no
    /// decodable RRC HandoverCommand cannot be executed, so the UE stays. No
    /// TNGRELOCoverall is armed (its expiry would release a UE that never left);
    /// the prepared handover is cancelled instead (TS 38.413 §8.4.5.1), and
    /// the UE context stays.
    #[tokio::test]
    async fn an_unexecutable_handover_command_is_cancelled_not_guarded() {
        for container in [Vec::new(), vec![0x01, 0x02]] {
            let (mut task, mut h) = handed_over_with(18, container).await;
            assert!(
                !task
                    .guard_timers
                    .is_pending(GuardTimer::HandoverOverall { ue_id: 18 }),
                "no TNGRELOCoverall for a handover the UE was never told of"
            );
            assert!(h.rrc_rx.try_recv().is_err(), "the UE is sent nothing");
            let bytes = next_sctp_pdu(&mut h.sctp_rx).expect("a Handover Cancel");
            let cancel = nextgsim_ngap::procedures::handover::decode_handover_cancel(&bytes)
                .expect("the PDU must decode as Handover Cancel");
            assert_eq!(cancel.amf_ue_ngap_id, 4242);
            assert_eq!(cancel.ran_ue_ngap_id, h.ran_ue_ngap_id);
            assert!(
                matches!(
                    cancel.cause,
                    NgSetupFailureCause::RadioNetwork(
                        RadioNetworkCause::HoFailureInTarget5gcNgranNodeOrTargetSystem
                    )
                ),
                "{:?}",
                cancel.cause
            );
            task.process_expired_guard_timers(Instant::now() + Duration::from_secs(3600))
                .await;
            assert!(
                next_sctp_pdu(&mut h.sctp_rx).is_none(),
                "and no UE Context Release Request later"
            );
            assert!(task.find_ue_context(18).is_some(), "the UE is still served");
        }
    }

    /// #560 review, MAJOR 1: the RRC channel being closed is a command that
    /// could not be forwarded either: cancelled, not guarded.
    #[tokio::test]
    async fn a_handover_command_rrc_cannot_take_is_cancelled_not_guarded() {
        let (mut task, mut sctp_rx) = task_with_ue(19).await; // RRC receiver dropped
        let ran_ue_ngap_id = task
            .find_ue_context(19)
            .map(|c| c.ran_ue_ngap_id)
            .expect("ue context") as u32;
        task.guard_timers.start(
            Instant::now(),
            Duration::from_secs(10),
            GuardTimer::HandoverPreparation { ue_id: 19 },
        );
        task.handle_handover_command(
            1,
            0,
            HandoverCommandData {
                amf_ue_ngap_id: 4242,
                ran_ue_ngap_id,
                handover_type: HandoverTypeValue::Intra5gs,
                target_to_source_transparent_container: executable_container(),
                pdu_session_resource_handover_list: None,
                pdu_session_resource_to_release_list: None,
            },
        )
        .await;
        assert!(!task
            .guard_timers
            .is_pending(GuardTimer::HandoverOverall { ue_id: 19 }));
        let bytes = next_sctp_pdu(&mut sctp_rx).expect("a Handover Cancel");
        let cancel = nextgsim_ngap::procedures::handover::decode_handover_cancel(&bytes)
            .expect("the PDU must decode as Handover Cancel");
        // #570: the target's command was executable; the fault is this gNB's.
        assert!(
            matches!(
                cancel.cause,
                NgSetupFailureCause::RadioNetwork(RadioNetworkCause::Unspecified)
            ),
            "a closed RRC channel is not the target's failure: {:?}",
            cancel.cause
        );
    }

    /// What [`commanded`] leaves behind for the assertions.
    struct Commanded {
        sctp_rx: tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::SctpMessage>>,
        gtp_rx: tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::GtpMessage>>,
        agent_rx: tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::AgentMessage>>,
        _rrc_rx: Option<tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::RrcMessage>>>,
    }

    /// #570: UE `ue_id` with an agent intent `ho-570` whose handover preparation
    /// is answered by a HANDOVER COMMAND carrying `container` and listing PDU
    /// session 5 in its PDU Session Resource to Release List. `rrc_open: false`
    /// closes the RRC channel first. The GTP and Agent receivers stay alive.
    async fn commanded(ue_id: i32, container: Vec<u8>, rrc_open: bool) -> (NgapTask, Commanded) {
        use nextgsim_ngap::procedures::handover::PduSessionResourceToReleaseHoCmdItem;
        let (mut task_base, _app_rx, _ngap_rx, rrc_rx, gtp_rx, _rls_rx, sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let sixg = task_base.init_6g_tasks(DEFAULT_CHANNEL_CAPACITY);
        let rrc_rx = rrc_open.then_some(rrc_rx);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 8, 8);
            ctx.state = AmfState::Ready;
        }
        task.create_ue_context(ue_id, 1).await.expect("ue context");
        if let Some(ctx) = task.find_ue_context_mut(ue_id) {
            ctx.amf_ue_ngap_id = Some(4242);
        }
        let ran_ue_ngap_id = task
            .find_ue_context(ue_id)
            .map(|c| c.ran_ue_ngap_id)
            .expect("ue context") as u32;
        task.agent_handover_intents
            .insert(ue_id, "ho-570".to_string());
        task.guard_timers.start(
            Instant::now(),
            Duration::from_secs(10),
            GuardTimer::HandoverPreparation { ue_id },
        );
        task.handle_handover_command(
            1,
            0,
            HandoverCommandData {
                amf_ue_ngap_id: 4242,
                ran_ue_ngap_id,
                handover_type: HandoverTypeValue::Intra5gs,
                target_to_source_transparent_container: container,
                pdu_session_resource_handover_list: None,
                pdu_session_resource_to_release_list: Some(vec![
                    PduSessionResourceToReleaseHoCmdItem {
                        pdu_session_id: 5,
                        handover_preparation_unsuccessful_transfer: vec![0x00],
                    },
                ]),
            },
        )
        .await;
        (
            task,
            Commanded {
                sctp_rx,
                gtp_rx,
                agent_rx: sixg.agent_rx,
                _rrc_rx: rrc_rx,
            },
        )
    }

    /// The ActuationResult the Agent task was sent, as `(intent, success,
    /// signalled, detail)`.
    fn actuation(
        agent_rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::AgentMessage>>,
    ) -> (String, bool, bool, String) {
        loop {
            match agent_rx.try_recv() {
                Ok(TaskMessage::Message(crate::tasks::AgentMessage::ActuationResult {
                    intent_id,
                    success,
                    signalled,
                    detail,
                    ..
                })) => return (intent_id, success, signalled, detail),
                Ok(_) => continue,
                Err(e) => panic!("no ActuationResult was sent to the Agent task: {e:?}"),
            }
        }
    }

    /// #570, TS 38.413 §8.4.1.2: the to-release list names the sessions "that
    /// could not be admitted in the target". When the source executes the
    /// command those sessions end, and D446A is told the actuation succeeded.
    #[tokio::test]
    async fn an_executed_handover_command_releases_the_sessions_the_target_refused() {
        let (_task, mut c) = commanded(22, executable_container(), true).await;
        assert!(
            next_sctp_pdu(&mut c.sctp_rx).is_none(),
            "nothing is cancelled"
        );
        match c.gtp_rx.try_recv() {
            Ok(TaskMessage::Message(crate::tasks::GtpMessage::SessionRelease { ue_id, psi })) => {
                assert_eq!((ue_id, psi), (22, 5));
            }
            other => panic!("expected the release of PDU session 5, got {other:?}"),
        }
        let (intent, success, signalled, detail) = actuation(&mut c.agent_rx);
        assert_eq!(intent, "ho-570");
        assert!(success && signalled, "{detail}");
    }

    /// #570: a HANDOVER COMMAND answered with HANDOVER CANCEL leaves the UE on
    /// the source, so it keeps every PDU session, those the target refused
    /// included. D446A learns of a final failure, not a success, and only after
    /// the cancel decision. Both refusal paths: an undecodable container (cause
    /// ho-failure-in-target...) and a closed RRC channel (cause unspecified).
    #[tokio::test]
    async fn a_cancelled_handover_command_keeps_every_session() {
        for (ue_id, container, rrc_open, want) in [
            (
                23,
                Vec::new(),
                true,
                RadioNetworkCause::HoFailureInTarget5gcNgranNodeOrTargetSystem,
            ),
            (
                24,
                executable_container(),
                false,
                RadioNetworkCause::Unspecified,
            ),
        ] {
            let (task, mut c) = commanded(ue_id, container, rrc_open).await;
            let bytes = next_sctp_pdu(&mut c.sctp_rx).expect("a Handover Cancel");
            let cancel = nextgsim_ngap::procedures::handover::decode_handover_cancel(&bytes)
                .expect("the PDU must decode as Handover Cancel");
            assert_eq!(
                cancel.cause,
                NgSetupFailureCause::RadioNetwork(want),
                "UE[{ue_id}]: the cancel cause names the path"
            );
            assert!(
                matches!(
                    c.gtp_rx.try_recv(),
                    Err(tokio::sync::mpsc::error::TryRecvError::Empty)
                ),
                "UE[{ue_id}] stays here, so no PDU session may be released"
            );
            let (intent, success, signalled, detail) = actuation(&mut c.agent_rx);
            assert_eq!(intent, "ho-570");
            assert!(!success, "a cancelled handover is not a success: {detail}");
            assert!(signalled, "the preparation reached the network: final");
            assert!(detail.ends_with("HANDOVER CANCEL sent"), "{detail}");
            assert!(task.find_ue_context(ue_id).is_some());
        }
    }

    /// #560 review, MAJOR 2a: a UE whose release is already requested (for
    /// example on radio link failure after the command) is not asked to be
    /// released a second time when TNGRELOCoverall expires.
    #[tokio::test]
    async fn tngreloc_overall_expiry_during_a_requested_release_sends_nothing_more() {
        let (mut task, mut sctp_rx, _, _, _) = handed_over(20).await;
        task.handle_ue_context_release_request(20, UeReleaseRequestCause::RadioLinkFailure)
            .await;
        let first = next_sctp_pdu(&mut sctp_rx).expect("the RLF release request");
        assert!(
            nextgsim_ngap::procedures::ue_context_release::decode_ue_context_release_request(
                &first
            )
            .is_ok()
        );
        assert_eq!(
            task.find_ue_context(20).map(|c| c.state),
            Some(crate::ngap::UeState::Releasing)
        );
        let deadline = task
            .guard_timers
            .deadline(GuardTimer::HandoverOverall { ue_id: 20 })
            .expect("TNGRELOCoverall still pending");
        // Only TNGRELOCoverall: the release guard (same duration) is cancelled so
        // its own local release does not mask the assertion.
        task.guard_timers
            .cancel(GuardTimer::UeContextRelease { ue_id: 20 });
        task.process_expired_guard_timers(deadline).await;
        assert!(
            next_sctp_pdu(&mut sctp_rx).is_none(),
            "no second UE Context Release Request"
        );
        assert!(task.find_ue_context(20).is_some());
    }

    /// #560 review, MAJOR 2b: a context released locally after the command
    /// takes its TNGRELOCoverall with it. A new UE on the same (reused) ue_id
    /// does not inherit the stale expiry.
    #[tokio::test]
    async fn a_reused_ue_id_does_not_inherit_a_stale_tngreloc_overall() {
        let (mut task, mut sctp_rx, _, _, _) = handed_over(21).await;
        let deadline = task
            .guard_timers
            .deadline(GuardTimer::HandoverOverall { ue_id: 21 })
            .expect("armed by the command");
        task.local_release_ue(21).await;
        while sctp_rx.try_recv().is_ok() {}
        task.create_ue_context(21, 1).await.expect("a new context");
        if let Some(ctx) = task.find_ue_context_mut(21) {
            ctx.amf_ue_ngap_id = Some(5151);
        }
        task.process_expired_guard_timers(deadline).await;
        assert!(
            next_sctp_pdu(&mut sctp_rx).is_none(),
            "the new UE must not be asked to be released"
        );
        assert_eq!(
            task.find_ue_context(21).map(|c| c.amf_ue_ngap_id),
            Some(Some(5151)),
            "the new context is intact"
        );
    }

    /// Criterion 6: an NG Setup Failure carrying Time to Wait schedules a retry, and the
    /// retry does not fire before the indicated time.
    #[tokio::test]
    async fn ng_setup_failure_time_to_wait_gates_the_retry() {
        use nextgsim_ngap::procedures::ng_setup::{build_ng_setup_failure, NgSetupFailureParams};
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, mut sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 8, 8);
            // An NG Setup Request is in flight: only that can fail (#312 review).
            ctx.state = AmfState::WaitingNgSetup;
        }

        let failure = build_ng_setup_failure(&NgSetupFailureParams {
            cause: NgSetupFailureCause::Misc(
                nextgsim_ngap::procedures::ng_setup::MiscCause::ControlProcessingOverload,
            ),
            time_to_wait: Some(TimeToWaitValue::V10s),
        })
        .expect("build failure");
        let bytes = nextgsim_ngap::codec::encode_ngap_pdu(&failure).expect("encode");
        assert!(
            task.handle_ng_setup_failure(1, &bytes),
            "the failure must be recognised"
        );
        assert!(
            task.guard_timers
                .is_pending(GuardTimer::NgSetupRetry { amf_id: 1 }),
            "Time to Wait must schedule a retry rather than being logged and dropped"
        );

        while sctp_rx.try_recv().is_ok() {}
        let base = Instant::now();
        task.process_expired_guard_timers(base + Duration::from_secs(9))
            .await;
        assert!(
            sctp_rx.try_recv().is_err(),
            "TS 38.413 §8.7.1.3: the retry must wait AT LEAST the indicated 10s"
        );

        task.process_expired_guard_timers(base + Duration::from_secs(10))
            .await;
        assert!(
            sctp_rx.try_recv().is_ok(),
            "once the wait has elapsed the NG Setup is re-initiated"
        );
    }

    /// The Time to Wait mapping is the whole of the IE's meaning, so it is asserted
    /// value by value rather than at one sample.
    #[test]
    fn time_to_wait_maps_to_the_seconds_ts_38_413_defines() {
        for (value, secs) in [
            (TimeToWaitValue::V1s, 1),
            (TimeToWaitValue::V2s, 2),
            (TimeToWaitValue::V5s, 5),
            (TimeToWaitValue::V10s, 10),
            (TimeToWaitValue::V20s, 20),
            (TimeToWaitValue::V60s, 60),
        ] {
            assert_eq!(value.as_duration(), Duration::from_secs(secs), "{value:?}");
        }
    }

    /// How many NG Setup Requests the task put on the SCTP channel (draining it).
    fn count_ng_setup_requests(
        rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::SctpMessage>>,
    ) -> usize {
        use nextgsim_ngap::codec::generated::{InitiatingMessageValue, NGAP_PDU};
        drain_sctp(rx)
            .iter()
            .filter(|bytes| {
                matches!(
                    nextgsim_ngap::codec::decode_ngap_pdu(bytes),
                    Ok(NGAP_PDU::InitiatingMessage(m))
                        if matches!(m.value, InitiatingMessageValue::Id_NGSetup(_))
                )
            })
            .count()
    }

    /// An encoded NG Setup Failure, with or without Time to Wait.
    fn ng_setup_failure_bytes(time_to_wait: Option<TimeToWaitValue>) -> Vec<u8> {
        use nextgsim_ngap::procedures::ng_setup::{build_ng_setup_failure, NgSetupFailureParams};
        let failure = build_ng_setup_failure(&NgSetupFailureParams {
            cause: NgSetupFailureCause::Misc(
                nextgsim_ngap::procedures::ng_setup::MiscCause::Unspecified,
            ),
            time_to_wait,
        })
        .expect("build failure");
        nextgsim_ngap::codec::encode_ngap_pdu(&failure).expect("encode")
    }

    /// An NG Setup Response as nextgcore's ogs-ngap encodes it (the same capture
    /// as `nextgsim-ngap`'s `CORE_NG_SETUP_RESPONSE`): AMF "nextgcore-amf", one
    /// GUAMI and one PLMN 001-01.
    const CORE_NG_SETUP_RESPONSE: [u8; 55] = [
        0x20, 0x15, 0x00, 0x33, 0x00, 0x00, 0x04, 0x00, 0x01, 0x00, 0x0f, 0x06, 0x00, 0x6e, 0x65,
        0x78, 0x74, 0x67, 0x63, 0x6f, 0x72, 0x65, 0x2d, 0x61, 0x6d, 0x66, 0x00, 0x60, 0x00, 0x08,
        0x00, 0x00, 0x00, 0xf1, 0x10, 0x02, 0x00, 0x41, 0x00, 0x56, 0x40, 0x01, 0xff, 0x00, 0x50,
        0x00, 0x08, 0x00, 0x00, 0xf1, 0x10, 0x00, 0x00, 0x00, 0x08,
    ];

    /// #312 review: an NG Setup Failure for an AMF that is already set up does not
    /// tear its setup down or schedule a retry.
    #[tokio::test]
    async fn an_ng_setup_failure_without_a_setup_in_flight_is_ignored() {
        let (mut task, mut sctp_rx) = task_with_ng_setup_in_flight().await;
        assert!(task.handle_ng_setup_response(1, &CORE_NG_SETUP_RESPONSE));
        assert!(task.handle_ng_setup_failure(1, &ng_setup_failure_bytes(None)));
        let ctx = task.find_amf_context(1).unwrap();
        assert_eq!(ctx.state, AmfState::Ready);
        assert!(!ctx.served_guami_list.is_empty(), "served GUAMIs kept");
        assert!(!task
            .guard_timers
            .is_pending(GuardTimer::NgSetupRetry { amf_id: 1 }));
        task.process_expired_guard_timers(Instant::now() + Duration::from_secs(3600))
            .await;
        assert_eq!(count_ng_setup_requests(&mut sctp_rx), 0);
    }

    /// #328 review, TS 38.413 §8.7.1.3: a Failure that arrives after the response
    /// timer has fired, while the retry is pending, still has its Time to Wait
    /// honoured: "shall wait at least for the indicated time before reinitiating
    /// the NG Setup procedure towards the same AMF". The pending retry is deferred
    /// to the wait. Without a Time to Wait the late Failure changes nothing.
    #[tokio::test]
    async fn a_late_ng_setup_failure_still_defers_the_retry_to_its_time_to_wait() {
        for (time_to_wait, deferred) in [(Some(TimeToWaitValue::V60s), true), (None, false)] {
            let (mut task, mut sctp_rx) = task_with_ng_setup_in_flight().await;
            let base = Instant::now();
            task.process_expired_guard_timers(base + NG_SETUP_RESPONSE_TIMEOUT)
                .await;
            assert!(task
                .guard_timers
                .is_pending(GuardTimer::NgSetupRetry { amf_id: 1 }));
            assert_eq!(
                task.find_amf_context(1).map(|c| c.state),
                Some(AmfState::Connected),
                "precondition: no NG Setup in flight"
            );

            assert!(task.handle_ng_setup_failure(1, &ng_setup_failure_bytes(time_to_wait)));
            task.process_expired_guard_timers(
                base + NG_SETUP_RESPONSE_TIMEOUT + NG_SETUP_BACKOFF_BASE,
            )
            .await;
            assert_eq!(
                count_ng_setup_requests(&mut sctp_rx),
                usize::from(!deferred),
                "{time_to_wait:?}: the backoff retry goes only without a Time to Wait"
            );
            if deferred {
                task.process_expired_guard_timers(Instant::now() + Duration::from_secs(60))
                    .await;
                assert_eq!(
                    count_ng_setup_requests(&mut sctp_rx),
                    1,
                    "the retry goes once the AMF's wait has passed"
                );
            }
        }
    }

    /// A task whose AMF 1 association just came up, so its first NG Setup Request
    /// is in flight; the SCTP channel is drained of it.
    async fn task_with_ng_setup_in_flight() -> (
        NgapTask,
        tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::SctpMessage>>,
    ) {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, mut sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);
        task.handle_association_up(1, 100, 8, 8).await;
        assert_eq!(count_ng_setup_requests(&mut sctp_rx), 1);
        assert_eq!(
            task.find_amf_context(1).map(|c| c.state),
            Some(AmfState::WaitingNgSetup)
        );
        (task, sctp_rx)
    }

    /// #312: an NG Setup Failure WITHOUT Time to Wait (TS 38.413 §8.7.1.3 mandates
    /// no wait then) is still
    /// retried -- the association stays up, so no reconnection will ever do it --
    /// after a backoff that doubles per consecutive failure and is capped.
    #[tokio::test]
    async fn ng_setup_failure_without_time_to_wait_is_retried_with_backoff() {
        let (mut task, mut sctp_rx) = task_with_ng_setup_in_flight().await;
        let mut expected = NG_SETUP_BACKOFF_BASE;
        for attempt in 1..=8u32 {
            let before = Instant::now();
            assert!(task.handle_ng_setup_failure(1, &ng_setup_failure_bytes(None)));
            let after = Instant::now();
            assert_eq!(
                task.find_amf_context(1).map(|c| c.state),
                Some(AmfState::Connected),
                "the association is still up after a failure"
            );
            assert!(task
                .guard_timers
                .is_pending(GuardTimer::NgSetupRetry { amf_id: 1 }));
            assert!(
                !task
                    .guard_timers
                    .is_pending(GuardTimer::NgSetupResponse { amf_id: 1 }),
                "the answer stops the response timer"
            );
            // Timing from the retry timer's own deadline (see
            // `an_unanswered_ng_setup_is_reinitiated`), checked against the window
            // the failure was handled in.
            let deadline = task
                .guard_timers
                .deadline(GuardTimer::NgSetupRetry { amf_id: 1 })
                .expect("the retry is armed");
            assert!(
                deadline >= before + expected && deadline <= after + expected,
                "attempt {attempt}: armed for the {expected:?} backoff"
            );
            let base = deadline - expected;
            task.process_expired_guard_timers(base + expected - Duration::from_millis(1))
                .await;
            assert_eq!(
                count_ng_setup_requests(&mut sctp_rx),
                0,
                "attempt {attempt}: not before the {expected:?} backoff"
            );
            task.process_expired_guard_timers(base + expected).await;
            assert_eq!(
                count_ng_setup_requests(&mut sctp_rx),
                1,
                "attempt {attempt}: one retry after the {expected:?} backoff"
            );
            expected = (expected * 2).min(NG_SETUP_BACKOFF_MAX);
        }
        assert_eq!(
            expected, NG_SETUP_BACKOFF_MAX,
            "the backoff reached its cap"
        );

        // A real NG Setup Response to the last retry resets the backoff.
        assert!(task.handle_ng_setup_response(1, &CORE_NG_SETUP_RESPONSE));
        assert_eq!(task.find_amf_context(1).unwrap().ng_setup_failures, 0);
        assert_eq!(task.ng_setup_backoff(1), NG_SETUP_BACKOFF_BASE);
    }

    /// #312: an NG Setup Request that gets NO answer is re-initiated once the
    /// response timer runs out, with the same content. TS 38.413 has no rule for
    /// this; the identical re-send follows §8.7.2.4's for RAN Configuration Update.
    #[tokio::test]
    async fn an_unanswered_ng_setup_is_reinitiated() {
        let before = Instant::now();
        let (mut task, mut sctp_rx) = task_with_ng_setup_in_flight().await;
        let after = Instant::now();
        // The timer was armed between `before` and `after`. Timing is taken from
        // its own deadline, not from a later `Instant::now()`: under CPU load the
        // gap between arming and the probe below exceeded the 1 ms margin and the
        // "not before" probe fired the timer (flaky in CI).
        let deadline = task
            .guard_timers
            .deadline(GuardTimer::NgSetupResponse { amf_id: 1 })
            .expect("the response timer is armed");
        assert!(
            deadline >= before + NG_SETUP_RESPONSE_TIMEOUT
                && deadline <= after + NG_SETUP_RESPONSE_TIMEOUT,
            "armed for NG_SETUP_RESPONSE_TIMEOUT"
        );
        let base = deadline - NG_SETUP_RESPONSE_TIMEOUT;
        task.process_expired_guard_timers(
            base + NG_SETUP_RESPONSE_TIMEOUT - Duration::from_millis(1),
        )
        .await;
        assert!(
            task.guard_timers
                .is_pending(GuardTimer::NgSetupResponse { amf_id: 1 }),
            "not before the response timeout"
        );
        task.process_expired_guard_timers(base + NG_SETUP_RESPONSE_TIMEOUT)
            .await;
        assert!(task
            .guard_timers
            .is_pending(GuardTimer::NgSetupRetry { amf_id: 1 }));
        task.process_expired_guard_timers(base + NG_SETUP_RESPONSE_TIMEOUT + NG_SETUP_BACKOFF_BASE)
            .await;
        assert_eq!(count_ng_setup_requests(&mut sctp_rx), 1, "re-initiated");
        assert_eq!(
            task.find_amf_context(1).map(|c| c.state),
            Some(AmfState::WaitingNgSetup)
        );
        assert!(
            task.guard_timers
                .is_pending(GuardTimer::NgSetupResponse { amf_id: 1 }),
            "the retry is bounded by its own response timer"
        );
    }

    /// #312: an NG Setup Response stops both the response timer and a pending
    /// retry, so neither can re-send NG Setup to an AMF that is set up.
    #[tokio::test]
    async fn an_ng_setup_response_stops_both_ng_setup_timers() {
        let (mut task, mut sctp_rx) = task_with_ng_setup_in_flight().await;
        // A retry pending alongside the response timer: the shape after a
        // response timeout whose late answer then arrives.
        task.guard_timers.start(
            Instant::now(),
            NG_SETUP_BACKOFF_BASE,
            GuardTimer::NgSetupRetry { amf_id: 1 },
        );
        assert!(task.handle_ng_setup_response(1, &CORE_NG_SETUP_RESPONSE));
        assert_eq!(
            task.find_amf_context(1).map(|c| c.state),
            Some(AmfState::Ready)
        );
        assert!(!task
            .guard_timers
            .is_pending(GuardTimer::NgSetupResponse { amf_id: 1 }));
        assert!(!task
            .guard_timers
            .is_pending(GuardTimer::NgSetupRetry { amf_id: 1 }));
        task.process_expired_guard_timers(Instant::now() + Duration::from_secs(3600))
            .await;
        assert_eq!(count_ng_setup_requests(&mut sctp_rx), 0);
    }

    /// #312: should a response timer still fire once the AMF is set up, its
    /// state guard ignores it.
    #[tokio::test]
    async fn a_response_timer_firing_after_setup_completed_is_ignored() {
        let (mut task, mut sctp_rx) = task_with_ng_setup_in_flight().await;
        task.guard_timers
            .cancel(GuardTimer::NgSetupResponse { amf_id: 1 });
        task.find_amf_context_mut(1).unwrap().state = AmfState::Ready;
        task.guard_timers.start(
            Instant::now(),
            Duration::ZERO,
            GuardTimer::NgSetupResponse { amf_id: 1 },
        );
        task.process_expired_guard_timers(Instant::now() + Duration::from_secs(3600))
            .await;
        assert_eq!(count_ng_setup_requests(&mut sctp_rx), 0);
        assert!(task.guard_timers.is_empty(), "nothing rescheduled");
    }

    /// #312: a retry armed by a Time to Wait must not fire once NG Setup has been
    /// re-sent another way -- here the association went down and came back up,
    /// which sends NG Setup itself. Before, that gave a duplicate NG Setup Request.
    #[tokio::test]
    async fn a_stale_ng_setup_retry_sends_no_duplicate_request() {
        let (mut task, mut sctp_rx) = task_with_ng_setup_in_flight().await;
        assert!(
            task.handle_ng_setup_failure(1, &ng_setup_failure_bytes(Some(TimeToWaitValue::V10s)))
        );
        task.handle_association_down(1).await;
        task.handle_association_up(1, 101, 8, 8).await;
        assert_eq!(
            count_ng_setup_requests(&mut sctp_rx),
            1,
            "the re-up sends one"
        );
        assert!(
            !task
                .guard_timers
                .is_pending(GuardTimer::NgSetupRetry { amf_id: 1 }),
            "the request in flight supersedes the scheduled retry"
        );
        // Even if a retry were pending, it is dropped while a request is in flight.
        task.guard_timers.start(
            Instant::now(),
            Duration::ZERO,
            GuardTimer::NgSetupRetry { amf_id: 1 },
        );
        task.guard_timers
            .cancel(GuardTimer::NgSetupResponse { amf_id: 1 });
        task.process_expired_guard_timers(Instant::now() + Duration::from_secs(60))
            .await;
        assert_eq!(count_ng_setup_requests(&mut sctp_rx), 0, "no duplicate");
    }

    // ========================================================================
    // PDU Session Resource Notify (issue #98, TS 38.413 §8.3.5)
    // ========================================================================

    /// Pops the next NGAP PDU handed to SCTP.
    fn next_ngap_pdu(
        rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::SctpMessage>>,
    ) -> Vec<u8> {
        loop {
            match rx.try_recv() {
                Ok(TaskMessage::Message(crate::tasks::SctpMessage::SendMessage {
                    buffer, ..
                })) => return buffer.data().to_vec(),
                Ok(_) => continue,
                Err(e) => panic!("expected an NGAP PDU on SCTP, got none: {e}"),
            }
        }
    }

    /// #98: a released PDU session is reported to the AMF at PER-SESSION
    /// granularity, and the emitted bytes decode as a real Notify.
    ///
    /// Asserted by DECODING what went to SCTP, not by inspecting the params: the
    /// whole point of the issue is that the procedure reaches the wire.
    #[tokio::test]
    async fn a_released_pdu_session_is_reported_as_a_notify_on_the_wire() {
        use nextgsim_ngap::procedures::pdu_session_resource_notify::decode_pdu_session_resource_notify;

        let (mut task, mut sctp_rx) = task_with_ue(11).await;

        task.send_pdu_session_resource_notify(
            11,
            vec![(5, NotifyCause::TransportResourceUnavailable)],
            Vec::new(),
        )
        .await;

        let bytes = next_ngap_pdu(&mut sctp_rx);
        let decoded = decode_pdu_session_resource_notify(&bytes)
            .expect("the emitted PDU must decode as a PDU Session Resource Notify");
        assert_eq!(decoded.amf_ue_ngap_id, 4242, "the AMF's own UE identity");
        assert_eq!(decoded.released_sessions.len(), 1);
        assert_eq!(decoded.released_sessions[0].pdu_session_id, 5);
        assert_eq!(
            decoded.released_sessions[0].cause,
            NotifyCause::TransportResourceUnavailable
        );
        assert!(
            decoded.notified_sessions.is_empty(),
            "reporting a release must not also claim a QoS-flow change"
        );
    }

    /// A surviving session with a not-fulfilled QoS flow is reported without
    /// releasing anything -- the distinction the two lists exist to make.
    #[tokio::test]
    async fn an_unfulfilled_qos_flow_is_reported_without_releasing_the_session() {
        use nextgsim_ngap::procedures::pdu_session_resource_notify::{
            decode_pdu_session_resource_notify, NotificationCauseValue,
        };

        let (mut task, mut sctp_rx) = task_with_ue(11).await;

        task.send_pdu_session_resource_notify(
            11,
            Vec::new(),
            vec![(
                7,
                vec![NotifiedQosFlow {
                    qos_flow_identifier: 3,
                    notification_cause: NotificationCauseValue::NotFulfilled,
                }],
            )],
        )
        .await;

        let bytes = next_ngap_pdu(&mut sctp_rx);
        let decoded = decode_pdu_session_resource_notify(&bytes).expect("decodes");
        assert!(
            decoded.released_sessions.is_empty(),
            "the session survives; only the flow's state changed"
        );
        assert_eq!(decoded.notified_sessions.len(), 1);
        assert_eq!(decoded.notified_sessions[0].pdu_session_id, 7);
        assert_eq!(
            decoded.notified_sessions[0].notified_flows[0].notification_cause,
            NotificationCauseValue::NotFulfilled
        );
    }

    /// The sender is reachable from the `NgapMessage` dispatch, not only by a
    /// direct call. A sender with no dispatch arm is unreachable in the running
    /// binary -- the recorded failure mode of a correct fix in an unreachable place.
    #[tokio::test]
    async fn the_notify_is_reachable_through_the_ngap_message_dispatch() {
        use nextgsim_ngap::procedures::pdu_session_resource_notify::decode_pdu_session_resource_notify;

        let (mut task, mut sctp_rx) = task_with_ue(11).await;
        let (tx, rx) = tokio::sync::mpsc::channel::<TaskMessage<NgapMessage>>(4);

        tx.send(TaskMessage::Message(
            NgapMessage::PduSessionResourceNotify {
                ue_id: 11,
                released_sessions: vec![(9, NotifyCause::RadioResourcesNotAvailable)],
                notified_sessions: Vec::new(),
            },
        ))
        .await
        .expect("queued");
        tx.send(TaskMessage::Shutdown).await.expect("queued");
        drop(tx);

        task.run(rx).await;

        let bytes = next_ngap_pdu(&mut sctp_rx);
        let decoded = decode_pdu_session_resource_notify(&bytes)
            .expect("the dispatched message must reach the wire as a Notify");
        assert_eq!(decoded.released_sessions[0].pdu_session_id, 9);
        assert_eq!(
            decoded.released_sessions[0].cause,
            NotifyCause::RadioResourcesNotAvailable
        );
    }

    /// A UE with no AMF-UE-NGAP-ID cannot be the subject of a Notify: the IE is
    /// mandatory, and a fabricated value is one the AMF would fail to resolve. The
    /// sender must report and send NOTHING rather than emit an unresolvable PDU.
    #[tokio::test]
    async fn a_ue_without_an_amf_ue_ngap_id_emits_no_notify() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, mut sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 8, 8);
            ctx.state = AmfState::Ready;
        }
        task.create_ue_context(12, 1).await.expect("ue context");
        // Deliberately NOT setting amf_ue_ngap_id.

        task.send_pdu_session_resource_notify(
            12,
            vec![(1, NotifyCause::TransportResourceUnavailable)],
            Vec::new(),
        )
        .await;

        assert!(
            sctp_rx.try_recv().is_err(),
            "no PDU may be emitted for a UE the AMF has not identified"
        );
    }

    /// An unknown UE emits nothing either, rather than panicking or sending a PDU
    /// with a fabricated RAN-UE-NGAP-ID.
    #[tokio::test]
    async fn an_unknown_ue_emits_no_notify() {
        let (mut task, mut sctp_rx) = task_with_ue(11).await;
        task.send_pdu_session_resource_notify(
            999,
            vec![(1, NotifyCause::TransportResourceUnavailable)],
            Vec::new(),
        )
        .await;
        assert!(sctp_rx.try_recv().is_err());
    }

    // ========================================================================
    // AMF interface management remainder (issue #41)
    // ========================================================================

    /// #41, criterion 3: an AMF that asked for a traffic reduction must actually
    /// receive less. The percentage used to be stored and read only in a log line.
    ///
    /// The gate is deterministic, so this asserts an EXACT count rather than a
    /// statistical range — a probabilistic gate would make this test a coin flip.
    #[test]
    fn a_traffic_load_reduction_throttles_initial_ue_messages_in_proportion() {
        let mut ctx = NgapAmfContext::new(1);
        ctx.on_association_up(1, 4, 4);
        ctx.state = AmfState::Ready;

        // No overload: everything is admitted.
        for i in 0..100 {
            assert!(
                admit(&mut ctx),
                "attempt {i} must be admitted with no reduction in force"
            );
        }

        // 75% reduction: exactly 25 of the next 100 attempts get through.
        ctx.on_overload_start(reduction(75));
        let admitted = (0..100).filter(|_| admit(&mut ctx)).count();
        assert_eq!(
            admitted, 25,
            "a 75% reduction must admit 25 of 100, not 0 and not 100"
        );

        // 1% reduction admits 99 -- the boundary that a naive "block if reduction
        // > 0" gate would get wrong by blocking everything.
        let mut ctx = NgapAmfContext::new(2);
        ctx.state = AmfState::Ready;
        ctx.on_overload_start(reduction(1));
        assert_eq!(
            (0..100).filter(|_| admit(&mut ctx)).count(),
            99,
            "a 1% reduction must barely throttle"
        );

        // 99% admits 1 -- the other boundary.
        let mut ctx = NgapAmfContext::new(3);
        ctx.state = AmfState::Ready;
        ctx.on_overload_start(reduction(99));
        assert_eq!(
            (0..100).filter(|_| admit(&mut ctx)).count(),
            1,
            "a 99% reduction must still let one through: the IE is a REDUCTION, \
             not a bar"
        );
    }

    /// OVERLOAD STOP restores full admission and does not leave a partial block
    /// behind.
    #[test]
    fn overload_stop_restores_full_admission() {
        let mut ctx = NgapAmfContext::new(1);
        ctx.state = AmfState::Ready;
        ctx.on_overload_start(reduction(90));
        // Consume a few attempts so the credit is mid-cycle.
        for _ in 0..5 {
            admit(&mut ctx);
        }
        ctx.on_overload_stop();
        for i in 0..20 {
            assert!(
                admit(&mut ctx),
                "attempt {i} after OVERLOAD STOP must be admitted"
            );
        }
    }

    /// The gate is on the ADMISSION path, not just on the context: an Initial UE
    /// Message for a new UE must not reach SCTP while the AMF is throttling, and
    /// no UE context may be created for it either -- creating one and abandoning it
    /// leaks a RAN UE NGAP ID and a stream for a UE the AMF never heard of.
    #[tokio::test]
    async fn a_throttled_initial_ue_message_reaches_neither_sctp_nor_a_ue_context() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, mut sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 8, 8);
            ctx.state = AmfState::Ready;
            ctx.on_overload_start(reduction(100));
        }

        task.handle_initial_nas_delivery(
            77,
            OctetString::from_slice(&[0x7e, 0x00, 0x41]),
            false,
            3,
            None,
            Vec::new(),
        )
        .await;

        assert!(
            sctp_rx.try_recv().is_err(),
            "a fully throttled AMF must receive no Initial UE Message"
        );
        assert!(
            task.find_ue_context(77).is_none(),
            "no UE context may be created for a UE whose Initial UE Message was \
             never sent"
        );
    }

    /// The positive control for the test above, and it exists because a revert
    /// round needed it.
    ///
    /// Disabling the admission gate left that test GREEN: an `Overloaded` AMF was
    /// excluded from the selection outright, so the
    /// Initial UE Message was blocked for a completely different reason and the
    /// gate could never run at all. This asserts the SAME overloaded AMF DOES get
    /// the message when its reduction admits one — so "blocked" above means the
    /// gate blocked it, not that no AMF was selectable.
    #[tokio::test]
    async fn an_overloaded_amf_still_receives_the_messages_its_reduction_admits() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, mut sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 8, 8);
            ctx.state = AmfState::Ready;
            ctx.on_overload_start(reduction(1));
        }
        assert_eq!(
            task.find_amf_context(1).map(|c| c.state),
            Some(AmfState::Overloaded),
            "precondition: the AMF really is overloaded"
        );

        task.handle_initial_nas_delivery(
            78,
            OctetString::from_slice(&[0x7e, 0x00, 0x41]),
            false,
            0,
            None,
            Vec::new(),
        )
        .await;

        assert!(
            sctp_rx.try_recv().is_ok(),
            "an overloaded AMF asking for a 1% reduction must still be SELECTED and \
             still receive this message; excluding it from selection would apply a \
             100% reduction whatever it asked for"
        );
        assert!(
            task.find_ue_context(78).is_some(),
            "and the admitted UE must get its context"
        );
    }

    /// #41, criterion 5: a TNL association the AMF asks to ADD is connected, and
    /// the Acknowledge reports it in `AMF-TNLAssociationSetupList` rather than
    /// being a bare acknowledge that reads as "nothing to do".
    #[tokio::test]
    async fn an_amf_configuration_update_adds_a_tnl_association_and_reports_it() {
        use nextgsim_ngap::procedures::ng_reset::{
            parse_amf_configuration_update_acknowledge, AmfConfigurationUpdateData,
            AmfTnlAssociationAddress, AmfTnlAssociationToAdd, TnlAssociationUsage,
        };
        use std::net::{IpAddr, Ipv4Addr};

        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, mut sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 4, 4);
            ctx.state = AmfState::Ready;
        }

        let endpoint = IpAddr::V4(Ipv4Addr::new(10, 20, 30, 40));
        let update = AmfConfigurationUpdateData {
            amf_name: None,
            served_guami_list: Vec::new(),
            relative_amf_capacity: None,
            plmn_support_list: Vec::new(),
            tnla_to_add: vec![AmfTnlAssociationToAdd {
                address: AmfTnlAssociationAddress { endpoint },
                usage: Some(TnlAssociationUsage::Both),
                weight_factor: 50,
            }],
            tnla_to_remove: Vec::new(),
            tnla_to_update: Vec::new(),
        };
        task.handle_amf_configuration_update(1, 0, update).await;

        // A ConnectionRequest to the named endpoint, and then the Acknowledge.
        let mut connect_seen = false;
        let mut ack_bytes = None;
        while let Ok(TaskMessage::Message(msg)) = sctp_rx.try_recv() {
            match msg {
                crate::tasks::SctpMessage::ConnectionRequest {
                    remote_address,
                    remote_port,
                    ..
                } => {
                    assert_eq!(remote_address, "10.20.30.40");
                    assert_eq!(remote_port, 38412, "the NGAP SCTP port");
                    connect_seen = true;
                }
                crate::tasks::SctpMessage::SendMessage { buffer, .. } => {
                    ack_bytes = Some(buffer.data().to_vec());
                }
                _ => {}
            }
        }
        assert!(
            connect_seen,
            "the gNB must actually open the TNL association the AMF named, not \
             just record it"
        );

        let ack = parse_amf_configuration_update_acknowledge(
            &ack_bytes.expect("an Acknowledge must be sent"),
        )
        .expect("the Acknowledge must decode");
        assert_eq!(
            ack.tnla_setup,
            vec![AmfTnlAssociationAddress { endpoint }],
            "the Acknowledge must report the association it set up; a bare \
             acknowledge reads as 'nothing to do' and the AMF would then balance \
             traffic onto an association it was never told about"
        );
        assert!(ack.tnla_failed_to_setup.is_empty());
    }

    /// An AMF asking to remove an association this gNB never established must not
    /// cause it to close something else -- notably not the association carrying
    /// the very message.
    #[tokio::test]
    async fn removing_an_unknown_tnl_association_closes_nothing() {
        use nextgsim_ngap::procedures::ng_reset::{
            AmfConfigurationUpdateData, AmfTnlAssociationAddress,
        };
        use std::net::{IpAddr, Ipv4Addr};

        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, mut sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 4, 4);
            ctx.state = AmfState::Ready;
        }

        let update = AmfConfigurationUpdateData {
            amf_name: None,
            served_guami_list: Vec::new(),
            relative_amf_capacity: None,
            plmn_support_list: Vec::new(),
            tnla_to_add: Vec::new(),
            tnla_to_remove: vec![AmfTnlAssociationAddress {
                endpoint: IpAddr::V4(Ipv4Addr::new(9, 9, 9, 9)),
            }],
            tnla_to_update: Vec::new(),
        };
        task.handle_amf_configuration_update(1, 0, update).await;

        let mut closes = 0;
        while let Ok(TaskMessage::Message(msg)) = sctp_rx.try_recv() {
            if matches!(msg, crate::tasks::SctpMessage::ConnectionClose { .. }) {
                closes += 1;
            }
        }
        assert_eq!(
            closes, 0,
            "an unknown address must close nothing; the association carrying this \
             very message is the one that would be torn down"
        );
        assert!(
            task.find_amf_context(1).is_some(),
            "and the AMF context must survive"
        );
    }

    /// #41, criterion 6: RAN CONFIGURATION UPDATE has a real send path, reachable
    /// from the `NgapMessage` dispatch. It used to carry `#[allow(dead_code)]` with
    /// no caller at all.
    #[tokio::test]
    async fn a_ran_configuration_update_is_sent_from_the_ngap_dispatch() {
        use nextgsim_ngap::procedures::ran_configuration_update::decode_ran_configuration_update;

        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, mut sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 4, 4);
            ctx.state = AmfState::Ready;
        }

        let (tx, rx) = tokio::sync::mpsc::channel::<TaskMessage<NgapMessage>>(4);
        tx.send(TaskMessage::Message(
            NgapMessage::SendRanConfigurationUpdate { amf_id: None },
        ))
        .await
        .expect("queued");
        tx.send(TaskMessage::Shutdown).await.expect("queued");
        drop(tx);
        task.run(rx).await;

        let mut sent = None;
        while let Ok(TaskMessage::Message(msg)) = sctp_rx.try_recv() {
            if let crate::tasks::SctpMessage::SendMessage { buffer, .. } = msg {
                sent = Some(buffer.data().to_vec());
            }
        }
        let bytes = sent.expect("a RAN Configuration Update must reach SCTP");
        let decoded = decode_ran_configuration_update(&bytes)
            .expect("and must decode as a RAN Configuration Update");
        assert_eq!(
            decoded.ran_node_name.as_deref(),
            Some("nextgsim-gnb"),
            "the update must carry this node's identity"
        );
    }

    // ========================================================================
    // MBS session procedures on the wire (TS 38.413 §9.2.9, issue #185)
    // ========================================================================

    /// A `MulticastSessionActivationRequest` as built by a real nextgcore AMF
    /// (`nextgcore_ngap::builder::build_multicast_session_activation_request`
    /// for TMGI 00F110010203). Byte 1 = 0x47 = procedure 71.
    const AMF_MBS_ACTIVATION: &[u8] = &[
        0x00, 0x47, 0x00, 0x1A, 0x00, 0x00, 0x02, 0x01, 0x2B, 0x00, 0x07, 0x00, 0x00, 0xF1, 0x10,
        0x01, 0x02, 0x03, 0x01, 0x30, 0x00, 0x08, 0x07, 0x00, 0x00, 0xF1, 0x10, 0x01, 0x02, 0x03,
    ];

    /// Its deactivation counterpart (procedure 72 = 0x48), same TMGI.
    const AMF_MBS_DEACTIVATION: &[u8] = &[
        0x00, 0x48, 0x00, 0x1A, 0x00, 0x00, 0x02, 0x01, 0x2B, 0x00, 0x07, 0x00, 0x00, 0xF1, 0x10,
        0x01, 0x02, 0x03, 0x01, 0x31, 0x00, 0x08, 0x07, 0x00, 0x00, 0xF1, 0x10, 0x01, 0x02, 0x03,
    ];

    /// `MulticastGroupPaging` (procedure 74 = 0x4A) for the same TMGI, naming
    /// TAC 000001 under PLMN 00F110 — which `test_config` serves.
    const AMF_MBS_GROUP_PAGING: &[u8] = &[
        0x00, 0x4A, 0x40, 0x1B, 0x00, 0x00, 0x02, 0x01, 0x2B, 0x00, 0x07, 0x00, 0x00, 0xF1, 0x10,
        0x01, 0x02, 0x03, 0x01, 0x33, 0x40, 0x09, 0x00, 0x00, 0x00, 0x00, 0xF1, 0x10, 0x00, 0x00,
        0x01,
    ];

    const AMF_MBS_TMGI: [u8; 6] = [0x00, 0xF1, 0x10, 0x01, 0x02, 0x03];

    /// An NGAP task with one AMF in the Ready state and no UE.
    fn seed_task_ready() -> (
        NgapTask,
        tokio::sync::mpsc::Receiver<TaskMessage<SctpMessage>>,
    ) {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 8, 8);
            ctx.state = AmfState::Ready;
        }
        (task, sctp_rx)
    }

    /// Criteria 1, 2 and 3 together: a real AMF's activation request arriving on
    /// the SCTP receive path reaches `NgapMbsManager`, and the gNB answers with a
    /// `MulticastSessionActivationResponse` whose `MBS-SessionID` echoes the
    /// request's.
    ///
    /// The session-count and TMGI assertions are only reachable if
    /// `handle_ngap_pdu` routed the PDU into the manager -- before this change
    /// the same bytes fell through to `handle_unroutable_pdu` and the reply was
    /// an Error Indication.
    #[tokio::test]
    async fn an_amf_mbs_activation_reaches_the_manager_and_is_answered() {
        let (mut task, mut sctp_rx) = seed_task_ready();
        assert_eq!(task.mbs_ngap_sessions.session_count(), 0);

        task.handle_ngap_pdu(1, 0, OctetString::from_slice(AMF_MBS_ACTIVATION))
            .await;

        // (1) The state machine saw it, keyed by the TMGI the AMF sent.
        assert_eq!(task.mbs_ngap_sessions.session_count(), 1);
        let session = task
            .mbs_ngap_sessions
            .get(&AMF_MBS_TMGI)
            .expect("the activated session must be keyed by its TMGI");
        assert_eq!(session.tmgi, AMF_MBS_TMGI);
        assert!(session.is_active(), "activation must leave it Active");
        assert!(
            session
                .active_cells
                .contains(&i32::from(phys_cell_id_from_nci(0x000000010))),
            "the session must be radiating in this gNB's served cell"
        );

        // (2) The reply is a MulticastSessionActivationResponse echoing the TMGI.
        let reply = match sctp_rx.try_recv() {
            Ok(TaskMessage::Message(SctpMessage::SendMessage { buffer, stream, .. })) => {
                assert_eq!(
                    stream, 0,
                    "MBS session procedures are non-UE-associated (TS 38.412 §7)"
                );
                buffer.data().to_vec()
            }
            other => panic!("expected an outbound SCTP SendMessage, got {other:?}"),
        };

        match decode_ngap_pdu(&reply).expect("the reply must be a valid NGAP PDU") {
            NGAP_PDU::SuccessfulOutcome(o) => {
                assert_eq!(
                    o.procedure_code.0, 71,
                    "the outcome must be id-MulticastSessionActivation"
                );
            }
            other => panic!("expected a SuccessfulOutcome, got {other:?}"),
        }

        // Decoded through the public codec so the echo is asserted on the wire
        // bytes, not on a struct this test built.
        let echoed =
            nextgsim_ngap::procedures::mbs::decode_multicast_session_activation_response(&reply)
                .expect("the reply must decode as a MulticastSessionActivationResponse");
        assert_eq!(
            echoed.mbs_session_id.tmgi, AMF_MBS_TMGI,
            "the response's MBS-SessionID must echo the request's"
        );
    }

    /// A deactivation request tears the session down and is answered with a
    /// `MulticastSessionDeactivationResponse` (TS 38.413 §9.2.9.3/§9.2.9.4).
    #[tokio::test]
    async fn an_amf_mbs_deactivation_tears_the_session_down_and_is_answered() {
        let (mut task, mut sctp_rx) = seed_task_ready();

        task.handle_ngap_pdu(1, 0, OctetString::from_slice(AMF_MBS_ACTIVATION))
            .await;
        assert_eq!(task.mbs_ngap_sessions.session_count(), 1);
        let _ = sctp_rx.try_recv(); // the activation response

        task.handle_ngap_pdu(1, 0, OctetString::from_slice(AMF_MBS_DEACTIVATION))
            .await;

        assert_eq!(
            task.mbs_ngap_sessions.session_count(),
            0,
            "deactivation must remove the session"
        );

        let reply = match sctp_rx.try_recv() {
            Ok(TaskMessage::Message(SctpMessage::SendMessage { buffer, .. })) => {
                buffer.data().to_vec()
            }
            other => panic!("expected an outbound SCTP SendMessage, got {other:?}"),
        };
        match decode_ngap_pdu(&reply).expect("valid NGAP PDU") {
            NGAP_PDU::SuccessfulOutcome(o) => assert_eq!(
                o.procedure_code.0, 72,
                "the outcome must be id-MulticastSessionDeactivation"
            ),
            other => panic!("expected a SuccessfulOutcome, got {other:?}"),
        }
    }

    /// `MulticastGroupPaging` is accepted for an active session and, per
    /// TS 38.413 §9.2.9.5, answered with nothing at all — in particular NOT with
    /// an Error Indication, which is what an unrouted PDU would have produced.
    #[tokio::test]
    async fn an_amf_multicast_group_paging_is_accepted_without_a_reply() {
        let (mut task, mut sctp_rx) = seed_task_ready();

        task.handle_ngap_pdu(1, 0, OctetString::from_slice(AMF_MBS_ACTIVATION))
            .await;
        let _ = sctp_rx.try_recv(); // the activation response

        task.handle_ngap_pdu(1, 0, OctetString::from_slice(AMF_MBS_GROUP_PAGING))
            .await;

        // The session is untouched by paging, and nothing went back on the wire.
        assert_eq!(task.mbs_ngap_sessions.session_count(), 1);
        match sctp_rx.try_recv() {
            Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {}
            Ok(TaskMessage::Message(SctpMessage::SendMessage { buffer, .. })) => {
                let pdu = decode_ngap_pdu(buffer.data());
                panic!("MulticastGroupPaging has no response message, but the gNB sent {pdu:?}");
            }
            other => panic!("unexpected SCTP traffic: {other:?}"),
        }
    }

    /// The MBS dispatch does not swallow procedures it does not implement.
    ///
    /// `BroadcastSessionSetupRequest` (procedure 68) carries an MB-UPF shared
    /// tunnel this node has no user-plane path for, so it must still fall through
    /// to the Error Indication rather than being silently accepted.
    #[tokio::test]
    async fn an_unsupported_mbs_procedure_still_earns_an_error_indication() {
        let (mut task, mut sctp_rx) = seed_task_ready();

        // Procedure 68 with an empty IE container: enough to decode as a
        // BroadcastSessionSetupRequest, which this node does not handle.
        let pdu = NGAP_PDU::InitiatingMessage(nextgsim_ngap::codec::InitiatingMessage {
            procedure_code: nextgsim_ngap::codec::ProcedureCode(68),
            criticality: nextgsim_ngap::codec::Criticality(
                nextgsim_ngap::codec::Criticality::REJECT,
            ),
            value: nextgsim_ngap::codec::InitiatingMessageValue::Id_BroadcastSessionSetup(
                nextgsim_ngap::codec::BroadcastSessionSetupRequest {
                    protocol_i_es: nextgsim_ngap::codec::BroadcastSessionSetupRequestProtocolIEs(
                        vec![],
                    ),
                },
            ),
        });
        let bytes = encode_ngap_pdu(&pdu).expect("procedure 68 must encode");

        task.handle_ngap_pdu(1, 0, OctetString::from_slice(&bytes))
            .await;

        assert_eq!(
            task.mbs_ngap_sessions.session_count(),
            0,
            "an unsupported broadcast setup must not create a session"
        );

        let reply = match sctp_rx.try_recv() {
            Ok(TaskMessage::Message(SctpMessage::SendMessage { buffer, .. })) => {
                buffer.data().to_vec()
            }
            other => panic!("expected an Error Indication, got {other:?}"),
        };
        let err = decode_error_indication(&reply)
            .expect("the reply to an unsupported procedure must be an Error Indication");
        assert_eq!(
            err.criticality_diagnostics
                .as_ref()
                .and_then(|d| d.procedure_code),
            Some(68),
            "the diagnostics must name the procedure that was not supported"
        );
    }

    // ==================================================================
    // Per-UE MBS membership, reached from the PDU Session procedures (#188)
    // ==================================================================

    /// The cell id `NgapMbsManager` tracks activations against, for the test
    /// config's NCI. Mirrors `served_mbs_cell_id`.
    fn test_served_cell_id() -> i32 {
        i32::from(phys_cell_id_from_nci(test_config().nci))
    }

    /// Activates an MBS session in this gNB's served cell, the way procedure 71
    /// would, so a join has something to attach to.
    fn activate_mbs_session(task: &mut NgapTask, tmgi: [u8; 6]) {
        let mut session = GnbMbsSession::new_multicast(tmgi_hex(&tmgi), tmgi);
        session.activate_cell(test_served_cell_id());
        task.mbs_ngap_sessions.start_session(session);
    }

    /// **Criterion 4.** A UE's MBS membership is reachable from a real NGAP
    /// procedure: an `MBSSessionSetupRequestList` (IE 318) on a PDU Session
    /// Resource Setup Request makes that specific UE observably a member.
    ///
    /// This is the positive assertion the whole issue turns on. Before this
    /// change, `ue_join` had no caller outside tests: the only handler that
    /// reached it sat behind `NgapMessage::MbsUeJoinRequest`, which nothing ever
    /// constructed. Named UE, named TMGI, membership read back from the manager.
    #[tokio::test]
    async fn a_setup_request_mbs_list_makes_the_ue_a_member() {
        let (mut task, _rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(31).await;
        key_ue(&mut task, 31, 2, 2);
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();
        activate_mbs_session(&mut task, AMF_MBS_TMGI);

        let item = setup_item_with_policy_and_mbs(
            1,
            None,
            vec![MbsSessionJoinRequest {
                tmgi: AMF_MBS_TMGI,
                area_session_id: Some(9),
                associated_qos_flows: vec![(5, 1)],
            }],
        );

        let ok = task
            .setup_one_pdu_session(31, &item, gnb_ip)
            .await
            .expect("the unicast session must succeed");

        // (1) The membership is real state on the session, for THIS UE.
        assert!(
            task.mbs_ngap_sessions
                .get(&AMF_MBS_TMGI)
                .expect("the session")
                .has_ue(31),
            "UE 31 must be observably a member after the NGAP procedure -- this is \
             the reachability the issue asked for"
        );
        assert_eq!(
            task.mbs_ngap_sessions
                .sessions_for_ue(31)
                .iter()
                .map(|s| s.tmgi)
                .collect::<Vec<_>>(),
            vec![AMF_MBS_TMGI]
        );

        // (2) The AMF is told, on the wire, that the join was accepted.
        let decoded =
            nextgsim_ngap::procedures::transfer::decode_setup_response_transfer(&ok.transfer)
                .expect("the response transfer must decode");
        assert_eq!(
            decoded.mbs_join_outcomes,
            vec![nextgsim_ngap::procedures::transfer::MbsSessionJoinOutcome {
                tmgi: AMF_MBS_TMGI,
                area_session_id: Some(9),
                refused_with: None,
            }],
            "an accepted join must be reported in MBSSessionSetupResponseList (312)"
        );
    }

    /// A join naming a TMGI this gNB is not radiating is refused on the wire, and
    /// the unicast PDU session still succeeds.
    ///
    /// Both halves matter. The refusal is because bringing the session up would
    /// need the Distribution Setup procedures against the MB-UPF that this node
    /// has no path for — the same reason procedures 68 and 73 stay unrouted. The
    /// survival is because IE 318 is `CRITICALITY ignore`: a RAN that cannot serve
    /// the multicast session must not destroy the unicast one.
    #[tokio::test]
    async fn an_unservable_mbs_join_is_refused_without_failing_the_pdu_session() {
        let (mut task, _rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(32).await;
        key_ue(&mut task, 32, 2, 2);
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();
        // Deliberately NO activation: the TMGI is unknown to this gNB.

        let item = setup_item_with_policy_and_mbs(
            1,
            None,
            vec![MbsSessionJoinRequest {
                tmgi: AMF_MBS_TMGI,
                area_session_id: None,
                associated_qos_flows: vec![],
            }],
        );

        let ok = task
            .setup_one_pdu_session(32, &item, gnb_ip)
            .await
            .expect("the unicast session must survive an unservable MBS join");

        assert_eq!(
            task.mbs_ngap_sessions.session_count(),
            0,
            "a refused join must not conjure the session into existence"
        );
        assert!(
            task.mbs_ngap_sessions.sessions_for_ue(32).is_empty(),
            "a refused join must leave no membership"
        );
        assert!(
            task.find_ue_context(32)
                .is_some_and(|c| c.pdu_session_count() == 1),
            "the unicast PDU session must still be established"
        );

        let decoded =
            nextgsim_ngap::procedures::transfer::decode_setup_response_transfer(&ok.transfer)
                .expect("decode");
        assert_eq!(decoded.mbs_join_outcomes.len(), 1);
        assert!(
            decoded.mbs_join_outcomes[0].refused_with.is_some(),
            "the AMF must be told the join was refused, in \
             MBSSessionFailedtoSetupList (310)"
        );
        assert_eq!(decoded.mbs_join_outcomes[0].tmgi, AMF_MBS_TMGI);
    }

    /// A Modify Request's `MBSSessionToReleaseList` (317) removes that UE's
    /// membership, and leaves every other member in place.
    #[tokio::test]
    async fn a_modify_request_release_list_drops_only_that_ues_membership() {
        use nextgsim_ngap::procedures::pdu_session_resource::{
            PduSessionResourceModifyRequestData, PduSessionResourceModifyRequestItem,
        };

        let (mut task, _rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(33).await;
        key_ue(&mut task, 33, 2, 2);
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();
        activate_mbs_session(&mut task, AMF_MBS_TMGI);

        // UE 33 joins via a Setup Request, and a second UE joins directly so the
        // release has a bystander to spare.
        let item = setup_item_with_policy_and_mbs(
            1,
            None,
            vec![MbsSessionJoinRequest {
                tmgi: AMF_MBS_TMGI,
                area_session_id: None,
                associated_qos_flows: vec![],
            }],
        );
        task.setup_one_pdu_session(33, &item, gnb_ip)
            .await
            .expect("setup");
        task.mbs_ngap_sessions
            .join_ue(&AMF_MBS_TMGI, 99, test_served_cell_id())
            .expect("the bystander joins the same session");
        assert!(task
            .mbs_ngap_sessions
            .get(&AMF_MBS_TMGI)
            .unwrap()
            .has_ue(33));

        // Now a Modify Request that releases UE 33's membership.
        let release_transfer = {
            use nextgsim_ngap::codec::*;
            let entries = vec![PDUSessionResourceModifyRequestTransferProtocolIEs_Entry {
                id: ProtocolIE_ID(ID_MBS_SESSION_TO_RELEASE_LIST),
                criticality: Criticality(Criticality::IGNORE),
                value: PDUSessionResourceModifyRequestTransferProtocolIEs_EntryValue::Id_MBSSessionToReleaseList(
                    MBSSessionToReleaseList(vec![MBSSessionToReleaseItem {
                        mbs_session_id: MBS_SessionID {
                            tmgi: TMGI(AMF_MBS_TMGI.to_vec()),
                            nid: None,
                            ie_extensions: None,
                        },
                        cause: Cause::RadioNetwork(CauseRadioNetwork(
                            CauseRadioNetwork::USER_INACTIVITY,
                        )),
                        ie_extensions: None,
                    }]),
                ),
            }];
            nextgsim_ngap::codec::encode_aper(&PDUSessionResourceModifyRequestTransfer {
                protocol_i_es: PDUSessionResourceModifyRequestTransferProtocolIEs(entries),
            })
            .expect("encode the modify transfer")
        };

        task.handle_pdu_session_resource_modify(
            1,
            0,
            PduSessionResourceModifyRequestData {
                amf_ue_ngap_id: 4242,
                ran_ue_ngap_id: task.find_ue_context(33).expect("ctx").ran_ue_ngap_id as u32,
                pdu_session_resource_modify_list: vec![PduSessionResourceModifyRequestItem {
                    pdu_session_id: 1,
                    nas_pdu: None,
                    transfer: release_transfer,
                }],
            },
        )
        .await;

        let session = task
            .mbs_ngap_sessions
            .get(&AMF_MBS_TMGI)
            .expect("the session outlives its members");
        assert!(
            !session.has_ue(33),
            "the release list must drop UE 33's membership"
        );
        assert!(
            session.has_ue(99),
            "releasing UE 33 must not evict UE 99: the release named one UE"
        );
    }

    /// Deleting a UE context drops its MBS memberships, so a session's member
    /// list does not accumulate UEs that are gone.
    #[tokio::test]
    async fn deleting_a_ue_context_drops_its_mbs_memberships() {
        let (mut task, _rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(34).await;
        key_ue(&mut task, 34, 2, 2);
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();
        activate_mbs_session(&mut task, AMF_MBS_TMGI);

        let item = setup_item_with_policy_and_mbs(
            1,
            None,
            vec![MbsSessionJoinRequest {
                tmgi: AMF_MBS_TMGI,
                area_session_id: None,
                associated_qos_flows: vec![],
            }],
        );
        task.setup_one_pdu_session(34, &item, gnb_ip)
            .await
            .expect("setup");
        task.mbs_ngap_sessions
            .join_ue(&AMF_MBS_TMGI, 99, test_served_cell_id())
            .expect("a bystander");
        assert!(task
            .mbs_ngap_sessions
            .get(&AMF_MBS_TMGI)
            .unwrap()
            .has_ue(34));

        task.delete_ue_context(34).await;

        let session = task.mbs_ngap_sessions.get(&AMF_MBS_TMGI).expect("session");
        assert!(
            !session.has_ue(34),
            "a released UE must not linger as a member of a radiating session"
        );
        assert!(session.has_ue(99), "the other member is untouched");
    }

    /// A deactivation reports how many UEs were receiving the session, which is
    /// only meaningful because joins now actually land.
    ///
    /// Ties the two halves of MBS together: membership arrives on the
    /// UE-associated procedures, and the session-level procedure sees it.
    #[tokio::test]
    async fn a_deactivation_sees_the_members_the_pdu_procedures_added() {
        let (mut task, _rrc_rx, _gtp_rx, _rls_rx) = task_with_live_receivers(35).await;
        key_ue(&mut task, 35, 2, 2);
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();
        activate_mbs_session(&mut task, AMF_MBS_TMGI);

        let item = setup_item_with_policy_and_mbs(
            1,
            None,
            vec![MbsSessionJoinRequest {
                tmgi: AMF_MBS_TMGI,
                area_session_id: None,
                associated_qos_flows: vec![],
            }],
        );
        task.setup_one_pdu_session(35, &item, gnb_ip)
            .await
            .expect("setup");

        let stopped = task
            .mbs_ngap_sessions
            .stop_session(&AMF_MBS_TMGI)
            .expect("the session was activated");
        assert_eq!(
            stopped.joined_ues.len(),
            1,
            "the torn-down session must know it had one member, which it only can \
             because the PDU Session procedure recorded the join"
        );
        assert!(stopped.joined_ues.contains(&35));
    }

    // ======================================================================
    // NRPPa positioning procedures (issue #45, TS 38.455 §8.2)
    // ======================================================================

    /// Build an APER-encoded DL UE-associated NGAP NRPPa transport carrying an
    /// E-CID Measurement Initiation Request, i.e. the bytes an AMF relaying for an
    /// LMF actually puts on N2.
    fn encode_dl_ue_nrppa_ecid_request(
        amf_ue_ngap_id: u64,
        ran_ue_ngap_id: u32,
        transaction_id: u16,
        lmf_ue_measurement_id: u16,
    ) -> Vec<u8> {
        use nextgsim_ngap::codec::generated::{
            Criticality, DownlinkUEAssociatedNRPPaTransport,
            DownlinkUEAssociatedNRPPaTransportProtocolIEs,
            DownlinkUEAssociatedNRPPaTransportProtocolIEs_Entry as Entry,
            DownlinkUEAssociatedNRPPaTransportProtocolIEs_EntryValue as V, InitiatingMessage,
            InitiatingMessageValue, NRPPa_PDU, ProcedureCode, ProtocolIE_ID, AMF_UE_NGAP_ID,
            RAN_UE_NGAP_ID,
        };
        use nextgsim_ngap::codec::nrppa_generated as nrppa;

        // The NRPPa payload: the three mandatory IEs of TS 38.455 §9.1.2.
        let quantities = nrppa::MeasurementQuantities(vec![nrppa::MeasurementQuantities_Entry {
            id: nrppa::ProtocolIE_ID(11),
            criticality: nrppa::Criticality(0),
            value: nrppa::MeasurementQuantities_EntryValue::Id_MeasurementQuantities_Item(
                nrppa::MeasurementQuantities_Item {
                    measurement_quantities_value: nrppa::MeasurementQuantitiesValue(
                        nrppa::MeasurementQuantitiesValue::R_SRP,
                    ),
                    ie_extensions: None,
                },
            ),
        }]);

        use nrppa::E_CIDMeasurementInitiationRequestProtocolIEs_EntryValue as NV;
        let nrppa_ies = vec![
            nrppa::E_CIDMeasurementInitiationRequestProtocolIEs_Entry {
                id: nrppa::ProtocolIE_ID(2),
                criticality: nrppa::Criticality(0),
                value: NV::Id_LMF_UE_Measurement_ID(nrppa::UE_Measurement_ID(
                    lmf_ue_measurement_id,
                )),
            },
            nrppa::E_CIDMeasurementInitiationRequestProtocolIEs_Entry {
                id: nrppa::ProtocolIE_ID(3),
                criticality: nrppa::Criticality(0),
                value: NV::Id_ReportCharacteristics(nrppa::ReportCharacteristics(
                    nrppa::ReportCharacteristics::ON_DEMAND,
                )),
            },
            nrppa::E_CIDMeasurementInitiationRequestProtocolIEs_Entry {
                id: nrppa::ProtocolIE_ID(5),
                criticality: nrppa::Criticality(0),
                value: NV::Id_MeasurementQuantities(quantities),
            },
        ];

        let nrppa_pdu = nrppa::NRPPA_PDU::InitiatingMessage(nrppa::InitiatingMessage {
            procedure_code: nrppa::ProcedureCode(2),
            criticality: nrppa::Criticality(0),
            nrppatransaction_id: nrppa::NRPPATransactionID(transaction_id),
            value: nrppa::InitiatingMessageValue::Id_e_CIDMeasurementInitiation(
                nrppa::E_CIDMeasurementInitiationRequest {
                    protocol_i_es: nrppa::E_CIDMeasurementInitiationRequestProtocolIEs(nrppa_ies),
                },
            ),
        });
        let payload = nextgsim_ngap::codec::encode_aper(&nrppa_pdu).expect("NRPPa encodes");

        let pdu = NGAP_PDU::InitiatingMessage(InitiatingMessage {
            // 8 = id-DownlinkUEAssociatedNRPPaTransport (TS 38.413 §9.3.1.2).
            procedure_code: ProcedureCode(8),
            criticality: Criticality(1),
            value: InitiatingMessageValue::Id_DownlinkUEAssociatedNRPPaTransport(
                DownlinkUEAssociatedNRPPaTransport {
                    protocol_i_es: DownlinkUEAssociatedNRPPaTransportProtocolIEs(vec![
                        Entry {
                            id: ProtocolIE_ID(10),
                            criticality: Criticality(0),
                            value: V::Id_AMF_UE_NGAP_ID(AMF_UE_NGAP_ID(amf_ue_ngap_id)),
                        },
                        Entry {
                            id: ProtocolIE_ID(85),
                            criticality: Criticality(0),
                            value: V::Id_RAN_UE_NGAP_ID(RAN_UE_NGAP_ID(ran_ue_ngap_id)),
                        },
                        Entry {
                            id: ProtocolIE_ID(89),
                            criticality: Criticality(0),
                            value: V::Id_RoutingID(nextgsim_ngap::codec::generated::RoutingID(
                                b"lmf-1".to_vec(),
                            )),
                        },
                        Entry {
                            id: ProtocolIE_ID(46),
                            criticality: Criticality(0),
                            value: V::Id_NRPPa_PDU(NRPPa_PDU(payload)),
                        },
                    ]),
                },
            ),
        });

        encode_ngap_pdu(&pdu).expect("DL NRPPa transport encodes")
    }

    /// Build a DL non-UE-associated NGAP NRPPa transport carrying a TRP
    /// Information Request.
    fn encode_dl_non_ue_nrppa_trp_request(routing_id: &[u8], transaction_id: u16) -> Vec<u8> {
        use nextgsim_ngap::codec::generated::{
            Criticality, DownlinkNonUEAssociatedNRPPaTransport,
            DownlinkNonUEAssociatedNRPPaTransportProtocolIEs,
            DownlinkNonUEAssociatedNRPPaTransportProtocolIEs_Entry as Entry,
            DownlinkNonUEAssociatedNRPPaTransportProtocolIEs_EntryValue as V, InitiatingMessage,
            InitiatingMessageValue, NRPPa_PDU, ProcedureCode, ProtocolIE_ID, RoutingID,
        };
        use nextgsim_ngap::codec::nrppa_generated as nrppa;

        // Ask for nR-PCI (0), nG-RAN-CGI (1) and aRFCN (2).
        let types = [0u8, 1, 2]
            .iter()
            .map(|ty| nrppa::TRPInformationTypeListTRPReq_Entry {
                id: nrppa::ProtocolIE_ID(57),
                criticality: nrppa::Criticality(0),
                value: nrppa::TRPInformationTypeListTRPReq_EntryValue::Id_TRPInformationTypeItem(
                    nrppa::TRPInformationTypeItem(*ty),
                ),
            })
            .collect();

        use nrppa::TRPInformationRequestProtocolIEs_EntryValue as NV;
        let nrppa_pdu = nrppa::NRPPA_PDU::InitiatingMessage(nrppa::InitiatingMessage {
            procedure_code: nrppa::ProcedureCode(16),
            criticality: nrppa::Criticality(0),
            nrppatransaction_id: nrppa::NRPPATransactionID(transaction_id),
            value: nrppa::InitiatingMessageValue::Id_tRPInformationExchange(
                nrppa::TRPInformationRequest {
                    protocol_i_es: nrppa::TRPInformationRequestProtocolIEs(vec![
                        nrppa::TRPInformationRequestProtocolIEs_Entry {
                            id: nrppa::ProtocolIE_ID(29),
                            criticality: nrppa::Criticality(0),
                            value: NV::Id_TRPInformationTypeListTRPReq(
                                nrppa::TRPInformationTypeListTRPReq(types),
                            ),
                        },
                    ]),
                },
            ),
        });
        let payload = nextgsim_ngap::codec::encode_aper(&nrppa_pdu).expect("NRPPa encodes");

        let pdu = NGAP_PDU::InitiatingMessage(InitiatingMessage {
            // 5 = id-DownlinkNonUEAssociatedNRPPaTransport (TS 38.413 §9.3.1.2).
            procedure_code: ProcedureCode(5),
            criticality: Criticality(1),
            value: InitiatingMessageValue::Id_DownlinkNonUEAssociatedNRPPaTransport(
                DownlinkNonUEAssociatedNRPPaTransport {
                    protocol_i_es: DownlinkNonUEAssociatedNRPPaTransportProtocolIEs(vec![
                        Entry {
                            id: ProtocolIE_ID(89),
                            criticality: Criticality(0),
                            value: V::Id_RoutingID(RoutingID(routing_id.to_vec())),
                        },
                        Entry {
                            id: ProtocolIE_ID(46),
                            criticality: Criticality(0),
                            value: V::Id_NRPPa_PDU(NRPPa_PDU(payload)),
                        },
                    ]),
                },
            ),
        });

        encode_ngap_pdu(&pdu).expect("DL non-UE NRPPa transport encodes")
    }

    /// A downlink NRPPa transport carrying `nrppa_pdu`: UE-associated for
    /// `Some((amf_ue_ngap_id, ran_ue_ngap_id))`, non-UE-associated (routing id
    /// 0x0001) for `None`.
    fn encode_dl_nrppa(
        nrppa_pdu: &nextgsim_ngap::codec::nrppa_generated::NRPPA_PDU,
        ue: Option<(u64, u32)>,
    ) -> Vec<u8> {
        use nextgsim_ngap::codec::generated::{
            Criticality, DownlinkNonUEAssociatedNRPPaTransport,
            DownlinkNonUEAssociatedNRPPaTransportProtocolIEs,
            DownlinkNonUEAssociatedNRPPaTransportProtocolIEs_Entry as NonUeEntry,
            DownlinkNonUEAssociatedNRPPaTransportProtocolIEs_EntryValue as NonUeV,
            DownlinkUEAssociatedNRPPaTransport, DownlinkUEAssociatedNRPPaTransportProtocolIEs,
            DownlinkUEAssociatedNRPPaTransportProtocolIEs_Entry as UeEntry,
            DownlinkUEAssociatedNRPPaTransportProtocolIEs_EntryValue as UeV, InitiatingMessage,
            InitiatingMessageValue, NRPPa_PDU, ProcedureCode, ProtocolIE_ID, RoutingID,
            AMF_UE_NGAP_ID, RAN_UE_NGAP_ID,
        };
        let payload = nextgsim_ngap::codec::encode_aper(nrppa_pdu).expect("NRPPa encodes");
        let pdu = match ue {
            Some((amf, ran)) => NGAP_PDU::InitiatingMessage(InitiatingMessage {
                procedure_code: ProcedureCode(8),
                criticality: Criticality(1),
                value: InitiatingMessageValue::Id_DownlinkUEAssociatedNRPPaTransport(
                    DownlinkUEAssociatedNRPPaTransport {
                        protocol_i_es: DownlinkUEAssociatedNRPPaTransportProtocolIEs(vec![
                            UeEntry {
                                id: ProtocolIE_ID(10),
                                criticality: Criticality(0),
                                value: UeV::Id_AMF_UE_NGAP_ID(AMF_UE_NGAP_ID(amf)),
                            },
                            UeEntry {
                                id: ProtocolIE_ID(85),
                                criticality: Criticality(0),
                                value: UeV::Id_RAN_UE_NGAP_ID(RAN_UE_NGAP_ID(ran)),
                            },
                            UeEntry {
                                id: ProtocolIE_ID(89),
                                criticality: Criticality(0),
                                value: UeV::Id_RoutingID(RoutingID(b"lmf-1".to_vec())),
                            },
                            UeEntry {
                                id: ProtocolIE_ID(46),
                                criticality: Criticality(0),
                                value: UeV::Id_NRPPa_PDU(NRPPa_PDU(payload)),
                            },
                        ]),
                    },
                ),
            }),
            None => NGAP_PDU::InitiatingMessage(InitiatingMessage {
                procedure_code: ProcedureCode(5),
                criticality: Criticality(1),
                value: InitiatingMessageValue::Id_DownlinkNonUEAssociatedNRPPaTransport(
                    DownlinkNonUEAssociatedNRPPaTransport {
                        protocol_i_es: DownlinkNonUEAssociatedNRPPaTransportProtocolIEs(vec![
                            NonUeEntry {
                                id: ProtocolIE_ID(89),
                                criticality: Criticality(0),
                                value: NonUeV::Id_RoutingID(RoutingID(vec![0x00, 0x01])),
                            },
                            NonUeEntry {
                                id: ProtocolIE_ID(46),
                                criticality: Criticality(0),
                                value: NonUeV::Id_NRPPa_PDU(NRPPa_PDU(payload)),
                            },
                        ]),
                    },
                ),
            }),
        };
        encode_ngap_pdu(&pdu).expect("DL NRPPa transport encodes")
    }

    /// The NRPPa PDU of the uplink NRPPa transport the task sent, or `None`
    /// when it sent nothing.
    fn sent_nrppa(
        sctp_rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<SctpMessage>>,
    ) -> Option<nextgsim_ngap::codec::nrppa_generated::NRPPA_PDU> {
        use nextgsim_ngap::codec::generated::{
            InitiatingMessageValue as I,
            UplinkNonUEAssociatedNRPPaTransportProtocolIEs_EntryValue as NonUeV,
            UplinkUEAssociatedNRPPaTransportProtocolIEs_EntryValue as UeV,
        };
        let Ok(TaskMessage::Message(SctpMessage::SendMessage { buffer, .. })) = sctp_rx.try_recv()
        else {
            return None;
        };
        let NGAP_PDU::InitiatingMessage(init) = decode_ngap_pdu(buffer.data()).expect("NGAP")
        else {
            panic!("an uplink NRPPa transport");
        };
        let payload = match init.value {
            I::Id_UplinkUEAssociatedNRPPaTransport(ul) => {
                ul.protocol_i_es
                    .0
                    .into_iter()
                    .find_map(|ie| match ie.value {
                        UeV::Id_NRPPa_PDU(p) => Some(p.0),
                        _ => None,
                    })
            }
            I::Id_UplinkNonUEAssociatedNRPPaTransport(ul) => ul
                .protocol_i_es
                .0
                .into_iter()
                .find_map(|ie| match ie.value {
                    NonUeV::Id_NRPPa_PDU(p) => Some(p.0),
                    _ => None,
                }),
            other => panic!("an uplink NRPPa transport, got {other:?}"),
        };
        Some(nextgsim_ngap::codec::decode_aper(&payload.expect("NRPPa-PDU")).expect("NRPPa"))
    }

    fn hex_nrppa(s: &str) -> nextgsim_ngap::codec::nrppa_generated::NRPPA_PDU {
        let bytes: Vec<u8> = s
            .split_whitespace()
            .map(|b| u8::from_str_radix(b, 16).unwrap())
            .collect();
        nextgsim_ngap::codec::decode_aper(&bytes).expect("lmfd's vector decodes")
    }

    /// A MEASUREMENT REQUEST as lmfd sends it: TRP 1, onDemand, gNB-RxTxTimeDiff,
    /// and the SRS Configuration the gNB gave.
    fn lmfd_measurement_request(
        srs: Option<nextgsim_ngap::codec::nrppa_generated::SRSConfiguration>,
    ) -> nextgsim_ngap::codec::nrppa_generated::NRPPA_PDU {
        use nextgsim_ngap::codec::nrppa_generated as nrppa;
        use nrppa::MeasurementRequestProtocolIEs_EntryValue as V;
        let ie = |id: u16, value: V| nrppa::MeasurementRequestProtocolIEs_Entry {
            id: nrppa::ProtocolIE_ID(id),
            criticality: nrppa::Criticality(0),
            value,
        };
        let mut ies = vec![
            ie(39, V::Id_LMF_Measurement_ID(nrppa::Measurement_ID(5))),
            ie(
                41,
                V::Id_TRP_MeasurementRequestList(nrppa::TRP_MeasurementRequestList(vec![
                    nrppa::TRP_MeasurementRequestItem {
                        trp_id: nrppa::TRP_ID(1),
                        search_window_information: None,
                        ie_extensions: None,
                    },
                ])),
            ),
            ie(
                3,
                V::Id_ReportCharacteristics(nrppa::ReportCharacteristics(0)),
            ),
            ie(
                52,
                V::Id_TRPMeasurementQuantities(nrppa::TRPMeasurementQuantities(vec![
                    nrppa::TRPMeasurementQuantitiesList_Item {
                        trp_measurement_type: nrppa::TRPMeasurementType(0),
                        timing_reporting_granularity_factor: None,
                        ie_extensions: None,
                    },
                ])),
            ),
        ];
        if let Some(srs) = srs {
            ies.push(ie(26, V::Id_SRSConfiguration(srs)));
        }
        nrppa::NRPPA_PDU::InitiatingMessage(nrppa::InitiatingMessage {
            procedure_code: nrppa::ProcedureCode(11),
            criticality: nrppa::Criticality(0),
            nrppatransaction_id: nrppa::NRPPATransactionID(30),
            value: nrppa::InitiatingMessageValue::Id_Measurement(nrppa::MeasurementRequest {
                protocol_i_es: nrppa::MeasurementRequestProtocolIEs(ies),
            }),
        })
    }

    fn deactivation(set: u8) -> nextgsim_ngap::codec::nrppa_generated::NRPPA_PDU {
        use nextgsim_ngap::codec::nrppa_generated as nrppa;
        use nrppa::PositioningDeactivationProtocolIEs_EntryValue as V;
        nrppa::NRPPA_PDU::InitiatingMessage(nrppa::InitiatingMessage {
            procedure_code: nrppa::ProcedureCode(18),
            criticality: nrppa::Criticality(1),
            nrppatransaction_id: nrppa::NRPPATransactionID(31),
            value: nrppa::InitiatingMessageValue::Id_positioningDeactivation(
                nrppa::PositioningDeactivation {
                    protocol_i_es: nrppa::PositioningDeactivationProtocolIEs(vec![
                        nrppa::PositioningDeactivationProtocolIEs_Entry {
                            id: nrppa::ProtocolIE_ID(53),
                            criticality: nrppa::Criticality(1),
                            value: V::Id_AbortTransmission(
                                nrppa::AbortTransmission::DeactivateSRSResourceSetID(
                                    nrppa::SRSResourceSetID(set),
                                ),
                            ),
                        },
                    ]),
                },
            ),
        })
    }

    /// #347: lmfd's Multi-RTT run against the gNB, in its order. Positioning
    /// Information (with SRS), Positioning Activation, Measurement, Positioning
    /// Deactivation; then a second Measurement finds no SRS transmitting.
    #[tokio::test]
    async fn a_multi_rtt_run_measures_the_gnb_rx_tx_of_the_srs_ue() {
        use nextgsim_ngap::codec::nrppa_generated as nrppa;
        let (mut task, mut sctp_rx, ran) = seed_task_with_ue().await;
        let ue = Some((777, ran as u32));
        // The UE is 150 m away: a 1000.7 ns round trip.
        task.task_base.ue_distances.set(10, 150.0);

        // 1. Positioning Information (lmfd's vector): the SRS Configuration.
        let dl = encode_dl_nrppa(
            &hex_nrppa("00 09 00 00 01 09 00 00 01 00 0c 40 02 01 08"),
            ue,
        );
        task.handle_ngap_pdu(1, 2, OctetString::from_slice(&dl))
            .await;
        let Some(nrppa::NRPPA_PDU::SuccessfulOutcome(info)) = sent_nrppa(&mut sctp_rx) else {
            panic!("a PositioningInformationResponse");
        };
        let nrppa::SuccessfulOutcomeValue::Id_positioningInformationExchange(info) = info.value
        else {
            panic!("a PositioningInformationResponse");
        };
        let srs = info
            .protocol_i_es
            .0
            .into_iter()
            .find_map(|ie| {
                match ie.value {
                nrppa::PositioningInformationResponseProtocolIEs_EntryValue::Id_SRSConfiguration(
                    c,
                ) => Some(c),
                _ => None,
            }
            })
            .expect("§8.2.6.2: the SRS Configuration");
        let set =
            nextgsim_ngap::procedures::nrppa::multi_rtt::srs_configuration_resource_sets(&srs)[0].0;

        // Before the activation, nothing is transmitting.
        let dl = encode_dl_nrppa(&lmfd_measurement_request(Some(srs.clone())), None);
        task.handle_ngap_pdu(1, 0, OctetString::from_slice(&dl))
            .await;
        assert!(matches!(
            sent_nrppa(&mut sctp_rx),
            Some(nrppa::NRPPA_PDU::UnsuccessfulOutcome(_))
        ));

        // 2. Positioning Activation of that set (lmfd's vector, set id replaced).
        let mut activation = hex_nrppa("00 11 00 00 00 09 00 00 01 00 2c 00 02 01 80");
        if let nrppa::NRPPA_PDU::InitiatingMessage(init) = &mut activation {
            if let nrppa::InitiatingMessageValue::Id_positioningActivation(req) = &mut init.value {
                for ie in &mut req.protocol_i_es.0 {
                    if let nrppa::PositioningActivationRequestProtocolIEs_EntryValue::Id_SRSType(
                        nrppa::SRSType::SemipersistentSRS(sp),
                    ) = &mut ie.value
                    {
                        sp.srs_resource_set_id = nrppa::SRSResourceSetID(set);
                    }
                }
            }
        }
        let dl = encode_dl_nrppa(&activation, ue);
        task.handle_ngap_pdu(1, 2, OctetString::from_slice(&dl))
            .await;
        assert!(matches!(
            sent_nrppa(&mut sctp_rx),
            Some(nrppa::NRPPA_PDU::SuccessfulOutcome(
                nrppa::SuccessfulOutcome {
                    value: nrppa::SuccessfulOutcomeValue::Id_positioningActivation(_),
                    ..
                }
            ))
        ));

        // 3. The Measurement: gNB Rx-Tx = 2 * 150 m / c.
        let dl = encode_dl_nrppa(&lmfd_measurement_request(Some(srs.clone())), None);
        task.handle_ngap_pdu(1, 0, OctetString::from_slice(&dl))
            .await;
        let Some(nrppa::NRPPA_PDU::SuccessfulOutcome(m)) = sent_nrppa(&mut sctp_rx) else {
            panic!("a MeasurementResponse");
        };
        let nrppa::SuccessfulOutcomeValue::Id_Measurement(m) = m.value else {
            panic!("a MeasurementResponse");
        };
        let list = m
            .protocol_i_es
            .0
            .into_iter()
            .find_map(|ie| {
                match ie.value {
                nrppa::MeasurementResponseProtocolIEs_EntryValue::Id_TRP_MeasurementResponseList(
                    l,
                ) => Some(l),
                _ => None,
            }
            })
            .expect("the TRP Measurement Response List");
        assert_eq!(list.0.len(), 1);
        assert_eq!(list.0[0].trp_id.0, 1);
        let nrppa::TrpMeasuredResultsValue::GNB_RxTxTimeDiff(rx_tx) =
            &list.0[0].measurement_result.0[0].measured_results_value
        else {
            panic!("a gNB Rx-Tx time difference");
        };
        let nrppa::GNBRxTxTimeDiffMeas::K0(v) = &rx_tx.rx_tx_time_diff else {
            panic!("k0");
        };
        // lmfd: ns = (v - 985024) * T_c.
        let ns = (f64::from(v.0) - 985_024.0) * 1e9 / (480_000.0 * 4096.0);
        let expected_ns = 2.0 * 150.0 / 299_792_458.0 * 1e9;
        assert!(
            (ns - expected_ns).abs() < 0.6,
            "{ns} ns vs {expected_ns} ns"
        );

        // 4. Deactivation: not answered, and the SRS stops.
        let dl = encode_dl_nrppa(&deactivation(set), ue);
        task.handle_ngap_pdu(1, 2, OctetString::from_slice(&dl))
            .await;
        assert!(sent_nrppa(&mut sctp_rx).is_none(), "§8.2.10 is class 2");
        let dl = encode_dl_nrppa(&lmfd_measurement_request(Some(srs)), None);
        task.handle_ngap_pdu(1, 0, OctetString::from_slice(&dl))
            .await;
        assert!(matches!(
            sent_nrppa(&mut sctp_rx),
            Some(nrppa::NRPPA_PDU::UnsuccessfulOutcome(_))
        ));
    }

    /// #347: a UE the RLS does not hear cannot be measured.
    #[tokio::test]
    async fn the_gnb_answers_failure_when_it_cannot_measure() {
        use nextgsim_ngap::codec::nrppa_generated as nrppa;
        let (mut task, mut sctp_rx, _ran) = seed_task_with_ue().await;

        // Configured and periodic (transmitting), but no distance: no measurement.
        let srs = task
            .positioning_srs
            .configure(
                10,
                nextgsim_ngap::procedures::nrppa::SrsResourceType::Periodic,
                0,
                0,
                |_| true,
            )
            .unwrap();
        let dl = encode_dl_nrppa(
            &lmfd_measurement_request(Some(
                nextgsim_ngap::procedures::nrppa::build_srs_configuration(&srs),
            )),
            None,
        );
        task.handle_ngap_pdu(1, 0, OctetString::from_slice(&dl))
            .await;
        assert!(matches!(
            sent_nrppa(&mut sctp_rx),
            Some(nrppa::NRPPA_PDU::UnsuccessfulOutcome(_))
        ));
        // With the distance it is measured.
        task.task_base.ue_distances.set(10, 30.0);
        task.handle_ngap_pdu(1, 0, OctetString::from_slice(&dl))
            .await;
        assert!(matches!(
            sent_nrppa(&mut sctp_rx),
            Some(nrppa::NRPPA_PDU::SuccessfulOutcome(_))
        ));
    }

    /// An E-CID Measurement Initiation Request fed into the SCTP-facing dispatch
    /// is answered with an UplinkUEAssociatedNRPPaTransport carrying a decodable
    /// E-CID response — NOT an Error Indication.
    ///
    /// This drives `handle_ngap_pdu`, the method the SCTP receive loop calls for
    /// every `NgapMessage::ReceiveNgapPdu`, so it exercises the production path
    /// rather than the handler in isolation.
    #[tokio::test]
    async fn test_dl_nrppa_ecid_request_is_answered_with_an_uplink_transport() {
        use nextgsim_ngap::codec::generated::{
            InitiatingMessageValue, UplinkUEAssociatedNRPPaTransportProtocolIEs_EntryValue as V,
        };
        use nextgsim_ngap::codec::nrppa_generated as nrppa;

        let (mut task, mut sctp_rx, ran) = seed_task_with_ue().await;
        let inbound = encode_dl_ue_nrppa_ecid_request(777, ran as u32, 7, 3);

        task.handle_ngap_pdu(1, 2, OctetString::from_slice(&inbound))
            .await;

        let reply = match sctp_rx.try_recv() {
            Ok(TaskMessage::Message(SctpMessage::SendMessage { buffer, .. })) => {
                buffer.data().to_vec()
            }
            other => panic!("expected an outbound NRPPa answer, got {other:?}"),
        };

        // It must NOT be an Error Indication -- the defect this issue names.
        assert!(
            decode_error_indication(&reply).is_err(),
            "an E-CID request must not be answered with an Error Indication"
        );

        // Positively: an UplinkUEAssociatedNRPPaTransport (NGAP 50) naming the
        // same UE and carrying an E-CID response with the serving cell and RSRP.
        let ngap = decode_ngap_pdu(&reply).expect("the answer must be a valid NGAP PDU");
        let NGAP_PDU::InitiatingMessage(init) = &ngap else {
            panic!("expected an NGAP InitiatingMessage, got {ngap:?}");
        };
        assert_eq!(
            init.procedure_code.0, 50,
            "id-UplinkUEAssociatedNRPPaTransport"
        );
        let InitiatingMessageValue::Id_UplinkUEAssociatedNRPPaTransport(ul) = &init.value else {
            panic!("expected an UplinkUEAssociatedNRPPaTransport");
        };

        let mut amf_id = None;
        let mut ran_id = None;
        let mut routing_id = None;
        let mut payload = None;
        for ie in &ul.protocol_i_es.0 {
            match &ie.value {
                V::Id_AMF_UE_NGAP_ID(id) => amf_id = Some(id.0),
                V::Id_RAN_UE_NGAP_ID(id) => ran_id = Some(id.0),
                V::Id_RoutingID(r) => routing_id = Some(r.0.clone()),
                V::Id_NRPPa_PDU(p) => payload = Some(p.0.clone()),
            }
        }
        // #374: TS 38.413 §9.2.9.2, mandatory with criticality reject.
        assert_eq!(
            routing_id.as_deref(),
            Some(&b"lmf-1"[..]),
            "the Routing ID is echoed"
        );
        assert_eq!(amf_id, Some(777), "the answer must name the requested UE");
        assert_eq!(ran_id, Some(ran as u32));

        let inner: nrppa::NRPPA_PDU =
            nextgsim_ngap::codec::decode_aper(&payload.expect("NRPPa-PDU IE present"))
                .expect("the tunnelled NRPPa PDU must decode");
        let nrppa::NRPPA_PDU::SuccessfulOutcome(outcome) = inner else {
            panic!("TS 38.455 §8.2.1.2 requires a successful outcome");
        };
        assert_eq!(outcome.procedure_code.0, 2, "id-e-CIDMeasurementInitiation");
        assert_eq!(
            outcome.nrppatransaction_id.0, 7,
            "the transactionID must be echoed"
        );

        let nrppa::SuccessfulOutcomeValue::Id_e_CIDMeasurementInitiation(resp) = &outcome.value
        else {
            panic!("expected an E-CIDMeasurementInitiationResponse");
        };

        use nrppa::E_CIDMeasurementInitiationResponseProtocolIEs_EntryValue as RV;
        let mut lmf_id = None;
        let mut result = None;
        for ie in &resp.protocol_i_es.0 {
            match &ie.value {
                RV::Id_LMF_UE_Measurement_ID(id) => lmf_id = Some(id.0),
                RV::Id_E_CID_MeasurementResult(r) => result = Some(r.clone()),
                _ => {}
            }
        }
        assert_eq!(lmf_id, Some(3), "the LMF's measurement id must be echoed");

        let result = result.expect("the response must carry an E-CID-MeasurementResult");

        // The serving cell is this gNB's configured cell, reached through the
        // production config rather than a test constant.
        let config = test_config();
        assert_eq!(
            result.serving_cell_id.plmn_identity.0,
            config.plmn.to_ran_octets()
        );
        let nrppa::NG_RANCell::NR_CellID(nci) = &result.serving_cell_id.ng_ra_ncell else {
            panic!("a gNB must report an NR cell identity");
        };
        let decoded_nci = nci.0.iter().fold(0u64, |acc, b| (acc << 1) | u64::from(*b));
        assert_eq!(decoded_nci, config.nci & 0xF_FFFF_FFFF);

        // And a radio quantity: SS-RSRP, at the configured level. -85 dBm is
        // offset 71 in ValueRSRP-NR's -156..-31 window.
        let measured = result
            .measured_results
            .expect("the response must carry a radio quantity");
        let nrppa::MeasuredResultsValue::Choice_Extension(ext) = &measured.0[0] else {
            panic!("SS-RSRP rides in the CHOICE extension arm");
        };
        let nrppa::MeasuredResultsValue_choice_ExtensionValue::Id_ResultSS_RSRP(rsrp) = &ext.value
        else {
            panic!("expected a ResultSS-RSRP");
        };
        assert_eq!(
            rsrp.0[0].value_ss_rsrp_cell.as_ref().map(|v| v.0),
            Some((config.nrppa_serving_rsrp_dbm + 156) as u8),
            "the reported RSRP must be the configured serving-cell level"
        );
        assert_eq!(rsrp.0[0].nr_arfcn.0, config.dl_arfcn);
    }

    /// A TRP Information Request arriving non-UE-associated is answered on the
    /// non-UE-associated uplink transport, on stream 0, with this node's TRPs.
    #[tokio::test]
    async fn test_dl_nrppa_trp_request_is_answered_on_the_non_ue_transport() {
        use nextgsim_ngap::codec::generated::{
            InitiatingMessageValue, UplinkNonUEAssociatedNRPPaTransportProtocolIEs_EntryValue as V,
        };
        use nextgsim_ngap::codec::nrppa_generated as nrppa;

        let (mut task, mut sctp_rx, _ran) = seed_task_with_ue().await;
        let routing_id = [0xAAu8, 0xBB];
        let inbound = encode_dl_non_ue_nrppa_trp_request(&routing_id, 21);

        task.handle_ngap_pdu(1, 0, OctetString::from_slice(&inbound))
            .await;

        let (reply, stream) = match sctp_rx.try_recv() {
            Ok(TaskMessage::Message(SctpMessage::SendMessage { buffer, stream, .. })) => {
                (buffer.data().to_vec(), stream)
            }
            other => panic!("expected an outbound NRPPa answer, got {other:?}"),
        };
        assert_eq!(
            stream, 0,
            "non-UE-associated signalling uses stream 0 (TS 38.412 §7)"
        );
        assert!(
            decode_error_indication(&reply).is_err(),
            "a TRP Information Request must not be answered with an Error Indication"
        );

        let ngap = decode_ngap_pdu(&reply).expect("valid NGAP");
        let NGAP_PDU::InitiatingMessage(init) = &ngap else {
            panic!("expected an InitiatingMessage");
        };
        assert_eq!(
            init.procedure_code.0, 47,
            "id-UplinkNonUEAssociatedNRPPaTransport"
        );
        let InitiatingMessageValue::Id_UplinkNonUEAssociatedNRPPaTransport(ul) = &init.value else {
            panic!("expected an UplinkNonUEAssociatedNRPPaTransport");
        };

        let mut echoed = None;
        let mut payload = None;
        for ie in &ul.protocol_i_es.0 {
            match &ie.value {
                V::Id_RoutingID(r) => echoed = Some(r.0.clone()),
                V::Id_NRPPa_PDU(p) => payload = Some(p.0.clone()),
            }
        }
        assert_eq!(
            echoed.as_deref(),
            Some(&routing_id[..]),
            "the RoutingID must be echoed so the answer reaches the originating LMF"
        );

        let inner: nrppa::NRPPA_PDU =
            nextgsim_ngap::codec::decode_aper(&payload.expect("payload")).expect("NRPPa decodes");
        let nrppa::NRPPA_PDU::SuccessfulOutcome(outcome) = inner else {
            panic!("§8.2.8 requires a TRPInformationResponse");
        };
        assert_eq!(outcome.procedure_code.0, 16, "id-tRPInformationExchange");

        let nrppa::SuccessfulOutcomeValue::Id_tRPInformationExchange(resp) = &outcome.value else {
            panic!("expected a TRPInformationResponse");
        };
        use nrppa::TRPInformationResponseProtocolIEs_EntryValue as RV;
        let RV::Id_TRPInformationListTRPResp(list) = &resp.protocol_i_es.0[0].value else {
            panic!("the response must carry id-TRPInformationListTRPResp");
        };

        let config = test_config();
        let reported: Vec<u16> = list.0.iter().map(|e| e.trp_information.trp_id.0).collect();
        assert_eq!(
            reported, config.nrppa_trp_ids,
            "the node must report the TRPs it is configured with"
        );
        assert_eq!(
            list.0[0]
                .trp_information
                .trp_information_type_response_list
                .0
                .len(),
            3,
            "three information types were requested, so three are answered"
        );
    }

    /// The counterpart of the two tests above: a Positioning Information Request
    /// is answered too, so all three §8.2 procedures reach the wire.
    #[tokio::test]
    async fn test_dl_nrppa_positioning_information_request_is_answered() {
        use nextgsim_ngap::codec::generated::{
            Criticality, DownlinkUEAssociatedNRPPaTransport,
            DownlinkUEAssociatedNRPPaTransportProtocolIEs,
            DownlinkUEAssociatedNRPPaTransportProtocolIEs_Entry as Entry,
            DownlinkUEAssociatedNRPPaTransportProtocolIEs_EntryValue as V, InitiatingMessage,
            InitiatingMessageValue, NRPPa_PDU, ProcedureCode, ProtocolIE_ID, AMF_UE_NGAP_ID,
            RAN_UE_NGAP_ID,
        };
        use nextgsim_ngap::codec::nrppa_generated as nrppa;

        let (mut task, mut sctp_rx, ran) = seed_task_with_ue().await;

        // Every IE of a PositioningInformationRequest is OPTIONAL (§9.1.10), so
        // an empty container is a legal request.
        let nrppa_pdu = nrppa::NRPPA_PDU::InitiatingMessage(nrppa::InitiatingMessage {
            procedure_code: nrppa::ProcedureCode(9),
            criticality: nrppa::Criticality(0),
            nrppatransaction_id: nrppa::NRPPATransactionID(33),
            value: nrppa::InitiatingMessageValue::Id_positioningInformationExchange(
                nrppa::PositioningInformationRequest {
                    protocol_i_es: nrppa::PositioningInformationRequestProtocolIEs(vec![]),
                },
            ),
        });
        let payload = nextgsim_ngap::codec::encode_aper(&nrppa_pdu).expect("encodes");

        let pdu = NGAP_PDU::InitiatingMessage(InitiatingMessage {
            procedure_code: ProcedureCode(8),
            criticality: Criticality(1),
            value: InitiatingMessageValue::Id_DownlinkUEAssociatedNRPPaTransport(
                DownlinkUEAssociatedNRPPaTransport {
                    protocol_i_es: DownlinkUEAssociatedNRPPaTransportProtocolIEs(vec![
                        Entry {
                            id: ProtocolIE_ID(10),
                            criticality: Criticality(0),
                            value: V::Id_AMF_UE_NGAP_ID(AMF_UE_NGAP_ID(5)),
                        },
                        Entry {
                            id: ProtocolIE_ID(85),
                            criticality: Criticality(0),
                            value: V::Id_RAN_UE_NGAP_ID(RAN_UE_NGAP_ID(ran as u32)),
                        },
                        Entry {
                            id: ProtocolIE_ID(89),
                            criticality: Criticality(0),
                            value: V::Id_RoutingID(nextgsim_ngap::codec::generated::RoutingID(
                                b"lmf-1".to_vec(),
                            )),
                        },
                        Entry {
                            id: ProtocolIE_ID(46),
                            criticality: Criticality(0),
                            value: V::Id_NRPPa_PDU(NRPPa_PDU(payload)),
                        },
                    ]),
                },
            ),
        });
        let inbound = encode_ngap_pdu(&pdu).expect("encodes");

        task.handle_ngap_pdu(1, 2, OctetString::from_slice(&inbound))
            .await;

        let reply = match sctp_rx.try_recv() {
            Ok(TaskMessage::Message(SctpMessage::SendMessage { buffer, .. })) => {
                buffer.data().to_vec()
            }
            other => panic!("expected an outbound NRPPa answer, got {other:?}"),
        };
        assert!(
            decode_error_indication(&reply).is_err(),
            "§8.2.6 must be answered, not rejected"
        );

        let ngap = decode_ngap_pdu(&reply).expect("valid NGAP");
        let NGAP_PDU::InitiatingMessage(init) = &ngap else {
            panic!("expected an InitiatingMessage");
        };
        let InitiatingMessageValue::Id_UplinkUEAssociatedNRPPaTransport(ul) = &init.value else {
            panic!("expected an UplinkUEAssociatedNRPPaTransport");
        };

        use nextgsim_ngap::codec::generated::UplinkUEAssociatedNRPPaTransportProtocolIEs_EntryValue as UV;
        let payload = ul
            .protocol_i_es
            .0
            .iter()
            .find_map(|ie| match &ie.value {
                UV::Id_NRPPa_PDU(p) => Some(p.0.clone()),
                _ => None,
            })
            .expect("NRPPa-PDU IE present");

        let inner: nrppa::NRPPA_PDU =
            nextgsim_ngap::codec::decode_aper(&payload).expect("NRPPa decodes");
        let nrppa::NRPPA_PDU::SuccessfulOutcome(outcome) = inner else {
            panic!("expected a PositioningInformationResponse");
        };
        assert_eq!(
            outcome.procedure_code.0, 9,
            "id-positioningInformationExchange"
        );
        assert_eq!(outcome.nrppatransaction_id.0, 33);

        let nrppa::SuccessfulOutcomeValue::Id_positioningInformationExchange(resp) = &outcome.value
        else {
            panic!("expected a PositioningInformationResponse");
        };
        use nrppa::PositioningInformationResponseProtocolIEs_EntryValue as RV;
        let RV::Id_SFNInitialisationTime(time) = &resp.protocol_i_es.0[0].value else {
            panic!("the response must carry id-SFNInitialisationTime");
        };
        assert_eq!(
            time.0.len(),
            64,
            "RelativeTime1900 is BIT STRING (SIZE(64))"
        );
    }

    /// Successive E-CID measurements get distinct RAN-UE-Measurement-IDs, so an
    /// LMF running two measurements can tell the node's answers apart
    /// (TS 38.455 §9.2.4).
    #[tokio::test]
    async fn test_successive_ecid_measurements_get_distinct_ran_measurement_ids() {
        use nextgsim_ngap::codec::generated::{
            InitiatingMessageValue, UplinkUEAssociatedNRPPaTransportProtocolIEs_EntryValue as V,
        };
        use nextgsim_ngap::codec::nrppa_generated as nrppa;

        let (mut task, mut sctp_rx, ran) = seed_task_with_ue().await;

        let mut ran_ids = Vec::new();
        for transaction in [1u16, 2] {
            let inbound = encode_dl_ue_nrppa_ecid_request(777, ran as u32, transaction, 3);
            task.handle_ngap_pdu(1, 2, OctetString::from_slice(&inbound))
                .await;

            let reply = match sctp_rx.try_recv() {
                Ok(TaskMessage::Message(SctpMessage::SendMessage { buffer, .. })) => {
                    buffer.data().to_vec()
                }
                other => panic!("expected an NRPPa answer, got {other:?}"),
            };
            let ngap = decode_ngap_pdu(&reply).expect("valid NGAP");
            let NGAP_PDU::InitiatingMessage(init) = &ngap else {
                panic!("expected an InitiatingMessage");
            };
            let InitiatingMessageValue::Id_UplinkUEAssociatedNRPPaTransport(ul) = &init.value
            else {
                panic!("expected an uplink transport");
            };
            let payload = ul
                .protocol_i_es
                .0
                .iter()
                .find_map(|ie| match &ie.value {
                    V::Id_NRPPa_PDU(p) => Some(p.0.clone()),
                    _ => None,
                })
                .expect("payload");
            let inner: nrppa::NRPPA_PDU =
                nextgsim_ngap::codec::decode_aper(&payload).expect("decodes");
            let nrppa::NRPPA_PDU::SuccessfulOutcome(outcome) = inner else {
                panic!("expected a successful outcome");
            };
            let nrppa::SuccessfulOutcomeValue::Id_e_CIDMeasurementInitiation(resp) = &outcome.value
            else {
                panic!("expected an E-CID response");
            };
            use nrppa::E_CIDMeasurementInitiationResponseProtocolIEs_EntryValue as RV;
            let ran_measurement_id = resp
                .protocol_i_es
                .0
                .iter()
                .find_map(|ie| match &ie.value {
                    RV::Id_RAN_UE_Measurement_ID(id) => Some(id.0),
                    _ => None,
                })
                .expect("RAN-UE-Measurement-ID is mandatory");
            ran_ids.push(ran_measurement_id);
        }

        assert_ne!(
            ran_ids[0], ran_ids[1],
            "two measurements must not share one RAN-UE-Measurement-ID"
        );
        assert!(
            ran_ids.iter().all(|id| *id >= 1),
            "UE-Measurement-ID starts at 1, so 0 is not encodable"
        );
    }

    /// UE-Measurement-ID is `INTEGER (1..15, ..., 16..256)` (TS 38.455 §9.2.4):
    /// 16..256 are extension values. Before #231 the codec refused to encode
    /// them, so the 16th E-CID measurement this node answered — and any LMF
    /// measurement id of 16 or more — produced no reply at all. Both ids past the
    /// root must now go out, and the allocator must wrap after 256, not 255.
    #[tokio::test]
    async fn test_ecid_measurement_ids_past_the_root_are_answered() {
        use nextgsim_ngap::codec::generated::{
            InitiatingMessageValue, UplinkUEAssociatedNRPPaTransportProtocolIEs_EntryValue as V,
        };
        use nextgsim_ngap::codec::nrppa_generated as nrppa;
        use nrppa::E_CIDMeasurementInitiationResponseProtocolIEs_EntryValue as RV;

        let (mut task, mut sctp_rx, ran) = seed_task_with_ue().await;
        // The next RAN id the node allocates is the first extension value.
        task.next_nrppa_measurement_id = 16;

        let inbound = encode_dl_ue_nrppa_ecid_request(777, ran as u32, 1, 200);
        task.handle_ngap_pdu(1, 2, OctetString::from_slice(&inbound))
            .await;
        let reply = match sctp_rx.try_recv() {
            Ok(TaskMessage::Message(SctpMessage::SendMessage { buffer, .. })) => {
                buffer.data().to_vec()
            }
            other => panic!("an LMF id of 200 and a RAN id of 16 must be answered, got {other:?}"),
        };
        let NGAP_PDU::InitiatingMessage(init) = decode_ngap_pdu(&reply).expect("valid NGAP") else {
            panic!("expected an InitiatingMessage");
        };
        let InitiatingMessageValue::Id_UplinkUEAssociatedNRPPaTransport(ul) = &init.value else {
            panic!("expected an uplink transport");
        };
        let payload = ul
            .protocol_i_es
            .0
            .iter()
            .find_map(|ie| match &ie.value {
                V::Id_NRPPa_PDU(p) => Some(p.0.clone()),
                _ => None,
            })
            .expect("payload");
        let nrppa::NRPPA_PDU::SuccessfulOutcome(outcome) =
            nextgsim_ngap::codec::decode_aper::<nrppa::NRPPA_PDU>(&payload).expect("decodes")
        else {
            panic!("expected a successful outcome");
        };
        let nrppa::SuccessfulOutcomeValue::Id_e_CIDMeasurementInitiation(resp) = &outcome.value
        else {
            panic!("expected an E-CID response");
        };
        let (mut lmf_id, mut ran_id) = (None, None);
        for ie in &resp.protocol_i_es.0 {
            match &ie.value {
                RV::Id_LMF_UE_Measurement_ID(id) => lmf_id = Some(id.0),
                RV::Id_RAN_UE_Measurement_ID(id) => ran_id = Some(id.0),
                _ => {}
            }
        }
        assert_eq!(lmf_id, Some(200), "the LMF's extension-range id is echoed");
        assert_eq!(
            ran_id,
            Some(16),
            "the node's first extension-range id is sent"
        );

        task.next_nrppa_measurement_id = 256;
        assert_eq!(
            task.next_nrppa_measurement_id(),
            256,
            "256 is the last valid id"
        );
        assert_eq!(
            task.next_nrppa_measurement_id(),
            1,
            "and the allocator wraps to 1"
        );
    }

    /// An NRPPa procedure this gNB does not implement still earns an Error
    /// Indication, which is the conformant reply to an unsupported procedure
    /// (TS 38.413 §8.7.5) — adding the NRPPa arm must not silently swallow it.
    #[tokio::test]
    async fn test_unsupported_nrppa_procedure_still_earns_an_error_indication() {
        use nextgsim_ngap::codec::generated::{
            Criticality, DownlinkUEAssociatedNRPPaTransport,
            DownlinkUEAssociatedNRPPaTransportProtocolIEs,
            DownlinkUEAssociatedNRPPaTransportProtocolIEs_Entry as Entry,
            DownlinkUEAssociatedNRPPaTransportProtocolIEs_EntryValue as V, InitiatingMessage,
            InitiatingMessageValue, NRPPa_PDU, ProcedureCode, ProtocolIE_ID, AMF_UE_NGAP_ID,
            RAN_UE_NGAP_ID,
        };
        use nextgsim_ngap::codec::nrppa_generated as nrppa;

        let (mut task, mut sctp_rx, ran) = seed_task_with_ue().await;

        // Procedure 6, OTDOA Information Exchange: a real NRPPa procedure this
        // node does not answer.
        let nrppa_pdu = nrppa::NRPPA_PDU::InitiatingMessage(nrppa::InitiatingMessage {
            procedure_code: nrppa::ProcedureCode(6),
            criticality: nrppa::Criticality(0),
            nrppatransaction_id: nrppa::NRPPATransactionID(1),
            value: nrppa::InitiatingMessageValue::Id_oTDOAInformationExchange(
                nrppa::OTDOAInformationRequest {
                    protocol_i_es: nrppa::OTDOAInformationRequestProtocolIEs(vec![]),
                },
            ),
        });
        let payload = nextgsim_ngap::codec::encode_aper(&nrppa_pdu).expect("encodes");

        let pdu = NGAP_PDU::InitiatingMessage(InitiatingMessage {
            procedure_code: ProcedureCode(8),
            criticality: Criticality(1),
            value: InitiatingMessageValue::Id_DownlinkUEAssociatedNRPPaTransport(
                DownlinkUEAssociatedNRPPaTransport {
                    protocol_i_es: DownlinkUEAssociatedNRPPaTransportProtocolIEs(vec![
                        Entry {
                            id: ProtocolIE_ID(10),
                            criticality: Criticality(0),
                            value: V::Id_AMF_UE_NGAP_ID(AMF_UE_NGAP_ID(1)),
                        },
                        Entry {
                            id: ProtocolIE_ID(85),
                            criticality: Criticality(0),
                            value: V::Id_RAN_UE_NGAP_ID(RAN_UE_NGAP_ID(ran as u32)),
                        },
                        Entry {
                            id: ProtocolIE_ID(89),
                            criticality: Criticality(0),
                            value: V::Id_RoutingID(nextgsim_ngap::codec::generated::RoutingID(
                                b"lmf-1".to_vec(),
                            )),
                        },
                        Entry {
                            id: ProtocolIE_ID(46),
                            criticality: Criticality(0),
                            value: V::Id_NRPPa_PDU(NRPPa_PDU(payload)),
                        },
                    ]),
                },
            ),
        });
        let inbound = encode_ngap_pdu(&pdu).expect("encodes");

        task.handle_ngap_pdu(1, 2, OctetString::from_slice(&inbound))
            .await;

        let reply = match sctp_rx.try_recv() {
            Ok(TaskMessage::Message(SctpMessage::SendMessage { buffer, .. })) => {
                buffer.data().to_vec()
            }
            other => panic!("expected an Error Indication, got {other:?}"),
        };
        let err = decode_error_indication(&reply)
            .expect("an unsupported NRPPa procedure must earn an Error Indication");
        assert_eq!(
            err.criticality_diagnostics
                .as_ref()
                .and_then(|d| d.procedure_code),
            Some(8),
            "the diagnostics must name the NGAP transport that could not be handled"
        );
    }

    // ------------------------------------------------------------------
    // TS 38.413 §10.3.4 at the dispatch gate, through `handle_ngap_pdu`.
    // ------------------------------------------------------------------

    fn overload_with(criticality: u8) -> Vec<u8> {
        crate::ngap::unknown_ies::tests::overload_start_with_unknown_ie(9999, criticality).0
    }

    fn amf_state(task: &NgapTask) -> AmfState {
        task.amf_contexts.get(&1).expect("amf").state
    }

    /// An unknown `ignore` IE: the Overload Start is applied and nothing is sent.
    /// Before the gate the default decode refused the message, so it was answered
    /// as undecodable and the overload was never applied.
    #[tokio::test]
    async fn an_unknown_ignore_ie_does_not_stop_the_procedure() {
        let (mut task, mut sctp_rx, _) = seed_task_with_ue().await;
        task.handle_ngap_pdu(1, 0, OctetString::from_slice(&overload_with(1)))
            .await;
        assert_eq!(amf_state(&task), AmfState::Overloaded);
        assert!(drain_sctp(&mut sctp_rx).is_empty(), "ignore is silent");
    }

    /// An unknown `notify` IE: applied, and one Error Indication names the IE.
    #[tokio::test]
    async fn an_unknown_notify_ie_is_applied_and_reported() {
        let (mut task, mut sctp_rx, _) = seed_task_with_ue().await;
        task.handle_ngap_pdu(1, 0, OctetString::from_slice(&overload_with(2)))
            .await;
        assert_eq!(amf_state(&task), AmfState::Overloaded);
        let sent = drain_sctp(&mut sctp_rx);
        assert_eq!(sent.len(), 1, "exactly one Error Indication");
        let ei = decode_error_indication(&sent[0]).expect("an Error Indication");
        let diag = ei.criticality_diagnostics.expect("diagnostics");
        assert_eq!(diag.procedure_code, Some(22));
        assert_eq!(diag.ies_criticality_diagnostics.len(), 1);
        assert_eq!(diag.ies_criticality_diagnostics[0].ie_id, 9999);
    }

    /// An unknown `reject` IE: the Overload Start is NOT applied, and the AMF is
    /// told with an abstract-syntax-error-reject Error Indication.
    #[tokio::test]
    async fn an_unknown_reject_ie_stops_the_procedure() {
        use nextgsim_ngap::procedures::ng_setup::{NgSetupFailureCause, ProtocolCause};
        let (mut task, mut sctp_rx, _) = seed_task_with_ue().await;
        task.handle_ngap_pdu(1, 0, OctetString::from_slice(&overload_with(0)))
            .await;
        assert_eq!(
            amf_state(&task),
            AmfState::Ready,
            "the procedure is not executed"
        );
        let sent = drain_sctp(&mut sctp_rx);
        assert_eq!(sent.len(), 1);
        let ei = decode_error_indication(&sent[0]).expect("an Error Indication");
        assert!(matches!(
            ei.cause,
            Some(NgSetupFailureCause::Protocol(
                ProtocolCause::AbstractSyntaxErrorReject
            ))
        ));
    }

    /// Every SCTP send, with its stream.
    fn drain_sends(
        rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<SctpMessage>>,
    ) -> Vec<(u16, Vec<u8>)> {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            if let TaskMessage::Message(SctpMessage::SendMessage { buffer, stream, .. }) = msg {
                out.push((stream, buffer.data().to_vec()));
            }
        }
        out
    }

    /// The (IE id, criticality) items of a Criticality Diagnostics.
    fn diagnosed(
        d: &CriticalityDiagnosticsInfo,
    ) -> Vec<(
        u16,
        nextgsim_ngap::procedures::error_indication::CriticalityValue,
    )> {
        d.ies_criticality_diagnostics
            .iter()
            .map(|i| (i.ie_id, i.ie_criticality))
            .collect()
    }

    /// The Criticality Diagnostics of an encoded UE CONTEXT MODIFICATION RESPONSE.
    fn ucm_response_diagnostics(bytes: &[u8]) -> Option<CriticalityDiagnosticsInfo> {
        use nextgsim_ngap::codec::generated::{
            SuccessfulOutcomeValue, UEContextModificationResponseProtocolIEs_EntryValue as V,
        };
        use nextgsim_ngap::procedures::error_indication::parse_criticality_diagnostics;
        let NGAP_PDU::SuccessfulOutcome(o) = decode_ngap_pdu(bytes).expect("decodes") else {
            panic!("expected a SuccessfulOutcome");
        };
        let SuccessfulOutcomeValue::Id_UEContextModification(r) = o.value else {
            panic!("expected a UE Context Modification Response");
        };
        r.protocol_i_es.0.iter().find_map(|ie| match &ie.value {
            V::Id_CriticalityDiagnostics(d) => Some(parse_criticality_diagnostics(d).unwrap()),
            _ => None,
        })
    }

    /// #268 (1), TS 38.413 §10.3.4.2 "Ignore IE and Notify Sender" in a message
    /// initiating a procedure with a response: the procedure runs, and the IE is
    /// reported in that response's Criticality Diagnostics -- not by Error
    /// Indication.
    #[tokio::test]
    async fn a_notify_ie_in_a_class_1_request_is_reported_in_its_response() {
        use nextgsim_ngap::procedures::error_indication::CriticalityValue;
        let (mut task, mut sctp_rx, ran) = seed_task_with_ue().await;
        let request = crate::ngap::unknown_ies::tests::with_unknown_ie(
            &crate::ngap::unknown_ies::tests::ucm_request(555, ran as u32),
            9999,
            2,
        );
        task.handle_ngap_pdu(1, 2, OctetString::from_slice(&request))
            .await;

        let sent = drain_sends(&mut sctp_rx);
        assert_eq!(
            sent.len(),
            1,
            "the response alone, no Error Indication: {sent:?}"
        );
        let (stream, response) = &sent[0];
        assert_eq!(*stream, 2);
        assert_eq!(response_ids(response), (555, ran as u32));
        let diag = ucm_response_diagnostics(response).expect("Criticality Diagnostics");
        assert_eq!(diagnosed(&diag), vec![(9999, CriticalityValue::Notify)]);
        assert_eq!(
            task.find_ue_context(10)
                .unwrap()
                .as_security
                .as_ref()
                .unwrap()
                .kgnb,
            [0x22u8; 32],
            "the procedure ran with the understood IEs"
        );
        assert!(
            task.pending_notify_lock().is_none(),
            "the report was consumed"
        );
    }

    /// #268 (2), §10.3.4.2 "Reject IE" in a request whose procedure has a
    /// failure message: none of it is executed and the AMF gets that failure
    /// message (cause abstract-syntax-error-reject, the IE named), on the UE's
    /// stream -- not an Error Indication.
    #[tokio::test]
    async fn a_reject_ie_in_a_request_with_a_failure_message_earns_the_failure() {
        use nextgsim_ngap::codec::generated::{Cause, CauseProtocol};
        use nextgsim_ngap::procedures::error_indication::CriticalityValue;
        let (mut task, mut sctp_rx, ran) = seed_task_with_ue().await;
        task.activate_as_security(10, [0x11u8; 32], &caps(0xC000, 0xC000))
            .await;
        let request = crate::ngap::unknown_ies::tests::with_unknown_ie(
            &crate::ngap::unknown_ies::tests::ucm_request(555, ran as u32),
            9999,
            0,
        );
        task.handle_ngap_pdu(1, 2, OctetString::from_slice(&request))
            .await;

        let sent = drain_sends(&mut sctp_rx);
        assert_eq!(sent.len(), 1, "{sent:?}");
        let (stream, failure) = &sent[0];
        assert_eq!(*stream, 2, "UE-associated");
        let (ids, cause, diag) = crate::ngap::unknown_ies::tests::ucm_failure(failure);
        assert_eq!(ids, Some((555, ran as u32)));
        assert_eq!(
            cause,
            Cause::Protocol(CauseProtocol(CauseProtocol::ABSTRACT_SYNTAX_ERROR_REJECT))
        );
        assert_eq!(diagnosed(&diag), vec![(9999, CriticalityValue::Reject)]);
        assert_eq!(
            task.find_ue_context(10)
                .unwrap()
                .as_security
                .as_ref()
                .unwrap()
                .kgnb,
            [0x11u8; 32],
            "the procedure is not executed"
        );
    }

    /// #268 (3), §8.7.5.2: an Error Indication about a UE-associated message
    /// carries its AMF and RAN UE NGAP IDs and uses UE-associated signalling --
    /// for a notify IE in a Class 2 message (reported by Error Indication) and a
    /// reject IE in a message whose procedure has no failure message.
    #[tokio::test]
    async fn an_error_indication_about_a_ue_associated_message_carries_its_ue_ngap_ids() {
        use nextgsim_ngap::procedures::error_indication::CriticalityValue;
        for (criticality, expected) in [
            (2u8, CriticalityValue::Notify),
            (0u8, CriticalityValue::Reject),
        ] {
            let (mut task, mut sctp_rx, ran) = seed_task_with_ue().await;
            let message = crate::ngap::unknown_ies::tests::with_unknown_ie(
                &crate::ngap::unknown_ies::tests::dl_nas(555, ran as u32),
                9999,
                criticality,
            );
            task.handle_ngap_pdu(1, 3, OctetString::from_slice(&message))
                .await;
            let indications: Vec<(u16, ErrorIndicationData)> = drain_sends(&mut sctp_rx)
                .into_iter()
                .filter_map(|(stream, p)| decode_error_indication(&p).ok().map(|e| (stream, e)))
                .collect();
            assert_eq!(indications.len(), 1, "criticality {criticality}");
            let (stream, ei) = &indications[0];
            assert_eq!(
                (ei.amf_ue_ngap_id, ei.ran_ue_ngap_id),
                (Some(555), Some(ran as u32)),
                "criticality {criticality}"
            );
            assert_eq!(*stream, 3, "UE-associated signalling");
            assert_eq!(
                diagnosed(ei.criticality_diagnostics.as_ref().unwrap()),
                vec![(9999, expected)]
            );
        }
    }

    /// TS 23.502 §4.2.6 step 1 / TS 38.413 §9.2.2.4: a UE Context Release
    /// Request for a UE with PDU sessions lists them (IE 133).
    #[tokio::test]
    async fn a_release_request_lists_the_ues_pdu_sessions() {
        use nextgsim_ngap::procedures::ue_context_release::parse_ue_context_release_request;
        let (mut task, mut sctp_rx, _) = seed_task_with_ue().await;
        let ctx = task.ue_contexts.get_mut(&10).expect("ue");
        ctx.amf_ue_ngap_id = Some(7777);
        for psi in [6u8, 5] {
            ctx.add_pdu_session(NgapPduSession {
                qos_flows: Vec::new(),
                psi,
                qfi: Some(1),
                uplink_teid: 1,
                downlink_teid: 2,
                upf_address: "10.0.0.1".parse().unwrap(),
                up_security_policy: UpSecurityPolicy::locally_configured_default(),
                up_security: DrbSecurityDecision::default(),
                drbs: Vec::new(),
                drb_specs: Vec::new(),
            });
        }
        task.handle_ue_context_release_request(10, UeReleaseRequestCause::RadioLinkFailure)
            .await;
        let sent = drain_sctp(&mut sctp_rx);
        let req = sent
            .iter()
            .find_map(|b| {
                decode_ngap_pdu(b)
                    .ok()
                    .and_then(|p| parse_ue_context_release_request(&p).ok())
            })
            .expect("a UE Context Release Request");
        assert_eq!(req.pdu_session_ids, vec![5, 6]);
    }

    /// #352, TS 38.413 §8.3.2 / §9.3.1.2: a user-inactivity release request
    /// carries cause radioNetwork "user-inactivity" on the wire.
    #[tokio::test]
    async fn a_user_inactivity_release_request_carries_cause_user_inactivity() {
        use nextgsim_ngap::procedures::ue_context_release::parse_ue_context_release_request;
        let (mut task, mut sctp_rx, _) = seed_task_with_ue().await;
        task.ue_contexts.get_mut(&10).expect("ue").amf_ue_ngap_id = Some(7777);
        task.handle_ue_context_release_request(10, UeReleaseRequestCause::UserInactivity)
            .await;
        let sent = drain_sctp(&mut sctp_rx);
        let req = sent
            .iter()
            .find_map(|b| {
                decode_ngap_pdu(b)
                    .ok()
                    .and_then(|p| parse_ue_context_release_request(&p).ok())
            })
            .expect("a UE Context Release Request");
        assert!(
            matches!(
                req.cause,
                NgSetupFailureCause::RadioNetwork(RadioNetworkCause::UserInactivity)
            ),
            "{:?}",
            req.cause
        );
    }

    /// #704, TS 38.413 §8.3.2 / §9.3.1.2: a release asked for because the
    /// initial AS security activation failed carries cause radioNetwork
    /// "failure in the radio interface procedure" on the wire.
    #[tokio::test]
    async fn a_failed_as_security_activation_asks_for_release_with_its_cause_704() {
        use nextgsim_ngap::procedures::ue_context_release::parse_ue_context_release_request;
        let (mut task, mut sctp_rx, _) = seed_task_with_ue().await;
        task.ue_contexts.get_mut(&10).expect("ue").amf_ue_ngap_id = Some(7777);
        task.handle_ue_context_release_request(
            10,
            UeReleaseRequestCause::AsSecurityActivationFailure,
        )
        .await;
        let sent = drain_sctp(&mut sctp_rx);
        let req = sent
            .iter()
            .find_map(|b| {
                decode_ngap_pdu(b)
                    .ok()
                    .and_then(|p| parse_ue_context_release_request(&p).ok())
            })
            .expect("a UE Context Release Request");
        assert!(
            matches!(
                req.cause,
                NgSetupFailureCause::RadioNetwork(
                    RadioNetworkCause::FailureInRadioInterfaceProcedure
                )
            ),
            "{:?}",
            req.cause
        );
    }

    // ========================================================================
    // RACS (TS 23.501 §5.4.4.1a, TS 38.413 §8.14) -- issue #120
    // ========================================================================

    use nextgsim_ngap::procedures::initial_context_setup::{
        AllowedSnssaiValue, GuamiValue, InitialContextSetupRequestData,
    };
    use nextgsim_ngap::procedures::ue_radio_capability::{
        decode_ue_radio_capability_id_mapping_request, decode_ue_radio_capability_info_indication,
        encode_ue_radio_capability_id_mapping_response, UeRadioCapabilityIdMappingResponseData,
    };

    fn racs_ics(
        ran_ue_ngap_id: u32,
        capability: Option<Vec<u8>>,
        id: Option<Vec<u8>>,
    ) -> InitialContextSetupRequestData {
        InitialContextSetupRequestData {
            mobility_restrictions: None,
            amf_ue_ngap_id: 7777,
            ran_ue_ngap_id,
            old_amf: None,
            ue_aggregate_max_bit_rate: None,
            guami: GuamiValue {
                plmn_identity: [0x09, 0xF1, 0x07],
                amf_region_id: 2,
                amf_set_id: 1,
                amf_pointer: 0,
            },
            allowed_nssai: vec![AllowedSnssaiValue { sst: 1, sd: None }],
            ue_security_capabilities: UeSecurityCapabilitiesValue {
                nr_encryption_algorithms: 0xE000,
                nr_integrity_algorithms: 0xE000,
                eutra_encryption_algorithms: None,
                eutra_integrity_algorithms: None,
            },
            security_key: [0x11; 32],
            nas_pdu: None,
            pdu_session_setup_list: Vec::new(),
            ue_radio_capability: capability,
            ue_radio_capability_id: id,
            location_reporting: None,
        }
    }

    /// What reached RRC about capabilities: `Some(None)` for an enquiry,
    /// `Some(Some(bytes))` for a capability handed over, per message in order.
    fn drain_rrc_capability(
        rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::RrcMessage>>,
    ) -> Vec<(i32, Option<Vec<u8>>)> {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            match msg {
                TaskMessage::Message(RrcMessage::UeCapabilityEnquiry { ue_id }) => {
                    out.push((ue_id, None))
                }
                TaskMessage::Message(RrcMessage::UeRadioCapability {
                    ue_id,
                    ue_radio_capability,
                }) => out.push((ue_id, Some(ue_radio_capability))),
                _ => {}
            }
        }
        out
    }

    fn mapping_requests(pdus: &[Vec<u8>]) -> Vec<Vec<u8>> {
        pdus.iter()
            .filter_map(|p| decode_ue_radio_capability_id_mapping_request(p).ok())
            .collect()
    }

    async fn ran_id(task: &NgapTask, ue_id: i32) -> u32 {
        task.find_ue_context(ue_id).expect("ue").ran_ue_ngap_id as u32
    }

    /// **#670**, TS 38.413 §8.3.1.2: an INITIAL CONTEXT SETUP REQUEST whose PDU
    /// sessions all fail still establishes the NG UE context, so the answer is an
    /// INITIAL CONTEXT SETUP RESPONSE with every session, and its unsuccessful
    /// transfer, in the PDU Session Resource Failed to Setup List -- not an
    /// INITIAL CONTEXT SETUP FAILURE (§8.3.1.3, for a context that cannot be
    /// established, on which the AMF "may consider that the NAS PDU ... was not
    /// delivered"). The NAS-PDU did go to the UE.
    #[tokio::test]
    async fn an_ics_whose_sessions_all_fail_is_answered_with_a_response_670() {
        use nextgsim_ngap::codec::generated::*;
        use nextgsim_ngap::procedures::transfer::decode_setup_unsuccessful_transfer;
        let (mut task, mut rrc_rx, _gtp, mut sctp_rx) = task_with_sctp(1).await;
        let ran = ran_id(&task, 1).await;
        let nas = vec![0x7E, 0x02, 0x11, 0x22, 0x33, 0x44, 0x01, 0x7E, 0x00, 0x42];
        let mut ics = racs_ics(ran, Some(vec![1]), None);
        ics.nas_pdu = Some(nas.clone());
        // Two sessions whose transfer does not decode: both fail
        // (transfer-syntax-error).
        ics.pdu_session_setup_list = [3, 4]
            .into_iter()
            .map(|psi| {
                let mut item = setup_item_with_policy(psi, None);
                item.transfer = vec![0xFF];
                item
            })
            .collect();
        task.handle_initial_context_setup_request(1, 1, ics).await;

        let mut nas_sent = Vec::new();
        while let Ok(TaskMessage::Message(m)) = rrc_rx.try_recv() {
            if let RrcMessage::NasDelivery { pdu, .. } = m {
                nas_sent.push(pdu.data().to_vec());
            }
        }
        assert_eq!(nas_sent, vec![nas], "the NAS-PDU went to the UE");

        let answers: Vec<NGAP_PDU> = drain_sctp(&mut sctp_rx)
            .iter()
            .filter_map(|b| decode_ngap_pdu(b).ok())
            .filter(|p| {
                matches!(
                    p,
                    NGAP_PDU::SuccessfulOutcome(SuccessfulOutcome {
                        value: SuccessfulOutcomeValue::Id_InitialContextSetup(_),
                        ..
                    }) | NGAP_PDU::UnsuccessfulOutcome(UnsuccessfulOutcome {
                        value: UnsuccessfulOutcomeValue::Id_InitialContextSetup(_),
                        ..
                    })
                )
            })
            .collect();
        assert_eq!(answers.len(), 1, "one answer to the ICS");
        let NGAP_PDU::SuccessfulOutcome(SuccessfulOutcome {
            value: SuccessfulOutcomeValue::Id_InitialContextSetup(response),
            ..
        }) = &answers[0]
        else {
            panic!(
                "an INITIAL CONTEXT SETUP RESPONSE, not a FAILURE: {:?}",
                answers[0]
            );
        };
        let mut failed = Vec::new();
        let mut set_up = false;
        for ie in &response.protocol_i_es.0 {
            match &ie.value {
                InitialContextSetupResponseProtocolIEs_EntryValue::Id_PDUSessionResourceFailedToSetupListCxtRes(list) => {
                    for item in &list.0 {
                        assert!(decode_setup_unsuccessful_transfer(
                            &item.pdu_session_resource_setup_unsuccessful_transfer.0
                        )
                        .is_ok());
                        failed.push(item.pdu_session_id.0);
                    }
                }
                InitialContextSetupResponseProtocolIEs_EntryValue::Id_PDUSessionResourceSetupListCxtRes(_) => set_up = true,
                _ => {}
            }
        }
        assert_eq!(failed, vec![3, 4], "every session in the failed list");
        assert!(!set_up, "no Setup List: nothing was set up");
    }

    /// TS 38.413 §8.3.1.2 + §8.14.3: an ICS carrying only an ID the gNB has never
    /// seen makes it ask the AMF -- once, however many UEs present that ID -- and NOT
    /// ask the UE.
    #[tokio::test]
    async fn an_unknown_id_is_mapped_by_the_amf_once_for_all_ues_presenting_it() {
        let (mut task, mut rrc_rx, _gtp, mut sctp_rx) = task_with_sctp(1).await;
        task.create_ue_context(2, 1).await.expect("ue 2");
        let id = vec![0x10, 0x20, 0x30];
        for ue in [1, 2] {
            let ran = ran_id(&task, ue).await;
            task.handle_initial_context_setup_request(1, 1, racs_ics(ran, None, Some(id.clone())))
                .await;
        }
        let sent = drain_sctp(&mut sctp_rx);
        assert_eq!(
            mapping_requests(&sent),
            vec![id.clone()],
            "exactly one mapping request"
        );
        assert!(
            drain_rrc_capability(&mut rrc_rx).is_empty(),
            "no UE capability enquiry and nothing applied while the mapping is outstanding"
        );
        assert_eq!(task.racs_pending.get(&id).map(Vec::len), Some(2));
    }

    /// The mapping response fills the cache and resolves every waiting UE; a later
    /// UE with the same ID is resolved from the cache with no new request.
    #[tokio::test]
    async fn the_mapping_response_resolves_waiters_and_later_ues_hit_the_cache() {
        let (mut task, mut rrc_rx, _gtp, mut sctp_rx) = task_with_sctp(1).await;
        task.create_ue_context(2, 1).await.expect("ue 2");
        let id = vec![0x42];
        let cap = vec![0x00, 0x18, 0x80, 0x1A, 0xB0];
        for ue in [1, 2] {
            let ran = ran_id(&task, ue).await;
            task.handle_initial_context_setup_request(1, 1, racs_ics(ran, None, Some(id.clone())))
                .await;
        }
        drain_sctp(&mut sctp_rx);
        drain_rrc_capability(&mut rrc_rx);

        let response = encode_ue_radio_capability_id_mapping_response(
            &UeRadioCapabilityIdMappingResponseData {
                ue_radio_capability_id: id.clone(),
                ue_radio_capability: cap.clone(),
            },
        )
        .unwrap();
        task.handle_ngap_pdu(1, 0, OctetString::from_slice(&response))
            .await;

        let mut applied = drain_rrc_capability(&mut rrc_rx);
        applied.sort();
        assert_eq!(
            applied,
            vec![(1, Some(cap.clone())), (2, Some(cap.clone()))]
        );
        assert!(task.racs_pending.is_empty());
        assert!(!task
            .guard_timers
            .is_pending(GuardTimer::RacsMapping { ue_id: 1 }));

        task.create_ue_context(3, 1).await.expect("ue 3");
        let ran = ran_id(&task, 3).await;
        task.handle_initial_context_setup_request(1, 1, racs_ics(ran, None, Some(id)))
            .await;
        assert!(
            mapping_requests(&drain_sctp(&mut sctp_rx)).is_empty(),
            "cache hit: no request"
        );
        assert_eq!(drain_rrc_capability(&mut rrc_rx), vec![(3, Some(cap))]);
    }

    /// Capability and ID together: use the capability, remember the pair, ask no one.
    #[tokio::test]
    async fn a_capability_with_its_id_is_used_and_cached() {
        let (mut task, mut rrc_rx, _gtp, mut sctp_rx) = task_with_sctp(1).await;
        let ran = ran_id(&task, 1).await;
        task.handle_initial_context_setup_request(
            1,
            1,
            racs_ics(ran, Some(vec![9, 9]), Some(vec![0x77])),
        )
        .await;
        assert!(mapping_requests(&drain_sctp(&mut sctp_rx)).is_empty());
        assert_eq!(
            drain_rrc_capability(&mut rrc_rx),
            vec![(1, Some(vec![9, 9]))]
        );
        let plmn = test_config().plmn.to_ran_octets();
        assert_eq!(task.racs_cache.get(&(plmn, vec![0x77])), Some(vec![9, 9]));
    }

    /// TS 38.413 §8.3.1.2: neither IE -- the gNB retrieves the capability from the UE.
    #[tokio::test]
    async fn neither_capability_nor_id_asks_the_ue() {
        let (mut task, mut rrc_rx, _gtp, mut sctp_rx) = task_with_sctp(1).await;
        let ran = ran_id(&task, 1).await;
        task.handle_initial_context_setup_request(1, 1, racs_ics(ran, None, None))
            .await;
        assert!(mapping_requests(&drain_sctp(&mut sctp_rx)).is_empty());
        assert_eq!(drain_rrc_capability(&mut rrc_rx), vec![(1, None)]);
    }

    /// No answer to the mapping: stop waiting and fall back to the UE.
    #[tokio::test]
    async fn an_unanswered_mapping_falls_back_to_the_ue_on_timeout() {
        let (mut task, mut rrc_rx, _gtp, mut sctp_rx) = task_with_sctp(1).await;
        let ran = ran_id(&task, 1).await;
        let before = Instant::now();
        task.handle_initial_context_setup_request(1, 1, racs_ics(ran, None, Some(vec![1])))
            .await;
        drain_sctp(&mut sctp_rx);
        drain_rrc_capability(&mut rrc_rx);
        task.process_expired_guard_timers(
            before + Duration::from_secs(super::super::racs::RACS_MAPPING_TIMEOUT_SECS + 1),
        )
        .await;
        assert_eq!(drain_rrc_capability(&mut rrc_rx), vec![(1, None)]);
        assert!(task.racs_pending.is_empty());
    }

    /// A released UE stops waiting on the mapping.
    #[tokio::test]
    async fn a_released_ue_no_longer_waits_on_a_mapping() {
        let (mut task, _rrc_rx, _gtp, _sctp_rx) = task_with_sctp(1).await;
        let ran = ran_id(&task, 1).await;
        task.handle_initial_context_setup_request(1, 1, racs_ics(ran, None, Some(vec![5])))
            .await;
        task.delete_ue_context(1).await;
        assert!(task.racs_pending.is_empty());
        assert!(!task
            .guard_timers
            .is_pending(GuardTimer::RacsMapping { ue_id: 1 }));
    }

    /// TS 38.413 §8.14.1: what the UE reported goes to the AMF as a UE RADIO
    /// CAPABILITY INFO INDICATION on the UE's stream, with its NGAP IDs.
    #[tokio::test]
    async fn a_capability_from_the_ue_is_reported_to_the_amf() {
        let (mut task, _rrc_rx, _gtp, mut sctp_rx) = task_with_sctp(1).await;
        let ran = ran_id(&task, 1).await;
        task.report_ue_radio_capability(1, vec![0xAB, 0xCD]).await;
        let ind: Vec<_> = drain_sctp(&mut sctp_rx)
            .iter()
            .filter_map(|p| decode_ue_radio_capability_info_indication(p).ok())
            .collect();
        assert_eq!(ind.len(), 1);
        assert_eq!(ind[0].amf_ue_ngap_id, 7777);
        assert_eq!(ind[0].ran_ue_ngap_id, ran);
        assert_eq!(ind[0].ue_radio_capability, vec![0xAB, 0xCD]);
    }

    // ---- RACS in the other messages that carry the ID or the capability (#254) ----

    use nextgsim_ngap::procedures::nas_transport::{
        encode_downlink_nas_transport, DownlinkNasTransportParams,
    };
    use nextgsim_ngap::procedures::ue_radio_capability::{
        decode_ue_radio_capability_check_response, encode_ue_radio_capability_check_request,
        UeRadioCapabilityCheckRequestData,
    };

    /// A real `UERadioAccessCapabilityInformation` around one NR container, with or
    /// without `voiceOverNR` (TS 38.331 §6.3.3).
    fn nr_capability(voice: bool) -> Vec<u8> {
        use nextgsim_rrc::procedures::ue_capability::{
            build_nr_capability_container, encode_ue_radio_access_capability_information,
            with_voice_over_nr, RatType, UeCapabilityRatContainer,
        };
        let mut nr = build_nr_capability_container(78, false).unwrap();
        if voice {
            nr = with_voice_over_nr(&nr).unwrap();
        }
        encode_ue_radio_access_capability_information(&[UeCapabilityRatContainer {
            rat_type: RatType::Nr,
            container: nr,
        }])
        .unwrap()
    }

    fn dl_nas_params(
        ran: u32,
        cap: Option<Vec<u8>>,
        id: Option<Vec<u8>>,
        info_request: bool,
    ) -> Vec<u8> {
        encode_downlink_nas_transport(&DownlinkNasTransportParams {
            amf_ue_ngap_id: 7777,
            ran_ue_ngap_id: ran,
            nas_pdu: vec![0x7E, 0x00, 0x56],
            old_amf: None,
            ran_paging_priority: None,
            index_to_rfsp: None,
            ue_ambr: None,
            allowed_nssai: None,
            ue_radio_capability: cap,
            ue_capability_info_request: info_request,
            ue_radio_capability_id: id,
        })
        .unwrap()
    }

    /// TS 38.413 §8.6.2.2: a DL NAS Transport's UE Radio Capability is stored and
    /// used (and cached under its ID); a bare unknown ID is mapped -- and the UE is
    /// never asked from a DL NAS Transport.
    #[tokio::test]
    async fn a_dl_nas_transport_capability_is_used_and_its_id_mapped() {
        let (mut task, mut rrc_rx, _gtp, mut sctp_rx) = task_with_sctp(1).await;
        task.create_ue_context(2, 1).await.expect("ue 2");
        let (r1, r2) = (ran_id(&task, 1).await, ran_id(&task, 2).await);

        let pdu = dl_nas_params(r1, Some(vec![7, 7]), Some(vec![0x31]), false);
        task.handle_ngap_pdu(1, 1, OctetString::from_slice(&pdu))
            .await;
        assert!(drain_rrc_capability(&mut rrc_rx).contains(&(1, Some(vec![7, 7]))));
        assert_eq!(
            task.racs_cache
                .get(&(task.task_base.config.plmn.to_ran_octets(), vec![0x31])),
            Some(vec![7, 7]),
            "the pair is cached"
        );

        let pdu = dl_nas_params(r2, None, Some(vec![0x32]), false);
        task.handle_ngap_pdu(1, 1, OctetString::from_slice(&pdu))
            .await;
        assert_eq!(
            mapping_requests(&drain_sctp(&mut sctp_rx)),
            vec![vec![0x32]]
        );
        assert!(drain_rrc_capability(&mut rrc_rx).is_empty(), "no enquiry");
    }

    /// §8.6.2.2 "Interaction with the UE Radio Capability Info Indication procedure":
    /// with AS security active the UE is enquired at once; before it, the request
    /// waits for Initial Context Setup (TS 38.331 §5.6.1.1) and is honoured there.
    #[tokio::test]
    async fn a_ue_capability_info_request_enquires_the_ue_once_secured() {
        let (mut task, mut rrc_rx, _gtp, _sctp_rx) = task_with_sctp(1).await;
        let ran = ran_id(&task, 1).await;
        let pdu = dl_nas_params(ran, None, None, true);
        task.handle_ngap_pdu(1, 1, OctetString::from_slice(&pdu))
            .await;
        assert!(
            drain_rrc_capability(&mut rrc_rx).is_empty(),
            "not before AS security"
        );
        assert!(task.capability_info_requested.contains(&1));

        // ICS carrying the capability: the resolution itself would not enquire, so the
        // deferred request does.
        task.handle_initial_context_setup_request(1, 1, racs_ics(ran, Some(vec![1]), None))
            .await;
        let rrc = drain_rrc_capability(&mut rrc_rx);
        assert!(rrc.contains(&(1, None)), "deferred enquiry made: {rrc:?}");
        assert!(!task.capability_info_requested.contains(&1));

        // Now secured: a further request enquires immediately.
        let pdu = dl_nas_params(ran, None, None, true);
        task.handle_ngap_pdu(1, 1, OctetString::from_slice(&pdu))
            .await;
        assert_eq!(drain_rrc_capability(&mut rrc_rx), vec![(1, None)]);
    }

    /// TS 38.413 §8.3.4.2: a UE Context Modification carrying a *new* UE Radio
    /// Capability ID re-resolves it even though the UE holds a capability; the same
    /// ID again changes nothing.
    #[tokio::test]
    async fn a_new_id_in_ue_context_modification_is_resolved_afresh() {
        let (mut task, _rrc_rx, _gtp, mut sctp_rx) = task_with_sctp(1).await;
        let ran = ran_id(&task, 1).await;
        task.handle_initial_context_setup_request(
            1,
            1,
            racs_ics(ran, Some(vec![1, 1]), Some(vec![0x50])),
        )
        .await;
        drain_sctp(&mut sctp_rx);

        let mut data = UeContextModificationRequestData {
            new_amf_ue_ngap_id: None,
            new_guami: None,
            amf_ue_ngap_id: 7777,
            ran_ue_ngap_id: ran,
            ue_aggregate_max_bit_rate: None,
            ue_security_capabilities: None,
            security_key: None,
            ue_radio_capability_id: Some(vec![0x50]),
        };
        task.handle_ngap_pdu(1, 1, OctetString::from_slice(&encode_ucm_request(&data)))
            .await;
        assert!(
            mapping_requests(&drain_sctp(&mut sctp_rx)).is_empty(),
            "same ID"
        );

        data.ue_radio_capability_id = Some(vec![0x51]);
        task.handle_ngap_pdu(1, 1, OctetString::from_slice(&encode_ucm_request(&data)))
            .await;
        assert_eq!(
            mapping_requests(&drain_sctp(&mut sctp_rx)),
            vec![vec![0x51]]
        );
        assert_eq!(
            task.find_ue_context(1).unwrap().ue_radio_capability,
            Some(vec![1, 1]),
            "the held capability stays in use until the new one is known"
        );
    }

    /// TS 23.502 §4.9.1.3.2 step 9: the target takes the UE radio capability from the
    /// Source to Target container's HandoverPreparationInformation, and so does not
    /// map the ID -- it caches the pair instead.
    #[tokio::test]
    async fn the_handover_target_reads_the_capability_from_the_container() {
        let (mut task, mut rrc_rx, _gtp, mut sctp_rx) = task_with_sctp(1).await;
        let nr = nextgsim_rrc::procedures::ue_capability::build_nr_capability_container(78, false)
            .unwrap();
        let rrc_container = encode_handover_preparation_information(&HandoverPreparationParams {
            nr_capability: Some(nr),
        })
        .unwrap();
        let container = encode_source_to_target_container(&SourceToTargetContainerParams {
            rrc_container,
            target_cell: HandoverNrCgiValue {
                plmn_identity: [0x09, 0xF1, 0x07],
                nr_cell_identity: 0x10,
            },
            source_cell: HandoverNrCgiValue {
                plmn_identity: [0x09, 0xF1, 0x07],
                nr_cell_identity: 0x20,
            },
            time_in_source_cell_s: 5,
            dl_forwarding_proposed: Vec::new(),
        })
        .unwrap();
        let pdu = handover_request(
            &[],
            Some(HandoverSecurityContext {
                next_hop_chaining_count: 1,
                next_hop_nh: [0xA5; 32],
            }),
        );
        let mut ho_req = nextgsim_ngap::procedures::handover::parse_handover_request(&pdu).unwrap();
        let expected =
            capability_from_source_to_target_container(&container).expect("an NR capability");
        ho_req.source_to_target_transparent_container = container;
        ho_req.ue_radio_capability_id = Some(vec![0x60]);
        task.handle_handover_request(1, 8, ho_req).await;

        assert!(
            mapping_requests(&drain_sctp(&mut sctp_rx)).is_empty(),
            "the container answered it: no mapping"
        );
        let applied: Vec<_> = drain_rrc_capability(&mut rrc_rx)
            .into_iter()
            .filter_map(|(_, c)| c)
            .collect();
        assert_eq!(
            applied,
            vec![expected.clone()],
            "the container's capability applied"
        );
        assert_eq!(
            task.racs_cache
                .get(&(task.task_base.config.plmn.to_ran_octets(), vec![0x60])),
            Some(expected),
            "cached under the ID"
        );
    }

    fn capability_check(ran: u32, cap: Option<Vec<u8>>, id: Option<Vec<u8>>) -> Vec<u8> {
        encode_ue_radio_capability_check_request(&UeRadioCapabilityCheckRequestData {
            amf_ue_ngap_id: 7777,
            ran_ue_ngap_id: ran,
            ue_radio_capability: cap,
            ue_radio_capability_id: id,
        })
        .unwrap()
    }

    fn check_responses(pdus: &[Vec<u8>]) -> Vec<bool> {
        pdus.iter()
            .filter_map(|p| decode_ue_radio_capability_check_response(p).ok())
            .map(|r| r.ims_voice_supported)
            .collect()
    }

    fn with_ims_voice(task: &mut NgapTask, on: bool) {
        let mut config = (*task.task_base.config).clone();
        config.ims_voice_over_nr = on;
        task.task_base.config = std::sync::Arc::new(config);
    }

    /// TS 38.413 §8.14.2.2: with the UE Radio Capability IE the answer is immediate,
    /// "supported" only when the network supports IMS voice over NR AND the
    /// capability declares voiceOverNR.
    #[tokio::test]
    async fn the_capability_check_answers_from_the_capability_ie() {
        let (mut task, _rrc, _gtp, mut sctp_rx) = task_with_sctp(1).await;
        let ran = ran_id(&task, 1).await;
        for (network, voice, expected) in [
            (true, true, true),
            (true, false, false),
            (false, true, false),
        ] {
            with_ims_voice(&mut task, network);
            let pdu = capability_check(ran, Some(nr_capability(voice)), None);
            task.handle_ngap_pdu(1, 1, OctetString::from_slice(&pdu))
                .await;
            assert_eq!(
                check_responses(&drain_sctp(&mut sctp_rx)),
                vec![expected],
                "network={network} voice={voice}"
            );
        }
    }

    /// With an unknown ID the check waits for the mapping, then answers from it.
    #[tokio::test]
    async fn the_capability_check_waits_for_the_id_mapping() {
        let (mut task, _rrc, _gtp, mut sctp_rx) = task_with_sctp(1).await;
        with_ims_voice(&mut task, true);
        let ran = ran_id(&task, 1).await;
        let pdu = capability_check(ran, None, Some(vec![0x70]));
        task.handle_ngap_pdu(1, 1, OctetString::from_slice(&pdu))
            .await;
        let sent = drain_sctp(&mut sctp_rx);
        assert_eq!(mapping_requests(&sent), vec![vec![0x70]]);
        assert!(check_responses(&sent).is_empty(), "not answered yet");

        let response = encode_ue_radio_capability_id_mapping_response(
            &UeRadioCapabilityIdMappingResponseData {
                ue_radio_capability_id: vec![0x70],
                ue_radio_capability: nr_capability(true),
            },
        )
        .unwrap();
        task.handle_ngap_pdu(1, 0, OctetString::from_slice(&response))
            .await;
        assert_eq!(check_responses(&drain_sctp(&mut sctp_rx)), vec![true]);
        assert!(task.capability_checks.is_empty());
    }

    /// #268 (1) for a response that waits beyond the request's dispatch: a notify
    /// IE in a UE Radio Capability Check Request is reported in the eventual
    /// UE RADIO CAPABILITY CHECK RESPONSE (TS 38.413 §10.3.4.2), and no Error
    /// Indication goes out meanwhile.
    #[tokio::test]
    async fn a_waiting_capability_check_response_still_carries_the_notify_report() {
        use nextgsim_ngap::codec::generated::{
            SuccessfulOutcomeValue, UERadioCapabilityCheckResponseProtocolIEs_EntryValue as V,
        };
        let (mut task, _rrc, _gtp, mut sctp_rx) = task_with_sctp(1).await;
        with_ims_voice(&mut task, true);
        let ran = ran_id(&task, 1).await;
        let pdu = crate::ngap::unknown_ies::tests::with_unknown_ie(
            &capability_check(ran, None, Some(vec![0x70])),
            9999,
            2,
        );
        task.handle_ngap_pdu(1, 1, OctetString::from_slice(&pdu))
            .await;
        let sent = drain_sctp(&mut sctp_rx);
        assert_eq!(mapping_requests(&sent), vec![vec![0x70]]);
        assert!(
            sent.iter().all(|p| decode_error_indication(p).is_err()),
            "no Error Indication while the response is owed"
        );

        let response = encode_ue_radio_capability_id_mapping_response(
            &UeRadioCapabilityIdMappingResponseData {
                ue_radio_capability_id: vec![0x70],
                ue_radio_capability: nr_capability(true),
            },
        )
        .unwrap();
        task.handle_ngap_pdu(1, 0, OctetString::from_slice(&response))
            .await;
        let sent = drain_sctp(&mut sctp_rx);
        assert_eq!(check_responses(&sent), vec![true]);
        let reported: Vec<u16> = sent
            .iter()
            .filter_map(|p| match decode_ngap_pdu(p).ok()? {
                NGAP_PDU::SuccessfulOutcome(o) => match o.value {
                    SuccessfulOutcomeValue::Id_UERadioCapabilityCheck(r) => {
                        r.protocol_i_es.0.into_iter().find_map(|ie| match ie.value {
                            V::Id_CriticalityDiagnostics(d) => Some(d),
                            _ => None,
                        })
                    }
                    _ => None,
                },
                _ => None,
            })
            .flat_map(|d| {
                d.i_es_criticality_diagnostics
                    .map(|l| l.0)
                    .unwrap_or_default()
            })
            .map(|i| i.ie_id.0)
            .collect();
        assert_eq!(reported, vec![9999]);
    }

    /// With neither IE and nothing held, the gNB asks the UE, reports the answer in a
    /// UE Radio Capability Info Indication, and answers the check from it.
    #[tokio::test]
    async fn the_capability_check_retrieves_the_capability_from_the_ue() {
        let (mut task, mut rrc_rx, _gtp, mut sctp_rx) = task_with_sctp(1).await;
        with_ims_voice(&mut task, true);
        let ran = ran_id(&task, 1).await;
        let pdu = capability_check(ran, None, None);
        task.handle_ngap_pdu(1, 1, OctetString::from_slice(&pdu))
            .await;
        assert_eq!(
            drain_rrc_capability(&mut rrc_rx),
            vec![(1, None)],
            "UE enquired"
        );
        assert!(check_responses(&drain_sctp(&mut sctp_rx)).is_empty());

        task.report_ue_radio_capability(1, nr_capability(true))
            .await;
        let sent = drain_sctp(&mut sctp_rx);
        assert_eq!(check_responses(&sent), vec![true]);
        assert_eq!(
            sent.iter()
                .filter(|p| decode_ue_radio_capability_info_indication(p).is_ok())
                .count(),
            1,
            "and the Info Indication still goes out"
        );
    }

    /// §8.14.2.3: no unsuccessful outcome, so a capability that never arrives is
    /// answered on timeout ("not supported": nothing shows the UE can do it), and an
    /// unknown UE is answered at once.
    #[tokio::test]
    async fn the_capability_check_is_always_answered() {
        let (mut task, _rrc, _gtp, mut sctp_rx) = task_with_sctp(1).await;
        with_ims_voice(&mut task, true);
        let ran = ran_id(&task, 1).await;
        let pdu = capability_check(ran, None, None);
        task.handle_ngap_pdu(1, 1, OctetString::from_slice(&pdu))
            .await;
        drain_sctp(&mut sctp_rx);
        task.process_expired_guard_timers(
            Instant::now()
                + Duration::from_secs(super::super::racs::RADIO_CAPABILITY_CHECK_TIMEOUT_SECS + 1),
        )
        .await;
        assert_eq!(check_responses(&drain_sctp(&mut sctp_rx)), vec![false]);
    }

    /// TS 23.502 §4.9.1.2.2 step 7: an ID in the Path Switch Request Acknowledge
    /// with nothing cached for it triggers the mapping.
    #[tokio::test]
    async fn a_path_switch_acknowledge_with_an_unknown_id_requests_the_mapping() {
        use nextgsim_ngap::procedures::path_switch::SwitchedSessionItem;
        let (mut task, _rrc_rx, _gtp, mut sctp_rx) = task_with_sctp(1).await;
        let ran = ran_id(&task, 1).await;
        task.handle_path_switch_request_acknowledge(
            1,
            8,
            PathSwitchRequestAcknowledgeData {
                amf_ue_ngap_id: 4242,
                ran_ue_ngap_id: ran,
                next_hop_chaining_count: 1,
                next_hop_nh: [0x77; 32],
                new_security_context: false,
                switched_sessions: vec![SwitchedSessionItem {
                    pdu_session_id: 1,
                    ul_tunnel: None,
                    security_indication: None,
                }],
                ue_radio_capability_id: Some(vec![0xEE]),
            },
        )
        .await;
        assert_eq!(
            mapping_requests(&drain_sctp(&mut sctp_rx)),
            vec![vec![0xEE]]
        );
    }

    // -- #609: the `up-setup-fail` test fault ----------------------------------

    /// A task like `task_with_live_receivers`'s, with `test_faults` as given.
    async fn task_with_test_faults_609(
        test_faults: bool,
    ) -> (
        NgapTask,
        tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::RrcMessage>>,
        tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::GtpMessage>>,
    ) {
        let mut config = test_config();
        config.test_faults = test_faults;
        let (task_base, _app_rx, _ngap_rx, rrc_rx, gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.create_amf_context(1);
        if let Some(ctx) = task.find_amf_context_mut(1) {
            ctx.on_association_up(100, 8, 8);
            ctx.state = AmfState::Ready;
        }
        task.create_ue_context(60, 1).await.expect("ue context");
        if let Some(ctx) = task.find_ue_context_mut(60) {
            ctx.amf_ue_ngap_id = Some(4242);
        }
        key_ue(&mut task, 60, 2, 2);
        (task, rrc_rx, gtp_rx)
    }

    /// #609: with `test_faults` off (the default) the fault cannot be armed, and
    /// the session is set up as usual.
    ///
    /// REVERT-VERIFIED (specs/evidence-609): without the NGAP-side config check,
    /// this fails at "not armed when off".
    #[tokio::test]
    async fn the_up_setup_fault_is_refused_when_test_faults_is_off_609() {
        let (mut task, _rrc_rx, _gtp_rx) = task_with_test_faults_609(false).await;
        assert!(!task.arm_up_setup_fault(5), "not armed when off");
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();
        task.setup_one_pdu_session(60, &setup_item_with_policy(5, None), gnb_ip)
            .await
            .expect("PSI 5 set up as usual");
    }

    /// #609: armed, the fault fails the next setup of its PSI once, as radio
    /// resources not available and before anything is set up (no GTP session, no
    /// context entry); another PSI is untouched, and the next setup of the same
    /// PSI succeeds.
    ///
    /// REVERT-VERIFIED (specs/evidence-609): with the fault left armed after it
    /// fires, this fails at "fires once".
    #[tokio::test]
    async fn the_up_setup_fault_fails_one_setup_of_its_psi_once_609() {
        use nextgsim_ngap::procedures::transfer::decode_setup_unsuccessful_transfer;
        let (mut task, _rrc_rx, mut gtp_rx) = task_with_test_faults_609(true).await;
        let gnb_ip: std::net::IpAddr = "10.0.0.1".parse().unwrap();
        assert!(task.arm_up_setup_fault(5));

        task.setup_one_pdu_session(60, &setup_item_with_policy(4, None), gnb_ip)
            .await
            .expect("another PSI is untouched");
        while gtp_rx.try_recv().is_ok() {}

        let failed = task
            .setup_one_pdu_session(60, &setup_item_with_policy(5, None), gnb_ip)
            .await
            .expect_err("the armed PSI fails");
        assert_eq!(failed.pdu_session_id, 5);
        assert_eq!(
            decode_setup_unsuccessful_transfer(&failed.transfer).expect("transfer"),
            NgSetupFailureCause::RadioNetwork(RadioNetworkCause::RadioResourcesNotAvailable)
        );
        assert!(
            !task
                .find_ue_context(60)
                .unwrap()
                .pdu_sessions
                .contains_key(&5),
            "no context entry"
        );
        assert!(gtp_rx.try_recv().is_err(), "no GTP session was created");

        task.setup_one_pdu_session(60, &setup_item_with_policy(5, None), gnb_ip)
            .await
            .expect("fires once");
    }

    // ========================================================================
    // A lost radio link (#915)
    // ========================================================================

    impl NgapTask {
        /// Makes AMF 1 ready.
        pub(crate) fn seed_ready_amf(&mut self) {
            self.create_amf_context(1);
            let ctx = self.find_amf_context_mut(1).expect("the AMF context");
            ctx.on_association_up(100, 8, 8);
            ctx.state = AmfState::Ready;
        }

        /// A UE context towards AMF 1 with PDU sessions 1 and 2.
        pub(crate) async fn seed_ue(&mut self, ue_id: i32, amf_ue_ngap_id: Option<i64>) {
            self.create_ue_context(ue_id, 1).await.expect("ue context");
            let ctx = self.find_ue_context_mut(ue_id).expect("ue context");
            ctx.amf_ue_ngap_id = amf_ue_ngap_id;
            for psi in [2, 1] {
                ctx.add_pdu_session(NgapPduSession {
                    qos_flows: Vec::new(),
                    psi,
                    up_security_policy: UpSecurityPolicy::locally_configured_default(),
                    up_security: DrbSecurityDecision::default(),
                    qfi: Some(1),
                    uplink_teid: 0x1000,
                    downlink_teid: 0x2000,
                    upf_address: "127.0.0.1".parse().unwrap(),
                    drbs: Vec::new(),
                    drb_specs: Vec::new(),
                });
            }
        }

        /// How many entries each per-UE store holds. The positioning SRS table is
        /// not in it: it drops released UEs when it is next used.
        pub(crate) fn per_ue_entries(&self) -> Vec<(&'static str, usize)> {
            vec![
                ("NGAP contexts", self.ue_contexts.len()),
                ("guard timers", self.guard_timers.len()),
                ("agent handovers", self.agent_handover_intents.len()),
                ("RACS waiters", self.racs_pending.len()),
                ("capability checks", self.capability_checks.len()),
                ("capability requests", self.capability_info_requested.len()),
            ]
        }
    }

    /// The UE Context Release Requests among the queued NGAP PDUs.
    fn release_requests(
        sctp_rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<crate::tasks::SctpMessage>>,
    ) -> Vec<nextgsim_ngap::procedures::ue_context_release::UeContextReleaseRequestData> {
        use nextgsim_ngap::procedures::ue_context_release::decode_ue_context_release_request;
        std::iter::from_fn(|| next_sctp_pdu(sctp_rx))
            .filter_map(|pdu| decode_ue_context_release_request(&pdu).ok())
            .collect()
    }

    const UE_LOST: NgSetupFailureCause =
        NgSetupFailureCause::RadioNetwork(RadioNetworkCause::RadioConnectionWithUeLost);

    /// TS 23.502 §4.2.6 step 1: one UE CONTEXT RELEASE REQUEST with the cause and the
    /// UE's sessions, however often the loss is reported.
    #[tokio::test]
    async fn a_lost_ue_is_requested_to_be_released_once() {
        let (mut task, _rrc_rx, _gtp_rx, mut sctp_rx) = task_with_sctp(30).await;
        task.seed_ue(31, Some(3131)).await;
        task.handle_radio_link_failure(31).await;
        task.handle_radio_link_failure(31).await;
        let requests = release_requests(&mut sctp_rx);
        assert_eq!(requests.len(), 1, "{requests:?}");
        assert_eq!(requests[0].amf_ue_ngap_id, 3131);
        assert_eq!(requests[0].pdu_session_ids, [1, 2]);
        assert_eq!(requests[0].cause, UE_LOST);
    }

    /// The UEs that the RRC and the GTP task were told to release.
    fn released_locally(
        rrc_rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<RrcMessage>>,
        gtp_rx: &mut tokio::sync::mpsc::Receiver<TaskMessage<GtpMessage>>,
    ) -> (Vec<i32>, Vec<i32>) {
        let rrc = std::iter::from_fn(|| rrc_rx.try_recv().ok())
            .filter_map(|msg| match msg {
                TaskMessage::Message(RrcMessage::AnRelease { ue_id, .. }) => Some(ue_id),
                _ => None,
            })
            .collect();
        let gtp = std::iter::from_fn(|| gtp_rx.try_recv().ok())
            .filter_map(|msg| match msg {
                TaskMessage::Message(GtpMessage::UeContextRelease { ue_id }) => Some(ue_id),
                _ => None,
            })
            .collect();
        (rrc, gtp)
    }

    /// A UE the AMF has given no id yet, or never heard of, is released in the gNB,
    /// without a message to the AMF.
    #[tokio::test]
    async fn a_lost_ue_the_amf_cannot_name_is_released_locally() {
        let (mut task, mut rrc_rx, mut gtp_rx, mut sctp_rx) = task_with_sctp(30).await;
        task.seed_ue(31, None).await;
        while sctp_rx.try_recv().is_ok() {}
        for ue_id in [31, 32] {
            task.handle_radio_link_failure(ue_id).await;
            assert!(task.find_ue_context(ue_id).is_none());
            assert_eq!(
                released_locally(&mut rrc_rx, &mut gtp_rx),
                (vec![ue_id], vec![ue_id])
            );
        }
        assert!(sctp_rx.try_recv().is_err(), "nothing goes to the AMF");
        assert!(task.find_ue_context(30).is_some(), "the other UE stays");
    }

    /// An AMF that never answers the request does not keep the context.
    #[tokio::test]
    async fn a_lost_ue_is_released_locally_when_the_amf_does_not_answer() {
        let (mut task, mut rrc_rx, mut gtp_rx, mut sctp_rx) = task_with_sctp(30).await;
        task.handle_radio_link_failure(30).await;
        assert_eq!(release_requests(&mut sctp_rx).len(), 1);
        let deadline = task
            .guard_timers
            .deadline(GuardTimer::UeContextRelease { ue_id: 30 })
            .expect("the wait for the AMF is bounded");
        task.process_expired_guard_timers(deadline).await;
        assert!(task.find_ue_context(30).is_none());
        assert_eq!(
            released_locally(&mut rrc_rx, &mut gtp_rx),
            (vec![30], vec![30])
        );
    }

    /// A context released on another path takes that wait with it: a new UE under
    /// the same id is not released by it.
    #[tokio::test]
    async fn a_reused_ue_id_does_not_inherit_the_wait_for_a_release_command() {
        let (mut task, _rrc_rx, _gtp_rx, _sctp_rx) = task_with_sctp(30).await;
        task.handle_radio_link_failure(30).await;
        task.local_release_ue(30).await;
        task.seed_ue(30, Some(3030)).await;
        task.process_expired_guard_timers(Instant::now() + Duration::from_secs(3600))
            .await;
        assert!(task.find_ue_context(30).is_some());
    }

    /// After a HANDOVER COMMAND the source expects to lose the UE. TNGRELOCoverall
    /// guards it, and its expiry requests the release.
    #[tokio::test]
    async fn a_ue_lost_after_the_handover_command_is_left_to_tngreloc_overall() {
        let (mut task, mut sctp_rx, ..) = handed_over(33).await;
        task.handle_radio_link_failure(33).await;
        assert!(release_requests(&mut sctp_rx).is_empty());
        let deadline = task
            .guard_timers
            .deadline(GuardTimer::HandoverOverall { ue_id: 33 })
            .expect("TNGRELOCoverall still runs");
        task.process_expired_guard_timers(deadline).await;
        assert_eq!(release_requests(&mut sctp_rx).len(), 1);
    }

    /// A UE lost while its handover is prepared: nothing happens until the
    /// preparation ends. If it fails, or its time runs out, the UE is released; if
    /// the UE returns before that, it is not.
    #[tokio::test]
    async fn a_ue_lost_during_a_handover_preparation_is_released_if_that_fails() {
        for (end, released) in [("failure", 1), ("expiry", 1), ("returned", 0)] {
            let (mut task, mut sctp_rx) = task_with_ue(34).await;
            let ran_ue_ngap_id = task.find_ue_context(34).expect("ue").ran_ue_ngap_id as u32;
            let prep = GuardTimer::HandoverPreparation { ue_id: 34 };
            task.guard_timers
                .start(Instant::now(), Duration::from_secs(10), prep);
            task.handle_radio_link_failure(34).await;
            assert!(
                release_requests(&mut sctp_rx).is_empty(),
                "{end}: too early"
            );
            if end == "returned" {
                task.handle_ue_reestablished(34).await;
            }
            if end == "expiry" {
                let deadline = task.guard_timers.deadline(prep).expect("still runs");
                task.process_expired_guard_timers(deadline).await;
            } else {
                task.handle_handover_preparation_failure(
                    1,
                    0,
                    HandoverPreparationFailureData {
                        amf_ue_ngap_id: 4242,
                        ran_ue_ngap_id,
                        cause: HandoverCause::RadioNetwork(
                            RadioNetworkCause::HoFailureInTarget5gcNgranNodeOrTargetSystem,
                        ),
                    },
                )
                .await;
            }
            assert_eq!(release_requests(&mut sctp_rx).len(), released, "{end}");
        }
    }

    /// #929, TS 38.413 §8.6.4 and §9.3.1.2: a UE in RRC_INACTIVE that is not reachable, in the
    /// NAS NON DELIVERY INDICATION and in the UE CONTEXT RELEASE REQUEST.
    #[tokio::test]
    async fn a_ran_paging_failure_is_reported_with_its_cause() {
        use nextgsim_ngap::codec::generated::{
            CauseRadioNetwork, InitiatingMessageValue,
            NASNonDeliveryIndicationProtocolIEs_EntryValue as Ie, *,
        };
        use nextgsim_ngap::procedures::ue_context_release::parse_ue_context_release_request;
        let (mut task, mut sctp_rx, _) = seed_task_with_ue().await;
        let nas = OctetString::from_slice(&[0x7e, 0x00, 0x55]);
        let cause = UeReleaseRequestCause::RanPagingFailure;
        task.handle_nas_not_delivered(10, &nas, cause).await;
        assert!(drain_sctp(&mut sctp_rx).is_empty(), "no AMF UE NGAP ID yet");

        task.ue_contexts.get_mut(&10).expect("ue").amf_ue_ngap_id = Some(7777);
        task.handle_nas_not_delivered(10, &nas, cause).await;
        task.handle_ue_context_release_request(10, cause).await;
        let sent = drain_sctp(&mut sctp_rx);
        assert_eq!(sent.len(), 2);
        assert_eq!(nas_non_delivery_pdu(&sent[0]), nas.data());
        let Ok(NGAP_PDU::InitiatingMessage(InitiatingMessage {
            value: InitiatingMessageValue::Id_NASNonDeliveryIndication(report),
            ..
        })) = decode_ngap_pdu(&sent[0])
        else {
            panic!("not a NAS NON DELIVERY INDICATION");
        };
        let not_reachable = CauseRadioNetwork::UE_IN_RRC_INACTIVE_STATE_NOT_REACHABLE;
        assert!(report.protocol_i_es.0.iter().any(|ie| matches!(
            &ie.value,
            Ie::Id_Cause(Cause::RadioNetwork(value)) if value.0 == not_reachable
        )));
        let request = decode_ngap_pdu(&sent[1])
            .ok()
            .and_then(|pdu| parse_ue_context_release_request(&pdu).ok())
            .expect("a UE CONTEXT RELEASE REQUEST");
        assert_eq!(
            request.cause,
            NgSetupFailureCause::RadioNetwork(RadioNetworkCause::UeInRrcInactiveStateNotReachable)
        );
    }

    /// #929: NGAP tells RLS that a UE has resumed, and not that it was suspended.
    #[tokio::test]
    async fn rls_hears_of_a_resume_from_ngap() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.handle_ue_inactivity(10, true).await;
        assert!(rls_rx.try_recv().is_err());
        task.handle_ue_inactivity(10, false).await;
        assert!(matches!(
            rls_rx.try_recv(),
            Ok(TaskMessage::Message(
                crate::tasks::RlsMessage::UeInactivity {
                    ue_id: 10,
                    inactive: false
                }
            ))
        ));
    }
}
