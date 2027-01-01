//! gNB Task Framework
//!
//! This module implements the actor-based task model with message passing for the gNB.
//! Each task runs as an independent async task and communicates via typed message channels.
//!
//! # Architecture
//!
//! The gNB uses the following tasks:
//! - **App Task**: Application management, CLI handling, status reporting
//! - **NGAP Task**: NGAP protocol handling, AMF communication
//! - **RRC Task**: RRC protocol handling, UE context management
//! - **GTP Task**: GTP-U tunnel management, user plane forwarding
//! - **RLS Task**: Radio Link Simulation, UE discovery
//! - **SCTP Task**: SCTP association management for NGAP transport
//!
//! # Task Lifecycle
//!
//! Tasks follow a lifecycle managed by `TaskManager`:
//! 1. **Created**: Task is instantiated but not yet running
//! 2. **Running**: Task is actively processing messages
//! 3. **Stopping**: Task received shutdown signal, cleaning up
//! 4. **Stopped**: Task has terminated
//! 5. **Failed**: Task terminated due to an error
//!
//! # Reference
//!
//! Based on UERANSIM's NTS (Network Task System) from `src/gnb/nts.hpp`

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;
use tokio::sync::watch;
use tokio::task::JoinHandle;

use nextgsim_common::config::GnbConfig;
use nextgsim_common::geo::GeoLocation;
use nextgsim_common::satellite::{CellSite, Orbit};
use nextgsim_common::OctetString;
use nextgsim_common::SNssai;
use nextgsim_ngap::procedures::initial_ue_message::NrCgi;
use nextgsim_ngap::procedures::pdu_session_resource_notify::{NotifiedQosFlow, NotifyCause};
use nextgsim_ngap::procedures::warning::{
    BroadcastArea, CancelledCell, PwsCancelRequestData, WarningMessageId,
    WriteReplaceWarningRequestData,
};
use nextgsim_rls::RrcChannel;

// ============================================================================
// Task Message Envelope
// ============================================================================

pub use nextgsim_common::TaskMessage;

// ============================================================================
// Task Lifecycle State
// ============================================================================

/// Task lifecycle state.
///
/// Based on UERANSIM's `NtsTask` lifecycle from `src/utils/nts.hpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TaskState {
    /// Task is created but not yet started
    #[default]
    Created,
    /// Task is running and processing messages
    Running,
    /// Task is in the process of stopping
    Stopping,
    /// Task has stopped gracefully
    Stopped,
    /// Task terminated due to an error
    Failed,
}

impl std::fmt::Display for TaskState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TaskState::Created => write!(f, "Created"),
            TaskState::Running => write!(f, "Running"),
            TaskState::Stopping => write!(f, "Stopping"),
            TaskState::Stopped => write!(f, "Stopped"),
            TaskState::Failed => write!(f, "Failed"),
        }
    }
}

/// Task identifier for the gNB tasks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TaskId {
    /// Application task
    App,
    /// NGAP task
    Ngap,
    /// RRC task
    Rrc,
    /// GTP task
    Gtp,
    /// RLS task
    Rls,
    /// SCTP task
    Sctp,
    // 6G AI-native network function tasks
    /// Service Hosting Environment (SHE) task
    She,
    /// Network Data Analytics Function (NWDAF) task
    Nwdaf,
    /// Network Knowledge Exposure Function (NKEF) task
    Nkef,
    /// Integrated Sensing and Communication (ISAC) task
    Isac,
    /// AI Agent Framework (AAF) task
    Agent,

    // ========================================================================
    // Rel-18 5G-Advanced tasks
    // ========================================================================
    /// Energy Savings - Cell sleep modes and energy efficiency metrics
    Energy,
}

impl std::fmt::Display for TaskId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TaskId::App => write!(f, "App"),
            TaskId::Ngap => write!(f, "NGAP"),
            TaskId::Rrc => write!(f, "RRC"),
            TaskId::Gtp => write!(f, "GTP"),
            TaskId::Rls => write!(f, "RLS"),
            TaskId::Sctp => write!(f, "SCTP"),
            TaskId::She => write!(f, "SHE"),
            TaskId::Nwdaf => write!(f, "NWDAF"),
            TaskId::Nkef => write!(f, "NKEF"),
            TaskId::Isac => write!(f, "ISAC"),
            TaskId::Agent => write!(f, "Agent"),
            TaskId::Energy => write!(f, "Energy"),
        }
    }
}

/// Information about a running task.
#[derive(Debug)]
pub struct TaskInfo {
    /// Task identifier
    pub id: TaskId,
    /// Current state
    pub state: TaskState,
    /// Time when the task was started
    pub started_at: Option<Instant>,
    /// Time when the task was stopped
    pub stopped_at: Option<Instant>,
    /// Error message if task failed
    pub error: Option<String>,
}

// ============================================================================
// Task Trait
// ============================================================================

/// Base trait for all gNB tasks.
///
/// Tasks are async actors that process messages from their receive channel.
/// Each task implementation defines its own message type and processing logic.
#[async_trait::async_trait]
pub trait Task: Send + 'static {
    /// The message type this task processes.
    type Message: Send;

    /// Runs the task's main loop, processing messages until shutdown.
    ///
    /// The task should:
    /// 1. Poll the receiver for messages
    /// 2. Process each message according to its type
    /// 3. Exit gracefully when receiving `TaskMessage::Shutdown`
    async fn run(&mut self, rx: mpsc::Receiver<TaskMessage<Self::Message>>);
}

// ============================================================================
// Message Types
// ============================================================================

/// Messages for the Application task.
#[derive(Debug)]
pub enum AppMessage {
    /// Status update from another task
    StatusUpdate(StatusUpdate),
    /// CLI command received
    CliCommand(CliCommand),
    /// The AMFs with an NG interface, each time that they change (#1042), for the CLI.
    AmfList(Vec<crate::app::AmfContext>),
    /// A UE-associated logical NG-connection was created, or its NGAP ID pair
    /// changed (issue #199).
    ///
    /// Sent by the NGAP task, which is the only task that can state this: the RAN
    /// UE NGAP ID is allocated there and the AMF UE NGAP ID arrives there on the
    /// wire, so RRC could report neither. Delivered so the CLI's UE registry has a
    /// writer at all — before this it had none outside tests, and `ue-list`
    /// answered `ues: []` for a fully registered UE while `ue-suspend` answered
    /// `UE not found`, which left [`RrcMessage::SuspendUe`] — the only production
    /// trigger for RRC_INACTIVE — unreachable.
    ///
    /// Idempotent by construction: the App task upserts, so a UE whose
    /// `amf_ue_ngap_id` is filled in later (it arrives at Initial Context Setup,
    /// not at Initial UE Message) produces a second send that revises the same
    /// entry rather than a duplicate.
    UeContextUpdate(UeContextUpdate),
    /// A UE-associated logical NG-connection is gone, so the CLI must stop
    /// offering its ID (issue #199).
    ///
    /// Paired with `UeContextUpdate` on purpose: a registry that only ever grows
    /// hands `ue-suspend` an ID whose UE has been released, and the resulting
    /// `RrcMessage::SuspendUe` would name a UE the RRC task no longer holds. The
    /// NGAP task sends this from its single context-deletion point, so every route
    /// to a release — AMF release command, gNB-initiated release request, radio
    /// link failure, NG Reset, Error Indication, or SCTP association loss — removes
    /// the CLI entry too.
    UeContextRemove {
        /// UE whose context is gone
        ue_id: i32,
    },
}

/// The UE state the CLI needs, as the NGAP task holds it (issue #199).
///
/// Deliberately a projection rather than the NGAP context itself: `NgapUeContext`
/// carries AS keys, PDU sessions and an RRC transaction allocator, none of which
/// any CLI command reads, and copying them into another task would put the AS key
/// material in a second place. These three fields are exactly what
/// `handle_ue_list`, `handle_ue_info`, `handle_ue_release`, `handle_ue_suspend` and
/// `handle_xn_path_switch` read.
#[derive(Debug, Clone, Copy)]
pub struct UeContextUpdate {
    /// UE ID (internal, shared with RRC)
    pub ue_id: i32,
    /// RAN UE NGAP ID, allocated by this gNB
    pub ran_ue_ngap_id: i64,
    /// AMF UE NGAP ID, once the AMF has assigned one
    pub amf_ue_ngap_id: Option<i64>,
}

/// Status update information.
#[derive(Debug, Clone)]
pub struct StatusUpdate {
    /// Status type identifier
    pub status_type: StatusType,
    /// Status value
    pub value: bool,
}

/// Types of status updates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusType {
    /// NGAP connection to AMF is up/down
    NgapIsUp,
}

/// CLI command for the gNB.
#[derive(Debug)]
pub struct CliCommand {
    /// Command type
    pub command: GnbCliCommandType,
    /// Response address (for sending reply)
    pub response_addr: Option<std::net::SocketAddr>,
}

/// Types of CLI commands.
#[derive(Debug, Clone)]
pub enum GnbCliCommandType {
    /// Show gNB info
    Info,
    /// Show gNB status
    Status,
    /// Show connected AMFs
    AmfList,
    /// Show connected UEs
    UeList,
    /// Show UE details
    UeInfo { ue_id: i32 },
    /// Release UE context
    UeRelease { ue_id: i32 },
    /// Check the COUNTs of a UE's DRBs (TS 38.331 §5.3.6, #938). By command only: when a
    /// gNB does it is left to the operator (TS 33.501 §6.13).
    CounterCheck { ue_id: i32 },
    /// Suspend a UE to RRC_INACTIVE (TS 38.331 §5.3.8.3, issue #38).
    ///
    /// Operator-triggered for the same reason `RanConfigUpdate` is: nothing in a
    /// simulator decides a UE has gone quiet. A real gNB suspends on a data-inactivity
    /// timer, and this RRC task has no data-activity signal to run one from — an
    /// automatic trigger would have to invent the inactivity it was reacting to.
    UeSuspend {
        /// UE ID to suspend
        ue_id: i32,
        /// `t380` in minutes (one of 5, 10, 20, 30, 60, 120, 360, 720), or `None`
        t380_minutes: Option<u16>,
    },
    /// Report an Xn handover-in by sending a PATH SWITCH REQUEST
    /// (TS 38.413 §8.4.4, issue #39).
    ///
    /// Operator-triggered because there is no Xn interface here — see
    /// [`NgapMessage::SendPathSwitchRequest`].
    XnPathSwitch {
        /// UE whose downlink tunnels move to this node
        ue_id: i32,
        /// The AMF UE NGAP ID the source node used
        source_amf_ue_ngap_id: u64,
    },
    /// Send a RAN CONFIGURATION UPDATE to a connected AMF
    /// (TS 38.413 §8.7.2, issue #41).
    ///
    /// Operator-triggered because that is what the procedure is FOR: it tells the
    /// AMF that the NG-RAN node's application-level configuration changed, and
    /// nothing changes a simulator's configuration except an operator. Inventing an
    /// automatic trigger would mean inventing a configuration change.
    RanConfigUpdate {
        /// Which AMF (its SCTP client ID), or `None` for every Ready AMF
        amf_id: Option<i32>,
    },
    /// Show whether the cell is on a satellite, or change it (#1066)
    Satellite(Option<SatelliteSwitch>),
    /// Show where the antenna is, or move it (#1066)
    Location(Option<GeoLocation>),
    /// Ask an AMF to remove the NG interface (TS 38.413 §8.7.9, #1042). By command only:
    /// when a node removes it is left to the operator.
    NgRemoval {
        /// The AMF (its SCTP client ID)
        amf_id: i32,
    },
    /// Test fault (nextgsim#609): fail the next PDU session resource setup of
    /// PDU session `psi`, in an INITIAL CONTEXT SETUP REQUEST or a PDU SESSION
    /// RESOURCE SETUP REQUEST, once, as radio resources not available
    /// (TS 38.413 §8.3.1.2, §8.2.1.2). Refused unless the gNB config sets
    /// `test_faults: true`.
    ///
    /// Keyed by PSI, not by UE: the CI step that uses it arms it while the UE
    /// is CM-IDLE, when the gNB holds no context for it, and the Service
    /// Request that follows creates a new one. So it fails that PSI's setup for
    /// whichever UE comes first, and is exact only when one UE is served.
    UpSetupFail {
        /// The PDU session ID whose next setup fails (1..=15)
        psi: u8,
    },
}

/// What `nr-cli` does with the satellite switch of a cell (#1066).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SatelliteSwitch {
    /// On a satellite, of this kind if one is given
    On(Option<Orbit>),
    /// On the ground
    Off,
}

/// What the RRC plane tells NGAP to start a handover with (issue #39).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandoverInitiation {
    /// UE to hand over
    pub ue_id: i32,
    /// Global gNB ID of the target node
    pub target_gnb_id: u32,
    /// Tracking Area Code of the target
    pub target_tac: u32,
    /// PLMN of the target. `None`: this gNB's own.
    pub target_plmn: Option<nextgsim_common::Plmn>,
    /// 36-bit NR Cell Identity of the target cell.
    ///
    /// Distinct from `target_gnb_id`: the AMF routes on the gNB ID and the **target**
    /// needs the cell, because that is what it compares against its own and what the UE
    /// was told to go to.
    pub target_cell_identity: u64,
    /// The UE's `UE-CapabilityRAT-Container`, as the source RRC plane collected it.
    ///
    /// `None` when the source never ran a UE Capability Enquiry, which is a real state
    /// and one the target should be able to see.
    pub ue_nr_capability: Option<Vec<u8>>,
    /// How long the UE has been on the source cell, in seconds, for the UE history.
    pub time_in_source_cell_s: u16,
    /// Why, and on whose behalf, the handover is asked for (nextgsim#483).
    pub trigger: HandoverTrigger,
}

/// The cause a HANDOVER REQUIRED carries and, for an agent-driven handover, the
/// intent that asked for it (nextgsim#483).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandoverTrigger {
    /// TS 38.413 §9.3.1.2. A measurement-driven handover is
    /// "Handover desirable for radio reasons"; a load-balancing agent's is
    /// "Reduce load in serving cell".
    pub cause: nextgsim_ngap::procedures::handover::HandoverCause,
    /// The agent intent this handover actuates, whose outcome is reported back
    /// to the Agent task. `None` for a measurement- or NWDAF-driven handover.
    pub agent_intent_id: Option<String>,
    /// Demo D442S (nextgsim#451): the senfd Object Id whose HINT started this
    /// handover, whose outcome NGAP records for `isac-hints`. `None` otherwise.
    pub sensing_object_id: Option<String>,
}

impl Default for HandoverTrigger {
    fn default() -> Self {
        Self {
            cause: nextgsim_ngap::procedures::handover::HandoverCause::RadioNetwork(
                nextgsim_ngap::procedures::ng_setup::RadioNetworkCause::HandoverDesirableForRadioReason,
            ),
            agent_intent_id: None,
            sensing_object_id: None,
        }
    }
}

/// The Agent task's answer to an inbound handover it arbitrated (nextgsim#483).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InboundHandoverVerdict {
    /// Admit the UE. `handback_hold` holds the source cell's PCI against an A3
    /// handback for that long.
    Admit {
        /// `(source PCI, hold)`, when the admitted handover is load balancing.
        handback_hold: Option<(i32, std::time::Duration)>,
    },
    /// Refuse it: HANDOVER FAILURE "Cell not available" (TS 38.413 §8.4.2.3).
    Refuse,
}

// ============================================================================
// NGAP Messages
// ============================================================================

/// Messages for the NGAP task.
#[derive(Debug)]
pub enum NgapMessage {
    /// The cell's answer to [`RrcMessage::WriteReplaceWarning`]
    WarningBroadcast {
        /// The AMF association that asked
        amf_id: i32,
        /// The warning message
        id: WarningMessageId,
        /// Where it is being broadcast, `None` when it is not
        completed: Option<BroadcastArea<NrCgi>>,
    },
    /// The cell's answer to [`RrcMessage::CancelWarning`]
    WarningCancelled {
        /// The AMF association that asked
        amf_id: i32,
        /// The warning message named in the request
        id: WarningMessageId,
        /// Where a broadcast was stopped, `None` when there was none
        cancelled: Option<BroadcastArea<CancelledCell>>,
    },
    /// The RRC plane re-keyed a UE at RRC re-establishment (TS 38.331 §5.3.7.5,
    /// TS 33.501 §6.11, #285 review): the NGAP task's AS context now chains
    /// from this `KgNB*`, so a later handover derives from the key the UE holds.
    AsKeyRefreshed {
        /// UE ID
        ue_id: i32,
        /// The new `KgNB`.
        kgnb: [u8; 32],
    },
    /// The change of a UE's key in a reconfiguration with sync has ended (TS 38.331
    /// §5.3.5.8.3, #994).
    KeyChangeEnded {
        /// UE ID
        ue_id: i32,
        /// The [`RrcMessage::ChangeKgnb`] it was for, `None` for a handover of this gNB
        change: Option<u32>,
        /// The `KgNB*` that the UE has taken into use, `None` when it has not and the
        /// key of before stays. With a new one the UE's DRBs start anew at COUNT 0
        /// (TS 38.323 §5.1.2).
        kgnb: Option<[u8; 32]>,
    },
    /// The RRC plane committed an RRC re-establishment for this UE (TS 38.331
    /// §5.3.7): the UE is served by this gNB again. A source that holds
    /// TNGRELOCoverall for it stops the timer and keeps serving the UE
    /// (TS 38.413 §8.3.3.4).
    UeReestablished {
        /// UE ID
        ue_id: i32,
    },
    /// The UE went to RRC_INACTIVE or came back to RRC_CONNECTED (from RRC): the
    /// AMF then gets its last known location with a time stamp (TS 23.502 §4.10).
    UeInactivity {
        /// UE ID
        ue_id: i32,
        /// Whether the UE is in RRC_INACTIVE now
        inactive: bool,
    },
    /// A NAS PDU did not reach the UE (from RRC): NGAP returns it to the AMF in a NAS NON
    /// DELIVERY INDICATION (TS 38.413 §8.6.4).
    NasNotDelivered {
        /// UE ID
        ue_id: i32,
        /// NAS PDU
        pdu: OctetString,
        /// Why
        cause: UeReleaseRequestCause,
    },
    /// The UE answered a UE capability enquiry (from RRC). NGAP stores the
    /// capability and reports it to the AMF in a UE RADIO CAPABILITY INFO INDICATION
    /// (TS 38.413 §8.14.1).
    UeRadioCapabilityInformation {
        /// UE ID
        ue_id: i32,
        /// An encoded TS 38.331 `UERadioAccessCapabilityInformation`
        ue_radio_capability: Vec<u8>,
    },
    /// SCTP association established
    SctpAssociationUp {
        /// SCTP client ID
        client_id: i32,
        /// Association ID
        association_id: i32,
        /// Number of inbound streams
        in_streams: u16,
        /// Number of outbound streams
        out_streams: u16,
    },
    /// SCTP association closed
    SctpAssociationDown {
        /// SCTP client ID
        client_id: i32,
    },
    /// Received NGAP PDU from AMF
    ReceiveNgapPdu {
        /// SCTP client ID
        client_id: i32,
        /// SCTP stream ID
        stream: u16,
        /// NGAP PDU data
        pdu: OctetString,
    },
    /// Initial NAS delivery from RRC
    InitialNasDelivery {
        /// UE ID
        ue_id: i32,
        /// NAS PDU
        pdu: OctetString,
        /// The UE set up its connection as a RedCap UE (TS 38.300 §16.13.3)
        redcap: bool,
        /// RRC establishment cause: the index in `EstablishmentCause` (TS 38.331 §6.2.2), or
        /// [`CAUSE_NOT_AVAILABLE`]
        rrc_establishment_cause: i64,
        /// The AMF that the UE is registered with, if it named one
        registered_amf: Option<RegisteredAmf>,
        /// Requested S-NSSAI(s) the UE signalled in RRCSetupComplete
        /// (TS 38.331 §6.2.2). The NGAP task uses these for slice-aware AMF
        /// selection. Empty when the UE signalled none.
        s_nssai_list: Vec<SNssai>,
    },
    /// Uplink NAS delivery from RRC
    UplinkNasDelivery {
        /// UE ID
        ue_id: i32,
        /// NAS PDU
        pdu: OctetString,
    },
    /// Radio link failure notification from RRC
    RadioLinkFailure {
        /// UE ID
        ue_id: i32,
    },
    /// UE Context Release Request (from App for CLI-initiated release)
    UeContextReleaseRequest {
        /// UE ID
        ue_id: i32,
        /// Release cause
        cause: UeReleaseRequestCause,
    },
    /// Start an inter-gNB handover for a UE (TS 38.413 §8.4.1.1, issue #39).
    ///
    /// This is the trigger the source-side senders never had: `initiate_handover`,
    /// `send_handover_required`, `send_handover_notify` and `send_path_switch_request`
    /// were all `#[allow(dead_code)]` because no message could reach them.
    ///
    /// Sent from the RRC plane, which is where the decision belongs: RRC owns the
    /// measurement reports and the NWDAF recommendation, and NGAP owns the AMF
    /// association. The UE's capability container rides along because the source RRC
    /// context holds it and the NGAP task does not.
    InitiateHandover(Box<HandoverInitiation>),
    /// The UE has successfully accessed this (target) cell after an N2 handover, so the
    /// AMF must be told (HANDOVER NOTIFY, TS 38.413 §8.4.3; issue #39).
    ///
    /// From the RRC plane, because "the UE has arrived" is an RRC fact: it is the
    /// `RRCReconfigurationComplete` on the target cell. NGAP cannot observe it.
    HandoverAccessCompleted {
        /// UE that arrived
        ue_id: i32,
    },
    /// The DRBs of a UE that goes to another gNB have stopped (from RRC, #901).
    DrbsFrozen {
        /// UE ID
        ue_id: i32,
        /// The status of each
        drbs: Vec<nextgsim_ngap::procedures::ran_status_transfer::DrbStatus>,
    },
    /// Ask the 5GC to switch the downlink GTP-U tunnels to this node
    /// (PATH SWITCH REQUEST, TS 38.413 §8.4.4; issue #39).
    ///
    /// The **Xn** counterpart of `HandoverAccessCompleted`, and the two are alternatives
    /// rather than a sequence: §8.4.3 is how a target reports an N2 handover and §8.4.4
    /// is how it reports an Xn one, where the RAN nodes prepared directly and the AMF was
    /// never involved.
    ///
    /// Operator-triggered, because this simulator has **no Xn interface**: the procedure
    /// needs the *source's* AMF UE NGAP ID, and only an Xn peer could supply it. An
    /// automatic trigger would have to invent the Xn handover it was reporting.
    SendPathSwitchRequest {
        /// UE whose tunnels move to this node
        ue_id: i32,
        /// The AMF UE NGAP ID the **source** node used, as the Xn peer would have given it
        source_amf_ue_ngap_id: u64,
    },
    /// Send a RAN CONFIGURATION UPDATE (TS 38.413 §8.7.2, issue #41), from the
    /// CLI.
    SendRanConfigurationUpdate {
        /// Which AMF, or `None` for every Ready AMF
        amf_id: Option<i32>,
    },
    /// Send an NG REMOVAL REQUEST (TS 38.413 §8.7.9, #1042), from the CLI.
    SendNgRemovalRequest {
        /// The AMF to ask
        amf_id: i32,
    },
    /// Arm the `up-setup-fail` test fault for PDU session `psi` (nextgsim#609;
    /// see [`GnbCliCommandType::UpSetupFail`]).
    ArmUpSetupFault {
        /// The PDU session ID whose next setup fails
        psi: u8,
    },
    /// PDU Session Resource Notify (TS 38.413 §8.3.5, issue #98): tell the AMF
    /// that specific PDU sessions are released, or that specific QoS flows are no
    /// longer fulfilled, without the AMF having asked.
    ///
    /// Per-session granularity is the whole point. The alternative already wired
    /// is `UeContextReleaseRequest`, which tears down the WHOLE UE context, so a
    /// UE with a session on a healthy UPF loses that too.
    PduSessionResourceNotify {
        /// UE ID
        ue_id: i32,
        /// PDU sessions the RAN has released, each with a cause
        released_sessions: Vec<(u8, NotifyCause)>,
        /// Surviving sessions whose QoS flows changed state: (PSI, flows)
        notified_sessions: Vec<(u8, Vec<NotifiedQosFlow>)>,
    },
}

/// The establishment cause of a UE that fell back from a re-establishment, or from a resume
/// whose cause has no establishment cause (TS 38.413 §9.3.1.111 "notAvailable").
pub const CAUSE_NOT_AVAILABLE: i64 = 10;

/// Cause for UE context release request.
#[derive(Debug, Clone, Copy)]
pub enum UeReleaseRequestCause {
    /// User triggered (CLI command)
    UserTriggered,
    /// Radio link failure
    RadioLinkFailure,
    /// RAN originated release
    RanOriginated,
    /// No user-plane activity for `inactivity_timer_secs` (#352)
    UserInactivity,
    /// TNGRELOCoverall expired at the source of an N2 handover (TS 38.413
    /// §8.3.3.4, §8.4.1.2)
    TngrelocOverallExpiry,
    /// The initial AS security activation failed (#704): a SecurityModeFailure,
    /// a SecurityModeComplete that did not verify, or no answer in time. TS
    /// 38.331 §5.3.1.2: "The network should release the RRC connection if the
    /// initial AS security activation and/ or the radio bearer establishment
    /// fails".
    AsSecurityActivationFailure,
    /// A UE in RRC_INACTIVE did not answer the RAN paging (TS 23.501 §5.3.3.2.5)
    RanPagingFailure,
}

/// The AMF that a UE is registered with, as the UE names it in RRCSetupComplete:
/// by its 5G-S-TMSI, or by the `registeredAMF` when it is outside its registration
/// area (TS 38.331 §5.3.3.4, TS 24.501 §5.3.1.1).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct RegisteredAmf {
    /// PLMN of the GUAMI; a 5G-S-TMSI has none
    pub plmn: Option<[u8; 3]>,
    /// AMF Region ID; a 5G-S-TMSI has none
    pub amf_region_id: Option<u8>,
    /// AMF Set ID (10 bits)
    pub amf_set_id: u16,
    /// AMF Pointer (6 bits)
    pub amf_pointer: u8,
    /// 5G-TMSI, when the UE sent its 5G-S-TMSI
    pub tmsi: Option<[u8; 4]>,
}

impl RegisteredAmf {
    /// From a 5G-S-TMSI: AMF Set ID, AMF Pointer and 5G-TMSI (TS 23.003 §2.10.1).
    pub fn from_s_tmsi(s_tmsi: u64) -> Self {
        Self {
            plmn: None,
            amf_region_id: None,
            amf_set_id: ((s_tmsi >> 38) & 0x3FF) as u16,
            amf_pointer: ((s_tmsi >> 32) & 0x3F) as u8,
            tmsi: Some((s_tmsi as u32).to_be_bytes()),
        }
    }
}

/// Without the 5G-TMSI, which identifies the subscriber.
impl std::fmt::Debug for RegisteredAmf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RegisteredAmf")
            .field("plmn", &self.plmn)
            .field("amf_region_id", &self.amf_region_id)
            .field("amf_set_id", &self.amf_set_id)
            .field("amf_pointer", &self.amf_pointer)
            .field("has_tmsi", &self.tmsi.is_some())
            .finish()
    }
}

// ============================================================================
// RRC Messages
// ============================================================================

/// Messages for the RRC task.
#[derive(Debug)]
pub enum RrcMessage {
    /// Radio power on (from NGAP after NG Setup)
    RadioPowerOn,
    /// Radio power off (from NGAP when no AMF is ready any more): the cell is
    /// barred until the next `RadioPowerOn` (#336).
    RadioPowerOff,
    /// A WRITE-REPLACE WARNING REQUEST (from NGAP, TS 38.413 §8.9.1), answered
    /// with [`NgapMessage::WarningBroadcast`]
    WriteReplaceWarning {
        /// The AMF association that asked
        amf_id: i32,
        /// The request
        request: Box<WriteReplaceWarningRequestData>,
    },
    /// A PWS CANCEL REQUEST (from NGAP, TS 38.413 §8.9.2), answered with
    /// [`NgapMessage::WarningCancelled`]
    CancelWarning {
        /// The AMF association that asked
        amf_id: i32,
        /// The request
        request: Box<PwsCancelRequestData>,
    },
    /// Signal detected from UE (from RLS)
    SignalDetected {
        /// UE ID
        ue_id: i32,
    },
    /// The cell no longer hears a UE (from RLS): no heartbeat for the tracker's
    /// time-out (#915). Sent for every UE that was in range, with or without an RRC
    /// connection here.
    SignalLost {
        /// UE ID
        ue_id: i32,
    },
    /// A UE does not acknowledge an SDU of an AM bearer after the maximum number of
    /// retransmissions (from RLS, TS 38.322 §5.3.2, #921).
    MaxRetransmissions {
        /// UE ID
        ue_id: i32,
    },
    /// A UE reported lost is back and uses its connection (from RLS, #915): it sent
    /// on a dedicated channel under the id it had.
    SignalRestored {
        /// UE ID
        ue_id: i32,
    },
    /// Check the COUNTs of a UE's DRBs against those of the UE (from the CLI,
    /// TS 38.331 §5.3.6, #938)
    CounterCheck {
        /// UE ID
        ue_id: i32,
    },
    /// The cell went to a satellite or to the ground, or moved (from the CLI, #1066)
    SiteChanged,
    /// The COUNTs of a UE's DRBs (from RLS), as [`RlsMessage::ReadDrbCounts`] asked
    DrbCounts {
        /// UE ID
        ue_id: i32,
        /// The DRBs that have a PDCP entity
        counts: Vec<nextgsim_rrc::procedures::counter_check::CountInfo>,
    },
    /// The DRBs of a UE that goes to another gNB have stopped (from RLS), as
    /// [`RlsMessage::FreezeDrbs`] asked
    DrbsFrozen {
        /// UE ID
        ue_id: i32,
        /// The status of each
        drbs: Vec<nextgsim_ngap::procedures::ran_status_transfer::DrbStatus>,
    },
    /// User data waits for a UE in RRC_INACTIVE (from RLS), once for all that waits.
    DownlinkDataWaiting {
        /// UE ID
        ue_id: i32,
    },
    /// Uplink RRC message from UE (from RLS)
    UplinkRrc {
        /// UE ID
        ue_id: i32,
        /// RRC channel
        rrc_channel: RrcChannel,
        /// RRC PDU data
        data: OctetString,
        /// The C-RNTI the UE presented with the PDU, if any (#355 review).
        c_rnti: Option<u16>,
    },
    /// Downlink NAS delivery (from NGAP)
    NasDelivery {
        /// UE ID
        ue_id: i32,
        /// NAS PDU
        pdu: OctetString,
    },
    /// Run UE capability transfer (TS 38.331 §5.6.1) for this UE (from NGAP).
    ///
    /// Sent when an INITIAL CONTEXT SETUP REQUEST carried neither the UE Radio
    /// Capability IE nor the UE Radio Capability ID IE (TS 38.413 §8.3.1.2), i.e.
    /// after AS security activation, as TS 38.331 §5.6.1.1 requires.
    UeCapabilityEnquiry {
        /// UE ID
        ue_id: i32,
    },
    /// A UE radio capability the gNB obtained from the core network rather than
    /// from the UE (from NGAP): in the Initial Context Setup Request, or via RACS —
    /// a cached or AMF-mapped UE Radio Capability ID (TS 23.501 §5.4.4.1a).
    UeRadioCapability {
        /// UE ID
        ue_id: i32,
        /// An encoded TS 38.331 `UERadioAccessCapabilityInformation`
        ue_radio_capability: Vec<u8>,
    },
    /// RRC Security Mode Command delivery on DL-DCCH (from NGAP, at Initial
    /// Context Setup — TS 38.331 §5.3.4). Carries the encoded DL-DCCH
    /// SecurityModeCommand PDU.
    SecurityModeCommand {
        /// UE ID
        ue_id: i32,
        /// Encoded DL-DCCH SecurityModeCommand PDU
        pdu: OctetString,
    },
    /// A new K_gNB from the AMF for a UE with AS security (from NGAP, TS 33.501
    /// §6.9.4.4, #994). RRC changes the key with the UE.
    ChangeKgnb {
        /// UE ID
        ue_id: i32,
        /// Names this change in [`NgapMessage::KeyChangeEnded`]
        change: u32,
        /// The K_gNB of the UE CONTEXT MODIFICATION REQUEST
        kgnb: [u8; 32],
    },
    /// The {NH, NCC} pair of a Path Switch Request Acknowledge (TS 33.501 §6.9.2.3.2,
    /// #897). RRC stores it for the next key of the UE; the key in use stays.
    StoreNextHop {
        /// UE ID
        ue_id: i32,
        /// The unused pair
        next_hop: crate::rrc::ue_context::NextHop,
    },
    /// The AS security material the RRC task needs to verify an
    /// `RRCReestablishmentRequest` (TS 38.331 §5.3.7.2), sent by NGAP alongside
    /// the SecurityModeCommand at Initial Context Setup.
    ///
    /// The full AS context stays on the NGAP task, which owns it; the RRC task
    /// gets the subset that a `shortMAC-I` verification and an
    /// `RRCReestablishment` reply need. Before this the K_RRCint was derived and
    /// never read by the path that has to use it.
    AsSecurityForReestablishment {
        /// UE ID
        ue_id: i32,
        /// K_RRCint (128-bit)
        k_rrc_int: [u8; 16],
        /// K_RRCenc (128-bit) — SRB PDCP ciphering (issue #31)
        k_rrc_enc: [u8; 16],
        /// Selected NR integrity algorithm identity (0 = NIA0 … 3 = NIA3)
        integrity_alg_id: u8,
        /// Selected NR ciphering algorithm identity (0 = NEA0 … 3 = NEA3)
        ciphering_alg_id: u8,
        /// C-RNTI the UE will present in a re-establishment request
        c_rnti: u16,
        /// Physical cell identity of the UE's PCell
        phys_cell_id: u16,
        /// `nextHopChainingCount` of the AS security context (0-7)
        next_hop_chaining_count: u8,
        /// `KgNB` the keys above derive from: a re-establishment re-keys from it
        /// (TS 38.331 §5.3.7.5, TS 33.501 §6.11, #285 review).
        kgnb: [u8; 32],
    },
    /// RRC Reconfiguration delivery on DL-DCCH (from NGAP, TS 38.331 §5.3.5.6)
    /// establishing a PDU session's DRBs (PDU Session Resource Setup) or
    /// releasing them (PDU Session Resource Release, #605). Carries the encoded
    /// DL-DCCH RRCReconfiguration PDU.
    RrcReconfiguration {
        /// UE ID
        ue_id: i32,
        /// Encoded DL-DCCH RRCReconfiguration PDU
        pdu: OctetString,
    },
    /// Send an N2 handover's RRCReconfiguration with reconfigurationWithSync to
    /// the UE (source gNB, TS 38.300 §9.2.3.2.1 step 8, #324): the target's
    /// HandoverCommand, unwrapped from the HANDOVER COMMAND.
    SendHandoverCommand {
        /// UE ID
        ue_id: i32,
        /// The RRCReconfiguration (DL-DCCH message).
        pdu: OctetString,
    },
    /// A handover-in has been ADMITTED for this UE, so the next
    /// `RRCReconfigurationComplete` from it means "the UE has landed" and not "the UE
    /// applied a reconfiguration" (TS 38.413 §8.4.3, issue #156).
    ///
    /// Sent by the NGAP task after HANDOVER REQUEST ACKNOWLEDGE. The distinction
    /// cannot be made in the RRC task alone: on the radio the two messages are
    /// identical, and the target never sent the reconfiguration the UE is completing
    /// -- the SOURCE delivered it.
    ExpectHandoverArrival {
        /// UE ID the admission allocated.
        ue_id: i32,
        /// The C-RNTI the admission allocated (`newUE-Identity`), by which the
        /// arriving UE is recognised (#355 review).
        c_rnti: u16,
        /// The SRB keys this target derived from `KgNB*` at admission (#325). With
        /// `as_security_enabled` the arriving RRCReconfigurationComplete is the
        /// first protected UL PDU on this cell (TS 38.331 §5.3.5.8.3); it is
        /// verified with these keys at UL COUNT 0, and SRB1 protection then runs
        /// on them. `None` when the admission derived no `KgNB*`.
        security: Option<Box<crate::rrc::ue_context::ReestablishmentSecurity>>,
        /// The DRBs the handover command stated (#626), which the UE has when it
        /// arrives: the RRC context's DRB mirror starts from them (#671).
        drbs: Vec<nextgsim_rrc::procedures::rrc_reconfiguration::HandoverBearerSession>,
    },
    /// RLS reports the UE that it heard as `from` under its other id from now on
    /// (`RlsMessage::RebindUe`): no message with `from` comes after this one (#1121).
    UeRebound {
        /// The id before.
        from: i32,
    },
    /// AN release request (from NGAP)
    AnRelease {
        /// UE ID
        ue_id: i32,
        /// Seconds (1..=16) that the UE has to wait before it tries again, when
        /// it is released because of overload (`waitTime`, TS 38.331 §6.2.2)
        wait_time: Option<u8>,
    },
    /// Suspend a UE to RRC_INACTIVE (from the App task's CLI, issue #38).
    ///
    /// Deliberately NOT from NGAP. Suspension is a purely RAN-local decision: the UE
    /// stays CM-CONNECTED and the AMF is told nothing, which is the whole point of
    /// RRC_INACTIVE (TS 38.331 §5.3.8.3). An NGAP release means the opposite — the
    /// core has finished with the UE — so routing suspension through `AnRelease` would
    /// suspend a UE whose NGAP context had just been torn down.
    SuspendUe {
        /// UE ID to suspend
        ue_id: i32,
        /// `t380` in minutes, or `None` for no periodic RNAU
        t380_minutes: Option<u16>,
    },
    /// Paging request (from NGAP)
    Paging {
        /// UE paging TMSI
        ue_paging_tmsi: Vec<u8>,
        /// TAI list for paging
        tai_list_for_paging: Vec<u8>,
        /// DRX cycle in radio frames from the NGAP `(default)PagingDRX` IE
        /// (TS 38.413 §9.3.1.90), i.e. the `T` of TS 38.304 §7.1.
        ///
        /// `None` when the AMF signalled none, in which case the RRC layer uses
        /// the cell's configured default paging cycle. Carried at all because the
        /// IE used to be decoded and logged and nothing consumed it, so the paging
        /// occasion could not be derived from what the network actually asked for
        /// (issue #99).
        drx_cycle_frames: Option<u16>,
        /// The NR Paging eDRX Information of the PAGING (TS 38.413 §9.3.1.227): the UE
        /// listens only as TS 38.304 §7.4 says (nextgcore #3632).
        extended_drx: Option<nextgsim_rrc::procedures::extended_drx::ExtendedDrx>,
    },
    // `NtnTimingAdvanceConfig` was REMOVED by issue #56.
    //
    // It carried `{ satellite_type, common_ta_us, k_offset, max_doppler_hz,
    // autonomous_ta }` from the NGAP task to the RRC task after NG Setup, where the
    // handler logged them and stored them in `RrcTask::ntn_config` -- which nothing
    // ever read, so no timing advance or Doppler pre-compensation was applied at
    // either end.
    //
    // It is not replaced by a wider sim-internal message. The NTN configuration is a
    // property of the cell, not something an AMF answer delivers, so the RRC task now
    // derives it from `GnbConfig::ntn_config` at construction and puts it on the air
    // in SIB19 -- which TS 38.300 §16.4 designates as its carrier, and which is the
    // only way the EPHEMERIS reaches the UE at all. Without an ephemeris the UE cannot
    // perform the §16.14.2.2 pre-compensation no matter how many scalars it is told.
    //
    // ========================================================================
    // 6G Message Routing (Rel-20 extensions)
    // ========================================================================
    /// AI/ML model inference request from UE (routed to SHE)
    SixgAiMlInference {
        /// UE ID
        ue_id: i32,
        /// Model identifier
        model_id: String,
        /// Input data
        input_data: Vec<f32>,
    },
    /// ISAC sensing data from UE (routed to ISAC task)
    SixgIsacSensingData {
        /// UE ID
        ue_id: i32,
        /// Measurement type
        measurement_type: String,
        /// Measurements
        measurements: Vec<f32>,
    },
    /// Semantic communication message from UE (routed to NKEF)
    SixgSemanticMessage {
        /// UE ID
        ue_id: i32,
        /// Semantic content type
        content_type: String,
        /// Encoded semantic data
        data: Vec<u8>,
    },
    /// NWDAF handover recommendation (from NWDAF task)
    NwdafHandoverRecommendation {
        /// UE identifier
        ue_id: i32,
        /// Recommended target cell
        target_cell: i32,
        /// Confidence score (0.0 - 1.0)
        confidence: f32,
    },
    /// Demo D442S (nextgsim#451): senfd's HINT for a tracked object the SEN2
    /// client linked to `ue_id`, checked and due within the lead: hand the UE
    /// over to `target_cell` (an NCI that names a handover neighbour).
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    SensingHandoverHint {
        /// The UE the object's detections link to (gNB-internal).
        ue_id: i32,
        /// The target cell's NR Cell Identity.
        target_cell: i32,
        /// senfd's Object Id.
        object_id: String,
        /// When the nearest SenE changes, ms after senfd sent the HINT.
        crossing_in_ms: i64,
    },
    /// An agent's handover intent to actuate (from the Agent task, nextgsim#483).
    AgentHandover {
        /// The UE to move.
        ue_id: i32,
        /// The target cell's NR Cell Identity.
        target_cell: i32,
        /// The cause and the intent.
        trigger: HandoverTrigger,
    },
    /// Hold `cell` (a PCI) against an A3-triggered handback of `ue_id` for
    /// `hold` (from NGAP, after admitting a load-balancing handover, nextgsim#483).
    HandbackHold {
        /// The admitted UE.
        ue_id: i32,
        /// The source cell's PCI.
        cell: i32,
        /// For how long.
        hold: std::time::Duration,
    },
    /// The configured neighbours a UE may not be handed over to, by NR Cell Identity (from
    /// NGAP, #1022). Replaces the ones told before.
    ForbiddenNeighbours {
        /// The UE.
        ue_id: i32,
        /// The NCIs of its forbidden neighbours.
        cells: Vec<u64>,
    },
    /// An energy-saving agent switched this cell off: bar it until restart
    /// (from the Agent task, nextgsim#483).
    EnergySwitchOff,
}

// ============================================================================
// GTP Messages
// ============================================================================

/// Messages for the GTP task.
#[derive(Debug)]
pub enum GtpMessage {
    /// UE context update (from NGAP)
    UeContextUpdate {
        /// UE ID
        ue_id: i32,
        /// Update information
        update: GtpUeContextUpdate,
    },
    /// UE context release (from NGAP)
    UeContextRelease {
        /// UE ID
        ue_id: i32,
    },
    /// The DRBs of a PDU session (from NGAP, #988): its downlink packets go on them.
    /// Comes before the [`GtpMessage::SessionCreate`], and again when it gets another.
    SessionDrbs {
        /// UE ID
        ue_id: i32,
        /// PDU session ID
        psi: u8,
        /// Its DRB identities
        drbs: crate::ngap::drb_identities::SessionDrbs,
    },
    /// PDU session create (from NGAP)
    SessionCreate {
        /// UE ID
        ue_id: i32,
        /// PDU session resource
        resource: PduSessionResource,
    },
    /// PDU session modify (from NGAP)
    SessionModify {
        /// UE ID
        ue_id: i32,
        /// PDU session resource (updated tunnel info)
        resource: PduSessionResource,
    },
    /// PDU session release (from NGAP)
    SessionRelease {
        /// UE ID
        ue_id: i32,
        /// PDU session ID
        psi: i32,
    },
    /// An N2 handover brings a UE here (from NGAP, #901): the source may forward the
    /// downlink packets of a PDU session into the tunnel `teid`. Comes after the
    /// [`GtpMessage::SessionCreate`].
    AcceptForwarding {
        /// UE ID
        ue_id: i32,
        /// PDU session ID
        psi: u8,
        /// The TEID of the forwarding tunnel
        teid: u32,
    },
    /// The UE of an N2 handover is in this cell (from NGAP).
    HandoverArrived {
        /// UE ID
        ue_id: i32,
    },
    /// An N2 handover takes a UE away (from NGAP, #901): its downlink packets are
    /// forwarded to the target from now on. `started` is answered when that is so, and
    /// the UE gets the handover command after that.
    StartForwarding {
        /// UE ID
        ue_id: i32,
        /// The PDU sessions with data forwarding
        sessions: Vec<(u8, nextgsim_ngap::procedures::transfer::DlForwarding)>,
        /// The answer
        started: tokio::sync::oneshot::Sender<()>,
    },
    /// The UE is served here after all (from NGAP).
    StopForwarding {
        /// UE ID
        ue_id: i32,
    },
    /// Data PDU delivery from UE (from RLS)
    DataPduDelivery {
        /// UE ID
        ue_id: i32,
        /// PDU session ID
        psi: i32,
        /// The QoS flow that the SDAP header names; `None` when the DRB has no SDAP
        /// header, and the packet is then of the session's default flow.
        qfi: Option<u8>,
        /// User plane PDU
        pdu: OctetString,
    },
}

/// A bit rate per direction, in bit/s.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BitRates {
    /// Downlink
    pub dl: u64,
    /// Uplink
    pub ul: u64,
}

/// A QoS flow that the core admitted on a PDU session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QosFlow {
    /// QoS Flow Identifier
    pub qfi: u8,
    /// Its 5QI; `None` for a dynamic 5QI without a value, or when nothing stated
    /// one
    pub five_qi: Option<u16>,
    /// Whether the core gave it GBR parameters
    pub gbr: bool,
    /// Its ARP priority level, if the core stated one
    pub arp_priority_level: Option<u8>,
}

impl QosFlow {
    /// A flow without GBR parameters.
    pub fn new(qfi: u8, five_qi: Option<u16>) -> Self {
        Self {
            qfi,
            five_qi,
            gbr: false,
            arp_priority_level: None,
        }
    }

    /// Whether this is a GBR flow: by its 5QI when that is a standardised one (TS
    /// 23.501 table 5.7.4-1), else by its GBR parameters.
    pub fn is_gbr(&self) -> bool {
        use nextgsim_gtp::qos::{lookup_5qi, QosResourceType};
        self.five_qi
            .and_then(lookup_5qi)
            .map_or(self.gbr, |c| c.resource_type != QosResourceType::NonGbr)
    }
}

/// Apply a modify to the flow set of a session (TS 38.413 §8.2.3.2): `released` go,
/// `changed` are added or replace the flow with their QFI, in place.
pub fn amend_qos_flows(flows: &mut Vec<QosFlow>, changed: &[QosFlow], released: &[u8]) {
    flows.retain(|f| !released.contains(&f.qfi));
    for new in changed {
        match flows.iter_mut().find(|f| f.qfi == new.qfi) {
            Some(flow) => *flow = *new,
            None => flows.push(*new),
        }
    }
}

/// GTP UE context update information.
#[derive(Debug, Clone)]
pub struct GtpUeContextUpdate {
    /// UE ID
    pub ue_id: i32,
    /// AMF UE NGAP ID
    pub amf_ue_ngap_id: Option<i64>,
    /// The UE-AMBR that the AMF gave; `None` leaves the one known
    pub ue_ambr: Option<BitRates>,
}

/// PDU session resource information.
#[derive(Debug, Clone)]
pub struct PduSessionResource {
    /// PDU session ID
    pub psi: i32,
    /// `QoS` flow identifier
    pub qfi: Option<u8>,
    /// Every QoS flow the core admitted on this session (issue #44).
    ///
    /// Kept beside `qfi` rather than replacing it because the two answer different
    /// questions: `qfi` is the session's *default* flow, which is what
    /// `PduSession::with_qfi` stamps into the uplink PDU Session Container, while
    /// this is the whole admitted set the QFI→DRB mapping (TS 37.324 §5.1) is a
    /// function of. One QFI cannot express a mapping, and the 5QI has to come with
    /// it: the flow's resource type is what selects its DRB, and a QFI alone says
    /// nothing about whether the flow is GBR. `None` for a dynamically assigned 5QI.
    ///
    /// Empty on the paths that add a session with no NGAP `QosFlowSetupInfo` to read
    /// (a bare context transfer, and the loopback/UPF auto-created sessions). Empty
    /// is not a degraded state: every downlink QFI then falls to the default DRB,
    /// which is TS 37.324 §5.3.1's own rule for a flow with no explicit mapping.
    pub qos_flows: Vec<QosFlow>,
    /// The Session-AMBR; `None` on a modify leaves the one known
    pub session_ambr: Option<BitRates>,
    /// The QoS flows the SMF asked this gNB to monitor, as `(qfi, request)`, from
    /// the NGAP QoS Monitoring Request (TS 38.413 §9.3.1.12, nextgsim#509).
    ///
    /// Like `qos_flows`, a create states the whole set and a modify is a delta:
    /// on a modify a flow absent here keeps its monitoring, and `Stop` ends it.
    pub qos_monitoring: Vec<(
        u8,
        nextgsim_ngap::procedures::transfer::QosMonitoringRequest,
    )>,
    /// The QFIs a PDU Session Resource Modify releases (the Modify Request
    /// Transfer's QoS Flow to Release List, TS 38.413 §9.3.4.3; nextgsim#522).
    /// §8.2.3.2: "the NG-RAN node shall de-associate the QoS flow with the
    /// previously associated DRB", so the GTP task drops each from the session's
    /// SDAP mapping and enforcer. A flow also in the add-or-modify list is not
    /// listed here (§8.2.3.2: it is not released). Always empty on a create.
    pub qos_flows_to_release: Vec<u8>,
    /// Uplink TEID (gNB -> UPF)
    pub uplink_teid: u32,
    /// Downlink TEID (UPF -> gNB)
    pub downlink_teid: u32,
    /// UPF address
    pub upf_address: std::net::IpAddr,
}

// ============================================================================
// RLS Messages
// ============================================================================

/// Messages for the RLS task.
#[derive(Debug)]
pub enum RlsMessage {
    /// Off the air (nextgsim#483): an energy-saving agent switched the cell off,
    /// so no UE heartbeat is answered any more and the cell cannot be detected.
    SetOffAir,
    /// Release every DRB's L2 entities (PDCP, RLC) of one UE (from RRC, #315).
    ///
    /// Sent when the UE's RRC connection is released and when a new one is set
    /// up for the same UE id, so a DRB of the next connection starts from COUNT 0
    /// on both ends (TS 38.323 §5.1.1, TS 38.331 §5.3.11).
    ReleaseUeDrbs {
        /// UE ID
        ue_id: i32,
    },
    /// The UE went to RRC_INACTIVE (from RRC) or is back in RRC_CONNECTED (from NGAP, after
    /// the new keys of its DRBs). Its downlink user data waits in between.
    UeInactivity {
        /// UE ID
        ue_id: i32,
        /// Whether the UE is in RRC_INACTIVE now
        inactive: bool,
    },
    /// A lost UE is not awaited under its id any more (from RRC, #915): it has no
    /// connection here, or its time to come back is over. If it is heard again it is
    /// a new UE.
    ForgetLostUe {
        /// UE ID
        ue_id: i32,
    },
    /// UE `ue_id` starts a new RRC connection although its last one has not ended here
    /// (from RRC, #916). The old one keeps the id until the AMF has released it. The UE
    /// gets a new id, under which `pdu` is delivered to RRC again.
    UeStartsAnew {
        /// The id of the old connection
        ue_id: i32,
        /// The channel of `pdu`: UL-CCCH or UL-CCCH1
        rrc_channel: RrcChannel,
        /// The message that starts the new connection
        pdu: OctetString,
    },
    /// The DRBs NGAP set up for one PDU session (#683): the RLS task records the
    /// session each bearer belongs to, so an uplink SDU finds the session's GTP-U
    /// tunnel and its RLC entity runs the mode the DRB setup stated, whichever
    /// direction carries the first packet. Sent before the RRCReconfiguration
    /// (or the handover command) that tells the UE about them.
    RegisterSessionDrbs {
        /// UE ID
        ue_id: i32,
        /// PDU session ID
        psi: i32,
        /// The DRB identities the session's bearers were set up with
        drb_ids: Vec<i32>,
    },
    /// Asks for the COUNTs of a UE's DRBs (from RRC, #938). Answered with
    /// [`RrcMessage::DrbCounts`].
    ReadDrbCounts {
        /// UE ID
        ue_id: i32,
    },
    /// The UE has the command of an N2 handover (from RRC, #901): its DRBs in RLC AM give
    /// no PDCP SN to a downlink packet any more. Answered with
    /// [`RrcMessage::DrbsFrozen`] if there is one with a PDCP entity.
    FreezeDrbs {
        /// UE ID
        ue_id: i32,
    },
    /// DRBs of a UE are released (from NGAP, #988): their entities go, and what still
    /// comes on them is discarded until one is set up again.
    ReleaseSessionDrbs {
        /// UE ID
        ue_id: i32,
        /// The DRB identities
        drb_ids: Vec<i32>,
    },
    /// Signal detected from UE
    SignalDetected {
        /// UE ID
        ue_id: i32,
    },
    /// Signal lost from UE
    SignalLost {
        /// UE ID
        ue_id: i32,
    },
    /// Received RLS message from network
    ReceiveRlsMessage {
        /// Raw RLS message data
        data: OctetString,
        /// Source address
        source: std::net::SocketAddr,
    },
    /// Downlink RRC PDU (from RRC)
    DownlinkRrc {
        /// UE ID
        ue_id: i32,
        /// RRC channel
        rrc_channel: RrcChannel,
        /// PDU ID for acknowledgment tracking
        pdu_id: u32,
        /// RRC PDU data
        data: OctetString,
    },
    /// Cell-wide broadcast of an RRC PDU on a common downlink channel
    /// (from RRC).
    ///
    /// Unlike [`RlsMessage::DownlinkRrc`] this carries no UE ID: a broadcast
    /// channel such as PCCH addresses every UE camped on the cell, and for
    /// paging the gNB does not know which UE (if any) is listening — that is
    /// what the paged identity inside the PDU is for (TS 38.331 §5.3.2.2).
    BroadcastRrc {
        /// RRC channel to broadcast on (a downlink common channel)
        rrc_channel: RrcChannel,
        /// PDU ID for acknowledgment tracking; 0 disables per-UE
        /// acknowledgment, which is what a broadcast wants
        pdu_id: u32,
        /// RRC PDU data
        data: OctetString,
    },
    /// Install (or remove) user-plane security on one UE's DRB, from NGAP
    /// (issue #32, TS 33.501 §6.6.1).
    ///
    /// The keys live in the NGAP UE context because that is where the SMF's policy
    /// and the `KgNB` arrive, and the PDCP entities live in the RLS task because
    /// that is where the data path is. This message is the seam. `security: None`
    /// removes protection, which is what a released session needs so the next UE to
    /// be allocated the same id cannot inherit keys.
    #[cfg(feature = "up-security")]
    InstallDrbSecurity {
        /// UE ID
        ue_id: i32,
        /// PDU session ID. Carried alongside `drb_id` and not merged with it since
        /// issue #44: the RLS task records which session a bearer belongs to so an
        /// uplink SDU can find its GTP-U tunnel, and the keys usually arrive before
        /// any traffic does — so this is the message that has to teach it.
        psi: i32,
        /// The DRB identity whose PDCP entity these keys belong to.
        ///
        /// Load-bearing, and not merely the PSI renamed: `PdcpSecurity::bearer` is the
        /// DRB identity minus one (TS 33.501 Annex D.3.1.2), so keying the entity by
        /// anything else would install the right BEARER on the wrong bearer and fail
        /// every MAC-I with no other symptom. Equal to `psi` without
        /// `sdap-dataplane`, where a session has exactly one DRB.
        drb_id: i32,
        /// The keys, algorithms and bearer binding, or `None` to remove it
        security: Option<Box<nextgsim_pdcp::PdcpSecurity>>,
        /// Re-establish the bearer with these keys (TS 38.323 §5.1.2). In one step: a
        /// packet between the two would use a COUNT that comes again with the same key.
        reestablish: bool,
    },
    /// A UE's key changes (from RRC, before the command), or the change has ended (from
    /// NGAP, after the keys of the DRBs). User data waits in between: the UE takes the
    /// new key into use before this gNB does.
    UeKeyChange {
        /// UE ID
        ue_id: i32,
        /// Whether the change runs now
        runs: bool,
    },
    /// Re-establish every DRB of one UE after a reconfiguration with sync.
    /// With `up-security` it is `InstallDrbSecurity` that does it.
    ReestablishUeDrbs {
        /// UE ID
        ue_id: i32,
    },
    /// Install (or lift) a per-UE MAC grant ceiling, from RRC (issue #57).
    ///
    /// Sent when the gNB learns from `supportOfRedCap-r17` in
    /// `UE-NR-Capability-v1700` (TS 38.331 §6.3.3) that a UE is RedCap, whose maximum
    /// bandwidth is 20 MHz in FR1 (TS 38.306 §4.2.21.1). The ceiling is derived in the
    /// RRC task, where the UE's capabilities live, and enforced in the RLS task, where
    /// grants are handed to RLC — this message is the seam, on the same pattern as
    /// `InstallDrbSecurity`.
    ///
    /// `grant_octets: None` lifts the restriction, which is what a released UE needs so
    /// the next UE allocated the same id cannot inherit a narrowed grant.
    SetUeGrantCeiling {
        /// UE ID
        ue_id: i32,
        /// The ceiling in octets, or `None` for unrestricted (the full cell budget)
        grant_octets: Option<usize>,
    },
    /// A UE heard as `from` has arrived on a handover-in that admitted it as `to`
    /// (#324): from now on this RLS reports and addresses the UE as `to`, the id
    /// the NGAP, GTP and RRC tasks hold its contexts under.
    RebindUe {
        /// The id the UE was detected with.
        from: i32,
        /// The id the handover admission allocated.
        to: i32,
    },
    /// Downlink data PDU (from GTP)
    DownlinkData {
        /// UE ID
        ue_id: i32,
        /// PDU session ID
        psi: i32,
        /// The DRB identity carrying this PDU, and the key of the RLC and PDCP
        /// entities that serve it (issue #44).
        ///
        /// Equal to `psi` without `sdap-dataplane`, which is the one-DRB-per-session
        /// numbering the pre-SDAP path used. With the feature the QFI→DRB policy may
        /// send this SDU to the session's *second* DRB, and then the two differ —
        /// which is why the entity maps are keyed on this field and not on `psi`: two
        /// bearers sharing an RLC entity would interleave their sequence-number
        /// spaces.
        ///
        /// `psi` is kept beside it because it is still what the GTP tunnel and the
        /// SDAP `pdu-Session` are keyed by; only the *radio* bearer is per-DRB.
        drb_id: i32,
        /// User plane PDU. Carries a one-octet SDAP header (TS 37.324 §6.2.2) when
        /// `sdap-dataplane` is on, and is the bare IP payload when it is not.
        pdu: OctetString,
    },
    /// Uplink RRC PDU (internal)
    UplinkRrc {
        /// UE ID
        ue_id: i32,
        /// RRC channel
        rrc_channel: RrcChannel,
        /// RRC PDU data
        data: OctetString,
    },
    /// Uplink data PDU (internal)
    UplinkData {
        /// UE ID
        ue_id: i32,
        /// PDU session ID
        psi: i32,
        /// User plane PDU
        pdu: OctetString,
    },
    /// Radio link failure
    RadioLinkFailure {
        /// UE ID
        ue_id: i32,
        /// Failure cause
        cause: RlfCause,
    },
    /// Transmission failure (PDUs not acknowledged)
    TransmissionFailure {
        /// List of failed PDU IDs
        pdu_list: Vec<u32>,
    },
}

/// Radio link failure cause.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RlfCause {
    /// PDU ID already exists
    PduIdExists,
    /// PDU ID buffer full
    PduIdFull,
    /// Signal lost to connected cell
    SignalLostToConnectedCell,
}

// ============================================================================
// SCTP Messages
// ============================================================================

/// Messages for the SCTP task.
#[derive(Debug)]
pub enum SctpMessage {
    /// Request to establish connection
    ConnectionRequest {
        /// Client ID for this connection
        client_id: i32,
        /// Local address to bind
        local_address: String,
        /// Local port
        local_port: u16,
        /// Remote address to connect
        remote_address: String,
        /// Remote port
        remote_port: u16,
        /// Payload protocol ID
        ppid: u32,
    },
    /// Request to close connection
    ConnectionClose {
        /// Client ID
        client_id: i32,
    },
    /// Association established (internal)
    AssociationSetup {
        /// Client ID
        client_id: i32,
        /// Association ID
        association_id: i32,
        /// Number of inbound streams
        in_streams: u16,
        /// Number of outbound streams
        out_streams: u16,
    },
    /// Association shutdown (internal)
    AssociationShutdown {
        /// Client ID
        client_id: i32,
    },
    /// Received message from peer
    ReceiveMessage {
        /// Client ID
        client_id: i32,
        /// Stream ID
        stream: u16,
        /// Message data
        buffer: OctetString,
    },
    /// Send message to peer
    SendMessage {
        /// Client ID
        client_id: i32,
        /// Stream ID
        stream: u16,
        /// Message data
        buffer: OctetString,
    },
    /// Unhandled SCTP notification
    UnhandledNotification {
        /// Client ID
        client_id: i32,
    },
}

// ============================================================================
// AI/ML Task Messages (6G AI-native network functions)
// ============================================================================

/// Messages for the Service Hosting Environment (SHE) task.
///
/// SHE provides three-tier distributed compute: Local Edge, Regional Edge, Core Cloud.
#[derive(Debug)]
pub enum SheMessage {
    /// Workload placement request
    PlaceWorkload {
        /// Workload identifier
        workload_id: u64,
        /// Required latency constraint (ms)
        max_latency_ms: u32,
        /// Required compute (FLOPS)
        compute_flops: u64,
        /// Required memory (bytes)
        memory_bytes: u64,
    },
    /// Inference request
    InferenceRequest {
        /// Model identifier
        model_id: String,
        /// Request identifier for response correlation
        request_id: u64,
        /// Input data
        input_data: Vec<f32>,
    },
    /// Resource status update
    ResourceUpdate {
        /// Node identifier
        node_id: u32,
        /// Available compute (FLOPS)
        available_flops: u64,
        /// Available memory (bytes)
        available_memory: u64,
    },
}

/// Messages for the Network Data Analytics Function (NWDAF) task.
///
/// NWDAF provides four-layer analytics with closed-loop automation per 3GPP TS 23.288.
#[derive(Debug)]
pub enum NwdafMessage {
    /// UE measurement report for analytics
    UeMeasurement {
        /// UE identifier
        ue_id: i32,
        /// Serving cell RSRP (dBm), or `None` when the sender has no radio
        /// measurement to report.
        ///
        /// Optional rather than defaulting to 0.0: the only producer on the
        /// live path is the ISAC task, which derives a fused *position* and has
        /// no access to RSRP. It used to send 0.0, and 0 dBm is not a neutral
        /// placeholder -- it is an implausibly strong signal that the
        /// downstream z-score anomaly detector happily consumed as real data.
        /// `None` cannot be mistaken for a measurement.
        rsrp: Option<f32>,
        /// Serving cell RSRQ (dB), or `None` when unavailable. See `rsrp`.
        rsrq: Option<f32>,
        /// Position (x, y, z in meters)
        position: (f32, f32, f32),
    },
    /// Cell load update
    CellLoad {
        /// Cell identifier
        cell_id: i32,
        /// Measured PRB occupancy ratio (0.0 - 1.0), or `None` when the sender
        /// cannot measure one.
        ///
        /// Optional for the same reason `rsrp` above is: this simulator has no
        /// PRB scheduler (see `rrc/task.rs`, where the RedCap PRB ceiling is
        /// reported rather than enforced), so no producer can observe real PRB
        /// occupancy. A fabricated constant is worse than `None` -- it is a
        /// perfectly stable series that the downstream z-score detector can
        /// never flag, and that load prediction would extrapolate as fact.
        prb_usage: Option<f32>,
        /// Number of UEs with a live radio association at the sender.
        connected_ues: u32,
        /// User-plane throughput measured over the reporting window (Mbps), or
        /// `None` when the sender counts no traffic.
        ///
        /// This is a *measured* quantity: the RLS task counts the uplink and
        /// downlink data octets it actually moves. It is what lets the analytics
        /// layer see a load series that varies with real traffic rather than one
        /// derived from a placeholder.
        throughput_mbps: Option<f32>,
    },
    /// RLS no longer hears this UE, or knows it by another id now: what NWDAF
    /// keeps under this id is dropped (#905).
    UeLost {
        /// UE identifier
        ue_id: i32,
    },
    /// Trajectory prediction request
    PredictTrajectory {
        /// UE identifier
        ue_id: i32,
        /// Prediction horizon (ms)
        horizon_ms: u32,
    },
    /// Handover optimization recommendation
    HandoverRecommendation {
        /// UE identifier
        ue_id: i32,
        /// Recommended target cell
        target_cell: i32,
        /// Confidence score (0.0 - 1.0)
        confidence: f32,
    },
    /// The `nr-cli <gnb> nwdaf-status` query (nextgsim#463): the model state,
    /// the serving counters and the model inventory, as one line of JSON.
    #[cfg(feature = "model-registry")]
    Status {
        /// Where the JSON goes.
        reply: tokio::sync::oneshot::Sender<String>,
    },
    /// Demo D440A (nextgsim#462): the NGAP task, releasing `ue_id`, asks for
    /// the paging recommendation `predictor` makes from the UE's heartbeats.
    #[cfg(feature = "demo-d440a-ai-paging")]
    D440aRecommend {
        /// The released UE.
        ue_id: i32,
        /// The demo mode's predictor, read once by the NGAP task.
        predictor: crate::nwdaf::d440a::Predictor,
        /// Where the recommendation goes.
        reply: tokio::sync::oneshot::Sender<crate::nwdaf::d440a::Recommendation>,
    },
    /// The UEs this gNB's RRC has connected and is not already handing over
    /// (demo D441D, nextgsim#467): the ones its predictor may hand over. Sent
    /// by RRC on change, only while the demo is active.
    #[cfg(feature = "demo-d441d-predictive-ho")]
    ServedUes {
        /// Sorted UE IDs.
        ue_ids: Vec<i32>,
    },
    /// RRC handed `ue_id` over on A3 because no predictive handover came within
    /// the grace (D441D's `fallback=a3`, nextgsim#467): counted in the scorecard.
    #[cfg(feature = "demo-d441d-predictive-ho")]
    A3Fallback {
        /// The UE.
        ue_id: i32,
    },
}

/// Messages for the Network Knowledge Exposure Function (NKEF) task.
///
/// NKEF provides knowledge graphs and semantic search for LLM integration.
#[derive(Debug)]
pub enum NkefMessage {
    /// Knowledge update
    UpdateKnowledge {
        /// Entity type
        entity_type: String,
        /// Entity identifier
        entity_id: String,
        /// Properties as key-value pairs
        properties: Vec<(String, String)>,
    },
    /// Semantic query
    SemanticQuery {
        /// Query string
        query: String,
        /// Maximum results
        max_results: u32,
    },
    /// RAG context retrieval
    RetrieveContext {
        /// Prompt for context retrieval
        prompt: String,
        /// Maximum context tokens
        max_tokens: u32,
    },
    /// A live fact from a tee (RLS, NGAP) or the SBA client (nextgsim#488).
    #[cfg(feature = "nextgsim-nkef")]
    LiveFact(nextgsim_nkef::live::Fact),
    /// One NRF discovery poll: the instances it returned, at `at_ms`. Any
    /// instance an earlier poll returned and this one did not expires.
    #[cfg(feature = "nextgsim-nkef")]
    NrfPoll {
        /// The NF instance facts this poll returned.
        facts: Vec<nextgsim_nkef::live::Fact>,
        /// When the poll answered, ms since the epoch.
        at_ms: u64,
    },
    /// What a tee of demo d447f-nkef-knowledge saw (nextgsim#491).
    #[cfg(feature = "nextgsim-nkef")]
    Saw {
        /// The UE, as this gNB numbers it.
        ue_id: i32,
        /// What happened to it.
        event: crate::nkef::live::Event,
        /// When.
        seen: crate::nkef::live::Seen,
    },
    /// A command of demo d447f-nkef-knowledge (nextgsim#491).
    #[cfg(feature = "nextgsim-nkef")]
    Knowledge {
        /// The question.
        ask: crate::nkef::cli::Ask,
        /// The answer, or why there is none.
        reply: tokio::sync::oneshot::Sender<Result<String, String>>,
    },
    /// `nr-cli nkef-query`: answer `question` for `consumer` on `reply`.
    #[cfg(feature = "nextgsim-nkef")]
    Query {
        /// The question.
        question: String,
        /// Who asks.
        consumer: nextgsim_nkef::live::Consumer,
        /// The bundle, or why there is none.
        reply: tokio::sync::oneshot::Sender<Result<String, String>>,
    },
    /// `nr-cli nkef-status`.
    #[cfg(feature = "nextgsim-nkef")]
    Status {
        /// The status line.
        reply: tokio::sync::oneshot::Sender<String>,
    },
}

/// Messages for the Integrated Sensing and Communication (ISAC) task.
///
/// ISAC provides sensing-communication convergence per 3GPP TR 22.837.
#[derive(Debug)]
pub enum IsacMessage {
    /// Sensing data from cell
    SensingData {
        /// Cell identifier
        cell_id: i32,
        /// Measurement type (`ToA`, `TDoA`, `AoA`, RSS, Doppler)
        measurement_type: String,
        /// Measurement values
        measurements: Vec<f32>,
    },
    /// Position fusion request
    FusionRequest {
        /// UE identifier
        ue_id: i32,
        /// Data source identifiers
        source_ids: Vec<u32>,
    },
    /// Tracking update
    TrackingUpdate {
        /// Object identifier
        object_id: u64,
        /// Position estimate (x, y, z)
        position: (f32, f32, f32),
        /// Velocity estimate (vx, vy, vz)
        velocity: (f32, f32, f32),
    },
    /// Demo D442A (nextgsim#469): a UE heartbeat the RLS acknowledged, as a
    /// target for the SEN2 scene. Identity-free by construction: no STI, UE id,
    /// RNTI or address, only where and when.
    #[cfg(feature = "demo-d442a-senf-tracking")]
    Echo {
        /// When the gNB heard it, Unix ms.
        t_ms: u64,
        /// The UE's simulated position (m).
        sim_pos: (f64, f64, f64),
        /// The UE's simulated velocity (m/s), if its heartbeat carried one
        /// (nextgsim#825).
        velocity: Option<(f64, f64, f64)>,
        /// Demo D442S (nextgsim#451): the gNB-internal id of the UE heard, set
        /// only while D442S is active, so the scene can link a detection to a
        /// consenting UE. Never leaves the gNB.
        #[cfg(feature = "demo-d442s-sense-to-connect")]
        ue_id: Option<i32>,
    },
}

/// Messages for the AI Agent Framework (AAF) task.
///
/// AAF provides multi-agent coordination with OAuth 2.0 authentication.
#[derive(Debug)]
pub enum AgentMessage {
    /// Agent registration
    RegisterAgent {
        /// Agent identifier
        agent_id: String,
        /// Agent type
        agent_type: String,
        /// Capabilities
        capabilities: Vec<String>,
    },
    /// Intent submission
    SubmitIntent {
        /// Agent identifier
        agent_id: String,
        /// Intent type
        intent_type: String,
        /// Intent parameters
        parameters: Vec<(String, String)>,
    },
    /// Agent coordination event
    CoordinationEvent {
        /// Event type
        event_type: String,
        /// Participating agents
        agent_ids: Vec<String>,
    },
    /// A periodic observation of the cell's measured state, from the RLS task
    /// (#459). Written into the agent framework's state store, where intent
    /// executors read live network state.
    CellObservation {
        /// Cell identifier
        cell_id: i32,
        /// UEs with a live radio association
        connected_ues: u32,
        /// User-plane throughput measured over the window (Mbps), or `None`
        /// when the window had no measurable duration
        throughput_mbps: Option<f32>,
        /// The UEs this cell serves (those with a user-plane bearer), lowest id
        /// first (nextgsim#483: an agent that moves a UE has to name one, and
        /// "empty" means no UE served, not no UE in range).
        served_ue_ids: Vec<i32>,
    },
    /// The UEs with an RRC context on this cell (RRC-connected, being set up,
    /// or an admitted handover arrival), lowest id first, from the RRC task
    /// whenever the set changes. Sent only while the D446A demo is active: the
    /// energy agent's `SwitchOffWithConnectedUes` guardrail counts them, a UE
    /// silent on its bearer included (nextgsim#483).
    ConnectedUes {
        /// The UEs' ids.
        ue_ids: Vec<i32>,
    },
    /// A HANDOVER REQUEST arrived for this (target) gNB; the Agent task decides
    /// whether to admit it (TS 38.300 §15.5.1.3, nextgsim#483). Sent by NGAP only
    /// when an arbitrating demo is active.
    InboundHandover {
        /// The request's cause (TS 38.413 §9.3.1.2), rendered with `{:?}`.
        cause: String,
        /// Whether the cause is "Reduce load in serving cell".
        load_balancing: bool,
        /// The source cell's NR Cell Identity, from the UE History Information.
        source_cell: Option<u64>,
        /// The source gNB ID derived from that cell, if any.
        source_gnb_id: Option<u32>,
        /// The target cell the source asked for (its NR Cell Identity).
        target_cell: u64,
        /// Where the verdict goes.
        reply: tokio::sync::oneshot::Sender<InboundHandoverVerdict>,
    },
    /// The outcome of a handover an agent intent asked for (nextgsim#483).
    ActuationResult {
        /// The intent.
        intent_id: String,
        /// The UE.
        ue_id: i32,
        /// Whether the preparation succeeded (HANDOVER COMMAND).
        success: bool,
        /// Whether a HANDOVER REQUIRED went out for it. `false` when nothing
        /// reached the network (e.g. the UE's PDU session resources were not set
        /// up yet), so the agent may pick the UE again.
        signalled: bool,
        /// What happened, for the audit.
        detail: String,
    },
}

// ============================================================================
// Rel-18 Energy Savings Messages
// ============================================================================

/// Messages for the Energy Savings task.
///
/// Handles cell sleep/dormant modes and energy efficiency metrics.
#[derive(Debug)]
pub enum EnergyMessage {
    /// Put cell into sleep mode
    CellSleep {
        /// Cell identifier
        cell_id: i32,
        /// Sleep mode: "light", "deep", or "dormant"
        sleep_mode: String,
        /// Timestamp in milliseconds
        timestamp_ms: u64,
    },
    /// Wake up cell from sleep
    CellWakeUp {
        /// Cell identifier
        cell_id: i32,
        /// Wake-up reason: "paging", "traffic", "timer", "manual"
        reason: String,
        /// Timestamp in milliseconds
        timestamp_ms: u64,
    },
    /// Report traffic volume for energy efficiency calculation
    TrafficReport {
        /// Cell identifier
        cell_id: i32,
        /// Data volume in bits
        data_bits: u64,
        /// Number of connected UEs
        connected_ues: u32,
    },
    /// Get energy efficiency metrics for all cells
    GetMetrics {
        /// Response channel
        response_tx:
            Option<tokio::sync::oneshot::Sender<Vec<crate::energy::task::CellEnergyReport>>>,
    },
}

// ============================================================================
// Task Handle
// ============================================================================

/// Handle for sending messages to a task.
///
/// This is a wrapper around `mpsc::Sender` that provides convenient methods
/// for sending messages and shutdown signals.
#[derive(Debug)]
pub struct TaskHandle<T> {
    tx: mpsc::Sender<TaskMessage<T>>,
}

impl<T> Clone for TaskHandle<T> {
    fn clone(&self) -> Self {
        Self {
            tx: self.tx.clone(),
        }
    }
}

impl<T> TaskHandle<T> {
    /// Creates a new task handle from a sender.
    pub fn new(tx: mpsc::Sender<TaskMessage<T>>) -> Self {
        Self { tx }
    }

    /// Sends a message to the task.
    ///
    /// Returns an error if the task has been dropped.
    pub async fn send(&self, msg: T) -> Result<(), mpsc::error::SendError<TaskMessage<T>>> {
        self.tx.send(TaskMessage::Message(msg)).await
    }

    /// Sends a message to the task without waiting.
    ///
    /// Returns an error if the channel is full or the task has been dropped.
    pub fn try_send(&self, msg: T) -> Result<(), mpsc::error::TrySendError<TaskMessage<T>>> {
        self.tx.try_send(TaskMessage::Message(msg))
    }

    /// Room for one message, if there is some now.
    pub(crate) fn try_reserve(
        &self,
    ) -> Result<mpsc::Permit<'_, TaskMessage<T>>, mpsc::error::TrySendError<()>> {
        self.tx.try_reserve()
    }

    /// Sends a shutdown signal to the task.
    pub async fn shutdown(&self) -> Result<(), mpsc::error::SendError<TaskMessage<T>>> {
        self.tx.send(TaskMessage::Shutdown).await
    }

    /// Waits for room for one message and reserves it.
    pub async fn reserve_owned(
        self,
    ) -> Result<mpsc::OwnedPermit<TaskMessage<T>>, mpsc::error::SendError<()>> {
        self.tx.reserve_owned().await
    }

    /// Returns true if the task channel is closed.
    pub fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }
}

// ============================================================================
// gNB Task Base
// ============================================================================

/// Base structure containing all task handles for the gNB.
///
/// This structure is shared among all tasks to enable inter-task communication.
/// Each task receives a clone of this structure and can send messages to any
/// other task through the appropriate handle.
#[derive(Clone)]
pub struct GnbTaskBase {
    /// gNB configuration
    pub config: Arc<GnbConfig>,
    /// Handle to the Application task
    pub app_tx: TaskHandle<AppMessage>,
    /// Handle to the NGAP task
    pub ngap_tx: TaskHandle<NgapMessage>,
    /// Handle to the RRC task
    pub rrc_tx: TaskHandle<RrcMessage>,
    /// Handle to the GTP task
    pub gtp_tx: TaskHandle<GtpMessage>,
    /// Handle to the RLS task
    pub rls_tx: TaskHandle<RlsMessage>,
    /// Handle to the SCTP task
    pub sctp_tx: TaskHandle<SctpMessage>,
    /// 6G task handles (initialized via `init_6g_tasks()`)
    pub sixg: Option<GnbSixgHandles>,
    /// How far each UE the RLS hears is from this gNB (written by RLS, read by
    /// NGAP for the NRPPa gNB Rx-Tx measurement, #347).
    pub ue_distances: UeDistances,
    /// Whether the cell is on a satellite and where its antenna is (written by the
    /// CLI, read by RRC and NGAP for SIB19 and by RLS for the delay, #1066).
    pub site: CellSite,
    /// User data dropped between the GTP and RLS tasks (written by them, read by
    /// the CLI's `status`, #868).
    pub user_plane_drops: crate::queues::UserPlaneDrops,
    /// How often a task's queue stayed full for signalling (read by the CLI's `status`,
    /// #902).
    pub signalling_backlogs: crate::queues::SignallingBacklogs,
    /// Where a core task says that it cannot work (read by `nr-gnb`, #946).
    pub task_failures: TaskFailures,
    /// Demo D442S (nextgsim#451): consent, the linkable UEs, the hold-offs and
    /// the hint ledger, shared by the SEN2 client, RRC, NGAP and the CLI.
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    pub sensing_hints: crate::sensing_hints::SensingHints,
}

/// Why a core task ended although nobody asked it to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TaskFailure {
    /// It panicked
    Panicked(TaskId),
    /// It could not start: which task, and what is missing
    NotStarted(TaskId, String),
}

impl std::fmt::Display for TaskFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Panicked(task) => write!(f, "the {task} task panicked"),
            Self::NotStarted(task, why) => write!(f, "the {task} task did not start: {why}"),
        }
    }
}

/// The first failure of a core task, shared by the tasks and the process that runs
/// them. A gNB does not work without one of its core tasks, so `nr-gnb` ends on it.
#[derive(Debug, Clone)]
pub struct TaskFailures(watch::Sender<Option<TaskFailure>>);

impl Default for TaskFailures {
    fn default() -> Self {
        Self(watch::Sender::new(None))
    }
}

impl TaskFailures {
    /// Logs and reports `failure`. A later one does not replace the first.
    pub fn report(&self, failure: TaskFailure) {
        tracing::error!("{failure}");
        self.0.send_if_modified(|first| {
            let is_first = first.is_none();
            first.get_or_insert(failure);
            is_first
        });
    }

    /// Returns a receiver for the first failure.
    #[must_use]
    pub fn receiver(&self) -> watch::Receiver<Option<TaskFailure>> {
        self.0.subscribe()
    }
}

/// The distance in metres between this gNB and each UE the RLS hears, keyed by
/// the RLS UE id (the NGAP UE context's `ue_id`).
///
/// The RLS updates it from every heartbeat, which carries the UE's position,
/// and forgets a UE it loses. Shared rather than messaged: a reader only ever
/// needs the latest value, and NGAP must not wait on the RLS task.
#[derive(Debug, Clone, Default)]
pub struct UeDistances(Arc<std::sync::RwLock<HashMap<i32, f64>>>);

impl UeDistances {
    /// Records `ue_id` at `metres`.
    pub fn set(&self, ue_id: i32, metres: f64) {
        if let Ok(mut map) = self.0.write() {
            map.insert(ue_id, metres);
        }
    }

    /// Forgets `ue_id`.
    pub fn remove(&self, ue_id: i32) {
        if let Ok(mut map) = self.0.write() {
            map.remove(&ue_id);
        }
    }

    /// The last distance recorded for `ue_id`.
    #[must_use]
    pub fn get(&self, ue_id: i32) -> Option<f64> {
        self.0.read().ok().and_then(|map| map.get(&ue_id).copied())
    }
}

/// 6G task handles for gNB (Rel-20 extensions)
#[derive(Clone)]
pub struct GnbSixgHandles {
    /// Handle to the SHE (Sub-network Hosted Entity) task
    pub she_tx: TaskHandle<SheMessage>,
    /// Handle to the NWDAF (Network Data Analytics) task
    pub nwdaf_tx: TaskHandle<NwdafMessage>,
    /// Handle to the NKEF (Network Knowledge Exchange) task
    pub nkef_tx: TaskHandle<NkefMessage>,
    /// What the tees could not hand to NKEF (nextgsim#491): its inbox was full.
    #[cfg(feature = "nextgsim-nkef")]
    pub nkef_tees_dropped: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Handle to the ISAC (Integrated Sensing and Communication) task
    pub isac_tx: TaskHandle<IsacMessage>,
    /// Handle to the Agent task
    pub agent_tx: TaskHandle<AgentMessage>,
    /// Optional in-process topic bus for cross-cutting observations (issue #16).
    ///
    /// A **second** path, not a replacement: every producer below keeps its
    /// point-to-point handle and publishes to the bus as well, so a default build
    /// (feature off, field absent) behaves exactly as before.
    #[cfg(feature = "event-bus")]
    pub bus: Option<nextgsim_common::bus::EventBus>,
}

/// 6G task receivers for gNB
pub struct GnbSixgReceivers {
    pub she_rx: mpsc::Receiver<TaskMessage<SheMessage>>,
    pub nwdaf_rx: mpsc::Receiver<TaskMessage<NwdafMessage>>,
    pub nkef_rx: mpsc::Receiver<TaskMessage<NkefMessage>>,
    pub isac_rx: mpsc::Receiver<TaskMessage<IsacMessage>>,
    pub agent_rx: mpsc::Receiver<TaskMessage<AgentMessage>>,
}

impl GnbTaskBase {
    /// Creates a new `GnbTaskBase` with the given configuration and channel capacity.
    ///
    /// Returns the task base along with receivers for each task.
    #[allow(clippy::type_complexity)]
    pub fn new(
        config: GnbConfig,
        channel_capacity: usize,
    ) -> (
        Self,
        mpsc::Receiver<TaskMessage<AppMessage>>,
        mpsc::Receiver<TaskMessage<NgapMessage>>,
        mpsc::Receiver<TaskMessage<RrcMessage>>,
        mpsc::Receiver<TaskMessage<GtpMessage>>,
        mpsc::Receiver<TaskMessage<RlsMessage>>,
        mpsc::Receiver<TaskMessage<SctpMessage>>,
    ) {
        let (app_tx, app_rx) = mpsc::channel(channel_capacity);
        let (ngap_tx, ngap_rx) = mpsc::channel(channel_capacity);
        let (rrc_tx, rrc_rx) = mpsc::channel(channel_capacity);
        let (gtp_tx, gtp_rx) = mpsc::channel(channel_capacity);
        let (rls_tx, rls_rx) = mpsc::channel(channel_capacity);
        let (sctp_tx, sctp_rx) = mpsc::channel(channel_capacity);
        #[cfg(feature = "demo-d442s-sense-to-connect")]
        let consent_default = config
            .sen2
            .as_ref()
            .and_then(|s| s.link_consent)
            .is_some_and(|c| c.default);

        // `nr-gnb` has refused a file that describes no site (`validate_gnb_config`).
        let site = CellSite::from_config(&config).unwrap_or_else(|e| {
            tracing::error!("The cell is on the ground at 0 N 0 E: {e}");
            CellSite::default()
        });
        let base = Self {
            config: Arc::new(config),
            app_tx: TaskHandle::new(app_tx),
            ngap_tx: TaskHandle::new(ngap_tx),
            rrc_tx: TaskHandle::new(rrc_tx),
            gtp_tx: TaskHandle::new(gtp_tx),
            rls_tx: TaskHandle::new(rls_tx),
            sctp_tx: TaskHandle::new(sctp_tx),
            sixg: None,
            ue_distances: UeDistances::default(),
            site,
            user_plane_drops: crate::queues::UserPlaneDrops::default(),
            signalling_backlogs: crate::queues::SignallingBacklogs::default(),
            task_failures: TaskFailures::default(),
            #[cfg(feature = "demo-d442s-sense-to-connect")]
            sensing_hints: crate::sensing_hints::SensingHints::new(consent_default),
        };

        (base, app_rx, ngap_rx, rrc_rx, gtp_rx, rls_rx, sctp_rx)
    }

    /// Initialize 6G task handles and return their receivers.
    ///
    /// Call this after `new()` to enable 6G tasks (SHE, NWDAF, NKEF, ISAC, Agent).
    /// The returned receivers should be used to spawn the 6G task loops.
    pub fn init_6g_tasks(&mut self, channel_capacity: usize) -> GnbSixgReceivers {
        let (she_tx, she_rx) = mpsc::channel(channel_capacity);
        let (nwdaf_tx, nwdaf_rx) = mpsc::channel(channel_capacity);
        let (nkef_tx, nkef_rx) = mpsc::channel(channel_capacity);
        let (isac_tx, isac_rx) = mpsc::channel(channel_capacity);
        let (agent_tx, agent_rx) = mpsc::channel(channel_capacity);

        self.sixg = Some(GnbSixgHandles {
            she_tx: TaskHandle::new(she_tx),
            nwdaf_tx: TaskHandle::new(nwdaf_tx),
            nkef_tx: TaskHandle::new(nkef_tx),
            #[cfg(feature = "nextgsim-nkef")]
            nkef_tees_dropped: std::sync::Arc::default(),
            isac_tx: TaskHandle::new(isac_tx),
            agent_tx: TaskHandle::new(agent_tx),
            #[cfg(feature = "event-bus")]
            bus: Some(nextgsim_common::bus::EventBus::default()),
        });

        GnbSixgReceivers {
            she_rx,
            nwdaf_rx,
            nkef_rx,
            isac_rx,
            agent_rx,
        }
    }

    /// Sends shutdown signals to all tasks.
    pub async fn shutdown_all(&self) {
        // Ignore errors - tasks may already be shut down
        let _ = self.app_tx.shutdown().await;
        let _ = self.ngap_tx.shutdown().await;
        let _ = self.rrc_tx.shutdown().await;
        let _ = self.gtp_tx.shutdown().await;
        let _ = self.rls_tx.shutdown().await;
        let _ = self.sctp_tx.shutdown().await;
        // 6G tasks (if initialized)
        if let Some(ref sixg) = self.sixg {
            let _ = sixg.she_tx.shutdown().await;
            let _ = sixg.nwdaf_tx.shutdown().await;
            let _ = sixg.nkef_tx.shutdown().await;
            let _ = sixg.isac_tx.shutdown().await;
            let _ = sixg.agent_tx.shutdown().await;
        }
    }
}

// ============================================================================
// Constants
// ============================================================================

/// Default channel capacity for task message queues.
pub const DEFAULT_CHANNEL_CAPACITY: usize = 256;

/// NGAP Payload Protocol ID for SCTP. Re-exported rather than redefined: this
/// crate used to carry a second copy beside nextgsim-sctp's (#205).
pub use nextgsim_sctp::NGAP_PPID;

/// Default shutdown timeout in milliseconds.
pub const DEFAULT_SHUTDOWN_TIMEOUT_MS: u64 = 5000;

// ============================================================================
// Task Manager
// ============================================================================

/// Manages the lifecycle of all gNB tasks.
///
/// The `TaskManager` is responsible for:
/// - Spawning tasks and tracking their handles
/// - Monitoring task health and state
/// - Coordinating graceful shutdown across all tasks
/// - Handling task failures and restarts
///
/// Based on UERANSIM's `GNodeB` class from `src/gnb/gnb.cpp`.
pub struct TaskManager {
    /// Task base with all message channels
    task_base: GnbTaskBase,
    /// Task state information
    task_states: HashMap<TaskId, TaskInfo>,
    /// Shutdown signal sender
    shutdown_tx: watch::Sender<bool>,
    /// Shutdown signal receiver (cloneable)
    shutdown_rx: watch::Receiver<bool>,
    /// Join handles for spawned tasks
    join_handles: HashMap<TaskId, JoinHandle<Result<(), TaskError>>>,
}

/// Error type for task operations.
#[derive(Debug, Clone)]
pub struct TaskError {
    /// Task that failed
    pub task_id: TaskId,
    /// Error message
    pub message: String,
}

impl std::fmt::Display for TaskError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Task {} error: {}", self.task_id, self.message)
    }
}

impl std::error::Error for TaskError {}

impl TaskManager {
    /// Creates a new `TaskManager` with the given configuration.
    ///
    /// Returns the manager along with receivers for each task.
    #[allow(clippy::type_complexity)]
    pub fn new(
        config: GnbConfig,
        channel_capacity: usize,
    ) -> (
        Self,
        mpsc::Receiver<TaskMessage<AppMessage>>,
        mpsc::Receiver<TaskMessage<NgapMessage>>,
        mpsc::Receiver<TaskMessage<RrcMessage>>,
        mpsc::Receiver<TaskMessage<GtpMessage>>,
        mpsc::Receiver<TaskMessage<RlsMessage>>,
        mpsc::Receiver<TaskMessage<SctpMessage>>,
    ) {
        let (task_base, app_rx, ngap_rx, rrc_rx, gtp_rx, rls_rx, sctp_rx) =
            GnbTaskBase::new(config, channel_capacity);

        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        // Initialize task states
        let mut task_states = HashMap::new();
        for task_id in [
            TaskId::App,
            TaskId::Ngap,
            TaskId::Rrc,
            TaskId::Gtp,
            TaskId::Rls,
            TaskId::Sctp,
            // 6G AI-native network function tasks
            TaskId::She,
            TaskId::Nwdaf,
            TaskId::Nkef,
            TaskId::Isac,
            TaskId::Agent,
            // Rel-18 5G-Advanced tasks
            TaskId::Energy,
        ] {
            task_states.insert(
                task_id,
                TaskInfo {
                    id: task_id,
                    state: TaskState::Created,
                    started_at: None,
                    stopped_at: None,
                    error: None,
                },
            );
        }

        let manager = Self {
            task_base,
            task_states,
            shutdown_tx,
            shutdown_rx,
            join_handles: HashMap::new(),
        };

        (manager, app_rx, ngap_rx, rrc_rx, gtp_rx, rls_rx, sctp_rx)
    }

    /// Returns a clone of the task base for inter-task communication.
    pub fn task_base(&self) -> GnbTaskBase {
        self.task_base.clone()
    }

    /// Initialize the 6G task handles on the manager's own task base and return
    /// the receivers for the task loops.
    ///
    /// Must be called before any [`TaskManager::task_base`] clone is handed to a
    /// task: the handles are a by-value `Option`, so a clone taken earlier keeps
    /// `sixg: None` for good and nothing that task sends reaches a 6G task
    /// (#452). Initializing here rather than on a clone also lets
    /// [`TaskManager::shutdown`] reach the 6G tasks.
    /// [`crate::wiring::GnbWiring`] is the one caller that gets the order right.
    pub fn init_6g_tasks(&mut self, channel_capacity: usize) -> GnbSixgReceivers {
        self.task_base.init_6g_tasks(channel_capacity)
    }

    /// Returns a receiver for the shutdown signal.
    ///
    /// Tasks can use this to detect when shutdown has been requested.
    pub fn shutdown_receiver(&self) -> watch::Receiver<bool> {
        self.shutdown_rx.clone()
    }

    /// Spawns `task` as `task_id` and reports a panic in it to every
    /// [`TaskManager::task_failure_receiver`].
    ///
    /// A gNB without one of its core tasks does not work, and Tokio keeps a
    /// panic inside the task it happened in, so nothing else would notice. A
    /// task that returns is not reported here: it says itself, through
    /// [`GnbTaskBase::task_failures`], when it could not start.
    ///
    /// [`TaskManager::shutdown`] waits for the end of `task`.
    pub fn spawn_supervised<F>(&mut self, task_id: TaskId, task: F)
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        let running = tokio::spawn(task);
        let failures = self.task_base.task_failures.clone();
        let supervisor = tokio::spawn(async move {
            if running.await.is_err_and(|e| e.is_panic()) {
                let failure = TaskFailure::Panicked(task_id);
                let message = failure.to_string();
                failures.report(failure);
                return Err(TaskError { task_id, message });
            }
            Ok(())
        });
        self.register_task_handle(task_id, supervisor);
    }

    /// Returns a receiver for the first core task that panicked or could not start.
    pub fn task_failure_receiver(&self) -> watch::Receiver<Option<TaskFailure>> {
        self.task_base.task_failures.receiver()
    }

    /// Gets the current state of a task.
    pub fn get_task_state(&self, task_id: TaskId) -> Option<TaskState> {
        self.task_states.get(&task_id).map(|info| info.state)
    }

    /// Gets information about a task.
    pub fn get_task_info(&self, task_id: TaskId) -> Option<&TaskInfo> {
        self.task_states.get(&task_id)
    }

    /// Returns true if all tasks are in the Running state.
    pub fn all_tasks_running(&self) -> bool {
        self.task_states
            .values()
            .all(|info| info.state == TaskState::Running)
    }

    /// Returns true if any task has failed.
    pub fn any_task_failed(&self) -> bool {
        self.task_states
            .values()
            .any(|info| info.state == TaskState::Failed)
    }

    /// Returns true if all tasks have stopped (either Stopped or Failed).
    pub fn all_tasks_stopped(&self) -> bool {
        self.task_states
            .values()
            .all(|info| info.state == TaskState::Stopped || info.state == TaskState::Failed)
    }

    /// Marks a task as started.
    pub fn mark_task_started(&mut self, task_id: TaskId) {
        if let Some(info) = self.task_states.get_mut(&task_id) {
            info.state = TaskState::Running;
            info.started_at = Some(Instant::now());
        }
    }

    /// Marks a task as stopping.
    pub fn mark_task_stopping(&mut self, task_id: TaskId) {
        if let Some(info) = self.task_states.get_mut(&task_id) {
            info.state = TaskState::Stopping;
        }
    }

    /// Marks a task as stopped.
    pub fn mark_task_stopped(&mut self, task_id: TaskId) {
        if let Some(info) = self.task_states.get_mut(&task_id) {
            info.state = TaskState::Stopped;
            info.stopped_at = Some(Instant::now());
        }
    }

    /// Marks a task as failed with an error message.
    pub fn mark_task_failed(&mut self, task_id: TaskId, error: String) {
        if let Some(info) = self.task_states.get_mut(&task_id) {
            info.state = TaskState::Failed;
            info.stopped_at = Some(Instant::now());
            info.error = Some(error);
        }
    }

    /// Registers a join handle for a spawned task.
    pub fn register_task_handle(
        &mut self,
        task_id: TaskId,
        handle: JoinHandle<Result<(), TaskError>>,
    ) {
        self.join_handles.insert(task_id, handle);
    }

    /// Initiates graceful shutdown of all tasks.
    ///
    /// This sends shutdown signals to all tasks and waits for them to complete.
    pub async fn shutdown(&mut self) -> Result<(), TaskError> {
        // Signal shutdown to all watchers
        let _ = self.shutdown_tx.send(true);

        // Mark all running tasks as stopping
        for info in self.task_states.values_mut() {
            if info.state == TaskState::Running {
                info.state = TaskState::Stopping;
            }
        }

        // Send shutdown messages to all tasks
        self.task_base.shutdown_all().await;

        // Wait for all tasks to complete with timeout
        let timeout = tokio::time::Duration::from_millis(DEFAULT_SHUTDOWN_TIMEOUT_MS);
        let deadline = tokio::time::Instant::now() + timeout;

        // Collect results first, then update states
        let handles: Vec<_> = self.join_handles.drain().collect();
        let mut results: Vec<(TaskId, Result<(), String>)> = Vec::new();

        for (task_id, handle) in handles {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            let result = match tokio::time::timeout(remaining, handle).await {
                Ok(Ok(Ok(()))) => Ok(()),
                Ok(Ok(Err(e))) => Err(e.message),
                Ok(Err(_join_error)) => Err("Task panicked".to_string()),
                Err(_timeout) => Err("Shutdown timeout".to_string()),
            };
            results.push((task_id, result));
        }

        // Now update states
        for (task_id, result) in results {
            match result {
                Ok(()) => self.mark_task_stopped(task_id),
                Err(msg) => self.mark_task_failed(task_id, msg),
            }
        }

        // Check if any tasks failed
        if self.any_task_failed() {
            let failed: Vec<_> = self
                .task_states
                .values()
                .filter(|info| info.state == TaskState::Failed)
                .map(|info| {
                    format!(
                        "{}: {}",
                        info.id,
                        info.error.as_deref().unwrap_or("unknown error")
                    )
                })
                .collect();
            return Err(TaskError {
                task_id: TaskId::App, // Use App as placeholder
                message: format!("Tasks failed during shutdown: {}", failed.join(", ")),
            });
        }

        Ok(())
    }

    /// Returns a summary of all task states.
    pub fn status_summary(&self) -> Vec<(TaskId, TaskState)> {
        self.task_states
            .iter()
            .map(|(id, info)| (*id, info.state))
            .collect()
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use nextgsim_common::Plmn;

    /// Creates a test `GnbConfig` for unit tests.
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
    fn test_task_message_variants() {
        let msg: TaskMessage<i32> = TaskMessage::message(42);
        assert!(!msg.is_shutdown());
        assert_eq!(msg.unwrap(), 42);

        let shutdown: TaskMessage<i32> = TaskMessage::shutdown();
        assert!(shutdown.is_shutdown());
        assert!(shutdown.into_message().is_none());
    }

    #[test]
    fn test_task_message_into_message() {
        let msg: TaskMessage<String> = TaskMessage::message("hello".to_string());
        assert_eq!(msg.into_message(), Some("hello".to_string()));

        let shutdown: TaskMessage<String> = TaskMessage::shutdown();
        assert_eq!(shutdown.into_message(), None);
    }

    #[tokio::test]
    async fn test_task_handle_send() {
        let (tx, mut rx) = mpsc::channel::<TaskMessage<i32>>(10);
        let handle = TaskHandle::new(tx);

        handle.send(42).await.unwrap();

        match rx.recv().await {
            Some(TaskMessage::Message(val)) => assert_eq!(val, 42),
            _ => panic!("expected message"),
        }
    }

    #[tokio::test]
    async fn test_task_handle_shutdown() {
        let (tx, mut rx) = mpsc::channel::<TaskMessage<i32>>(10);
        let handle = TaskHandle::new(tx);

        handle.shutdown().await.unwrap();

        match rx.recv().await {
            Some(TaskMessage::Shutdown) => {}
            _ => panic!("expected shutdown"),
        }
    }

    /// The shutdown waits for what a supervised task still does after its signal (#1126).
    #[tokio::test]
    async fn the_shutdown_waits_for_a_supervised_task_1126() {
        let (mut manager, _app, _ngap, _rrc, _gtp, _rls, mut sctp_rx) =
            TaskManager::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let (done, mut is_done) = tokio::sync::oneshot::channel();
        manager.spawn_supervised(TaskId::Sctp, async move {
            while !matches!(sctp_rx.recv().await, Some(TaskMessage::Shutdown)) {}
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            let _ = done.send(());
        });
        manager.shutdown().await.expect("the task ends");
        assert!(is_done.try_recv().is_ok(), "the task has ended before");
        assert_eq!(
            manager.get_task_state(TaskId::Sctp),
            Some(TaskState::Stopped)
        );
    }

    /// A panic in a supervised task is reported with the task's name; a task
    /// that returns is not, and a later panic does not replace the first.
    #[tokio::test]
    async fn a_panic_in_a_supervised_task_is_reported() {
        let (mut manager, ..) = TaskManager::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut failed = manager.task_failure_receiver();
        manager.spawn_supervised(TaskId::Rls, async {});
        let quiet = tokio::time::timeout(
            std::time::Duration::from_millis(100),
            failed.wait_for(Option::is_some),
        )
        .await
        .is_err();
        assert!(quiet, "a task that returns is not reported");

        for task_id in [TaskId::Gtp, TaskId::Ngap] {
            manager.spawn_supervised(task_id, async { panic!("test") });
            let first = tokio::time::timeout(
                std::time::Duration::from_secs(5),
                failed.wait_for(Option::is_some),
            )
            .await
            .expect("the panic is reported")
            .unwrap()
            .clone();
            assert_eq!(first, Some(TaskFailure::Panicked(TaskId::Gtp)));
        }
    }

    #[tokio::test]
    async fn test_gnb_task_base_creation() {
        let config = test_config();
        let (base, app_rx, ngap_rx, rrc_rx, gtp_rx, rls_rx, sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);

        // Verify all handles are functional
        assert!(!base.app_tx.is_closed());
        assert!(!base.ngap_tx.is_closed());
        assert!(!base.rrc_tx.is_closed());
        assert!(!base.gtp_tx.is_closed());
        assert!(!base.rls_tx.is_closed());
        assert!(!base.sctp_tx.is_closed());

        // Drop receivers to close channels
        drop(app_rx);
        drop(ngap_rx);
        drop(rrc_rx);
        drop(gtp_rx);
        drop(rls_rx);
        drop(sctp_rx);

        // Verify handles detect closed channels
        assert!(base.app_tx.is_closed());
        assert!(base.ngap_tx.is_closed());
        assert!(base.rrc_tx.is_closed());
        assert!(base.gtp_tx.is_closed());
        assert!(base.rls_tx.is_closed());
        assert!(base.sctp_tx.is_closed());
    }

    #[tokio::test]
    async fn test_inter_task_communication() {
        let config = test_config();
        let (base, _app_rx, mut ngap_rx, mut rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);

        // Simulate RRC -> NGAP communication
        base.ngap_tx
            .send(NgapMessage::UplinkNasDelivery {
                ue_id: 1,
                pdu: OctetString::from_slice(&[0x7e, 0x00, 0x41]),
            })
            .await
            .unwrap();

        // Simulate NGAP -> RRC communication
        base.rrc_tx
            .send(RrcMessage::NasDelivery {
                ue_id: 1,
                pdu: OctetString::from_slice(&[0x7e, 0x00, 0x42]),
            })
            .await
            .unwrap();

        // Verify messages received
        match ngap_rx.recv().await {
            Some(TaskMessage::Message(NgapMessage::UplinkNasDelivery { ue_id, .. })) => {
                assert_eq!(ue_id, 1);
            }
            _ => panic!("expected UplinkNasDelivery"),
        }

        match rrc_rx.recv().await {
            Some(TaskMessage::Message(RrcMessage::NasDelivery { ue_id, .. })) => {
                assert_eq!(ue_id, 1);
            }
            _ => panic!("expected NasDelivery"),
        }
    }

    #[test]
    fn test_status_update() {
        let update = StatusUpdate {
            status_type: StatusType::NgapIsUp,
            value: true,
        };
        assert_eq!(update.status_type, StatusType::NgapIsUp);
        assert!(update.value);
    }

    #[test]
    fn test_cli_command_types() {
        let cmd = GnbCliCommandType::Info;
        assert!(matches!(cmd, GnbCliCommandType::Info));

        let cmd = GnbCliCommandType::UeInfo { ue_id: 42 };
        if let GnbCliCommandType::UeInfo { ue_id } = cmd {
            assert_eq!(ue_id, 42);
        } else {
            panic!("expected UeInfo");
        }
    }

    #[test]
    fn test_rlf_cause() {
        assert_eq!(RlfCause::PduIdExists, RlfCause::PduIdExists);
        assert_ne!(RlfCause::PduIdExists, RlfCause::PduIdFull);
    }

    // ========================================================================
    // Task Lifecycle Management Tests
    // ========================================================================

    #[test]
    fn test_task_state_default() {
        let state = TaskState::default();
        assert_eq!(state, TaskState::Created);
    }

    #[test]
    fn test_task_state_display() {
        assert_eq!(format!("{}", TaskState::Created), "Created");
        assert_eq!(format!("{}", TaskState::Running), "Running");
        assert_eq!(format!("{}", TaskState::Stopping), "Stopping");
        assert_eq!(format!("{}", TaskState::Stopped), "Stopped");
        assert_eq!(format!("{}", TaskState::Failed), "Failed");
    }

    #[test]
    fn test_task_id_display() {
        assert_eq!(format!("{}", TaskId::App), "App");
        assert_eq!(format!("{}", TaskId::Ngap), "NGAP");
        assert_eq!(format!("{}", TaskId::Rrc), "RRC");
        assert_eq!(format!("{}", TaskId::Gtp), "GTP");
        assert_eq!(format!("{}", TaskId::Rls), "RLS");
        assert_eq!(format!("{}", TaskId::Sctp), "SCTP");
    }

    #[tokio::test]
    async fn test_task_manager_creation() {
        let config = test_config();
        let (manager, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            TaskManager::new(config, DEFAULT_CHANNEL_CAPACITY);

        // All tasks should start in Created state
        assert_eq!(
            manager.get_task_state(TaskId::App),
            Some(TaskState::Created)
        );
        assert_eq!(
            manager.get_task_state(TaskId::Ngap),
            Some(TaskState::Created)
        );
        assert_eq!(
            manager.get_task_state(TaskId::Rrc),
            Some(TaskState::Created)
        );
        assert_eq!(
            manager.get_task_state(TaskId::Gtp),
            Some(TaskState::Created)
        );
        assert_eq!(
            manager.get_task_state(TaskId::Rls),
            Some(TaskState::Created)
        );
        assert_eq!(
            manager.get_task_state(TaskId::Sctp),
            Some(TaskState::Created)
        );
    }

    #[tokio::test]
    async fn test_task_manager_state_transitions() {
        let config = test_config();
        let (mut manager, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            TaskManager::new(config, DEFAULT_CHANNEL_CAPACITY);

        // Test state transitions
        manager.mark_task_started(TaskId::App);
        assert_eq!(
            manager.get_task_state(TaskId::App),
            Some(TaskState::Running)
        );
        assert!(manager
            .get_task_info(TaskId::App)
            .unwrap()
            .started_at
            .is_some());

        manager.mark_task_stopping(TaskId::App);
        assert_eq!(
            manager.get_task_state(TaskId::App),
            Some(TaskState::Stopping)
        );

        manager.mark_task_stopped(TaskId::App);
        assert_eq!(
            manager.get_task_state(TaskId::App),
            Some(TaskState::Stopped)
        );
        assert!(manager
            .get_task_info(TaskId::App)
            .unwrap()
            .stopped_at
            .is_some());
    }

    #[tokio::test]
    async fn test_task_manager_failure_tracking() {
        let config = test_config();
        let (mut manager, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            TaskManager::new(config, DEFAULT_CHANNEL_CAPACITY);

        manager.mark_task_started(TaskId::Ngap);
        manager.mark_task_failed(TaskId::Ngap, "Connection refused".to_string());

        assert_eq!(
            manager.get_task_state(TaskId::Ngap),
            Some(TaskState::Failed)
        );
        assert!(manager.any_task_failed());

        let info = manager.get_task_info(TaskId::Ngap).unwrap();
        assert_eq!(info.error.as_deref(), Some("Connection refused"));
    }

    #[tokio::test]
    async fn test_task_manager_all_running_check() {
        let config = test_config();
        let (mut manager, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            TaskManager::new(config, DEFAULT_CHANNEL_CAPACITY);

        assert!(!manager.all_tasks_running());

        // Start all tasks (including 6G + Rel-18 tasks)
        for task_id in [
            TaskId::App,
            TaskId::Ngap,
            TaskId::Rrc,
            TaskId::Gtp,
            TaskId::Rls,
            TaskId::Sctp,
            TaskId::She,
            TaskId::Nwdaf,
            TaskId::Nkef,
            TaskId::Isac,
            TaskId::Agent,
            TaskId::Energy,
        ] {
            manager.mark_task_started(task_id);
        }

        assert!(manager.all_tasks_running());
    }

    #[tokio::test]
    async fn test_task_manager_shutdown_receiver() {
        let config = test_config();
        let (manager, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            TaskManager::new(config, DEFAULT_CHANNEL_CAPACITY);

        let shutdown_rx = manager.shutdown_receiver();
        assert!(!*shutdown_rx.borrow());
    }

    #[tokio::test]
    async fn test_task_manager_status_summary() {
        let config = test_config();
        let (mut manager, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            TaskManager::new(config, DEFAULT_CHANNEL_CAPACITY);

        manager.mark_task_started(TaskId::App);
        manager.mark_task_started(TaskId::Ngap);

        let summary = manager.status_summary();
        assert_eq!(summary.len(), 12);

        // Find App and Ngap in summary
        let app_state = summary
            .iter()
            .find(|(id, _)| *id == TaskId::App)
            .map(|(_, s)| *s);
        let ngap_state = summary
            .iter()
            .find(|(id, _)| *id == TaskId::Ngap)
            .map(|(_, s)| *s);

        assert_eq!(app_state, Some(TaskState::Running));
        assert_eq!(ngap_state, Some(TaskState::Running));
    }

    #[test]
    fn test_task_error_display() {
        let error = TaskError {
            task_id: TaskId::Sctp,
            message: "Connection timeout".to_string(),
        };
        assert_eq!(format!("{error}"), "Task SCTP error: Connection timeout");
    }
}
