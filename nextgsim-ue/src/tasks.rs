//! UE Task Framework
//!
//! This module implements the actor-based task model with message passing for the UE.
//! Each task runs as an independent async task and communicates via typed message channels.
//!
//! # Architecture
//!
//! The UE uses the following tasks:
//! - **App Task**: Application management, CLI handling, TUN interface, status reporting
//! - **NAS Task**: NAS protocol handling, MM/SM state machines
//! - **RRC Task**: RRC protocol handling, cell selection, connection management
//! - **RLS Task**: Radio Link Simulation, gNB discovery, RRC/data transport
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
//! Based on UERANSIM's NTS (Network Task System) from `src/ue/nts.hpp`

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;
use tokio::sync::watch;
use tokio::task::JoinHandle;

use crate::whereabouts::Whereabouts;
use nextgsim_common::config::UeConfig;
use nextgsim_common::geo::GeoLocation;
use nextgsim_common::types::Tai;
use nextgsim_common::{OctetString, SNssai};
use nextgsim_rls::RrcChannel;
use nextgsim_rrc::procedures::paging::FIVE_G_S_TMSI_LEN;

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

/// Task identifier for the UE tasks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TaskId {
    /// Application task
    App,
    /// NAS task (MM + SM)
    Nas,
    /// RRC task
    Rrc,
    /// RLS task
    Rls,

    // ========================================================================
    // 6G AI-native network function tasks
    // ========================================================================
    /// SHE Client - Service Hosting Environment client for edge inference
    #[cfg(feature = "nextgsim-she")]
    SheClient,
    /// NWDAF Reporter - Reports measurements and receives analytics
    #[cfg(feature = "nextgsim-nwdaf")]
    NwdafReporter,
    /// ISAC Sensor - Integrated Sensing and Communication data collection
    #[cfg(feature = "nextgsim-isac")]
    IsacSensor,
    /// FL Participant - Federated Learning local training participant
    #[cfg(feature = "nextgsim-fl")]
    FlParticipant,
    /// Semantic Codec - Semantic communication encoder/decoder
    #[cfg(feature = "nextgsim-semantic")]
    SemanticCodec,

    // ========================================================================
    // Rel-18 5G-Advanced tasks
    // ========================================================================
    /// Ranging - UE-to-UE ranging and carrier phase positioning (TS 23.586)
    Ranging,
    /// MINT - Multi-IMSI terminal support (TS 23.761)
    Mint,
    /// Sidelink - NR relay, discovery, PC5, sidelink positioning
    #[cfg(feature = "sidelink")]
    Sidelink,
}

impl std::fmt::Display for TaskId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TaskId::App => write!(f, "App"),
            TaskId::Nas => write!(f, "NAS"),
            TaskId::Rrc => write!(f, "RRC"),
            TaskId::Rls => write!(f, "RLS"),
            // 6G AI-native network function tasks
            #[cfg(feature = "nextgsim-she")]
            TaskId::SheClient => write!(f, "SHE-Client"),
            #[cfg(feature = "nextgsim-nwdaf")]
            TaskId::NwdafReporter => write!(f, "NWDAF-Reporter"),
            #[cfg(feature = "nextgsim-isac")]
            TaskId::IsacSensor => write!(f, "ISAC-Sensor"),
            #[cfg(feature = "nextgsim-fl")]
            TaskId::FlParticipant => write!(f, "FL-Participant"),
            #[cfg(feature = "nextgsim-semantic")]
            TaskId::SemanticCodec => write!(f, "Semantic-Codec"),
            // Rel-18 5G-Advanced tasks
            TaskId::Ranging => write!(f, "Ranging"),
            TaskId::Mint => write!(f, "MINT"),
            #[cfg(feature = "sidelink")]
            TaskId::Sidelink => write!(f, "Sidelink"),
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

/// Base trait for all UE tasks.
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
// App Task Messages
// ============================================================================

/// Messages for the Application task.
///
/// Based on `NmUeTunToApp`, `NmUeNasToApp`, `NmUeCliCommand` from `src/ue/nts.hpp`.
#[derive(Debug)]
pub enum AppMessage {
    /// Data PDU delivery from TUN interface (uplink)
    TunDataDelivery {
        /// PDU session ID
        psi: i32,
        /// User data
        data: OctetString,
    },
    /// TUN interface error
    TunError {
        /// Error message
        error: String,
    },
    /// Downlink data delivery from NAS (to TUN)
    DownlinkDataDelivery {
        /// PDU session ID
        psi: i32,
        /// User data
        data: OctetString,
    },
    /// Perform switch off (from NAS)
    PerformSwitchOff,
    /// Status update
    StatusUpdate(UeStatusUpdate),
    /// CLI command received
    CliCommand(UeCliCommand),
    /// The answer of the NAS task to a CLI command
    CliAnswer(CliAnswer),
}

/// An answer for a CLI client. `Debug` shows its length only, as it may have the text of a short
/// message in it.
pub struct CliAnswer {
    /// Where it goes to
    pub client_addr: std::net::SocketAddr,
    /// The answer, or what is wrong with the command
    pub result: Result<String, String>,
}

impl std::fmt::Debug for CliAnswer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (kind, text) = match &self.result {
            Ok(text) => ("result", text),
            Err(text) => ("error", text),
        };
        write!(f, "CliAnswer({kind}, {} octets)", text.len())
    }
}

/// UE status update information.
#[derive(Debug, Clone)]
pub enum UeStatusUpdate {
    /// PDU session established
    SessionEstablishment {
        /// PDU session ID
        psi: i32,
    },
    /// PDU session released
    SessionRelease {
        /// PDU session ID
        psi: i32,
    },
    /// The network changed a live PDU session's Session-AMBR with a PDU
    /// SESSION MODIFICATION COMMAND, network- or UE-initiated (TS 24.501
    /// §6.3.2.3, #454). Carries the value now in force.
    SessionParametersChanged {
        /// PDU session ID
        psi: i32,
        /// The Session-AMBR now in force (TS 24.501 §9.11.4.14)
        session_ambr: nextgsim_nas::messages::sm::IeSessionAmbr,
    },
    /// The QoS flows of a PDU session are new or changed
    SessionQosChanged {
        /// PDU session ID
        psi: i32,
        /// Each QFI with the parameters of its QoS flow description
        flows: Vec<(u8, nextgsim_nas::messages::sm::qos::QosFlowParameters)>,
    },
    /// CM state changed
    CmStateChanged {
        /// New CM state
        cm_state: CmState,
    },
    /// Whether the network allows SMS over NAS changed. Only from a UE that has SMS on.
    SmsChanged {
        /// The UE is registered with "SMS over NAS allowed"
        allowed: bool,
    },
    /// The addresses of the P-CSCF for a session that the UE asked for them with. For a new session
    /// this comes after `SessionEstablishment`.
    PcscfAddresses {
        /// PDU session ID
        psi: i32,
        /// In the order of the network, none if it sent none
        addresses: Vec<std::net::IpAddr>,
    },
    /// Whether the network supports voice over IMS changed. Only from a UE that has IMS on.
    ImsVoiceChanged {
        /// The UE is registered with "IMS voice over PS session supported over 3GPP access"
        supported: bool,
    },
    /// The serving cell broadcast a public warning message (TS 23.041)
    WarningReceived(crate::rrc::warning::WarningMessage),
    /// The NAS task's 5GMM state changed (TS 24.501 §5.1.3). The App task
    /// gates CLI commands (`deregister`, `ps-establish`, ...) on it, so the
    /// NAS task publishes every change (issue #266: the App task's copy used
    /// to be written by nothing and stayed DEREGISTERED forever).
    MmStateChanged {
        /// RM state
        rm_state: crate::nas::mm::RmState,
        /// 5GMM main state
        mm_state: crate::nas::mm::MmState,
        /// 5GMM sub-state
        mm_sub_state: crate::nas::mm::MmSubState,
    },
}

/// Connection Management state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmState {
    /// CM-IDLE state
    Idle,
    /// CM-CONNECTED state
    Connected,
}

impl std::fmt::Display for CmState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CmState::Idle => write!(f, "CM-IDLE"),
            CmState::Connected => write!(f, "CM-CONNECTED"),
        }
    }
}

/// CLI command for the UE.
#[derive(Debug)]
pub struct UeCliCommand {
    /// Command type
    pub command: UeCliCommandType,
    /// Response address (for sending reply)
    pub response_addr: Option<std::net::SocketAddr>,
}

/// Types of CLI commands for UE.
#[derive(Debug, Clone)]
pub enum UeCliCommandType {
    /// Show UE info
    Info,
    /// Show UE status
    Status,
    /// Show timers
    Timers,
    /// Show the public warning messages received
    Warnings,
    /// Deregister from network
    Deregister {
        /// The de-registration's cause: `normal`, `switch-off`,
        /// `disable-5g` or `remove-sim` (nr-cli's types)
        cause: crate::nas::mm::DeregistrationCause,
    },
    /// Establish PDU session
    PsEstablish {
        /// Session type
        session_type: Option<crate::app::PduSessionType>,
        /// APN/DNN
        apn: Option<String>,
        /// S-NSSAI: the SST, and the SD if one is given
        s_nssai: Option<Vec<u8>>,
    },
    /// Release PDU session
    PsRelease {
        /// PDU session ID
        psi: i32,
    },
    /// Release all PDU sessions
    PsReleaseAll,
    /// Initiate emergency registration
    EmergencyRegister,
    /// Enable 5GS services again, leaving 5GMM-NULL (#686)
    Enable5gs,
    /// Show where the UE is on the globe, or move it (#1066)
    Location(Option<GeoLocation>),
}

// ============================================================================
// NAS Task Messages
// ============================================================================

/// An access category (TS 24.501 §4.5.2, table 4.5.2.2), which the NAS
/// determines for an access attempt and gives the lower layers for the access
/// barring check (§4.5.4, TS 38.331 §5.3.14, nextgsim#743).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct AccessCategory(pub u8);

impl AccessCategory {
    /// '0': mobile terminated access, the response to paging.
    pub const MT_ACCESS: Self = Self(0);
    /// '2': emergency.
    pub const EMERGENCY: Self = Self(2);
    /// '3': mobile originated signalling, a registration among others.
    pub const MO_SIGNALLING: Self = Self(3);
    /// '6': mobile originated SMS.
    pub const MO_SMS: Self = Self(6);
    /// '7': mobile originated data.
    pub const MO_DATA: Self = Self(7);
    /// '8': mobile originated signalling on RRC level, other than in answer
    /// to paging (TS 24.501 table 4.5.2.1). RRC selects it for an RNA update
    /// (TS 38.331 §5.3.13.2, nextgsim#745).
    pub const MO_SIGNALLING_RRC: Self = Self(8);

    /// Whether T302 bars it: every access category except '0' and '2' (TS
    /// 38.331 §5.3.14.2).
    pub fn barred_by_t302(self) -> bool {
        !matches!(self, Self::MT_ACCESS | Self::EMERGENCY)
    }
}

impl std::fmt::Display for AccessCategory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "access category {}", self.0)
    }
}

/// A set of access categories: those that the RRC layer reports as barred, or as alleviated
/// (TS 38.331 §5.3.14).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AccessCategories(u64);

impl AccessCategories {
    /// No access category.
    pub const NONE: Self = Self(0);
    /// Every access category.
    pub const ALL: Self = Self(u64::MAX);
    /// Every access category except '0' and '2', which T302 bars.
    pub const BARRED_BY_T302: Self = Self(!0b101);
    /// Every access category except '0': T302 runs, and T390 for category '2'.
    pub const ALL_BUT_MT: Self = Self(!0b1);

    /// The set of one access category (0 to 63).
    pub fn only(category: AccessCategory) -> Self {
        Self(1u64.checked_shl(u32::from(category.0)).unwrap_or(0))
    }

    /// Whether `category` is in the set.
    pub fn contains(self, category: AccessCategory) -> bool {
        self.intersects(Self::only(category))
    }

    /// Whether the set has no access category.
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Whether an access category is in both sets.
    pub fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }

    /// The access categories in both sets.
    pub fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// The access categories in at least one of the sets.
    pub fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// The access categories of this set that are not in `other`.
    pub fn minus(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

impl std::fmt::Display for AccessCategories {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let list = |f: &mut std::fmt::Formatter<'_>, bits: u64| {
            for (i, n) in (0..64).filter(|n| bits & (1 << n) != 0).enumerate() {
                write!(f, "{}{n}", if i == 0 { "" } else { ", " })?;
            }
            Ok(())
        };
        match self.0 {
            0 => write!(f, "no access category"),
            u64::MAX => write!(f, "all access categories"),
            bits if bits.count_ones() > 32 => {
                write!(f, "all access categories except ")?;
                list(f, !bits)
            }
            bits => {
                write!(f, "access category ")?;
                list(f, bits)
            }
        }
    }
}

/// The access identities of an access attempt (TS 24.501 §4.5.2, table 4.5.2.1), which the NAS
/// determines. Empty is access identity 0: none of the others applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AccessIdentities(u16);

impl AccessIdentities {
    /// Whether `identity` applies.
    pub fn contains(self, identity: u8) -> bool {
        self.0 & 1u16.checked_shl(u32::from(identity)).unwrap_or(0) != 0
    }

    /// Whether only access identity 0 applies.
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl FromIterator<u8> for AccessIdentities {
    /// The set of the given access identities (1 to 15).
    fn from_iter<I: IntoIterator<Item = u8>>(identities: I) -> Self {
        Self(
            identities
                .into_iter()
                .filter(|identity| (1..=15).contains(identity))
                .fold(0, |bits, identity| bits | 1 << identity),
        )
    }
}

/// Messages for the NAS task.
///
/// Based on `NmUeRrcToNas`, `NmUeAppToNas`, `NmUeNasToNas` from `src/ue/nts.hpp`.
#[derive(Debug)]
pub enum NasMessage {
    /// A CLI command for short messages (from the App task), answered with
    /// [`AppMessage::CliAnswer`]
    Sms {
        /// The command
        command: crate::nas::sms::command::Command,
        /// Where the answer goes to
        client_addr: std::net::SocketAddr,
    },
    /// A challenge for the USIM from the CLI (from the App task), answered with
    /// [`AppMessage::CliAnswer`]
    UsimAuth {
        /// The challenge
        challenge: crate::nas::mm::UsimChallenge,
        /// Where the answer goes to
        client_addr: std::net::SocketAddr,
    },
    /// NAS notify (from RRC)
    NasNotify,
    /// Downlink NAS delivery (from RRC)
    NasDelivery {
        /// NAS PDU
        pdu: OctetString,
    },
    /// RRC connection setup complete (from RRC)
    RrcConnectionSetup,
    /// Fallback of the RRC connection (from RRC, TS 38.331 §5.3.3.4, #669): the
    /// network answered a re-establishment or a resume with an RRCSetup. The NAS
    /// enters 5GMM-IDLE and answers with the NAS message the RRCSetupComplete
    /// carries (TS 24.501 §5.3.1.2), or with a local release.
    RrcConnectionFallback,
    /// RRC connection release (from RRC)
    RrcConnectionRelease,
    /// An uplink NAS message was not sent (from RRC, nextgsim#1098): the connection it is for
    /// had ended, and it is no message that starts another.
    UplinkNasNotSent {
        /// The NAS PDU, as RRC got it
        pdu: OctetString,
    },
    /// The RRC connection was suspended to RRC_INACTIVE (from RRC, TS 38.331
    /// §5.3.8.3). The N1 NAS signalling connection survives it (TS 24.501
    /// §5.3.1.4): NAS enters 5GMM-CONNECTED mode with RRC inactive indication,
    /// keeping its secure exchange (#603) and the sessions' suspended user plane
    /// (#726) for the resume.
    RrcConnectionSuspended,
    /// The suspended RRC connection was resumed (from RRC, TS 38.331
    /// §5.3.13.4): the same N1 NAS signalling connection, not a new one (#603).
    RrcConnectionResumed,
    /// A handover command has a NAS container (from RRC, TS 38.331 §5.3.5.7, #1041). NAS
    /// answers with `RrcMessage::HandoverContainerChecked`, and RRC does not start the
    /// handover before.
    HandoverContainer {
        /// The number of the command, for the answer.
        attempt: u32,
        /// The `nas-Container`
        contents: Vec<u8>,
    },
    /// The handover with a NAS container has ended (from RRC, #1041).
    HandoverEnded {
        /// The UE is in the target cell. Else NAS goes back to its context from before.
        is_complete: bool,
    },
    /// RRC establishment failure (from RRC)
    RrcEstablishmentFailure,
    /// The resumption of the RRC connection the NAS asked for failed and the UE
    /// stays in RRC_INACTIVE (from RRC, TS 38.331 §5.3.15.2: an RRCReject, or a
    /// resume the access barring check refused, §5.3.14.2). While access is
    /// barred the NAS stays in 5GMM-CONNECTED mode with RRC inactive indication
    /// (TS 24.501 §5.3.1.4 a), nextgsim#738).
    RrcResumeFailure {
        /// The access categories for which access barring is applicable; none
        /// when the resume failed for another reason.
        barred: AccessCategories,
        /// The access category of the resume that failed.
        attempt: AccessCategory,
    },
    /// The barring RRC indicated to the NAS is alleviated for these access
    /// categories: T302 or T390 expired or was stopped (from RRC, TS 38.331
    /// §5.3.14.4, nextgsim#738).
    AccessBarringAlleviated {
        /// The access categories that are no longer barred.
        categories: AccessCategories,
    },
    /// An access attempt from RRC_IDLE is barred (from RRC, nextgsim#743, #744):
    /// T302 or T390 is running or the check with the barring in SIB1 failed (TS
    /// 38.331 §5.3.14.2), or an RRCReject answered the RRCSetupRequest
    /// (§5.3.15.2). The NAS message that asked for the connection was not sent.
    AccessBarred {
        /// The access categories for which access barring is applicable.
        barred: AccessCategories,
        /// The access category of the attempt. An RRCReject also answers one
        /// that is not barred.
        attempt: AccessCategory,
    },
    /// Radio link failure (from RRC)
    RadioLinkFailure,
    /// The user-plane resources of one PDU session were established or released
    /// (from RRC; TS 24.501 §5.6.1.1 NOTE 1, nextgsim #605). RRC sends it when a
    /// reconfiguration gives the session its first DRB (TS 38.331 §5.3.5.6.5) or
    /// leaves it with none (§5.3.5.6.1). The end of the whole connection is
    /// `RrcConnectionRelease` or `RadioLinkFailure` instead, with no per-session
    /// indication.
    UserPlaneIndication {
        /// PDU session ID
        psi: u8,
        /// Established (`true`) or released (`false`)
        established: bool,
    },
    /// Paging indication (from RRC): the RRC layer received a PCCH `Paging`
    /// message (TS 38.331 §5.3.2.2) whose `PagingRecord` matched this UE's own
    /// 5G-S-TMSI, so the UE shall start the MT service request procedure
    /// (TS 24.501 §5.6.1.1).
    ///
    /// Sent for CN paging only: RAN paging (the fullI-RNTI) is a resume, which
    /// the NAS sees as `RrcConnectionResumed`. CN paging in RRC_INACTIVE also
    /// moves RRC to RRC_IDLE, with no separate release indication: for a NAS in
    /// 5GMM-CONNECTED mode with RRC inactive indication this is the AMF paging
    /// indication of TS 24.501 §5.3.1.4, and it enters 5GMM-IDLE on it (#739).
    Paging {
        /// The matched 5G-S-TMSI(s), each 48 bits in the TS 23.003 §2.10.1
        /// order: AMF Set ID (10 bits) + AMF Pointer (6 bits) packed into two
        /// octets, then the 32-bit 5G-TMSI. Non-matching records are not
        /// reported — the AS filters them.
        paging_s_tmsi: Vec<[u8; FIVE_G_S_TMSI_LEN]>,
    },
    /// Active cell changed (from RRC)
    ActiveCellChanged {
        /// Previous TAI
        previous_tai: Tai,
        /// TAI of the cell the UE is now camped on, from its SIB1 (PLMN + TAC).
        ///
        /// NAS needs it to tell whether the serving cell's TA is in its TAI
        /// list, which decides the 5GMM substate after a failed registration
        /// update (TS 24.501 §5.5.1.3.7, #277).
        serving_tai: Tai,
        /// PLMNs currently available on the radio (broadcast by the cells the
        /// UE can detect), reported by the RRC CellSelector for TS 23.122
        /// §4.4.3 automatic PLMN selection. Empty if none are known yet.
        available_plmns: Vec<crate::rrc::cell_selection::Plmn>,
        /// PLMN broadcast by the cell the UE is now camped on, when its SIB1 has
        /// been read (issue #49).
        ///
        /// This is what makes the REGISTERED PLMN knowable. It used to be recorded
        /// as the configured home PLMN unconditionally, so `PlmnSelector` could not
        /// tell an HPLMN from a VPLMN -- and because its periodic-search guard turns
        /// on exactly that distinction, the TS 23.122 §4.4.3.3 higher-priority
        /// search could never fire.
        serving_plmn: Option<crate::rrc::cell_selection::Plmn>,
        /// Whether the camped cell is SUITABLE (normal service) or only
        /// ACCEPTABLE (limited service only) per TS 38.304 §4.4 (issue #50).
        ///
        /// This decides which registration NAS may attempt: TS 23.122 §3.3 allows
        /// only EMERGENCY registration in the limited-service state, so a UE that
        /// attempted normal initial registration on an acceptable-only cell would
        /// be claiming a service the cell cannot give it.
        ///
        /// Carried on this message rather than queried from RRC because the
        /// category is a property of the CAMP, decided by the selection that just
        /// happened -- asking afterwards would race a subsequent reselection.
        cell_category: crate::rrc::cell_selection::CellCategory,
    },
    /// Serving-cell measurements (from RRC), the raw material of an E-CID
    /// positioning report (issue #46, TS 37.355 §6.5.4).
    ///
    /// Sent only when a value actually changes, so it is a trickle rather than one
    /// message per RRC cycle. NAS needs it because an LPP request arrives on the NAS
    /// task while the measurements live on the RRC task's `MeasurementManager`.
    ServingCellMeasurement {
        /// Physical cell identity of the serving cell. The RLS cell id doubles as
        /// the PCI throughout this simulator.
        phys_cell_id: u16,
        /// SS-RSRP of the serving cell, in dBm as the RLS reports it. Converted to
        /// the TS 36.133 report value at the LPP layer rather than here, so the
        /// message carries the measurement and not an encoding of it.
        rsrp_dbm: i32,
    },
    /// The cell the UE is camped on or connected to (from RRC), when it changes; `None`
    /// without one. NAS watches the area events of a deferred location request
    /// (TS 23.273 §6.3.1, nextgsim#974) and needs the cell identity from SIB1 for them.
    ServingCell {
        /// The cell, once its SIB1 is read.
        cell: Option<crate::nas::lcs::ServingCell>,
    },
    /// The SL-RTT measurements this UE currently holds, one per ranged peer
    /// (TS 38.305 §8.15.2), for the SLPP endpoint to report to the LMF
    /// (nextgcore #557).
    ///
    /// Pushed by the ranging task rather than pulled by the SLPP layer, exactly
    /// as `ServingCellMeasurement` is: the endpoint is synchronous and cannot
    /// await another task, and a report built from whatever last arrived is what
    /// a real UE would send.
    SidelinkRttMeasurements {
        /// One entry per ranged peer.
        measurements: Vec<crate::nas::slpp::SlRttMeasurement>,
    },
    /// RRC fallback indication (from RRC)
    RrcFallbackIndication,
    /// Uplink data delivery (from App)
    UplinkDataDelivery {
        /// PDU session ID
        psi: i32,
        /// User data
        data: OctetString,
    },
    /// NAS timer expired (internal)
    NasTimerExpire {
        /// Timer ID
        timer_id: i32,
    },
    /// Initiate PDU session establishment (from App)
    InitiatePduSessionEstablishment {
        /// PDU session ID
        psi: u8,
        /// Procedure transaction identity
        pti: u8,
        /// Session type
        session_type: nextgsim_nas::messages::sm::PduSessionTypeValue,
        /// APN/DNN (optional)
        apn: Option<String>,
        /// S-NSSAI (optional): the SST, and the SD if one is given
        s_nssai: Option<Vec<u8>>,
    },
    /// Initiate PDU session release (from App)
    InitiatePduSessionRelease {
        /// PDU session ID
        psi: u8,
        /// Procedure transaction identity
        pti: u8,
    },
    /// Initiate deregistration (from App)
    InitiateDeregistration {
        /// Deregistration cause: switch-off, or a normal de-registration for
        /// another reason (disabling 5GS services ends in 5GMM-NULL, #606)
        cause: crate::nas::mm::DeregistrationCause,
    },
    /// Downlink data delivery (from NAS for data plane)
    DownlinkDataDelivery {
        /// PDU session ID
        psi: i32,
        /// User data
        data: OctetString,
    },
    /// Initiate Service Request procedure (IDLE -> CONNECTED transition)
    ///
    /// Triggered when UE has data to send while in CM-IDLE or CM-INACTIVE state.
    /// Sends NAS Service Request message (5GMM type 0x4C) via RRC.
    InitiateServiceRequest {
        /// Application information classified from the uplink packet that
        /// triggered this, for URSP evaluation (TS 24.526 §5.2, issue #97).
        ///
        /// `None` when the packet could not be classified, or when
        /// `ursp_evaluation` is off. This is what gives
        /// `SmOrchestrator::start_establishment_for_app` a production caller: the
        /// URSP matchers for remote address, protocol and port were correct and
        /// unreachable, because nothing in the tree ever reported a flow.
        app: Option<Box<crate::nas::sm::ApplicationDescriptor>>,
        /// PDU session the pending uplink data belongs to, which becomes the
        /// Uplink data status bit the SERVICE REQUEST advertises (TS 24.501
        /// §5.6.1.2, §9.11.3.44). `None` for a trigger that names no session,
        /// in which case no Uplink data status IE is sent — an absent IE is
        /// what the spec means by "no pending uplink data", whereas a
        /// fabricated bitmap asks the network to reactivate a session the UE
        /// has no data for.
        psi: Option<u8>,
    },
    /// Initiate emergency registration (from App/CLI).
    ///
    /// Builds a `RegistrationRequest` with `RegistrationType::EmergencyRegistration`
    /// and sends it via RRC. The UE must currently be in a DEREGISTERED sub-state.
    InitiateEmergencyRegistration,
    /// Enable 5GS services again (from App/CLI, #686): leave 5GMM-NULL, where
    /// a switch-off or a de-registration that disabled them left the UE
    /// (TS 24.501 §5.1.3.2.1.2.1), and register as on a cell change.
    Enable5gsServices,
}

impl NasMessage {
    /// The change of the RRC connection this message reports, if it reports
    /// one (#642). main.rs hands it to
    /// [`crate::nas::mm::MmOrchestrator::on_rrc_connection_event`].
    pub fn rrc_connection_event(&self) -> Option<crate::nas::mm::RrcConnectionEvent> {
        use crate::nas::mm::RrcConnectionEvent;
        match self {
            NasMessage::RrcConnectionSetup => Some(RrcConnectionEvent::Setup),
            NasMessage::RrcConnectionResumed => Some(RrcConnectionEvent::Resumed),
            NasMessage::RrcConnectionSuspended => Some(RrcConnectionEvent::Suspended),
            NasMessage::RadioLinkFailure => Some(RrcConnectionEvent::RadioLinkFailure),
            NasMessage::RrcConnectionRelease => Some(RrcConnectionEvent::Released),
            NasMessage::RrcConnectionFallback => Some(RrcConnectionEvent::Fallback),
            _ => None,
        }
    }
}

// ============================================================================
// RRC Task Messages
// ============================================================================

/// When a UE in RRC_IDLE listens for a page (nextgcore #3632).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PagingMonitoring {
    /// In each DRX cycle
    #[default]
    Normal,
    /// As extended DRX says, if the cell allows it (TS 38.304 §7.4)
    Extended(nextgsim_rrc::procedures::extended_drx::ExtendedDrx),
    /// Not at all: the UE sleeps in MICO mode (TS 24.501 §5.3.6)
    Off,
}

/// How the UE names its AMF in RRC (TS 24.501 §5.3.1.1 e)).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RegisteredIdentity {
    /// 5G-S-TMSI, inside the registration area
    STmsi([u8; FIVE_G_S_TMSI_LEN]),
    /// GUAMI of the 5G-GUTI, outside the registration area
    Guami {
        /// PLMN of the GUAMI
        plmn: [u8; 3],
        /// AMF Region ID
        amf_region_id: u8,
        /// AMF Set ID (10 bits)
        amf_set_id: u16,
        /// AMF Pointer (6 bits)
        amf_pointer: u8,
    },
}

/// Without the 5G-S-TMSI, which identifies the subscriber.
impl std::fmt::Debug for RegisteredIdentity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::STmsi(_) => "5G-S-TMSI",
            Self::Guami { .. } => "GUAMI",
        })
    }
}

/// Messages for the RRC task.
///
/// Based on `NmUeNasToRrc`, `NmUeRlsToRrc`, `NmUeRrcToRrc` from `src/ue/nts.hpp`.
#[derive(Debug)]
pub enum RrcMessage {
    /// The PLMN automatic selection chose (TS 23.122 §4.4.3, issue #49).
    ///
    /// Pushes the NAS-side selection result back into the RRC cell selector, which
    /// is what `PlmnSelector::set_selected_plmn`'s own doc comment says should
    /// happen ("called by NAS after PLMN selection") and which nothing did: cell
    /// selection stayed pinned to the configured home PLMN, so a UE that selected
    /// another available PLMN would still only camp on cells of its own.
    SetSelectedPlmn {
        /// The chosen PLMN.
        plmn: crate::rrc::cell_selection::Plmn,
        /// Whether NAS waits for the result (#1107): RRC then answers the next cell selection
        /// with one [`NasMessage::ActiveCellChanged`], also when it stays on the same cell and
        /// that is no suitable one.
        is_result_wanted: bool,
    },
    /// NAS's "5GS forbidden tracking areas" lists changed (TS 24.501 §5.3.13,
    /// nextgsim #322). Replaces both lists in the cell selector; a cell in one
    /// of them is not suitable (TS 38.304 §4.5).
    SetForbiddenTais {
        /// "5GS forbidden tracking areas for roaming".
        roaming: Vec<crate::rrc::cell_selection::Tai>,
        /// "5GS forbidden tracking areas for regional provision of service".
        regional_service: Vec<crate::rrc::cell_selection::Tai>,
    },
    /// NAS's registered PLMN or equivalent-PLMN list changed (#567). Replaces
    /// both in the cell selector: TS 38.304 §4.5 counts a cell of either as
    /// suitable, like one of the selected PLMN.
    SetRegisteredPlmns {
        /// The registered PLMN, `None` when the UE is not registered.
        registered: Option<crate::rrc::cell_selection::Plmn>,
        /// The equivalent PLMNs (TS 24.501 §5.5.1.2.4).
        equivalent: Vec<crate::rrc::cell_selection::Plmn>,
    },
    /// The COUNTs of the DRBs (from RLS, #938), as [`RlsMessage::ReadDrbCounts`] asked.
    DrbCounts {
        /// The CounterCheck to answer
        check: nextgsim_rrc::procedures::counter_check::CounterCheckData,
        /// The DRBs established when it came
        established: Vec<u8>,
        /// The COUNTs of the DRBs that have a PDCP entity
        counts: Vec<nextgsim_rrc::procedures::counter_check::CountInfo>,
    },
    /// The UE moved on the globe (from the CLI, #1066)
    LocationChanged,
    /// Local release connection (from NAS)
    LocalReleaseConnection {
        /// Treat as barred
        treat_barred: bool,
    },
    /// Uplink NAS delivery (from NAS)
    UplinkNasDelivery {
        /// PDU ID for acknowledgment tracking
        pdu_id: u32,
        /// NAS PDU
        pdu: OctetString,
        /// The access category of the access attempt this message makes, when
        /// it is an initial NAS message from 5GMM-IDLE or 5GMM-CONNECTED mode
        /// with RRC inactive indication (TS 24.501 §4.5.4, nextgsim#743);
        /// `None` on a NAS signalling connection that is up.
        access_category: Option<AccessCategory>,
        /// The NSSAI for the RRCSetupComplete when the message opens a connection
        /// (TS 24.501 §4.6.2.3, #1103). Empty for none.
        nssai: Vec<SNssai>,
    },
    /// RRC notify (from NAS)
    RrcNotify,
    /// Resume the suspended RRC connection (from NAS, TS 24.501 §5.3.1.4 b),
    /// nextgsim #726): uplink user data is held for a PDU session whose user
    /// plane is suspended. RRC in RRC_INACTIVE resumes with cause mo-data and no
    /// NAS message (TS 38.331 §5.3.13.2); RRC already back in RRC_IDLE tells
    /// the NAS the connection is gone (`NasMessage::RrcConnectionRelease`).
    ResumeRrcConnection,
    /// KgNB handed down from the NAS plane once NAS security is active
    /// (TS 33.501 §6.9.4.1). The RRC task stores it and derives K_RRCint/
    /// K_RRCenc when the AS SecurityModeCommand arrives (Wave-6 I5).
    AsSecurityKey {
        /// 256-bit KgNB derived from KAMF and the uplink NAS COUNT.
        kgnb: [u8; 32],
        /// K_AMF the KgNB came from (#325): the UE's NH chain is derived from it
        /// (TS 33.501 §6.9.2.1.1, Annex A.10), for the vertical `KgNB*` of a
        /// handover or re-establishment that signals a new NCC.
        kamf: Option<[u8; 32]>,
        /// The KgNB from this K_AMF and the uplink NAS COUNT of the latest SECURITY
        /// MODE COMPLETE, for a handover with keySetChangeIndicator true (TS 33.501
        /// §6.9.4.4, #941). Differs from `kgnb` when another NAS message opened the
        /// connection.
        security_mode_kgnb: Option<[u8; 32]>,
        /// Whether the AS may use NIA0 (TS 33.501 §6.7.3.6, #1080), see
        /// `MmOrchestrator::allows_nia0_for_as`.
        nia0_allowed: bool,
    },
    /// The answer to `NasMessage::HandoverContainer` (from NAS, #1041).
    HandoverContainerChecked {
        /// The number of the command
        attempt: u32,
        /// The keys for the target, `None` for a container that is invalid.
        keys: Option<crate::nas::mm::HandoverKeys>,
    },
    /// The paging identity the AS shall match PCCH `PagingRecord`s against
    /// (from NAS).
    ///
    /// The 5G-S-TMSI is derived by the NAS layer from the assigned 5G-GUTI
    /// (TS 24.501 §9.11.3.4) and handed down because only the NAS plane knows
    /// it. `None` deletes it — after deregistration or a GUTI deletion the UE
    /// has no paging identity and must not respond to any paging record.
    PagingIdentity {
        /// 48-bit 5G-S-TMSI in TS 23.003 §2.10.1 order, or `None` to clear
        s_tmsi: Option<[u8; FIVE_G_S_TMSI_LEN]>,
    },
    /// When the UE listens for a page in RRC_IDLE (from NAS)
    PagingMonitoring {
        /// Holds until the next one
        monitoring: PagingMonitoring,
    },
    /// The identity for the routing of the next initial NAS message to the right AMF
    /// (from NAS, TS 24.501 §5.3.1.1); `None` when the UE has none to give.
    RegisteredIdentity {
        /// The identity that RRC sends in a new connection establishment
        identity: Option<RegisteredIdentity>,
    },
    /// The access identities that apply to the access attempts from now on (from
    /// NAS, TS 24.501 §4.5.2), for the access barring check (TS 38.331 §5.3.14.5)
    AccessIdentities {
        /// Empty for access identity 0
        identities: AccessIdentities,
    },
    /// Downlink RRC delivery (from RLS)
    DownlinkRrcDelivery {
        /// Cell ID
        cell_id: i32,
        /// RRC channel
        channel: RrcChannel,
        /// RRC PDU
        pdu: OctetString,
    },
    /// Signal changed (from RLS)
    SignalChanged {
        /// Cell ID
        cell_id: i32,
        /// Signal strength in dBm
        dbm: i32,
    },
    /// Radio link failure (from RLS)
    RadioLinkFailure {
        /// Failure cause
        cause: RlfCause,
    },
    /// Trigger cycle (internal)
    TriggerCycle,
    // `NtnTimingAdvanceReceived` was REMOVED by issue #56.
    //
    // It carried `{ common_ta_us, k_offset, autonomous_ta, max_doppler_hz }` to the
    // UE's RRC task, which stored them in `self.ntn_timing` and read them back
    // nowhere. Two things were wrong. The state was never read, so no timing advance
    // or Doppler pre-compensation was ever applied; and the message had **no sender
    // anywhere in the tree**, so even the write site was unreachable -- the
    // parameters never arrived in the first place.
    //
    // It is not replaced by a wider sim-internal message. What a UE needs includes
    // the satellite EPHEMERIS (TS 38.300 §16.14.2.2), and SIB19 is the IE §16.4
    // designates to carry it. The UE now decodes SIB19 off BCCH -- and `ntn-Config`
    // out of an RRCReconfiguration's `dedicatedSystemInformationDelivery` in
    // connected mode -- derives its pre-compensation, and pushes the APPLIED values
    // to the RLS task as `RlsMessage::ApplyNtnPrecompensation`.

    // ========================================================================
    // 6G Message Routing (Rel-20 extensions)
    // ========================================================================
    /// AI/ML inference request (route to SHE Client)
    #[cfg(feature = "nextgsim-she")]
    SixgInferenceRequest {
        /// Model identifier
        model_id: String,
        /// Input data
        input_data: Vec<f32>,
    },
    /// ISAC sensing measurement (route to ISAC Sensor)
    #[cfg(feature = "nextgsim-isac")]
    SixgSensingMeasurement {
        /// Measurement type
        measurement_type: String,
        /// Measurement data
        measurements: Vec<f32>,
    },
    /// Semantic communication data (route to Semantic Codec)
    #[cfg(feature = "nextgsim-semantic")]
    SixgSemanticData {
        /// Content type identifier
        content_type: String,
        /// Encoded data
        data: Vec<u8>,
    },
    /// This UE's sidelink interest changed, so the RRC layer must request resources
    /// from the network (TS 38.331 §5.8.3.2; issue #141).
    ///
    /// Sent by the **sidelink task**, which is the only place that knows what PC5 is
    /// doing: which peers it holds unicast links to and which it is about to open one
    /// with. That is what makes the RRC request reachable in production rather than
    /// test-only — the defect issue #141 names is handlers with no sender, and this is
    /// the sender.
    ///
    /// §5.8.3.2 triggers on a *change* of interest, so the sidelink task sends this when
    /// its destination set changes rather than periodically; the RRC task additionally
    /// suppresses an unchanged request.
    #[cfg(feature = "sidelink")]
    SidelinkInterestChanged {
        /// The carrier indices this UE wants to receive sidelink on, each `1..=8`.
        rx_interested_freqs: Vec<u8>,
        /// The peer Layer-2 IDs this UE wants transmission resources for, and whether
        /// each is for a unicast link.
        ///
        /// Carried as `(l2_id, is_unicast)` rather than as the RRC crate's own
        /// `SlTxResourceRequest` so that `nextgsim-ue::tasks` — which every task
        /// imports — does not gain a dependency on an RRC procedure type merely to
        /// name a message.
        tx_destinations: Vec<(u32, bool)>,
        /// Whether this UE is declaring itself an L2 UE-to-Network **relay** UE, a
        /// **remote** UE, or neither (issue #190).
        ///
        /// `None` is a plain PC5 UE, which is every UE issue #141 produced. `Some` becomes
        /// `ue-Type-r17` in the request and is what asks the gNB for relay resources —
        /// so this field is the wire-level trigger for the whole relay configuration.
        ///
        /// A `bool` pair would have been enough for two roles, but the two are mutually
        /// exclusive and a pair can express "both", which is not a state a UE can be in.
        relay_role: Option<SidelinkRelayRole>,
    },
    /// A remote UE's SRAP PDU, to leave on this **relay** UE's own Uu connection
    /// (TS 38.300 §16.12.2.1, TS 38.351; issue #190).
    ///
    /// **Sent by the sidelink task**, having adapted a remote UE's payload through SRAP.
    /// This is the hop that makes UE-to-Network relaying different from UE-to-UE relaying:
    /// the traffic leaves the relay's Uu leg, which is RRC's channel, rather than going back
    /// out over PC5.
    ///
    /// The PDU is opaque here — header included, already built by the SRAP entity — because
    /// the relay does not inspect a remote UE's end-to-end PDCP PDU: PDCP is terminated at
    /// the remote UE and the gNB, not at the relay (§16.12.2.1).
    #[cfg(feature = "sidelink")]
    RelayedUplink {
        /// Which remote UE the traffic came from, by PC5 Layer-2 ID, for the relay's logs.
        ///
        /// The value the *gNB* correlates on is the local Remote UE ID inside `pdu`'s SRAP
        /// header; this is the relay-side identity, and the two are deliberately separate
        /// spaces (§16.12.2.1).
        remote_l2_id: u32,
        /// The SRAP PDU, adaptation header first.
        pdu: Vec<u8>,
    },
}

/// The L2 UE-to-Network relay role a UE declares to the network (issue #190).
///
/// Mirrors `nextgsim_rrc::procedures::sidelink_ue_information::SlUeType` rather than using
/// it directly, for the reason `tx_destinations` is a tuple: `nextgsim-ue::tasks` is
/// imported by every task, and it should not gain a dependency on an RRC procedure type
/// merely to name a message. The RRC task converts at the boundary.
#[cfg(feature = "sidelink")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidelinkRelayRole {
    /// This UE is offering itself as an L2 UE-to-Network relay.
    Relay,
    /// This UE wants to reach the network through a relay.
    Remote,
}

/// Radio link failure cause.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RlfCause {
    /// PDU ID already exists
    PduIdExists,
    /// PDU ID buffer full
    PduIdFull,
    /// A DCCH message (#925) or an RLC SDU of an AM DRB (#921) was repeated the
    /// maximum number of times without an acknowledgement (TS 38.331 §5.3.10.3).
    MaxRetransmissions,
    /// Signal lost to connected cell
    SignalLostToConnectedCell,
    /// The measured downlink quality of the serving cell stayed below Qout for T310
    /// (TS 38.331 §5.3.10.3).
    ///
    /// Distinct from [`RlfCause::SignalLostToConnectedCell`], which the RLS task raises when
    /// the *transport* stops answering — i.e. the peer went away. This one is the radio
    /// link degrading while the peer is still there, which is what N310/N311 filtering and
    /// T310 exist for and what a real UE reaches RLF through. Reusing
    /// `SignalLostToConnectedCell` would have made the log claim the transport failed
    /// (issue #168).
    RadioLinkQualityLost,
}

// ============================================================================
// RLS Task Messages
// ============================================================================

/// Messages for the RLS task.
///
/// Based on `NmUeRrcToRls`, `NmUeNasToRls`, `NmUeRlsToRls` from `src/ue/nts.hpp`.
#[derive(Debug)]
pub enum RlsMessage {
    /// Assign current cell (from RRC). Clears any C-RNTI set for the previous
    /// cell (see [`Self::SetCRnti`]).
    AssignCurrentCell {
        /// Cell ID
        cell_id: i32,
    },
    /// The C-RNTI a handover's reconfigurationWithSync assigned in the serving
    /// cell (`newUE-Identity`, from RRC; #355 review). RLS stamps it on every
    /// uplink RRC PDU to the cell, as the C-RNTI MAC CE identifies the UE to a
    /// handover target (TS 38.321 §6.1.3.2). Send it after `AssignCurrentCell`.
    SetCRnti {
        /// The C-RNTI.
        c_rnti: u16,
    },
    /// Install (or remove) user-plane security on one DRB, from RRC
    /// (issue #32, TS 33.501 §6.6.1).
    ///
    /// The keys are derived in the RRC task from `KgNB`, and the PDCP entities live
    /// in the RLS task where the data path is; this message is the seam. `security:
    /// None` removes protection, so a released and re-established session cannot
    /// inherit keys from the previous one.
    #[cfg(feature = "up-security")]
    InstallDrbSecurity {
        /// PDU session ID.
        ///
        /// Carried alongside `drb_id` and not merged with it since issue #44: the RLS
        /// task records which session a bearer belongs to so a received SDU can be
        /// handed to NAS under the right PSI, and the keys normally arrive before any
        /// traffic does — so this is the message that has to teach it.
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
    },
    /// Install the QoS-flow-to-DRB mapping the network signalled for ONE DRB, from
    /// RRC (issue #44, TS 37.324 §5.1).
    ///
    /// The UE is **told** the mapping rather than recomputing it: the gNB derived it
    /// from the 5QIs the core admitted and stated it in each DRB's
    /// `mappedQoS-FlowsToAdd`, and the RRC task reads it back out of the
    /// `RRCReconfiguration`. That is what lets the network's policy change without a
    /// matching change here — a UE that recomputed `nextgsim_gtp::qfi_drb`'s policy
    /// locally would be a second copy of it, and the two would drift.
    ///
    /// # Why one message per DRB and not one carrying the whole session
    ///
    /// Because `DRB-ToAddModList` is add/**modify** semantics (TS 38.331 §5.3.5.6.5):
    /// a later `RRCReconfiguration` may add a session's second DRB without restating
    /// the first. A message carrying "the session's whole DRB set" would therefore
    /// arrive holding only the DRB that changed, and a receiver that replaced its
    /// state with it would erase the mapping an earlier reconfiguration installed —
    /// silently moving those QFIs back to the default DRB. Per-DRB messages
    /// accumulate, which is what the signalling actually means.
    #[cfg(feature = "sdap-dataplane")]
    InstallSdapMapping {
        /// The PDU session this DRB belongs to, from the DRB's own `SDAP-Config`.
        ///
        /// The RLS task needs it to hand a received SDU to NAS, which is per session:
        /// `NasMessage::UplinkDataDelivery` is keyed by PSI, and the radio bearer is
        /// not.
        psi: i32,
        /// `drb-Identity`, which keys the RLC and PDCP entities and goes on the wire.
        drb_id: i32,
        /// Every QFI mapped to this DRB (`mappedQoS-FlowsToAdd`), ascending.
        ///
        /// Empty when the network mapped no flow to the bearer, which is a DRB that
        /// only unmapped flows reach — and only if it is also the default DRB.
        qfis: Vec<u8>,
        /// `defaultDRB`: the bearer an unmapped QoS flow falls to (§5.3.1).
        ///
        /// The UE's uplink uses this DRB, because it has no per-packet classifier to
        /// choose another with. See `RlsTask::handle_data_pdu_delivery`.
        default_drb: bool,
        /// The QFIs whose mapping to this DRB is released
        /// (`mappedQoS-FlowsToRelease`, TS 37.324 §5.3.1, #704). A QFI listed in
        /// neither list keeps the mapping it had.
        released_qfis: Vec<u8>,
    },
    /// Forget the stored QoS flow to DRB mapping rules of DRBs that are
    /// released (TS 38.331 §5.3.5.6.4, which indicates the release to SDAP,
    /// TS 37.324 §5.3.3), from RRC (#704): `Some` names the DRBs, `None` is
    /// every DRB, for a full configuration (§5.3.5.11 releases every SDAP
    /// entity).
    #[cfg(feature = "sdap-dataplane")]
    ReleaseSdapRules {
        /// The DRBs released, or `None` for all of them.
        drb_ids: Option<Vec<i32>>,
    },
    /// Install the NTN uplink pre-compensation the UE derived from SIB19, from RRC
    /// (TS 38.300 §16.14.2.2, issue #56).
    ///
    /// The RRC task decodes SIB19 and computes the timing advance and Doppler shift;
    /// the *transmitter* lives in the RLS task. This message is the seam, and it is
    /// the seam the old design lacked: the parameters used to stop at the RRC task's
    /// `ntn_timing` field, which no uplink path ever consulted.
    ///
    /// # Why the APPLIED values and not the configuration
    ///
    /// Sending `ntn-Config` and letting the RLS task derive its own TA would put the
    /// same computation in two places — and the recorded failure mode in this tree is
    /// exactly that: two copies of a derivation that drift. The RRC task owns the
    /// derivation because it owns the SIB19 decode and the UE's GNSS position; the
    /// RLS task applies what it is given.
    ApplyNtnPrecompensation {
        /// `T_TA` in microseconds: how much earlier every uplink transmission leaves.
        ///
        /// Always non-zero in practice — it contains at minimum the service-link RTT,
        /// and a satellite is never at zero range — which is what makes it assertable
        /// end to end.
        ta_us: f64,
        /// The uplink Doppler pre-compensation in Hz, applied to the transmitter so
        /// the signal arrives at the satellite on the nominal frequency.
        doppler_hz: f64,
        /// `cellSpecificKoffset` in slots (TS 38.300 §16.14.2.1), the scheduling
        /// offset that accompanies the timing advance.
        k_offset: u16,
    },
    /// The serving cell is not on a satellite, or its SIB19 is too old: apply no NTN
    /// uplink pre-compensation (#1066).
    ClearNtnPrecompensation,
    /// RRC PDU delivery (from RRC)
    RrcPduDelivery {
        /// RRC channel
        channel: RrcChannel,
        /// PDU ID for acknowledgment tracking
        pdu_id: u32,
        /// RRC PDU
        pdu: OctetString,
    },
    /// Reset STI (from RRC)
    ResetSti,
    /// Configure one DRB's L2 entities from what the network sent for it (from
    /// RRC, #681): its `pdcp-Config` (TS 38.331 §5.3.5.6.5), and the
    /// `rlc-Config` and `mac-LogicalChannelConfig` of the `RLC-BearerConfig`
    /// serving it (§5.3.5.5.4). Sent before the DRB's keys, so the entity the
    /// keys create is already the configured one.
    ///
    /// `None` is a field the message did not carry, which leaves that part of
    /// the DRB's configuration as it was.
    ConfigureDrbL2 {
        /// `drb-Identity`, which keys the entities.
        drb_id: i32,
        /// The DRB part of the received `pdcp-Config`.
        pdcp: Option<nextgsim_rrc::procedures::ReceivedPdcpConfig>,
        /// The received `rlc-Config`.
        rlc: Option<nextgsim_rrc::procedures::ReceivedRlcConfig>,
        /// The uplink part of the received `mac-LogicalChannelConfig`.
        logical_channel: Option<nextgsim_rrc::procedures::ReceivedLogicalChannelConfig>,
    },
    /// Release every DRB's L2 entities (from RRC, #315): the RRC connection was
    /// released or lost, or a new one is being set up, and neither leaves a DRB
    /// behind (TS 38.331 §5.3.11, §5.3.3.4). The next DRB starts at COUNT 0.
    ReleaseDrbs,
    /// Release some DRBs and set up others (from RRC, #988). A DRB that is set up starts
    /// with new entities at COUNT 0 (TS 38.331 §5.3.5.6.5, TS 38.323 §5.1.1). Comes
    /// before the configuration, the keys and the QoS flows of the DRBs.
    ChangeDrbs(crate::rrc::drb_sessions::DrbChanges),
    /// Hold the user data of all DRBs, in both directions (from RRC, #988): the keys or
    /// the entities of DRBs change, and a packet handled halfway would leave without
    /// protection, or with a COUNT that the new key uses again. Until
    /// [`RlsMessage::ResumeDrbs`] or [`RlsMessage::ReleaseDrbs`].
    HoldDrbs,
    /// The change is complete, or it failed and the DRBs are as before: send and receive
    /// what was held (from RRC, #988).
    ResumeDrbs,
    /// Re-establish every DRB's PDCP and RLC entity (from RRC, #315): a
    /// reconfiguration with sync (handover) moved the UE to a target whose
    /// entities start fresh (TS 38.323 §5.1.2, TS 38.322 §5.1.2).
    ReestablishDrbs,
    /// Asks for the COUNTs of the DRBs (from RRC, #938): the gNB sent a CounterCheck.
    /// Answered with [`RrcMessage::DrbCounts`].
    ReadDrbCounts {
        /// The CounterCheck
        check: nextgsim_rrc::procedures::counter_check::CounterCheckData,
        /// The DRBs established when it came
        established: Vec<u8>,
    },
    /// The QoS rules that give each uplink packet of a PDU session its QoS flow (from
    /// NAS, TS 24.501 §6.2.5.1.3); `None` when the session is gone.
    SetUplinkQos {
        /// PDU session ID
        psi: i32,
        /// The session's rules
        classifier: Option<crate::rls::uplink_qos::UplinkClassifier>,
    },
    /// Data PDU delivery (from NAS)
    DataPduDelivery {
        /// PDU session ID
        psi: i32,
        /// User data PDU
        pdu: OctetString,
    },
    /// Received RLS message from network (internal)
    ReceiveRlsMessage {
        /// Cell ID
        cell_id: i32,
        /// Raw RLS message data
        data: OctetString,
    },
    /// Signal changed (internal)
    SignalChanged {
        /// Cell ID
        cell_id: i32,
        /// Signal strength in dBm
        dbm: i32,
    },
    /// Uplink data (internal)
    UplinkData {
        /// PDU session ID
        psi: i32,
        /// User data
        data: OctetString,
    },
    /// Uplink RRC (internal)
    UplinkRrc {
        /// Cell ID
        cell_id: i32,
        /// RRC channel
        channel: RrcChannel,
        /// PDU ID
        pdu_id: u32,
        /// RRC PDU
        data: OctetString,
    },
    /// Downlink data (internal)
    DownlinkData {
        /// PDU session ID
        psi: i32,
        /// User data
        data: OctetString,
    },
    /// Downlink RRC (internal)
    DownlinkRrc {
        /// Cell ID
        cell_id: i32,
        /// RRC channel
        channel: RrcChannel,
        /// RRC PDU
        data: OctetString,
    },
    /// Radio link failure (internal)
    RadioLinkFailure {
        /// Failure cause
        cause: RlfCause,
    },
    /// Transmission failure (internal)
    TransmissionFailure {
        /// List of failed PDU IDs
        pdu_list: Vec<u32>,
    },
}

// ============================================================================
// 6G AI-native Network Function Messages (UE-side)
// ============================================================================

/// Messages for the SHE Client task.
///
/// Handles edge inference requests and workload offloading from the UE.
#[cfg(feature = "nextgsim-she")]
#[derive(Debug)]
pub enum SheClientMessage {
    /// Request inference at the edge
    InferenceRequest {
        /// Model identifier
        model_id: String,
        /// Input tensor data (flattened)
        input: Vec<f32>,
        /// Input shape
        input_shape: Vec<usize>,
        /// Deadline in milliseconds (0 = no deadline)
        deadline_ms: u32,
        /// Response channel
        response_tx: Option<tokio::sync::oneshot::Sender<SheClientResponse>>,
    },
    /// Cancel pending inference request
    CancelInference {
        /// Request ID to cancel
        request_id: u64,
    },
    /// Update available edge nodes
    EdgeNodeUpdate {
        /// List of available edge node addresses
        nodes: Vec<std::net::SocketAddr>,
    },
    /// Offload computation to edge
    OffloadComputation {
        /// Computation type identifier
        computation_type: String,
        /// Input data
        data: Vec<u8>,
        /// Response channel
        response_tx: Option<tokio::sync::oneshot::Sender<SheClientResponse>>,
    },
}

/// Response from SHE Client operations.
#[cfg(feature = "nextgsim-she")]
#[derive(Debug)]
pub enum SheClientResponse {
    /// Inference completed successfully
    InferenceResult {
        /// Request ID
        request_id: u64,
        /// Output tensor data
        output: Vec<f32>,
        /// Output shape
        output_shape: Vec<usize>,
        /// Inference latency in milliseconds
        latency_ms: u32,
    },
    /// Computation offload result
    ComputationResult {
        /// Result data
        result: Vec<u8>,
        /// Latency in milliseconds
        latency_ms: u32,
    },
    /// Request failed
    Error {
        /// Error message
        message: String,
    },
}

/// Messages for the NWDAF Reporter task.
///
/// Reports UE measurements to NWDAF and receives analytics/predictions.
#[cfg(feature = "nextgsim-nwdaf")]
#[derive(Debug)]
pub enum NwdafReporterMessage {
    /// Report radio measurement to NWDAF
    ReportMeasurement {
        /// Serving cell RSRP (dBm)
        rsrp: f32,
        /// Serving cell RSRQ (dB), or `None` when unmeasured. Optional for the
        /// reason the gNB's NWDAF measurement is (#453): TS 38.215 §5.1.3 defines
        /// RSRQ as N×RSRP/RSSI, and the RLS channel model has no RSSI.
        rsrq: Option<f32>,
        /// Serving cell SINR (dB)
        sinr: Option<f32>,
        /// UE position (x, y, z) if available
        position: Option<(f32, f32, f32)>,
        /// UE velocity (vx, vy, vz) if available
        velocity: Option<(f32, f32, f32)>,
        /// Timestamp in milliseconds
        timestamp_ms: u64,
    },
    /// Report neighbor cell measurements
    ReportNeighborMeasurements {
        /// List of neighbor measurements
        neighbors: Vec<NeighborMeasurementReport>,
    },
    /// Request trajectory prediction
    RequestTrajectoryPrediction {
        /// Prediction horizon in milliseconds
        horizon_ms: u32,
        /// Response channel
        response_tx: Option<tokio::sync::oneshot::Sender<NwdafReporterResponse>>,
    },
    /// Receive handover recommendation from NWDAF
    HandoverRecommendation {
        /// Recommended target cell ID
        target_cell_id: i32,
        /// Confidence score (0.0 to 1.0)
        confidence: f32,
        /// Reason for recommendation
        reason: String,
    },
    /// Update reporting configuration
    UpdateReportingConfig {
        /// Reporting interval in milliseconds
        interval_ms: u32,
        /// Enable position reporting
        report_position: bool,
        /// Enable velocity reporting
        report_velocity: bool,
    },
}

/// Neighbor cell measurement report.
#[cfg(feature = "nextgsim-nwdaf")]
#[derive(Debug, Clone)]
pub struct NeighborMeasurementReport {
    /// Cell ID
    pub cell_id: i32,
    /// RSRP (dBm)
    pub rsrp: f32,
    /// RSRQ (dB)
    pub rsrq: f32,
}

/// Response from NWDAF Reporter operations.
#[cfg(feature = "nextgsim-nwdaf")]
#[derive(Debug)]
pub enum NwdafReporterResponse {
    /// Trajectory prediction result
    TrajectoryPrediction {
        /// Predicted waypoints (position, `timestamp_ms`)
        waypoints: Vec<((f32, f32, f32), u64)>,
        /// Confidence scores for each waypoint
        confidence: Vec<f32>,
    },
    /// Analytics update
    AnalyticsUpdate {
        /// Analytics type
        analytics_type: String,
        /// Analytics data (JSON-encoded)
        data: String,
    },
    /// Error response
    Error {
        /// Error message
        message: String,
    },
}

/// Messages for the ISAC Sensor task.
///
/// Collects sensing data for Integrated Sensing and Communication.
#[cfg(feature = "nextgsim-isac")]
#[derive(Debug)]
pub enum IsacSensorMessage {
    /// Start sensing with given configuration
    StartSensing {
        /// Sensing configuration
        config: IsacSensingConfig,
    },
    /// Stop sensing
    StopSensing,
    /// Report sensing measurement
    SensingMeasurement {
        /// Measurement type
        measurement_type: IsacMeasurementType,
        /// Raw measurement data
        data: Vec<f32>,
        /// Timestamp in milliseconds
        timestamp_ms: u64,
    },
    /// Request fused position estimate
    RequestFusedPosition {
        /// Response channel
        response_tx: Option<tokio::sync::oneshot::Sender<IsacSensorResponse>>,
    },
    /// Receive positioning update from network
    PositioningUpdate {
        /// Estimated position (x, y, z)
        position: (f32, f32, f32),
        /// Position uncertainty (meters)
        uncertainty: f32,
        /// Timestamp in milliseconds
        timestamp_ms: u64,
    },
}

/// ISAC sensing configuration.
#[cfg(feature = "nextgsim-isac")]
#[derive(Debug, Clone)]
pub struct IsacSensingConfig {
    /// Sensing mode
    pub mode: IsacSensingMode,
    /// Measurement interval in milliseconds
    pub interval_ms: u32,
    /// Enable `ToA` (Time of Arrival) measurements
    pub enable_toa: bool,
    /// Enable `AoA` (Angle of Arrival) measurements
    pub enable_aoa: bool,
    /// Enable Doppler measurements
    pub enable_doppler: bool,
}

/// ISAC sensing mode.
#[cfg(feature = "nextgsim-isac")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IsacSensingMode {
    /// Passive sensing (listen only)
    Passive,
    /// Active sensing (transmit and receive)
    Active,
    /// Cooperative sensing with network
    Cooperative,
}

/// ISAC measurement type.
#[cfg(feature = "nextgsim-isac")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IsacMeasurementType {
    /// Time of Arrival
    ToA,
    /// Angle of Arrival
    AoA,
    /// Doppler shift
    Doppler,
    /// Channel State Information
    Csi,
    /// Combined multi-path measurement
    MultiPath,
}

/// Response from ISAC Sensor operations.
#[cfg(feature = "nextgsim-isac")]
#[derive(Debug)]
pub enum IsacSensorResponse {
    /// Fused position estimate
    FusedPosition {
        /// Position (x, y, z)
        position: (f32, f32, f32),
        /// Velocity (vx, vy, vz)
        velocity: (f32, f32, f32),
        /// Position uncertainty (meters)
        position_uncertainty: f32,
        /// Velocity uncertainty (m/s)
        velocity_uncertainty: f32,
        /// Confidence score (0.0 to 1.0)
        confidence: f32,
    },
    /// Error response
    Error {
        /// Error message
        message: String,
    },
}

/// Messages for the FL Participant task.
///
/// Handles local model training and updates for Federated Learning.
#[cfg(feature = "nextgsim-fl")]
#[derive(Debug)]
pub enum FlParticipantMessage {
    /// Receive global model from aggregator
    ReceiveGlobalModel {
        /// Round number
        round: u32,
        /// Model weights (serialized)
        weights: Vec<u8>,
        /// Model version
        version: String,
    },
    /// Start local training
    StartTraining {
        /// Training configuration
        config: FlTrainingConfig,
    },
    /// Add training sample
    AddTrainingSample {
        /// Feature vector
        features: Vec<f32>,
        /// Label
        label: Vec<f32>,
    },
    /// Submit local update to aggregator
    SubmitUpdate {
        /// Response channel for acknowledgment
        response_tx: Option<tokio::sync::oneshot::Sender<FlParticipantResponse>>,
    },
    /// Abort current training round
    AbortTraining {
        /// Reason for abort
        reason: String,
    },
    /// Get current training status
    GetStatus {
        /// Response channel
        response_tx: Option<tokio::sync::oneshot::Sender<FlParticipantResponse>>,
    },
}

/// FL training configuration for local participant.
#[cfg(feature = "nextgsim-fl")]
#[derive(Debug, Clone)]
pub struct FlTrainingConfig {
    /// Number of local epochs
    pub local_epochs: u32,
    /// Batch size
    pub batch_size: u32,
    /// Learning rate
    pub learning_rate: f32,
    /// Enable differential privacy
    pub enable_dp: bool,
    /// Noise multiplier for DP
    pub noise_multiplier: f32,
    /// Gradient clipping threshold
    pub max_grad_norm: f32,
}

#[cfg(feature = "nextgsim-fl")]
impl Default for FlTrainingConfig {
    fn default() -> Self {
        Self {
            local_epochs: 1,
            batch_size: 32,
            learning_rate: 0.01,
            enable_dp: false,
            noise_multiplier: 1.0,
            max_grad_norm: 1.0,
        }
    }
}

/// Response from FL Participant operations.
#[cfg(feature = "nextgsim-fl")]
#[derive(Debug)]
pub enum FlParticipantResponse {
    /// Training completed, update ready
    UpdateReady {
        /// Round number
        round: u32,
        /// Model update weights (serialized)
        weights: Vec<u8>,
        /// Number of samples used
        num_samples: u32,
        /// Local loss after training
        loss: f32,
    },
    /// Current training status
    Status {
        /// Current round
        round: u32,
        /// Current epoch within round
        epoch: u32,
        /// Number of samples processed
        samples_processed: u32,
        /// Current loss
        loss: f32,
        /// Is training active
        is_training: bool,
    },
    /// Update submission acknowledged
    Acknowledged {
        /// Round number
        round: u32,
    },
    /// Error response
    Error {
        /// Error message
        message: String,
    },
}

/// Messages for the Semantic Codec task.
///
/// Handles semantic encoding/decoding for task-oriented communication.
#[cfg(feature = "nextgsim-semantic")]
#[derive(Debug)]
pub enum SemanticCodecMessage {
    /// Encode data for transmission
    Encode {
        /// Task type for encoding
        task_type: SemanticTaskType,
        /// Raw input data
        data: Vec<f32>,
        /// Data dimensions
        dimensions: Vec<usize>,
        /// Channel quality information
        channel_quality: Option<ChannelQualityInfo>,
        /// Response channel
        response_tx: Option<tokio::sync::oneshot::Sender<SemanticCodecResponse>>,
    },
    /// Decode received features
    Decode {
        /// Task type for decoding
        task_type: SemanticTaskType,
        /// Received semantic features
        features: Vec<f32>,
        /// Feature importance weights
        importance: Vec<f32>,
        /// Original dimensions
        original_dims: Vec<usize>,
        /// Response channel
        response_tx: Option<tokio::sync::oneshot::Sender<SemanticCodecResponse>>,
    },
    /// Update encoder model
    UpdateEncoder {
        /// Model path or identifier
        model_id: String,
    },
    /// Update decoder model
    UpdateDecoder {
        /// Model path or identifier
        model_id: String,
    },
    /// The network changed a PDU session's Session-AMBR (#454's upward
    /// `SessionParametersChanged`, forwarded by the App task). Demo D444A
    /// (#477) re-plans its UL feature stream from it; nothing else reads it.
    SessionAmbrChanged {
        /// PDU session ID
        psi: u8,
        /// The Session-AMBR now in force (TS 24.501 §9.11.4.14)
        session_ambr: nextgsim_nas::messages::sm::IeSessionAmbr,
    },
    /// Set adaptive compression parameters
    SetAdaptiveCompression {
        /// Enable adaptive compression
        enabled: bool,
        /// Minimum quality threshold (0.0 to 1.0)
        min_quality: f32,
        /// Target compression ratio
        target_compression: f32,
    },
}

/// Semantic task type for encoding/decoding.
#[cfg(feature = "nextgsim-semantic")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SemanticTaskType {
    /// Image classification
    ImageClassification,
    /// Object detection
    ObjectDetection,
    /// Speech recognition
    SpeechRecognition,
    /// Sensor data fusion
    SensorFusion,
    /// Video analytics
    VideoAnalytics,
    /// Text understanding
    TextUnderstanding,
    /// Custom task with ID
    Custom(u32),
}

/// Channel quality information for adaptive encoding.
#[cfg(feature = "nextgsim-semantic")]
#[derive(Debug, Clone)]
pub struct ChannelQualityInfo {
    /// Signal-to-noise ratio (dB)
    pub snr_db: f32,
    /// Available bandwidth (kHz)
    pub bandwidth_khz: f32,
    /// Packet error rate
    pub per: f32,
}

/// Response from Semantic Codec operations.
#[cfg(feature = "nextgsim-semantic")]
#[derive(Debug)]
pub enum SemanticCodecResponse {
    /// Encoding completed
    Encoded {
        /// Semantic features
        features: Vec<f32>,
        /// Importance weights
        importance: Vec<f32>,
        /// Compression ratio achieved
        compression_ratio: f32,
    },
    /// Decoding completed
    Decoded {
        /// Reconstructed data
        data: Vec<f32>,
        /// Reconstruction quality score (0.0 to 1.0)
        quality: f32,
    },
    /// Task-specific output (for classification, detection, etc.)
    TaskOutput {
        /// Task result (interpretation depends on task type)
        result: Vec<f32>,
        /// Confidence score
        confidence: f32,
    },
    /// Error response
    Error {
        /// Error message
        message: String,
    },
}

// ============================================================================
// Rel-18 Ranging Messages (TS 23.586)
// ============================================================================

/// Messages for the Ranging task.
///
/// Handles UE-to-UE ranging via RTT and carrier phase positioning.
#[derive(Debug)]
pub enum RangingMessage {
    /// Start ranging session with a peer UE
    StartRanging {
        /// Peer UE identifier
        peer_ue_id: u64,
        /// Ranging method
        method: String,
    },
    /// Stop ranging session
    StopRanging {
        /// Peer UE identifier
        peer_ue_id: u64,
    },
    /// RTT measurement result
    RttMeasurement {
        /// Peer UE identifier
        peer_ue_id: u64,
        /// Round-trip time in nanoseconds
        rtt_ns: u64,
        /// Timestamp in milliseconds
        timestamp_ms: u64,
    },
    /// Carrier phase measurement for high-precision ranging
    CarrierPhaseMeasurement {
        /// Peer UE identifier
        peer_ue_id: u64,
        /// Frequency in MHz
        frequency_mhz: f64,
        /// Measured phase in radians
        phase_rad: f64,
        /// Phase quality indicator (0.0 - 1.0)
        quality: f64,
    },
    /// Report ranging results to LMF
    ReportToLmf {
        /// Response channel for ranging results
        response_tx: Option<tokio::sync::oneshot::Sender<Vec<crate::ranging::task::RangingResult>>>,
    },
}

// ============================================================================
// Rel-18 MINT Messages (TS 23.761)
// ============================================================================

/// Messages for the MINT (Multi-IMSI) task.
///
/// Handles multi-subscription management for dual-SIM UEs.
#[derive(Debug)]
pub enum MintMessage {
    /// Switch active subscription
    SwitchSubscription {
        /// Subscription index to activate
        index: u8,
    },
    /// Registration status update for a subscription
    RegistrationUpdate {
        /// Subscription index
        subscription_index: u8,
        /// Whether registered
        registered: bool,
        /// Serving PLMN (MCC, MNC)
        serving_plmn: Option<(u16, u16)>,
        /// Assigned GUTI
        guti: Option<String>,
    },
    /// Select subscription for outgoing session
    SelectForSession {
        /// DNN for the session
        dnn: String,
        /// Response: (subscription_index, supi)
        response_tx: Option<tokio::sync::oneshot::Sender<(u8, String)>>,
    },
    /// PDU session update on a subscription
    SessionUpdate {
        /// Subscription index
        subscription_index: u8,
        /// PDU session ID
        psi: u8,
        /// Whether session is active
        active: bool,
    },
    /// Get status of all subscriptions
    GetStatus {
        /// Response: Vec of (index, supi, registered, active_session_count)
        #[allow(clippy::type_complexity)]
        response_tx: Option<tokio::sync::oneshot::Sender<Vec<(u8, String, bool, usize)>>>,
    },
}

// ============================================================================
// Rel-18 Sidelink Messages
// ============================================================================

/// Messages for the Sidelink task.
///
/// Handles NR sidelink relay, discovery, PC5, and sidelink positioning.
///
/// Behind the off-by-default `sidelink` feature (issue #54): only
/// `StartDiscovery`/`StopDiscovery` have a sender anywhere in the tree, so every
/// other variant is an unreachable handler. Gating the enum is what makes
/// criterion 1's "the sidelink types are absent from the default build" true —
/// it lives here rather than in `sidelink/` because the actor framework owns
/// every inter-task message type.
#[cfg(feature = "sidelink")]
#[derive(Debug)]
pub enum SidelinkMessage {
    /// Start sidelink discovery
    StartDiscovery,
    /// Stop sidelink discovery
    StopDiscovery,
    /// Peer UE discovered via sidelink
    PeerDiscovered {
        /// Peer UE identifier
        peer_ue_id: u64,
        /// Signal quality in dBm
        signal_dbm: i32,
        /// Timestamp in milliseconds
        timestamp_ms: u64,
    },
    /// Establish PC5 link with peer
    EstablishPc5Link {
        /// Peer UE identifier
        peer_ue_id: u64,
    },
    /// Release PC5 link
    ReleasePc5Link {
        /// Peer UE identifier
        peer_ue_id: u64,
    },
    /// Set relay mode
    SetRelayMode {
        /// Mode: "l2", "l3", "ue-to-network", or "none"
        mode: String,
    },
    /// Relay data between UEs
    RelayData {
        /// Source UE
        source_ue_id: u64,
        /// Destination UE
        destination_ue_id: u64,
        /// Data size in bytes
        data_size: u32,
    },
    /// Sidelink positioning measurement
    PositioningMeasurement {
        /// Peer UE identifier
        peer_ue_id: u64,
        /// Measured distance in meters
        distance_m: f64,
        /// Peer position if known (x, y, z)
        peer_position: Option<(f64, f64, f64)>,
    },
    /// Request cooperative positioning estimate
    CooperativePositioning {
        /// Response: estimated position (x, y, z)
        response_tx: Option<tokio::sync::oneshot::Sender<Option<(f64, f64, f64)>>>,
    },
    /// An SL-PRS transmission occasion has come round (TS 23.586 §5.3.3,
    /// issue #136): measure every configured anchor and report the results to the
    /// ranging task.
    ///
    /// This is the stimulus the ranging pipeline had none of. Sent by the UE
    /// binary on the interval `RangingConfig::interval_ms` names, and only when
    /// ranging is enabled.
    SlPrsOccasion {
        /// Occasion timestamp in milliseconds, carried through to the
        /// measurements so a session can tell one occasion from the next.
        timestamp_ms: u64,
    },
    /// A PC5-S message arrived from a peer UE (TS 24.554, issue #141).
    ///
    /// The **receive half of every PC5 procedure**: a `Direct Communication
    /// Request`/`Accept`/`Reject`/`Release`, or a Model A announcement or Model B
    /// solicitation/response. Carried as bytes rather than as a decoded message so that
    /// the decode — and therefore every malformed-input path — happens inside the
    /// sidelink task, which is where the procedure is. A pre-decoded message would let a
    /// sender construct a value the wire could not carry.
    ///
    /// Sent by the peer UE, which is what makes this simulator's PC5 exchanges real
    /// exchanges: before issue #141 there was no PC5 receive path at all, so
    /// `EstablishPc5Link` completed by assignment rather than by answer.
    Pc5SReceived {
        /// The PC5-S PDU, message-type octet first.
        pdu: Vec<u8>,
    },
    /// Data to be relayed between two other UEs over PC5 (TS 23.304 §6.4.3.10).
    ///
    /// Distinct from `RelayData`, which carries only a size: this carries the payload, so
    /// a relay can actually forward it and a test can assert the octets arrived. Sent by
    /// the source UE.
    RelayPayload {
        /// The originating UE's Layer-2 ID.
        source_l2_id: u32,
        /// The intended final destination's Layer-2 ID.
        destination_l2_id: u32,
        /// The payload to forward.
        payload: Vec<u8>,
    },
    /// The network has configured this UE's SRAP bearer mapping for L2 UE-to-Network relay
    /// (TS 38.331 §5.3.5.17, TS 38.351; issue #190).
    ///
    /// **Sent by the RRC task**, on decoding an `sl-L2RelayUE-Config` or
    /// `sl-L2RemoteUE-Config` in an `RRCReconfiguration`. That is what makes the SRAP
    /// mapping reachable in production rather than test-only: the mapping originates at the
    /// gNB, arrives on SRB1, and this message is how it reaches the task that adapts PC5
    /// traffic with it.
    ///
    /// RRC owns the decode because SRB1 is its channel; the sidelink task owns the entity
    /// because it is what carries the traffic.
    #[cfg(feature = "sidelink")]
    SrapMappingConfigured {
        /// The remote UE this mapping is for, by PC5 Layer-2 ID.
        ///
        /// For a **relay** this is the remote UE it serves. For a **remote** UE it is its
        /// own Layer-2 ID, because the mapping describes its own traffic.
        remote_l2_id: u32,
        /// The local Remote UE ID that goes in the SRAP header
        /// (`sl-LocalIdentity-r17`, TS 38.300 §16.12.2.1).
        local_remote_ue_id: u8,
        /// Whether this UE is the relay (`true`) or the remote UE (`false`).
        ///
        /// Carried because the two roles map the same bearer onto different egress hops —
        /// the relay's is Uu towards the gNB, the remote UE's is PC5 towards the relay —
        /// and a single mapping applied to the wrong role would send traffic the wrong way.
        is_relay: bool,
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

    /// Sends a shutdown signal to the task.
    pub async fn shutdown(&self) -> Result<(), mpsc::error::SendError<TaskMessage<T>>> {
        self.tx.send(TaskMessage::Shutdown).await
    }

    /// Returns true if the task channel is closed.
    pub fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }
}

// ============================================================================
// UE Task Base
// ============================================================================

/// Base structure containing all task handles for the UE.
///
/// This structure is shared among all tasks to enable inter-task communication.
/// Each task receives a clone of this structure and can send messages to any
/// other task through the appropriate handle.
#[derive(Clone)]
pub struct UeTaskBase {
    /// UE configuration
    pub config: Arc<UeConfig>,
    /// Handle to the Application task
    pub app_tx: TaskHandle<AppMessage>,
    /// Handle to the NAS task
    pub nas_tx: TaskHandle<NasMessage>,
    /// Handle to the RRC task
    pub rrc_tx: TaskHandle<RrcMessage>,
    /// Handle to the RLS task
    pub rls_tx: TaskHandle<RlsMessage>,
    /// Where the UE is on the globe, and the timing it applies on a satellite cell
    /// (#1066)
    pub whereabouts: Whereabouts,
    /// 6G task handles (initialized via `init_6g_tasks()`)
    #[cfg(any(
        feature = "nextgsim-she",
        feature = "nextgsim-nwdaf",
        feature = "nextgsim-isac",
        feature = "nextgsim-fl",
        feature = "nextgsim-semantic",
    ))]
    pub sixg: Option<UeSixgHandles>,
    /// Rel-18 task handles (initialized via `init_rel18_tasks()`)
    pub rel18: Option<UeRel18Handles>,
}

/// 6G task handles for UE (Rel-20 extensions)
#[cfg(any(
    feature = "nextgsim-she",
    feature = "nextgsim-nwdaf",
    feature = "nextgsim-isac",
    feature = "nextgsim-fl",
    feature = "nextgsim-semantic",
))]
#[derive(Clone)]
pub struct UeSixgHandles {
    /// Handle to the SHE Client (edge inference/offloading) task
    #[cfg(feature = "nextgsim-she")]
    pub she_client_tx: TaskHandle<SheClientMessage>,
    /// Handle to the NWDAF Reporter (analytics reporting) task
    #[cfg(feature = "nextgsim-nwdaf")]
    pub nwdaf_reporter_tx: TaskHandle<NwdafReporterMessage>,
    /// Handle to the ISAC Sensor (sensing and communication) task
    #[cfg(feature = "nextgsim-isac")]
    pub isac_sensor_tx: TaskHandle<IsacSensorMessage>,
    /// Handle to the FL Participant (federated learning) task
    #[cfg(feature = "nextgsim-fl")]
    pub fl_participant_tx: TaskHandle<FlParticipantMessage>,
    /// Handle to the Semantic Codec (task-oriented communication) task
    #[cfg(feature = "nextgsim-semantic")]
    pub semantic_codec_tx: TaskHandle<SemanticCodecMessage>,
    /// Optional in-process topic bus for cross-cutting observations (issue #16).
    /// A second path, not a replacement — see the gNB's field for the reasoning.
    #[cfg(feature = "event-bus")]
    pub bus: Option<nextgsim_common::bus::EventBus>,
}

/// 6G task receivers for UE
#[cfg(any(
    feature = "nextgsim-she",
    feature = "nextgsim-nwdaf",
    feature = "nextgsim-isac",
    feature = "nextgsim-fl",
    feature = "nextgsim-semantic",
))]
pub struct UeSixgReceivers {
    #[cfg(feature = "nextgsim-she")]
    pub she_client_rx: mpsc::Receiver<TaskMessage<SheClientMessage>>,
    #[cfg(feature = "nextgsim-nwdaf")]
    pub nwdaf_reporter_rx: mpsc::Receiver<TaskMessage<NwdafReporterMessage>>,
    #[cfg(feature = "nextgsim-isac")]
    pub isac_sensor_rx: mpsc::Receiver<TaskMessage<IsacSensorMessage>>,
    #[cfg(feature = "nextgsim-fl")]
    pub fl_participant_rx: mpsc::Receiver<TaskMessage<FlParticipantMessage>>,
    #[cfg(feature = "nextgsim-semantic")]
    pub semantic_codec_rx: mpsc::Receiver<TaskMessage<SemanticCodecMessage>>,
}

/// Rel-18 5G-Advanced task handles for UE
#[derive(Clone)]
pub struct UeRel18Handles {
    /// Handle to the Ranging task (TS 23.586)
    pub ranging_tx: TaskHandle<RangingMessage>,
    /// Handle to the MINT (Multi-IMSI) task (TS 23.761)
    pub mint_tx: TaskHandle<MintMessage>,
    /// Handle to the Sidelink (NR relay, PC5, positioning) task
    #[cfg(feature = "sidelink")]
    pub sidelink_tx: TaskHandle<SidelinkMessage>,
}

/// Rel-18 task receivers for UE
pub struct UeRel18Receivers {
    pub ranging_rx: mpsc::Receiver<TaskMessage<RangingMessage>>,
    pub mint_rx: mpsc::Receiver<TaskMessage<MintMessage>>,
    #[cfg(feature = "sidelink")]
    pub sidelink_rx: mpsc::Receiver<TaskMessage<SidelinkMessage>>,
}

impl UeTaskBase {
    /// Creates a new `UeTaskBase` with the given configuration and channel capacity.
    ///
    /// Returns the task base along with receivers for each task.
    #[allow(clippy::type_complexity)]
    pub fn new(
        config: UeConfig,
        channel_capacity: usize,
    ) -> (
        Self,
        mpsc::Receiver<TaskMessage<AppMessage>>,
        mpsc::Receiver<TaskMessage<NasMessage>>,
        mpsc::Receiver<TaskMessage<RrcMessage>>,
        mpsc::Receiver<TaskMessage<RlsMessage>>,
    ) {
        let (app_tx, app_rx) = mpsc::channel(channel_capacity);
        let (nas_tx, nas_rx) = mpsc::channel(channel_capacity);
        let (rrc_tx, rrc_rx) = mpsc::channel(channel_capacity);
        let (rls_tx, rls_rx) = mpsc::channel(channel_capacity);

        let base = Self {
            whereabouts: Whereabouts::from_config(&config),
            config: Arc::new(config),
            app_tx: TaskHandle::new(app_tx),
            nas_tx: TaskHandle::new(nas_tx),
            rrc_tx: TaskHandle::new(rrc_tx),
            rls_tx: TaskHandle::new(rls_tx),
            #[cfg(any(
                feature = "nextgsim-she",
                feature = "nextgsim-nwdaf",
                feature = "nextgsim-isac",
                feature = "nextgsim-fl",
                feature = "nextgsim-semantic",
            ))]
            sixg: None,
            rel18: None,
        };

        (base, app_rx, nas_rx, rrc_rx, rls_rx)
    }

    /// Builds a `UeTaskBase` from handles the caller already owns, with no 6G
    /// task handles and the given Rel-18 handles.
    ///
    /// Code outside this crate cannot write a `UeTaskBase { .. }` literal that
    /// compiles under every feature set: the `sixg` field exists only when one of
    /// the 6G features is on, and a dependent crate cannot see this crate's
    /// features to `#[cfg]` it (#319). This constructor is the feature-independent
    /// way to wire a task base around test or harness channels.
    pub fn from_handles(
        config: Arc<UeConfig>,
        app_tx: TaskHandle<AppMessage>,
        nas_tx: TaskHandle<NasMessage>,
        rrc_tx: TaskHandle<RrcMessage>,
        rls_tx: TaskHandle<RlsMessage>,
        rel18: Option<UeRel18Handles>,
    ) -> Self {
        Self {
            whereabouts: Whereabouts::from_config(&config),
            config,
            app_tx,
            nas_tx,
            rrc_tx,
            rls_tx,
            #[cfg(any(
                feature = "nextgsim-she",
                feature = "nextgsim-nwdaf",
                feature = "nextgsim-isac",
                feature = "nextgsim-fl",
                feature = "nextgsim-semantic",
            ))]
            sixg: None,
            rel18,
        }
    }

    /// The FL participant's inbox: the hook the FL demo attaches its producer
    /// to (#459). `None` until the 6G handles are installed (see
    /// [`crate::wiring::UeWiring`]).
    #[cfg(feature = "nextgsim-fl")]
    pub fn fl_participant_tx(&self) -> Option<&TaskHandle<FlParticipantMessage>> {
        self.sixg.as_ref().map(|sixg| &sixg.fl_participant_tx)
    }

    /// Initialize 6G task handles and return their receivers.
    ///
    /// Call this after `new()` to enable 6G tasks (SHE Client, NWDAF Reporter,
    /// ISAC Sensor, FL Participant, Semantic Codec).
    /// The returned receivers should be used to spawn the 6G task loops.
    #[cfg(any(
        feature = "nextgsim-she",
        feature = "nextgsim-nwdaf",
        feature = "nextgsim-isac",
        feature = "nextgsim-fl",
        feature = "nextgsim-semantic",
    ))]
    pub fn init_6g_tasks(&mut self, channel_capacity: usize) -> UeSixgReceivers {
        #[cfg(feature = "nextgsim-she")]
        let (she_client_tx, she_client_rx) = mpsc::channel(channel_capacity);
        #[cfg(feature = "nextgsim-nwdaf")]
        let (nwdaf_reporter_tx, nwdaf_reporter_rx) = mpsc::channel(channel_capacity);
        #[cfg(feature = "nextgsim-isac")]
        let (isac_sensor_tx, isac_sensor_rx) = mpsc::channel(channel_capacity);
        #[cfg(feature = "nextgsim-fl")]
        let (fl_participant_tx, fl_participant_rx) = mpsc::channel(channel_capacity);
        #[cfg(feature = "nextgsim-semantic")]
        let (semantic_codec_tx, semantic_codec_rx) = mpsc::channel(channel_capacity);

        self.sixg = Some(UeSixgHandles {
            #[cfg(feature = "nextgsim-she")]
            she_client_tx: TaskHandle::new(she_client_tx),
            #[cfg(feature = "nextgsim-nwdaf")]
            nwdaf_reporter_tx: TaskHandle::new(nwdaf_reporter_tx),
            #[cfg(feature = "nextgsim-isac")]
            isac_sensor_tx: TaskHandle::new(isac_sensor_tx),
            #[cfg(feature = "nextgsim-fl")]
            fl_participant_tx: TaskHandle::new(fl_participant_tx),
            #[cfg(feature = "nextgsim-semantic")]
            semantic_codec_tx: TaskHandle::new(semantic_codec_tx),
            #[cfg(feature = "event-bus")]
            bus: Some(nextgsim_common::bus::EventBus::default()),
        });

        UeSixgReceivers {
            #[cfg(feature = "nextgsim-she")]
            she_client_rx,
            #[cfg(feature = "nextgsim-nwdaf")]
            nwdaf_reporter_rx,
            #[cfg(feature = "nextgsim-isac")]
            isac_sensor_rx,
            #[cfg(feature = "nextgsim-fl")]
            fl_participant_rx,
            #[cfg(feature = "nextgsim-semantic")]
            semantic_codec_rx,
        }
    }

    /// Initialize Rel-18 5G-Advanced task handles and return their receivers.
    ///
    /// Call this after `new()` to enable Rel-18 tasks (Ranging, MINT, Sidelink).
    pub fn init_rel18_tasks(&mut self, channel_capacity: usize) -> UeRel18Receivers {
        let (ranging_tx, ranging_rx) = mpsc::channel(channel_capacity);
        let (mint_tx, mint_rx) = mpsc::channel(channel_capacity);
        #[cfg(feature = "sidelink")]
        let (sidelink_tx, sidelink_rx) = mpsc::channel(channel_capacity);

        self.rel18 = Some(UeRel18Handles {
            ranging_tx: TaskHandle::new(ranging_tx),
            mint_tx: TaskHandle::new(mint_tx),
            #[cfg(feature = "sidelink")]
            sidelink_tx: TaskHandle::new(sidelink_tx),
        });

        UeRel18Receivers {
            ranging_rx,
            mint_rx,
            #[cfg(feature = "sidelink")]
            sidelink_rx,
        }
    }

    /// Sends shutdown signals to all tasks.
    pub async fn shutdown_all(&self) {
        // Ignore errors - tasks may already be shut down
        let _ = self.app_tx.shutdown().await;
        let _ = self.nas_tx.shutdown().await;
        let _ = self.rrc_tx.shutdown().await;
        let _ = self.rls_tx.shutdown().await;
        // 6G tasks (if initialized)
        #[cfg(any(
            feature = "nextgsim-she",
            feature = "nextgsim-nwdaf",
            feature = "nextgsim-isac",
            feature = "nextgsim-fl",
            feature = "nextgsim-semantic",
        ))]
        if let Some(ref sixg) = self.sixg {
            #[cfg(feature = "nextgsim-she")]
            let _ = sixg.she_client_tx.shutdown().await;
            #[cfg(feature = "nextgsim-nwdaf")]
            let _ = sixg.nwdaf_reporter_tx.shutdown().await;
            #[cfg(feature = "nextgsim-isac")]
            let _ = sixg.isac_sensor_tx.shutdown().await;
            #[cfg(feature = "nextgsim-fl")]
            let _ = sixg.fl_participant_tx.shutdown().await;
            #[cfg(feature = "nextgsim-semantic")]
            let _ = sixg.semantic_codec_tx.shutdown().await;
        }
        // Rel-18 tasks (if initialized)
        if let Some(ref rel18) = self.rel18 {
            let _ = rel18.ranging_tx.shutdown().await;
            let _ = rel18.mint_tx.shutdown().await;
            #[cfg(feature = "sidelink")]
            let _ = rel18.sidelink_tx.shutdown().await;
        }
    }
}

// ============================================================================
// Constants
// ============================================================================

/// Default channel capacity for task message queues.
pub const DEFAULT_CHANNEL_CAPACITY: usize = 256;

/// Default shutdown timeout in milliseconds.
pub const DEFAULT_SHUTDOWN_TIMEOUT_MS: u64 = 5000;

// ============================================================================
// Task Manager
// ============================================================================

/// Manages the lifecycle of all UE tasks.
///
/// The `TaskManager` is responsible for:
/// - Spawning tasks and tracking their handles
/// - Monitoring task health and state
/// - Coordinating graceful shutdown across all tasks
/// - Handling task failures and restarts
///
/// Based on UERANSIM's `UserEquipment` class from `src/ue/ue.cpp`.
pub struct TaskManager {
    /// Task base with all message channels
    task_base: UeTaskBase,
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
        config: UeConfig,
        channel_capacity: usize,
    ) -> (
        Self,
        mpsc::Receiver<TaskMessage<AppMessage>>,
        mpsc::Receiver<TaskMessage<NasMessage>>,
        mpsc::Receiver<TaskMessage<RrcMessage>>,
        mpsc::Receiver<TaskMessage<RlsMessage>>,
    ) {
        let (task_base, app_rx, nas_rx, rrc_rx, rls_rx) = UeTaskBase::new(config, channel_capacity);

        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        // Initialize task states
        let mut task_states = HashMap::new();
        macro_rules! register_task {
            ($id:expr) => {
                task_states.insert(
                    $id,
                    TaskInfo {
                        id: $id,
                        state: TaskState::Created,
                        started_at: None,
                        stopped_at: None,
                        error: None,
                    },
                );
            };
        }
        register_task!(TaskId::App);
        register_task!(TaskId::Nas);
        register_task!(TaskId::Rrc);
        register_task!(TaskId::Rls);
        // 6G AI-native network function tasks
        #[cfg(feature = "nextgsim-she")]
        register_task!(TaskId::SheClient);
        #[cfg(feature = "nextgsim-nwdaf")]
        register_task!(TaskId::NwdafReporter);
        #[cfg(feature = "nextgsim-isac")]
        register_task!(TaskId::IsacSensor);
        #[cfg(feature = "nextgsim-fl")]
        register_task!(TaskId::FlParticipant);
        #[cfg(feature = "nextgsim-semantic")]
        register_task!(TaskId::SemanticCodec);
        // Rel-18 5G-Advanced tasks
        register_task!(TaskId::Ranging);
        register_task!(TaskId::Mint);
        #[cfg(feature = "sidelink")]
        register_task!(TaskId::Sidelink);

        let manager = Self {
            task_base,
            task_states,
            shutdown_tx,
            shutdown_rx,
            join_handles: HashMap::new(),
        };

        (manager, app_rx, nas_rx, rrc_rx, rls_rx)
    }

    /// Returns a clone of the task base for inter-task communication.
    pub fn task_base(&self) -> UeTaskBase {
        self.task_base.clone()
    }

    /// Initialize the Rel-18 task handles (Ranging, MINT, Sidelink) on the
    /// manager's task base and return the receivers for the task loops.
    ///
    /// Must be called before [`TaskManager::task_base`] so every task clone
    /// carries the Rel-18 handles and `shutdown_all()` reaches the actors.
    pub fn init_rel18_tasks(&mut self, channel_capacity: usize) -> UeRel18Receivers {
        self.task_base.init_rel18_tasks(channel_capacity)
    }

    /// Initialize the 6G task handles on the manager's task base and return the
    /// receivers for the task loops.
    ///
    /// The same ordering rule as [`TaskManager::init_rel18_tasks`] applies: a
    /// task base cloned before this keeps `sixg: None`, so nothing that task
    /// sends reaches a 6G task (#452). [`crate::wiring::UeWiring`] is the one
    /// caller that gets the order right.
    #[cfg(any(
        feature = "nextgsim-she",
        feature = "nextgsim-nwdaf",
        feature = "nextgsim-isac",
        feature = "nextgsim-fl",
        feature = "nextgsim-semantic",
    ))]
    pub fn init_6g_tasks(&mut self, channel_capacity: usize) -> UeSixgReceivers {
        self.task_base.init_6g_tasks(channel_capacity)
    }

    /// Returns a receiver for the shutdown signal.
    ///
    /// Tasks can use this to detect when shutdown has been requested.
    pub fn shutdown_receiver(&self) -> watch::Receiver<bool> {
        self.shutdown_rx.clone()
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

    /// Creates a test `UeConfig` for unit tests.
    fn test_config() -> UeConfig {
        UeConfig::default()
    }

    /// #54, criterion 4: the honesty invariant, asserted over the task registry
    /// rather than over the source.
    ///
    /// `TaskManager::new` registers every task the build carries, so
    /// `status_summary()` is the runtime answer to "does this build have a
    /// sidelink task". In a default build the `TaskId::Sidelink` variant does not
    /// exist, so this cannot be written as `get_task_state(TaskId::Sidelink)` —
    /// it has to go through `Display`, which is also what an operator reads.
    #[test]
    #[cfg(not(feature = "sidelink"))]
    fn a_default_build_registers_no_sidelink_task() {
        let (manager, _app_rx, _nas_rx, _rrc_rx, _rls_rx) =
            TaskManager::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let names: Vec<String> = manager
            .status_summary()
            .into_iter()
            .map(|(id, _)| id.to_string())
            .collect();

        // Positive control first: an absence proves nothing unless the registry
        // is populated at all. Ranging and MINT are the sidelink task's
        // un-gated Rel-18 siblings, so their presence is what makes the
        // following absence meaningful rather than vacuous.
        assert!(
            names.iter().any(|n| n == "Ranging") && names.iter().any(|n| n == "MINT"),
            "the Rel-18 siblings are missing from the registry, so nothing can \
             be concluded from Sidelink also being absent; registered: {names:?}"
        );

        assert!(
            !names.iter().any(|n| n == "Sidelink"),
            "a default build registered a sidelink task; registered: {names:?}"
        );
    }

    /// The twin of [`a_default_build_registers_no_sidelink_task`]. Without this,
    /// that test would still pass if `Sidelink` had simply been deleted from the
    /// registry outright rather than gated — the two together pin the gate, not
    /// just the absence.
    #[test]
    #[cfg(feature = "sidelink")]
    fn the_sidelink_feature_registers_the_sidelink_task() {
        let (manager, _app_rx, _nas_rx, _rrc_rx, _rls_rx) =
            TaskManager::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let names: Vec<String> = manager
            .status_summary()
            .into_iter()
            .map(|(id, _)| id.to_string())
            .collect();

        assert!(
            names.iter().any(|n| n == "Sidelink"),
            "the sidelink feature is on but no sidelink task is registered, so \
             the feature-off test is asserting about a registry that never \
             carries it; registered: {names:?}"
        );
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

    #[tokio::test]
    async fn test_ue_task_base_creation() {
        let config = test_config();
        let (base, app_rx, nas_rx, rrc_rx, rls_rx) =
            UeTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);

        // Verify all handles are functional
        assert!(!base.app_tx.is_closed());
        assert!(!base.nas_tx.is_closed());
        assert!(!base.rrc_tx.is_closed());
        assert!(!base.rls_tx.is_closed());

        // Drop receivers to close channels
        drop(app_rx);
        drop(nas_rx);
        drop(rrc_rx);
        drop(rls_rx);

        // Verify handles detect closed channels
        assert!(base.app_tx.is_closed());
        assert!(base.nas_tx.is_closed());
        assert!(base.rrc_tx.is_closed());
        assert!(base.rls_tx.is_closed());
    }

    #[tokio::test]
    async fn test_inter_task_communication() {
        let config = test_config();
        let (base, _app_rx, mut nas_rx, mut rrc_rx, _rls_rx) =
            UeTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);

        // Simulate RRC -> NAS communication
        base.nas_tx
            .send(NasMessage::NasDelivery {
                pdu: OctetString::from_slice(&[0x7e, 0x00, 0x41]),
            })
            .await
            .unwrap();

        // Simulate NAS -> RRC communication
        base.rrc_tx
            .send(RrcMessage::UplinkNasDelivery {
                pdu_id: 1,
                pdu: OctetString::from_slice(&[0x7e, 0x00, 0x42]),
                access_category: None,
                nssai: Vec::new(),
            })
            .await
            .unwrap();

        // Verify messages received
        match nas_rx.recv().await {
            Some(TaskMessage::Message(NasMessage::NasDelivery { pdu })) => {
                assert_eq!(pdu.len(), 3);
            }
            _ => panic!("expected NasDelivery"),
        }

        match rrc_rx.recv().await {
            Some(TaskMessage::Message(RrcMessage::UplinkNasDelivery { pdu_id, .. })) => {
                assert_eq!(pdu_id, 1);
            }
            _ => panic!("expected UplinkNasDelivery"),
        }
    }

    #[test]
    fn test_cm_state_display() {
        assert_eq!(format!("{}", CmState::Idle), "CM-IDLE");
        assert_eq!(format!("{}", CmState::Connected), "CM-CONNECTED");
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
        assert_eq!(format!("{}", TaskId::Nas), "NAS");
        assert_eq!(format!("{}", TaskId::Rrc), "RRC");
        assert_eq!(format!("{}", TaskId::Rls), "RLS");
        // 6G AI-native network function tasks
        #[cfg(feature = "nextgsim-she")]
        assert_eq!(format!("{}", TaskId::SheClient), "SHE-Client");
        #[cfg(feature = "nextgsim-nwdaf")]
        assert_eq!(format!("{}", TaskId::NwdafReporter), "NWDAF-Reporter");
        #[cfg(feature = "nextgsim-isac")]
        assert_eq!(format!("{}", TaskId::IsacSensor), "ISAC-Sensor");
        #[cfg(feature = "nextgsim-fl")]
        assert_eq!(format!("{}", TaskId::FlParticipant), "FL-Participant");
        #[cfg(feature = "nextgsim-semantic")]
        assert_eq!(format!("{}", TaskId::SemanticCodec), "Semantic-Codec");
    }

    #[tokio::test]
    async fn test_task_manager_creation() {
        let config = test_config();
        let (manager, _app_rx, _nas_rx, _rrc_rx, _rls_rx) =
            TaskManager::new(config, DEFAULT_CHANNEL_CAPACITY);

        // All tasks should start in Created state
        assert_eq!(
            manager.get_task_state(TaskId::App),
            Some(TaskState::Created)
        );
        assert_eq!(
            manager.get_task_state(TaskId::Nas),
            Some(TaskState::Created)
        );
        assert_eq!(
            manager.get_task_state(TaskId::Rrc),
            Some(TaskState::Created)
        );
        assert_eq!(
            manager.get_task_state(TaskId::Rls),
            Some(TaskState::Created)
        );
        // 6G AI-native network function tasks
        #[cfg(feature = "nextgsim-she")]
        assert_eq!(
            manager.get_task_state(TaskId::SheClient),
            Some(TaskState::Created)
        );
        #[cfg(feature = "nextgsim-nwdaf")]
        assert_eq!(
            manager.get_task_state(TaskId::NwdafReporter),
            Some(TaskState::Created)
        );
        #[cfg(feature = "nextgsim-isac")]
        assert_eq!(
            manager.get_task_state(TaskId::IsacSensor),
            Some(TaskState::Created)
        );
        #[cfg(feature = "nextgsim-fl")]
        assert_eq!(
            manager.get_task_state(TaskId::FlParticipant),
            Some(TaskState::Created)
        );
        #[cfg(feature = "nextgsim-semantic")]
        assert_eq!(
            manager.get_task_state(TaskId::SemanticCodec),
            Some(TaskState::Created)
        );
    }

    #[tokio::test]
    async fn test_task_manager_state_transitions() {
        let config = test_config();
        let (mut manager, _app_rx, _nas_rx, _rrc_rx, _rls_rx) =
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
        let (mut manager, _app_rx, _nas_rx, _rrc_rx, _rls_rx) =
            TaskManager::new(config, DEFAULT_CHANNEL_CAPACITY);

        manager.mark_task_started(TaskId::Nas);
        manager.mark_task_failed(TaskId::Nas, "Connection refused".to_string());

        assert_eq!(manager.get_task_state(TaskId::Nas), Some(TaskState::Failed));
        assert!(manager.any_task_failed());

        let info = manager.get_task_info(TaskId::Nas).unwrap();
        assert_eq!(info.error.as_deref(), Some("Connection refused"));
    }

    #[tokio::test]
    async fn test_task_manager_all_running_check() {
        let config = test_config();
        let (mut manager, _app_rx, _nas_rx, _rrc_rx, _rls_rx) =
            TaskManager::new(config, DEFAULT_CHANNEL_CAPACITY);

        assert!(!manager.all_tasks_running());

        // Start all tasks
        for task_id in [TaskId::App, TaskId::Nas, TaskId::Rrc, TaskId::Rls] {
            manager.mark_task_started(task_id);
        }
        // 6G AI-native network function tasks
        #[cfg(feature = "nextgsim-she")]
        manager.mark_task_started(TaskId::SheClient);
        #[cfg(feature = "nextgsim-nwdaf")]
        manager.mark_task_started(TaskId::NwdafReporter);
        #[cfg(feature = "nextgsim-isac")]
        manager.mark_task_started(TaskId::IsacSensor);
        #[cfg(feature = "nextgsim-fl")]
        manager.mark_task_started(TaskId::FlParticipant);
        #[cfg(feature = "nextgsim-semantic")]
        manager.mark_task_started(TaskId::SemanticCodec);
        // Rel-18 5G-Advanced tasks
        for task_id in [
            TaskId::Ranging,
            TaskId::Mint,
            #[cfg(feature = "sidelink")]
            TaskId::Sidelink,
        ] {
            manager.mark_task_started(task_id);
        }

        assert!(manager.all_tasks_running());
    }

    #[tokio::test]
    async fn test_task_manager_shutdown_receiver() {
        let config = test_config();
        let (manager, _app_rx, _nas_rx, _rrc_rx, _rls_rx) =
            TaskManager::new(config, DEFAULT_CHANNEL_CAPACITY);

        let shutdown_rx = manager.shutdown_receiver();
        assert!(!*shutdown_rx.borrow());
    }

    #[tokio::test]
    async fn test_task_manager_status_summary() {
        let config = test_config();
        let (mut manager, _app_rx, _nas_rx, _rrc_rx, _rls_rx) =
            TaskManager::new(config, DEFAULT_CHANNEL_CAPACITY);

        manager.mark_task_started(TaskId::App);
        manager.mark_task_started(TaskId::Nas);

        let summary = manager.status_summary();
        // 4 core tasks + the always-on Rel-18 tasks (Ranging, MINT) + Sidelink
        // when its feature is on (issue #54 gated it off by default) + however
        // many 6G features are enabled.
        let expected_6g: usize = [
            cfg!(feature = "nextgsim-she"),
            cfg!(feature = "nextgsim-nwdaf"),
            cfg!(feature = "nextgsim-isac"),
            cfg!(feature = "nextgsim-fl"),
            cfg!(feature = "nextgsim-semantic"),
        ]
        .iter()
        .filter(|&&x| x)
        .count();
        let expected_rel18 = 2 + usize::from(cfg!(feature = "sidelink"));
        assert_eq!(summary.len(), 4 + expected_rel18 + expected_6g);

        // Find App and Nas in summary
        let app_state = summary
            .iter()
            .find(|(id, _)| *id == TaskId::App)
            .map(|(_, s)| *s);
        let nas_state = summary
            .iter()
            .find(|(id, _)| *id == TaskId::Nas)
            .map(|(_, s)| *s);

        assert_eq!(app_state, Some(TaskState::Running));
        assert_eq!(nas_state, Some(TaskState::Running));
    }

    #[test]
    fn test_task_error_display() {
        let error = TaskError {
            task_id: TaskId::Rls,
            message: "Connection timeout".to_string(),
        };
        assert_eq!(format!("{error}"), "Task RLS error: Connection timeout");
    }
}
