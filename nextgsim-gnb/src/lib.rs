//! nextgsim-gnb - 5G gNB (gNodeB) Simulator Library
#![allow(missing_docs)]
//!
//! This crate provides the gNB implementation for the nextgsim 5G simulator.
//! It implements the gNodeB functionality including:
//!
//! - NGAP protocol handling for AMF communication
//! - RRC protocol handling for UE management
//! - GTP-U tunnel management for user plane
//! - RLS (Radio Link Simulation) for UE discovery
//! - SCTP transport for NGAP
//!
//! # Architecture
//!
//! The gNB uses an actor-based task model where each component runs as an
//! independent async task communicating via typed message channels.
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────┐
//! │                         gNB                                  │
//! │  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐        │
//! │  │   App   │  │  NGAP   │  │   RRC   │  │   GTP   │        │
//! │  │  Task   │  │  Task   │  │  Task   │  │  Task   │        │
//! │  └────┬────┘  └────┬────┘  └────┬────┘  └────┬────┘        │
//! │       │            │            │            │              │
//! │       └────────────┴────────────┴────────────┘              │
//! │                         │                                    │
//! │  ┌─────────┐      ┌─────┴─────┐                             │
//! │  │  SCTP   │      │    RLS    │                             │
//! │  │  Task   │      │   Task    │                             │
//! │  └────┬────┘      └─────┬─────┘                             │
//! │       │                 │                                    │
//! └───────┼─────────────────┼────────────────────────────────────┘
//!         │                 │
//!         ▼                 ▼
//!       AMF               UEs
//! ```
//!
//! # Task Lifecycle
//!
//! Tasks are managed by `TaskManager` which handles:
//! - Task spawning and initialization
//! - Health monitoring and state tracking
//! - Graceful shutdown coordination
//! - Error handling and recovery
//!
//! # Configuration Loading
//!
//! The `app` module provides configuration loading and validation:
//!
//! ```rust,ignore
//! use nextgsim_gnb::app::{load_gnb_config, validate_gnb_config};
//!
//! let config = load_gnb_config("config/gnb.yaml")?;
//! validate_gnb_config(&config)?;
//! ```
//!
//! # Example
//!
//! ```rust,ignore
//! use nextgsim_gnb::tasks::{TaskManager, DEFAULT_CHANNEL_CAPACITY};
//! use nextgsim_gnb::app::load_and_validate_gnb_config;
//!
//! #[tokio::main]
//! async fn main() {
//!     let config = load_and_validate_gnb_config("config/gnb.yaml").expect("value expected");
//!     let (mut manager, app_rx, ngap_rx, rrc_rx, gtp_rx, rls_rx, sctp_rx) =
//!         TaskManager::new(config, DEFAULT_CHANNEL_CAPACITY);
//!
//!     // Spawn tasks with their receivers...
//!     // manager.shutdown().await;
//! }
//! ```

pub mod app;
#[cfg(any(
    all(feature = "nextgsim-isac", feature = "sbi-client"),
    feature = "demo-d446c-agent-oauth"
))]
mod cca_key;
#[cfg(feature = "demo-d441a-congestion-loop")]
pub mod congestion;
pub mod demo;
pub mod gtp;
pub mod ngap;
pub mod queues;
pub mod rls;
pub mod rrc;
pub mod sctp;
#[cfg(feature = "demo-d442s-sense-to-connect")]
pub mod sensing_hints;
pub mod tasks;
pub mod wiring;

// 6G AI-native network function modules (optional; each gated behind its crate
// feature so a lean `cargo build -p nextgsim-gnb` excludes them).
#[cfg(feature = "nextgsim-agent")]
pub mod agent;
#[cfg(feature = "nextgsim-isac")]
pub mod isac;
#[cfg(feature = "nextgsim-nkef")]
pub mod nkef;
#[cfg(feature = "nextgsim-nwdaf")]
pub mod nwdaf;
// The gNB as a SEN2 Sensing Entity (nextgsim#713): the ISAC engine plus the
// SBI client; run only with a `sen2` block.
#[cfg(all(feature = "nextgsim-isac", feature = "sbi-client"))]
pub mod sene;
#[cfg(feature = "nextgsim-she")]
pub mod she;

// Rel-18 5G-Advanced modules
pub mod energy;

// Rel-17 protocol extensions
pub mod daps; // DAPS handover (TS 38.300 §10.1.2.4)
pub mod mbs_ngap; // MBS NGAP session procedures (TS 38.413 §8.21)

#[cfg(test)]
mod radio_link_loss_tests;
#[cfg(test)]
mod task_queue_tests;

// Re-export NGAP module types
pub use ngap::{AmfContextInfo, AmfState, NgapAmfContext, NgapTask, NgapUeContext, UeState};

// Re-export RRC module types
pub use rrc::{
    RrcConnectionManager, RrcReleaseResult, RrcSetupCompleteResult, RrcSetupResult, RrcState,
    RrcTask, RrcUeContext, RrcUeContextManager,
};

// Re-export SCTP module types
pub use sctp::{
    AmfConnection, AmfConnectionConfig, AmfConnectionEvent, AmfConnectionState, SctpTask,
};

// Re-export GTP module types
pub use gtp::GtpTask;

// Re-export RLS module types
pub use rls::RlsTask;

// Re-export app module types. The CLI transport types are deliberately NOT
// re-exported here: `nextgsim_common::cli_server` owns the one implementation
// `nr-cli` can reach, and a second set of names under `nextgsim_gnb` is how the
// unregistered duplicate stayed invisible for so long (issue #197).
pub use app::{
    load_and_validate_gnb_config, load_gnb_config, load_gnb_config_from_str, parse_cli_command,
    validate_gnb_config, AmfContext, AppTask, CliResponse, ConfigError, ConfigValidationError,
    GnbCmdHandler, GnbStatusInfo, StatusReporter, UeContext,
};

// Re-export commonly used types
pub use tasks::{
    AppMessage, CliCommand, GnbCliCommandType, GnbTaskBase, GtpMessage, GtpUeContextUpdate,
    NgapMessage, PduSessionResource, RegisteredAmf, RlfCause, RlsMessage, RrcMessage, SctpMessage,
    StatusType, StatusUpdate, Task, TaskHandle, TaskMessage, UeContextUpdate,
    DEFAULT_CHANNEL_CAPACITY, NGAP_PPID,
};

// Re-export lifecycle management types
pub use tasks::{
    TaskError, TaskFailure, TaskFailures, TaskId, TaskInfo, TaskManager, TaskState,
    DEFAULT_SHUTDOWN_TIMEOUT_MS,
};

// Re-export the task wiring the binary and the integration tests share (#452)
pub use wiring::{GnbCoreReceivers, GnbWiring};

// Re-export 6G AI-native network function types (feature-gated to match the
// optional module declarations above).
#[cfg(feature = "nextgsim-agent")]
pub use agent::AgentTask;
#[cfg(feature = "nextgsim-isac")]
pub use isac::IsacTask;
#[cfg(feature = "nextgsim-nkef")]
pub use nkef::NkefTask;
#[cfg(feature = "nextgsim-nwdaf")]
pub use nwdaf::NwdafTask;
#[cfg(feature = "nextgsim-she")]
pub use she::SheTask;

// Re-export Rel-18 5G-Advanced types
pub use energy::EnergyTask;

// Re-export Rel-17 protocol extension types
pub use daps::{DapsManager, DapsRlcBearer, DapsSession, DapsState};
pub use mbs_ngap::{
    GnbMbsSession, GnbMbsState, MbsFlow, MbsJoinAccepted, MbsJoinRefusal, NgapMbsManager,
};
