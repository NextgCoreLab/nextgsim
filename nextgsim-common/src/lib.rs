//! Common types and utilities for nextgsim
#![allow(missing_docs)]
//!
//! This crate provides shared types, configuration structures, and utilities
//! used across all nextgsim crates.

pub mod bit_buffer;
pub mod bit_string;
/// In-process topic pub/sub bus for cross-cutting 6G measurements and events
/// (issue #16). Off by default; enable with the `event-bus` cargo feature.
///
/// A cargo feature and not a runtime switch, unlike the other opt-ins in this
/// tree: it adds a module and an optional handle field rather than changing the
/// behaviour of a shipped code path, so a default build is unaffected by its
/// existence. The cost is that `cargo test --workspace` does not compile it —
/// which is why CI has an `event-bus` job.
#[cfg(feature = "event-bus")]
pub mod bus;
pub mod cli_server;
pub mod config;
pub mod env_override;
pub mod error;
pub mod frame_clock;
pub mod logging;
pub mod octet;
pub mod octet_string;
pub mod octet_view;
pub mod outcome_guard;
pub mod peer_addr;
pub mod shutdown;
pub mod sim_tick;
pub mod transport;
pub mod types;

pub use bit_buffer::{BitBuffer, BitBufferReader};
pub use bit_string::BitString;
pub use cli_server::{
    lookup_node_port, proc_entry_is_live, process_start_time, CliCommand, CliMessage,
    CliMessageType, CliResponse, CliServer, ProcTableEntry, CMD_SERVER_IP, PROC_TABLE_DIR,
    VERSION_MAJOR, VERSION_MINOR, VERSION_PATCH,
};
pub use config::{
    AmbientIotConfig, AmbientIotDeviceType, AmfConfig, GnbConfig, MintConfig, OpType,
    PduSessionType, RangingConfig, RangingMethod, RedCapR18Config, SessionConfig, SupportedAlgs,
    UavConfig, UeConfig, XrConfig, XrTrafficType,
};
pub use error::Error;
pub use logging::{
    format_hex_compact, format_hex_dump, init_logging, init_logging_with_filter, log_gtp_message,
    log_nas_message, log_ngap_message, log_protocol_message, log_rls_message, log_rrc_message,
    Direction, HexDump, LogLevel,
};
pub use octet_string::OctetString;
pub use octet_view::OctetView;
pub use shutdown::{shutdown_signal, ShutdownSignal, ShutdownSignals};
pub use sim_tick::{SimulationClock, SimulationStepper, SimulationTick, SimulationTimeConfig};
pub use transport::UdpTransport;
pub use types::*;
