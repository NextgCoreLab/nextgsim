//! TUN interface module for UE user plane data
//!
//! This module provides TUN interface management for the UE, enabling
//! IP packet handling for PDU sessions. When a PDU session is established,
//! a TUN interface is created to handle user plane data.
//!
//! # Architecture
//!
//! - `TunInterface`: Wrapper around the TUN device for async I/O
//! - `TunTask`: Task that manages TUN interface lifecycle and packet handling
//! - IP packets read from TUN are sent to the App task for GTP encapsulation
//! - Downlink IP packets from GTP are written to the TUN interface
//! - `routing`: the default route and source rule the UE programs for each
//!   session interface, so the kernel has a path back to the data network
//! - `ethernet`: the frames of an Ethernet PDU session, whose interface is a TAP device
//! - `ipv6`: router solicitation and address autoconfiguration of a session with IPv6
//!
//! # Reference
//!
//! Based on UERANSIM's TUN implementation from `src/ue/tun/`

pub mod config;
pub mod ethernet;
pub mod interface;
pub mod ipv6;
pub mod packet;
pub mod routing;
pub mod task;
pub mod uplink_buffer;

pub use config::TunConfig;
pub use interface::{TunError, TunInterface, TunReader, TunWriter};
pub use packet::{is_valid_ip_packet, IpPacket, IpVersion};
pub use routing::SessionRoute;
pub use task::{
    program_session_route, remove_session_route, spawn_tun_reader, TunAppMessage, TunMessage,
    TunTask, TunTaskConfig,
};
pub use uplink_buffer::{psi_bit, UplinkBuffer, DEFAULT_UPLINK_BUFFER_PACKETS};
