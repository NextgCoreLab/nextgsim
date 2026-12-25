//! Radio Link Simulation (RLS) protocol
#![allow(missing_docs)]
//!
//! This crate provides the RLS protocol implementation for simulated radio link
//! communication between UE and gNB over UDP. RLS is UERANSIM's protocol for
//! testing 5G NR without real radio hardware.
//!
//! # Protocol Overview
//!
//! RLS uses UDP for transport and supports the following message types:
//!
//! - **Heartbeat**: Sent by UE for cell search and connection maintenance
//! - **`HeartbeatAck`**: Sent by gNB in response, indicating signal strength
//! - **`PduTransmission`**: Carries RRC messages or user plane data
//! - **`PduTransmissionAck`**: Acknowledges received PDUs
//!
//! # Modules
//!
//! - [`protocol`]: RLS message types and structures
//! - [`codec`]: Message encoding and decoding
//! - [`cell_search`]: Cell discovery and tracking for UE and gNB
//! - [`channel`]: pluggable signal models behind the [`channel::ChannelModel`]
//!   trait — the default [`channel::DistanceModel`] (negated distance, what the
//!   tracker always did) and the opt-in [`channel::FreeSpaceModel`] (Friis path
//!   loss), plus [`channel::ShadowedModel`], seeded spatially consistent
//!   log-normal shadowing on top of either (non-normative, off by default). TR 38.901, sub-THz, RIS and NTN models are intended future
//!   implementations of the same trait; the last three are non-normative, as no
//!   frozen Rel-20 stage-3 specification exists.
//! - [`transport`]: RRC and user plane data transport
//! - [`lte`]: E-UTRA logical channels (LCIDs) on the RLS `payload` field
//!
//! # Example
//!
//! ```rust
//! use nextgsim_rls::protocol::{RlsMessage, RlsHeartbeat, SimCoord};
//! use nextgsim_rls::codec;
//!
//! // Create a heartbeat message
//! let heartbeat = RlsMessage::Heartbeat(RlsHeartbeat::with_position(
//!     12345,
//!     SimCoord::new(100, 200, 0),
//! ));
//!
//! // Encode for transmission
//! let encoded = codec::encode(&heartbeat);
//!
//! // Decode received message
//! let decoded = codec::decode(&encoded).expect("value expected");
//! assert_eq!(heartbeat, decoded);
//! ```
//!
//! # Cell Search Example
//!
//! ```rust
//! use nextgsim_rls::cell_search::{UeCellSearch, GnbCellTracker};
//! use nextgsim_rls::protocol::SimCoord;
//! use std::net::SocketAddr;
//!
//! // UE side: create cell search manager
//! let search_space: Vec<SocketAddr> = vec!["127.0.0.1:4997".parse().expect("value expected")];
//! let mut ue_search = UeCellSearch::new(12345, search_space);
//!
//! // Create heartbeats to send
//! let heartbeats = ue_search.create_heartbeats();
//!
//! // gNB side: create cell tracker
//! let mut gnb_tracker = GnbCellTracker::new(67890, SimCoord::new(0, 0, 0));
//! ```

pub mod cell_search;
pub mod channel;
pub mod codec;
pub mod lte;
pub mod protocol;
pub mod srb_link;
pub mod transport;

// Re-export commonly used types from protocol
pub use channel::{ChannelModel, DistanceModel, FreeSpaceModel, ShadowedModel, Shadowing};
pub use codec::{decode, encode, RlsCodecError};
pub use protocol::{
    MessageType, Motion, PduInfo, PduType, RlfCause, RlsHeartbeat, RlsHeartbeatAck, RlsMessage,
    RlsPduTransmission, RlsPduTransmissionAck, SimCoord,
};

// Re-export cell search types
pub use cell_search::{
    CellInfo, CellSearchEvent, GnbCellTracker, GnbTrackerEvent, UeCellSearch, UeInfo,
    DEFAULT_HEARTBEAT_INTERVAL_MS, DEFAULT_HEARTBEAT_THRESHOLD_MS, DETECTED_UE_ID_LIMIT,
    MAX_DISCOVERED_CELLS, MIN_ALLOWED_DBM,
};

pub use srb_link::{SrbPoll, SrbReceived, SrbReceiver, SrbSender, SrbSequence};

// Re-export transport types
pub use transport::{RlsTransport, RrcChannel, TransportEvent, MAX_PDU_COUNT, MAX_PDU_TTL_MS};
