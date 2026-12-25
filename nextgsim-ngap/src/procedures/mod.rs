//! NGAP Procedures
//!
//! This module contains implementations for NGAP procedures as defined in 3GPP TS 38.413,
//! along with 6G extensions for ISAC, AI-native, and NTN support.

pub mod ai_native;
pub mod amf_status_indication;
pub mod error_indication;
pub mod handover;
pub mod handover_preparation_failure;
pub mod initial_context_setup;
pub mod initial_ue_message;
pub mod isac_reporting;
pub mod location_reporting;
pub mod mbs;
pub mod nas_non_delivery_indication;
pub mod nas_transport;
pub mod ng_reset;
pub mod ng_setup;
pub mod nrppa;
pub mod ntn_support;
pub mod overload;
pub mod paging;
pub mod path_switch;
pub mod pdu_session_resource;
pub mod pdu_session_resource_notify;
pub mod ran_configuration_update;
pub mod transfer;
pub mod ue_context_modification;
pub mod ue_context_release;
pub mod ue_radio_capability;
pub mod warning;

pub use error_indication::*;
// Note: handover exports UserLocationInfoNr which conflicts with initial_ue_message
// Use explicit imports when both are needed
pub use ai_native::*;
pub use amf_status_indication::*;
#[allow(ambiguous_glob_reexports)]
pub use handover::*;
pub use handover_preparation_failure::*;
pub use initial_context_setup::*;
pub use initial_ue_message::*;
pub use isac_reporting::*;
pub use location_reporting::*;
pub use mbs::*;
pub use nas_non_delivery_indication::*;
pub use nas_transport::*;
pub use ng_reset::*;
pub use ng_setup::*;
pub use ntn_support::*;
pub use overload::*;
pub use paging::*;
pub use pdu_session_resource::*;
pub use pdu_session_resource_notify::*;
pub use ran_configuration_update::*;
pub use ue_context_modification::*;
pub use ue_context_release::*;
pub use ue_radio_capability::*;
pub use warning::*;
