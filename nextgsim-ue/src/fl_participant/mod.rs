//! FL Participant module for UE
#[cfg(feature = "demo-d445a-fl-t8")]
pub mod d445a;
#[cfg(feature = "demo-d445d-fl-handover")]
pub mod d445d;
pub mod task;
pub use task::FlParticipantTask;
