//! AI Agent Framework (AAF) module for gNB

#[cfg(feature = "agent-demo")]
pub mod audit;
#[cfg(feature = "demo-d446a-agent-conflict")]
pub mod d446a;
#[cfg(feature = "demo-d446b-agent-mbr")]
pub mod d446b;
#[cfg(feature = "demo-d446c-agent-oauth")]
pub mod d446c;
pub mod task;
pub use task::AgentTask;
