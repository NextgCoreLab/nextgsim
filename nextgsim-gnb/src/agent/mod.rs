//! AI Agent Framework (AAF) module for gNB

#[cfg(feature = "agent-demo")]
pub mod audit;
#[cfg(feature = "demo-d446a-agent-conflict")]
pub mod d446a;
pub mod task;
pub use task::AgentTask;
