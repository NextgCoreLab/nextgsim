//! `nr-delay-relay`: a userspace delay relay for the edge demos (nextgsim#472
//! P4, `D443_NETEM=relay`).
//!
//! The demos emulated distance with `tc netem`, which needs NET_ADMIN and the
//! node's `sch_netem` module. Neither is available on every platform, and the
//! operator decided against node changes, so this relay adds the delay in
//! userspace instead:
//!
//! - a route forwards UDP or TCP from a `listen` address to a `target`;
//! - every packet (UDP) or chunk (TCP) is held for `delay` plus a uniform
//!   jitter in `[-jitter, +jitter]`, **in both directions**;
//! - a flow is never reordered: a packet's due time is raised to the previous
//!   due time of its flow ([`delayline::due_time`]);
//! - the queue of each route and direction is bounded; UDP drops (counted)
//!   past the bound, TCP stops reading (flow control pushes back);
//! - no capabilities, raw sockets or TUN devices: ordinary sockets only.
//!
//! The delay line runs on an OS thread that sleeps to an absolute deadline
//! (a condition variable with a timeout), not on a tokio timer, whose 1 ms
//! granularity, paid on both hops, would eat the ±1 ms accuracy budget.
//!
//! The banner starts with [`BANNER`], and every other INFO line and every
//! control answer ends with [`LABEL`], so a demo output that quotes any of
//! them says how the delay was produced.

pub mod config;
pub mod control;
pub mod delayline;
pub mod relay;
pub mod srcmap;

/// The phrase every INFO line (but the banner) and control answer ends with.
pub const LABEL: &str = "(delay emulated in userspace relay)";

/// What the banner says first, after `nr-delay-relay: `. The D443 verdict
/// quotes it verbatim (nextgsim#472 P5): change it only with the verdict.
pub const BANNER: &str = "delay emulated in userspace relay (no tc/netem)";
