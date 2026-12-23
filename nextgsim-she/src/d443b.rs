//! Demo D443B (nextgsim#472): the EAS lifecycle. **Non-normative.**
//!
//! The demo scales an EAS out and in under load, and the UE learns of each
//! change from an EAS discovery notification (TS 23.558 §8.5.2.3, the
//! subscribe-notify model of EAS discovery). This module is the nextgsim side's
//! shared part: the demo's key and modes, which eesd, the UE and `nr-she-eas`
//! register alike (the toggle convention, nextgsim#458), and the sidecar's
//! unload.
//!
//! # The unload (scale-in)
//!
//! With `demo.d443b-eas-lifecycle` enabled, `nr-she-eas` takes SIGUSR2 as the
//! scale-in: it logs [`UNLOAD_LINE`], deletes its EAS registration at the EES
//! (`EAS-DEREG`, TS 23.558 §8.4.3.2.4, TS 29.558 §5.2.2.4), which eesd reports
//! to its discovery subscribers as the EAS's removal, and exits 0. A deregistration that gets no answer exits 1, so
//! the caller's stop step sees that the EES was not told. Without the block,
//! or in a build without the feature, the sidecar installs no SIGUSR2 handler
//! and the signal keeps its default action (the process ends, nothing is
//! deregistered), as before.
//!
//! # The UE's Act 2 (notifications)
//!
//! [`session`] is the UE's side of Act 2: the EEC registration is kept (one
//! selection, D443A asks per job), the EEC subscribes to
//! `EAS_AVAILABILITY_CHANGE` for its AC (TS 24.558 `Eees_EASDiscovery`,
//! [`notify`]) with an h2c receiver (`nextgsim-sbi-client::callback`), and
//! re-ranks on each notification ([`state`]): an ENABLED EAS that beats the
//! current one takes the next job, a DISABLED current one is re-selected.
//! In `control`, or with the demo off, a job is D443A's, unchanged.
//!
//! # The UE's Act 1 (instantiation)
//!
//! [`act1`] is the UE's side of Act 1: an EAS discovery for the AC
//! `eec.act1.ac_id` naming the EAS `eec.act1.eas_id`, with `easIntTrigSup`
//! and EdgeApp_2 (TS 24.558 §5.3.2.2.2 e) 1)), so eesd may have that EAS
//! instantiated and answer with it. By request in `lifecycle`, by a
//! subscription in `lifecycle-sub` (§5.3.2.3.2 d) 1)), and without
//! `easIntTrigSup` in `control`. One job then runs on the EAS discovered.
//!
//! # Honesty labels
//! - Scaling an EAS in is the ECSP management system's business, outside
//!   TS 23.558; a signal to the sidecar stands in for it, and the EAS
//!   de-registration is all the EES sees of it.
//! - The re-rank rule (strictly lower `maxRespTime + ceil(reqComp /
//!   avlComp)` than the current EAS's latency) is the demo's: TS 23.558
//!   §8.5.2.3.3 leaves the choice among discovered EASes to the EEC.
//! - A notified EAS without `statusVal` is taken as ENABLED, an
//!   interpretation, logged once per subscription.
//! - The receiver listens on the UE's core-side address, not through the
//!   PDU session; the notification token comes from the UE, with no
//!   TS 33.558 security.

pub mod act1;
#[cfg(test)]
mod act1_tests;
#[cfg(test)]
mod act2_tests;
pub mod notify;
pub mod session;
pub mod sidecar;
pub mod state;

/// The demo key (nextgsim#458 convention); eesd and the UE use the same.
pub const KEY: &str = "d443b-eas-lifecycle";
/// `lifecycle` (the default: Act 1 by discovery request, then Act 2's
/// notifications), `lifecycle-sub` (Act 1 by a discovery subscription) and
/// `control` (both baselines: no trigger, no subscription).
pub const MODES: &[&str] = &["lifecycle", "lifecycle-sub", "control"];
/// The start of the sidecar's log line when SIGUSR2 unloads it.
pub const UNLOAD_LINE: &str = "EAS-UNLOAD";

#[cfg(test)]
mod tests {
    use super::*;

    /// The key and modes are the plan's (nextgsim#472 §5), which eesd and the
    /// UE register too; `lifecycle` is the default, so it comes first.
    #[test]
    fn the_key_and_modes_are_the_plans_472() {
        assert_eq!(KEY, "d443b-eas-lifecycle");
        assert_eq!(MODES, ["lifecycle", "lifecycle-sub", "control"]);
    }
}
