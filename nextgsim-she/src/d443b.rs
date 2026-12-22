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
//! # Honesty labels
//! - Scaling an EAS in is the ECSP management system's business, outside
//!   TS 23.558; a signal to the sidecar stands in for it, and the EAS
//!   de-registration is all the EES sees of it.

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
