//! The demos this UE binary knows (the toggle convention, nextgsim#458).
//!
//! A demo registers its [`DemoSpec`] here **only under its own cargo feature**
//! (`demo-<key>`), so a default build registers nothing: its registry is empty,
//! any `demo.<key>` block in the config fails startup with
//! `DemoConfigError::UnknownKey`, and no demo state is ever active.
//!
//! ```rust,ignore
//! #[cfg(feature = "demo-d441a-congestion-loop")]
//! specs.push(DemoSpec { key: "d441a-congestion-loop", modes: &["baseline", "closed-loop"], requires: &[] });
//! ```

use nextgsim_demo::{DemoConfigError, DemoRegistry, DemoRuntime, DemoSpec};

/// The demos compiled into this binary.
#[allow(clippy::vec_init_then_push)] // one push per demo feature
pub fn registry() -> DemoRegistry {
    #[allow(unused_mut)]
    let mut specs: Vec<DemoSpec> = Vec::new();
    // D444A, app adaptation to a network-signalled Session-AMBR (nextgsim#477).
    #[cfg(feature = "demo-d444a-ambr-adapt")]
    specs.push(DemoSpec {
        key: nextgsim_semantic::rate_adapt::D444A_KEY,
        modes: nextgsim_semantic::rate_adapt::D444A_MODES,
        requires: &[],
    });
    // D445A, network-assisted federated learning over PDU sessions (nextgsim#480).
    #[cfg(feature = "demo-d445a-fl-t8")]
    specs.push(DemoSpec {
        key: nextgsim_fl::d445a::KEY,
        modes: nextgsim_fl::d445a::MODES,
        requires: &[],
    });
    // D445D, an FL round survives an N2 handover (nextgsim#481); extends D445A's
    // FL client, so it needs that demo active too.
    #[cfg(feature = "demo-d445d-fl-handover")]
    specs.push(DemoSpec {
        key: nextgsim_fl::d445d::KEY,
        modes: nextgsim_fl::d445d::MODES,
        requires: &[nextgsim_fl::d445a::KEY],
    });
    // D443A, EES selection on a UPF-measured comm + compute budget (nextgsim#471).
    #[cfg(feature = "demo-d443a-edge-budget")]
    specs.push(DemoSpec {
        key: nextgsim_she::d443a::KEY,
        modes: nextgsim_she::d443a::MODES,
        requires: &[],
    });
    // D443B, EAS lifecycle pushed by notification (nextgsim#472); extends
    // D443A's EEC, so it needs that demo active too.
    #[cfg(feature = "demo-d443b-eas-lifecycle")]
    specs.push(DemoSpec {
        key: nextgsim_she::d443b::KEY,
        modes: nextgsim_she::d443b::MODES,
        requires: &[nextgsim_she::d443a::KEY],
    });
    DemoRegistry::new(&specs)
}

/// Read and install the `demo:` block of the UE config text at startup. An
/// error must fail startup: the convention allows no silent fallback.
pub fn init(config_yaml: &str) -> Result<&'static DemoRuntime, DemoConfigError> {
    nextgsim_demo::init_from_yaml(config_yaml, registry())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A default build knows no demo, so a `demo.<key>` block cannot switch
    /// anything on: it fails startup instead.
    #[test]
    #[cfg(not(any(
        feature = "demo-d444a-ambr-adapt",
        feature = "demo-d445a-fl-t8",
        feature = "demo-d443a-edge-budget",
        feature = "demo-d443b-eas-lifecycle"
    )))]
    fn a_default_build_rejects_every_demo_key() {
        assert!(registry().is_empty());
        let root: serde_yaml::Value = serde_yaml::from_str(
            "demo:\n  enabled: true\n  d441a-congestion-loop:\n    enabled: true\n    mode: baseline\n",
        )
        .unwrap();
        assert!(matches!(
            DemoRuntime::from_root(&root, registry()),
            Err(DemoConfigError::UnknownKey { .. })
        ));
        // A config without the block, or with only the kill switch, is unchanged.
        for yaml in ["nci: 16\n", "demo:\n  enabled: false\n"] {
            let root: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
            let rt = DemoRuntime::from_root(&root, registry()).unwrap();
            assert!(rt.snapshot().is_empty());
        }
    }

    /// nextgsim#477: a `demo-d444a-ambr-adapt` build knows d444a-ambr-adapt with
    /// modes `semantic` and `raw`; `mode: bogus` fails startup with no fallback.
    #[test]
    #[cfg(feature = "demo-d444a-ambr-adapt")]
    fn a_d444a_build_registers_its_two_modes_and_rejects_an_unknown_one() {
        let parse = |mode: &str| {
            let root: serde_yaml::Value = serde_yaml::from_str(&format!(
                "demo:\n  enabled: true\n  d444a-ambr-adapt:\n    enabled: true\n    mode: {mode}\n"
            ))
            .unwrap();
            DemoRuntime::from_root(&root, registry())
        };
        for mode in ["semantic", "raw"] {
            assert_eq!(
                parse(mode).unwrap().mode("d444a-ambr-adapt").as_deref(),
                Some(mode)
            );
        }
        match parse("bogus") {
            Err(DemoConfigError::UnknownMode { demo, mode, .. }) => {
                assert_eq!(
                    (demo.as_str(), mode.as_str()),
                    ("d444a-ambr-adapt", "bogus")
                );
            }
            other => panic!("expected UnknownMode, got {other:?}"),
        }
        // Off: no block, or the kill switch off, activates nothing.
        for yaml in [
            "nci: 16\n",
            "demo:\n  enabled: false\n  d444a-ambr-adapt:\n    enabled: true\n    mode: semantic\n",
        ] {
            let root: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
            assert!(DemoRuntime::from_root(&root, registry())
                .unwrap()
                .snapshot()
                .is_empty());
        }
    }

    /// nextgsim#480: a `demo-d445a-fl-t8` build knows d445a-fl-t8 with modes
    /// `t8-exclusion` and `poisoned-ue`; `mode: bogus` fails startup with
    /// `UnknownMode { demo: "d445a-fl-t8", mode: "bogus" }`, and the kill switch
    /// off activates nothing.
    #[test]
    #[cfg(feature = "demo-d445a-fl-t8")]
    fn a_d445a_build_registers_its_two_modes_and_rejects_an_unknown_one() {
        let parse = |kill: bool, on: bool, mode: &str| {
            let root: serde_yaml::Value = serde_yaml::from_str(&format!(
                "demo:\n  enabled: {kill}\n  d445a-fl-t8:\n    enabled: {on}\n    mode: {mode}\n"
            ))
            .unwrap();
            DemoRuntime::from_root(&root, registry())
        };
        for mode in ["t8-exclusion", "poisoned-ue"] {
            assert_eq!(
                parse(true, true, mode)
                    .unwrap()
                    .mode("d445a-fl-t8")
                    .as_deref(),
                Some(mode)
            );
        }
        match parse(true, true, "bogus") {
            Err(DemoConfigError::UnknownMode { demo, mode, .. }) => {
                assert_eq!((demo.as_str(), mode.as_str()), ("d445a-fl-t8", "bogus"));
            }
            other => panic!("expected UnknownMode, got {other:?}"),
        }
        assert!(parse(false, true, "t8-exclusion")
            .unwrap()
            .snapshot()
            .is_empty());
        assert!(parse(true, false, "t8-exclusion")
            .unwrap()
            .snapshot()
            .is_empty());
    }

    /// nextgsim#471: a `demo-d443a-edge-budget` build knows d443a-edge-budget
    /// with modes `measured-budget` and `static` (eesd's); `mode: bogus` fails
    /// startup with `UnknownMode { demo: "d443a-edge-budget", mode: "bogus" }`;
    /// no block, the kill switch off, or the demo's flag off activate nothing.
    #[test]
    #[cfg(feature = "demo-d443a-edge-budget")]
    fn a_d443a_build_registers_its_two_modes_and_rejects_an_unknown_one_471() {
        let parse = |kill: bool, on: bool, mode: &str| {
            let root: serde_yaml::Value = serde_yaml::from_str(&format!(
                "demo:\n  enabled: {kill}\n  d443a-edge-budget:\n    enabled: {on}\n    mode: {mode}\n"
            ))
            .unwrap();
            DemoRuntime::from_root(&root, registry())
        };
        for mode in ["measured-budget", "static"] {
            assert_eq!(
                parse(true, true, mode)
                    .unwrap()
                    .mode("d443a-edge-budget")
                    .as_deref(),
                Some(mode)
            );
        }
        match parse(true, true, "bogus") {
            Err(DemoConfigError::UnknownMode { demo, mode, .. }) => {
                assert_eq!(
                    (demo.as_str(), mode.as_str()),
                    ("d443a-edge-budget", "bogus")
                );
            }
            other => panic!("expected UnknownMode, got {other:?}"),
        }
        assert!(parse(false, true, "static").unwrap().snapshot().is_empty());
        assert!(parse(true, false, "static").unwrap().snapshot().is_empty());
        let root: serde_yaml::Value = serde_yaml::from_str("nci: 16\n").unwrap();
        assert!(DemoRuntime::from_root(&root, registry())
            .unwrap()
            .snapshot()
            .is_empty());
        // The runtime switch: audited, an unknown mode refused, the mode kept.
        let rt = parse(true, true, "measured-budget").unwrap();
        assert!(rt.set_mode("d443a-edge-budget", "bogus", "nr-cli").is_err());
        assert_eq!(
            rt.mode("d443a-edge-budget").as_deref(),
            Some("measured-budget")
        );
        rt.set_mode("d443a-edge-budget", "static", "nr-cli")
            .unwrap();
        assert_eq!(rt.mode("d443a-edge-budget").as_deref(), Some("static"));
        assert!(rt.show("d443a-edge-budget").unwrap().contains("static"));
    }

    /// nextgsim#472: a `demo-d443b-eas-lifecycle` build knows
    /// d443b-eas-lifecycle with the plan's three modes, refuses
    /// `mode: bogus`, and refuses the demo without d443a-edge-budget active.
    #[test]
    #[cfg(feature = "demo-d443b-eas-lifecycle")]
    fn a_d443b_build_registers_its_modes_and_needs_d443a_472() {
        let parse = |d443a: bool, mode: &str| {
            let root: serde_yaml::Value = serde_yaml::from_str(&format!(
                "demo:\n  enabled: true\n  d443a-edge-budget:\n    enabled: {d443a}\n    \
                 mode: static\n  d443b-eas-lifecycle:\n    enabled: true\n    mode: {mode}\n"
            ))
            .unwrap();
            DemoRuntime::from_root(&root, registry())
        };
        for mode in ["lifecycle", "lifecycle-sub", "control"] {
            let rt = parse(true, mode).unwrap();
            assert_eq!(rt.mode("d443b-eas-lifecycle").as_deref(), Some(mode));
            assert_eq!(rt.mode("d443a-edge-budget").as_deref(), Some("static"));
        }
        assert!(matches!(
            parse(true, "bogus"),
            Err(DemoConfigError::UnknownMode { .. })
        ));
        assert!(parse(false, "lifecycle").is_err(), "needs d443a active");
        let rt = parse(true, "lifecycle").unwrap();
        rt.set_mode("d443b-eas-lifecycle", "control", "nr-cli")
            .unwrap();
        assert_eq!(rt.mode("d443b-eas-lifecycle").as_deref(), Some("control"));
        assert!(rt
            .set_mode("d443b-eas-lifecycle", "bogus", "nr-cli")
            .is_err());
    }

    /// nextgsim#481: a `demo-d445d-fl-handover` build knows d445d-fl-handover
    /// with its three modes, only beside an active d445a-fl-t8; `mode: bogus`
    /// and a missing D445A fail startup, and the kill switch activates neither.
    #[test]
    #[cfg(feature = "demo-d445d-fl-handover")]
    fn a_d445d_build_registers_its_modes_and_needs_d445a_481() {
        let parse = |kill: bool, d445a: bool, mode: &str| {
            let root: serde_yaml::Value = serde_yaml::from_str(&format!(
                "demo:\n  enabled: {kill}\n  d445a-fl-t8:\n    enabled: {d445a}\n    \
                 mode: t8-exclusion\n  d445d-fl-handover:\n    enabled: true\n    mode: {mode}\n"
            ))
            .unwrap();
            DemoRuntime::from_root(&root, registry())
        };
        for mode in ["handover", "no-handover", "rolling"] {
            let rt = parse(true, true, mode).unwrap();
            assert_eq!(rt.mode("d445d-fl-handover").as_deref(), Some(mode));
        }
        match parse(true, true, "bogus") {
            Err(DemoConfigError::UnknownMode { demo, mode, .. }) => {
                assert_eq!(
                    (demo.as_str(), mode.as_str()),
                    ("d445d-fl-handover", "bogus")
                );
            }
            other => panic!("expected UnknownMode, got {other:?}"),
        }
        assert!(matches!(
            parse(true, false, "handover"),
            Err(DemoConfigError::MissingDependency { .. })
        ));
        assert!(parse(false, true, "handover")
            .unwrap()
            .snapshot()
            .is_empty());
    }
}
