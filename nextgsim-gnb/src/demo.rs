//! The demos this gNB binary knows (the toggle convention, nextgsim#458).
//!
//! A demo registers its [`DemoSpec`] here **only under its own cargo feature**
//! (`demo-<key>`), so a default build registers nothing: its registry is empty,
//! any `demo.<key>` block in the config fails startup with
//! `DemoConfigError::UnknownKey`, and no demo state is ever active.
//!
//! ```rust,ignore
//! #[cfg(feature = "demo-d441a-congestion-loop")]
//! specs.push(DemoSpec { key: D441A_KEY, modes: D441A_MODES, requires: &[] });
//! ```

use nextgsim_demo::{ActiveDemos, DemoConfigError, DemoRegistry, DemoRuntime, DemoSpec};

/// D446A, load-balancing vs energy-saving agents over a booster cell (nextgsim#483).
pub const D446A_KEY: &str = "d446a-agent-conflict";
/// D446A's modes: which agent wins a `Cell:<booster>` contest.
pub const D446A_MODES: &[&str] = &["load-balancing", "energy-saving"];

/// D446B, an agent conflict resolved into one Npcf_PolicyAuthorization that
/// upfd enforces as an MBR (nextgsim#484). Registered under the
/// `demo-d446b-agent-mbr` cargo feature. It triggers no handover, so it is not
/// in [`HANDOVER_DEMOS`] and may run beside D446A on one gNB.
pub const D446B_KEY: &str = "d446b-agent-mbr";
/// D446B's modes. `arbitrated`: fair-share and premium-qos contest the UE's
/// downlink QoS flow, and the winner's MBR is requested from the PCF.
/// `no-agents`: neither agent runs and nothing is requested (the baseline).
pub const D446B_MODES: &[&str] = &["arbitrated", "no-agents"];

/// D446C, third-party agents authorised by the core (nextgsim#485). Registered
/// under the `demo-d446c-agent-oauth` cargo feature. It triggers no handover.
pub const D446C_KEY: &str = "d446c-agent-oauth";
/// D446C's modes, the ones nwdafd registers for the same key, so one `demo:` block
/// reads the same on both. nwdafd acts on them; the gNB does the same in both.
pub const D446C_MODES: &[&str] = &["granted", "deny-default"];

/// The handover-triggering demos (#467 D441D, #483 D446A, #486 D446D, #487
/// D446E). At most one of them may be active on one gNB: two would each drive
/// handovers of the same UEs and neither demo's chain would mean anything.
pub const HANDOVER_DEMOS: &[&str] = &[
    D441D_KEY,
    D446A_KEY,
    "d446d-agent-mobility",
    "d446e-agent-actuation",
    D442S_KEY,
];

/// D447A, live-state knowledge exposure (nextgsim#488). Registered under the
/// `nkef-sba` cargo feature.
pub const D447A_KEY: &str = "d447a-nkef-live";

/// D447A's modes. `on`: the RLS, N2 and SBA tees feed NKEF and a query answers
/// from them. `baseline`: today's NKEF, tees off, so nothing live is returned.
/// `internal` / `external` are per-query consumers, not modes.
pub const D447A_MODES: &[&str] = &["on", "baseline"];

/// D447F, knowledge from a live handover (nextgsim#491): what changed and what
/// the state was then. Registered under the `nkef-sba` cargo feature. It reads
/// what D447A collects, so it needs D447A in mode `on`.
pub const D447F_KEY: &str = "d447f-nkef-knowledge";

/// D447F's modes. `on`: changes are recorded. `legacy`: they are not, and only
/// the current state can be told, as with D447A alone.
pub const D447F_MODES: &[&str] = &["on", "legacy"];

/// Held by every test that reads or switches D447A's process-global mode, so a
/// test that switches it to `baseline` cannot race one that expects `on`.
#[cfg(all(test, feature = "nkef-sba"))]
pub static D447A_TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// D440B, verified OAM-style model loading with serving counters (nextgsim#463).
/// Registered under the `model-registry` cargo feature.
pub const D440B_KEY: &str = "d440b-model-verify";

/// D440B's modes. `verify`: the model is checked and activated only on a pass.
/// `fallback`: no model is activated and every prediction uses the fallback,
/// reproducing the silent-fallback state a consumer's check must catch.
pub const D440B_MODES: &[&str] = &["verify", "fallback"];

/// D440A, model-predicted paging (nextgsim#462). Registered under the
/// `demo-d440a-ai-paging` cargo feature.
pub const D440A_KEY: &str = "d440a-ai-paging";

/// D440A's modes, one per arm of the table, all on the same route seeds:
/// - `page-all`: the predictor-off arm. No recommendation, so the AMF pages the
///   registration area, exactly as with no demo.
/// - `last-served`: the Release Complete recommends this gNB alone.
/// - `ct`: the live physics baseline (the ticket's default arm): a per-axis
///   constant-velocity Kalman filter, a least-squares turn-rate fit on the
///   filtered heading, and a constant-turn arc extrapolation. Not a CT-state
///   filter.
/// - `lsq`: least-squares constant velocity (the control).
/// - `onnx`: the d440b-verified ONNX model (needs `d440b-model-verify` in mode
///   `verify`); a prediction no verified model served is labelled
///   `predictor=fallback`.
pub const D440A_MODES: &[&str] = &["page-all", "last-served", "ct", "lsq", "onnx"];

/// D441A, the RAN-fed User Data Congestion loop (nextgsim#465). Registered under
/// the `demo-d441a-congestion-loop` cargo feature.
pub const D441A_KEY: &str = "d441a-congestion-loop";

/// D441A's modes. `statistics`: export the measured cell occupancy every
/// window. `prediction`: the same, plus the 8-sample OLS prediction.
/// `no-loop`: no export (the baseline), the capacity-C queue still in place.
pub const D441A_MODES: &[&str] = &["statistics", "prediction", "no-loop"];

/// D441D, predictive N2 handover from the gNB NWDAF vs A3 (nextgsim#467).
/// Registered under the `demo-d441d-predictive-ho` cargo feature.
pub const D441D_KEY: &str = "d441d-predictive-ho";

/// D441D's modes, all on the same route and shadowing seeds:
/// - `a3`: the baseline. No predictor; the gNB acts on the UE's A3
///   MeasurementReport exactly as with no demo.
/// - `lsq`: the least-squares trajectory predictor triggers the handover; A3 is
///   evaluated in shadow and not acted on.
/// - `onnx`: the same with a d440b-verified ONNX model (needs
///   `d440b-model-verify` in mode `verify`); a prediction no verified model
///   served is labelled `predictor=fallback`.
pub const D441D_MODES: &[&str] = &["a3", "lsq", "onnx"];

/// D440C, NWDAF UE-mobility analytics steer AMF paging (nextgsim#464).
/// Registered under the `demo-d440c-nwdaf-paging` cargo feature.
pub const D440C_KEY: &str = "d440c-nwdaf-paging";

/// D440C's modes, the ones amfd registers for the same key (nextgcore#1469), so
/// one `demo:` block reads the same on every node. On the gNB each mode only
/// turns the PAGING assistance log on: what is sent is amfd's decision.
/// `ran-recommendation` is not registered on amfd until #462's amfd demo lands,
/// so it is not here either (no mode is accepted before it does what it names).
pub const D440C_MODES: &[&str] = &["nwdaf-mobility", "registration-area"];

/// D442A, the gNB as a SEN2 Sensing Entity whose detections senfd tracks
/// (nextgsim#469 S2b). Registered under the `demo-d442a-senf-tracking` cargo
/// feature; it needs the `sen2` block and `isac_enabled`.
pub const D442A_KEY: &str = "d442a-senf-tracking";

/// D442A's gNB modes. Each perturbs only what the SEN2 encoder sends, after the
/// detection stage, never the stage or the engine:
/// - `honest`: the detection stage's output as it is;
/// - `biased`: every `rangeM` 2 m long (validation's accuracy checks fail);
/// - `overconfident`: every sigma halved (the false precision reaches senfd's
///   output as a smaller ellipse).
pub const D442A_MODES: &[&str] = &["honest", "biased", "overconfident"];

/// D442S, sense-to-connect: senfd's mobility HINT for a tracked object starts
/// an N2 handover of the consenting UE the gNB links it to (nextgsim#451 S2).
/// Registered under the `demo-d442s-sense-to-connect` cargo feature; it needs
/// D442A (its Echo scene is what links a detection to a UE).
pub const D442S_KEY: &str = "d442s-sense-to-connect";

/// D442S's gNB modes, switched at runtime from the next HINT:
/// - `act`: a HINT that passes every check hands the UE over;
/// - `observe`: the same checks, logged, never a handover (the baseline).
pub const D442S_MODES: &[&str] = &["act", "observe"];

/// D443A, the edge budget (nextgsim#471). On the gNB it only puts N3 behind the
/// userspace delay relay that emulates Act 3's N3 delay (nextgsim#795).
/// Registered under the `demo-d443a-edge-budget` cargo feature.
pub const D443A_KEY: &str = "d443a-edge-budget";

/// D443A's modes, the ones eesd and the UE register for the same key, so one
/// `demo:` block reads the same on every node. The gNB does the same in both.
pub const D443A_MODES: &[&str] = &["measured-budget", "static"];

/// The demos compiled into this binary.
#[allow(clippy::vec_init_then_push)] // one push per demo feature
pub fn registry() -> DemoRegistry {
    #[allow(unused_mut)]
    let mut specs: Vec<DemoSpec> = Vec::new();
    #[cfg(feature = "demo-d446a-agent-conflict")]
    specs.push(DemoSpec {
        key: D446A_KEY,
        modes: D446A_MODES,
        requires: &[],
    });
    // Its `onnx` mode alone needs d440b, which a per-demo `requires` cannot
    // say: [`check_d440a_dependencies`] checks it.
    #[cfg(feature = "demo-d440a-ai-paging")]
    specs.push(DemoSpec {
        key: D440A_KEY,
        modes: D440A_MODES,
        requires: &[],
    });
    #[cfg(feature = "nkef-sba")]
    specs.push(DemoSpec {
        key: D447A_KEY,
        modes: D447A_MODES,
        requires: &[],
    });
    #[cfg(feature = "nkef-sba")]
    specs.push(DemoSpec {
        key: D447F_KEY,
        modes: D447F_MODES,
        requires: &[D447A_KEY],
    });
    #[cfg(feature = "model-registry")]
    specs.push(DemoSpec {
        key: D440B_KEY,
        modes: D440B_MODES,
        requires: &[],
    });
    #[cfg(feature = "demo-d441a-congestion-loop")]
    specs.push(DemoSpec {
        key: D441A_KEY,
        modes: D441A_MODES,
        requires: &[],
    });
    // Its `onnx` mode alone needs d440b, which a per-demo `requires` cannot
    // say: [`check_d441d_dependencies`] checks it.
    #[cfg(feature = "demo-d441d-predictive-ho")]
    specs.push(DemoSpec {
        key: D441D_KEY,
        modes: D441D_MODES,
        requires: &[],
    });
    #[cfg(feature = "demo-d446b-agent-mbr")]
    specs.push(DemoSpec {
        key: D446B_KEY,
        modes: D446B_MODES,
        requires: &[],
    });
    #[cfg(feature = "demo-d446c-agent-oauth")]
    specs.push(DemoSpec {
        key: D446C_KEY,
        modes: D446C_MODES,
        requires: &[],
    });
    #[cfg(feature = "demo-d440c-nwdaf-paging")]
    specs.push(DemoSpec {
        key: D440C_KEY,
        modes: D440C_MODES,
        requires: &[],
    });
    #[cfg(feature = "demo-d442a-senf-tracking")]
    specs.push(DemoSpec {
        key: D442A_KEY,
        modes: D442A_MODES,
        requires: &[],
    });
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    specs.push(DemoSpec {
        key: D442S_KEY,
        modes: D442S_MODES,
        requires: &[D442A_KEY],
    });
    #[cfg(feature = "demo-d443a-edge-budget")]
    specs.push(DemoSpec {
        key: D443A_KEY,
        modes: D443A_MODES,
        requires: &[],
    });
    DemoRegistry::new(&specs)
}

/// A gNB demo block that cannot start.
#[derive(Debug, thiserror::Error)]
pub enum GnbDemoError {
    /// The block itself is invalid (unknown key or mode, malformed).
    #[error(transparent)]
    Config(#[from] DemoConfigError),
    /// Two handover-triggering demos are active on this gNB.
    #[error("HandoverDemoConflict: demos {first} and {second} both trigger handovers; enable one per gNB")]
    HandoverDemoConflict {
        /// One of them.
        first: String,
        /// The other.
        second: String,
    },
    /// D440A is active but the gNB config cannot run it.
    #[error("demo d440a-ai-paging cannot start: {0}")]
    D440a(String),
    /// D441D is active but the gNB config cannot run it.
    #[error("demo d441d-predictive-ho cannot start: {0}")]
    D441d(String),
    /// D442A is active but the gNB config cannot run it.
    #[error("demo d442a-senf-tracking cannot start: {0}")]
    D442a(String),
    /// D442S is active but the gNB config cannot run it.
    #[error("demo d442s-sense-to-connect cannot start: {0}")]
    D442s(String),
    /// D443A is active but the gNB config cannot run it.
    #[error("demo d443a-edge-budget cannot start: {0}")]
    D443a(String),
    /// D447F is active but the gNB config cannot run it.
    #[error("demo d447f-nkef-knowledge cannot start: {0}")]
    D447f(String),
    /// D446B is active but the gNB config cannot run it.
    #[error("demo d446b-agent-mbr cannot start: {0}")]
    D446b(String),
    /// D446C is active but the gNB config cannot run it.
    #[error("demo d446c-agent-oauth cannot start: {0}")]
    D446c(String),
}

/// D440A's `onnx` mode needs `d440b-model-verify` active in mode `verify` on
/// the same gNB (nextgsim#462): the model it predicts with must be one the
/// d440b checks verified. Startup fails otherwise.
pub fn check_d440a_dependencies(active: &ActiveDemos) -> Result<(), GnbDemoError> {
    if active.mode(D440A_KEY) == Some("onnx") && active.mode(D440B_KEY) != Some("verify") {
        return Err(GnbDemoError::Config(DemoConfigError::MissingDependency {
            demo: D440A_KEY.to_string(),
            requires: format!("{D440B_KEY} (mode verify)"),
        }));
    }
    Ok(())
}

/// D441D's `onnx` mode needs `d440b-model-verify` active in mode `verify` on
/// the same gNB (nextgsim#467): the model it predicts with must be one the
/// d440b checks verified. Startup fails otherwise.
pub fn check_d441d_dependencies(active: &ActiveDemos) -> Result<(), GnbDemoError> {
    if active.mode(D441D_KEY) == Some("onnx") && active.mode(D440B_KEY) != Some("verify") {
        return Err(GnbDemoError::Config(DemoConfigError::MissingDependency {
            demo: D441D_KEY.to_string(),
            requires: format!("{D440B_KEY} (mode verify)"),
        }));
    }
    Ok(())
}

/// D447F reads the facts D447A's mode `on` collects (nextgsim#491), so it needs
/// that mode, at startup and through every switch of either side.
pub fn check_d447f_dependencies(active: &ActiveDemos) -> Result<(), GnbDemoError> {
    if active.is_active(D447F_KEY) && active.mode(D447A_KEY) != Some("on") {
        return Err(GnbDemoError::Config(DemoConfigError::MissingDependency {
            demo: D447F_KEY.to_string(),
            requires: format!("{D447A_KEY} (mode on)"),
        }));
    }
    Ok(())
}

/// What D447F needs of the gNB config: the NKEF task, a history that can hold
/// something, and consumers that may be granted what they are. Checked once, at startup.
fn d447f_check_config(config: &nextgsim_common::config::GnbConfig) -> Result<(), GnbDemoError> {
    let nkef = &config.nkef_live;
    if !config.nkef_enabled {
        return Err(GnbDemoError::D447f("nkef_enabled is false".to_string()));
    }
    if nkef.history_max == 0
        || nkef.history_subjects_max == 0
        || nkef.congestion_debounce_windows == 0
    {
        return Err(GnbDemoError::D447f(
            "nkef_live.history_max, history_subjects_max and congestion_debounce_windows must be \
             at least 1"
                .to_string(),
        ));
    }
    #[cfg(feature = "nextgsim-nkef")]
    crate::nkef::live::catalogue(nkef).map_err(GnbDemoError::D447f)?;
    Ok(())
}

/// Fails when more than one of [`HANDOVER_DEMOS`] is active.
pub fn check_handover_demo_exclusive(active: &ActiveDemos) -> Result<(), GnbDemoError> {
    let mut on = HANDOVER_DEMOS.iter().filter(|k| active.is_active(k));
    match (on.next(), on.next()) {
        (Some(a), Some(b)) => Err(GnbDemoError::HandoverDemoConflict {
            first: (*a).to_string(),
            second: (*b).to_string(),
        }),
        _ => Ok(()),
    }
}

/// The checks a demo state must pass, at startup and on every runtime `nr-cli
/// ... demo <key> set mode=` (nextgsim#537), against the gNB config:
/// - at most one handover-triggering demo;
/// - D440A's and D441D's `onnx` need d440b-model-verify in `verify`, which a
///   switch of either side can break;
/// - D447F needs d447a-nkef-live in `on`;
/// - D440A's per-mode config needs ([`d440a_check_config`]): a predictor mode
///   needs the NWDAF task and a paging grid, which `page-all` does not.
///
/// D441D's config needs are the same in every mode and are checked once at
/// startup ([`d441d_startup`]), so a mode switch cannot invalidate them.
pub fn check_demo_state(
    config: &nextgsim_common::config::GnbConfig,
    state: &ActiveDemos,
) -> Result<(), GnbDemoError> {
    check_handover_demo_exclusive(state)?;
    check_d440a_dependencies(state)?;
    check_d441d_dependencies(state)?;
    check_d447f_dependencies(state)?;
    d440a_check_config(config, state.mode(D440A_KEY))?;
    Ok(())
}

/// The demo state for the gNB config text, with the startup checks run and
/// [`check_demo_state`] registered for every runtime switch (nextgsim#537).
/// `config` is the same config, parsed.
pub fn runtime(
    config_yaml: &str,
    config: &nextgsim_common::config::GnbConfig,
) -> Result<DemoRuntime, GnbDemoError> {
    let root: serde_yaml::Value =
        serde_yaml::from_str(config_yaml).map_err(|e| DemoConfigError::Malformed {
            detail: format!("config is not valid YAML: {e}"),
        })?;
    let runtime = DemoRuntime::from_root(&root, registry())?;
    let state = runtime.snapshot();
    check_handover_demo_exclusive(&state)?;
    check_d440a_dependencies(&state)?;
    check_d441d_dependencies(&state)?;
    check_d447f_dependencies(&state)?;
    if state.is_active(D447F_KEY) {
        d447f_check_config(config)?;
    }
    // D440A's config part stays in `d440a_startup`, which also logs its line.
    let config = config.clone();
    Ok(runtime
        .with_check(Box::new(move |s| check_d446c_mode_kept(&state, s)))
        .with_check(Box::new(move |state: &ActiveDemos| {
            check_demo_state(&config, state).map_err(|e| e.to_string())
        })))
}

/// Read and install the `demo:` block of the gNB config text at startup. An
/// error must fail startup: the convention allows no silent fallback. `config`
/// is the same config, parsed; runtime mode switches are checked against it.
pub fn init(
    config_yaml: &str,
    config: &nextgsim_common::config::GnbConfig,
) -> Result<&'static DemoRuntime, GnbDemoError> {
    nextgsim_demo::install(runtime(config_yaml, config)?)
        .map_err(|_| GnbDemoError::Config(DemoConfigError::AlreadyInstalled))
}

/// Whether D440A is active in this process (its feature compiled in, and both
/// gates on). Always false in a build without `demo-d440a-ai-paging`.
pub fn d440a_active() -> bool {
    cfg!(feature = "demo-d440a-ai-paging") && nextgsim_demo::active_mode(D440A_KEY).is_some()
}

/// What D440A needs of the gNB config in `mode`, and the startup line it logs
/// (nextgsim#462). A predictor mode needs the NWDAF task (`nwdaf_enabled`),
/// which holds the heartbeat history, and a non-empty `paging_grid` to name a
/// next gNB from. `page-all` needs neither. `Ok(None)` when the demo is off.
pub fn d440a_check_config(
    config: &nextgsim_common::config::GnbConfig,
    mode: Option<&str>,
) -> Result<Option<String>, GnbDemoError> {
    let Some(mode) = mode else {
        return Ok(None);
    };
    if mode != "page-all" {
        if !config.nwdaf_enabled {
            return Err(GnbDemoError::D440a(format!(
                "mode {mode} needs nwdaf_enabled: true (the predictor runs in the NWDAF task)"
            )));
        }
        if config.paging_grid.is_empty() {
            return Err(GnbDemoError::D440a(format!(
                "mode {mode} needs a paging_grid: a recommendation names a neighbour from it"
            )));
        }
    }
    let cells: Vec<String> = config
        .paging_grid
        .iter()
        .map(|e| {
            format!(
                "gNB {:#x} cell {:#x} at ({}, {}, {})",
                e.gnb_id(config.gnb_id_length),
                e.nci,
                e.position.x,
                e.position.y,
                e.position.z
            )
        })
        .collect();
    let horizon = if mode == "page-all" {
        String::new()
    } else {
        format!(", mode {mode}, horizon {} ms", D440A_HORIZON_MS)
    };
    Ok(Some(format!(
        "paging grid: this gNB {:#x} at ({}, {}, {}), {} neighbour cell(s): [{}]{horizon}",
        config.gnb_id(),
        config.sim_position.x,
        config.sim_position.y,
        config.sim_position.z,
        cells.len(),
        cells.join(", ")
    )))
}

/// The prediction horizon the startup line reports (the predictor's own
/// constant, `nwdaf::d440a::HORIZON_MS`, in a D440A build).
#[cfg(feature = "demo-d440a-ai-paging")]
const D440A_HORIZON_MS: u32 = crate::nwdaf::d440a::HORIZON_MS;
#[cfg(not(feature = "demo-d440a-ai-paging"))]
const D440A_HORIZON_MS: u32 = 0;

/// D440A's startup check and line, against the installed demo state
/// (nextgsim#462). An error fails startup. Silent and `Ok` when the demo is
/// off, so a default run logs nothing new.
pub fn d440a_startup(config: &nextgsim_common::config::GnbConfig) -> Result<(), GnbDemoError> {
    if !d440a_active() {
        return Ok(());
    }
    if let Some(line) =
        d440a_check_config(config, nextgsim_demo::active_mode(D440A_KEY).as_deref())?
    {
        nextgsim_demo::demo_log!(info, D440A_KEY, "{line}");
    }
    Ok(())
}

/// Whether D441D is active in this process (its feature compiled in, and both
/// gates on). Always false in a build without `demo-d441d-predictive-ho`.
pub fn d441d_active() -> bool {
    cfg!(feature = "demo-d441d-predictive-ho") && nextgsim_demo::active_mode(D441D_KEY).is_some()
}

/// What D441D needs of the gNB config, and the startup line it logs
/// (nextgsim#467): the NWDAF task on, and at least one positioned handover
/// neighbour. `Ok(None)` when the demo is not active.
#[cfg(feature = "demo-d441d-predictive-ho")]
pub fn d441d_check_config(
    config: &nextgsim_common::config::GnbConfig,
    mode: Option<&str>,
) -> Result<Option<String>, GnbDemoError> {
    use crate::nwdaf::d441d;
    let Some(mode) = mode else {
        return Ok(None);
    };
    if !config.nwdaf_enabled {
        return Err(GnbDemoError::D441d(
            "nwdaf_enabled is false: the predictor and the shadow A3 run in the NWDAF task".into(),
        ));
    }
    d441d::Engine::from_config(config).map_err(GnbDemoError::D441d)?;
    let cells: Vec<String> = config
        .handover_neighbours
        .iter()
        .filter_map(|n| {
            n.position
                .map(|p| format!("cell {:#x} at ({}, {}, {})", n.nci, p.x, p.y, p.z))
        })
        .collect();
    let s = config.shadowing;
    Ok(Some(format!(
        "predictive handover mode={mode}: this cell {:#x} at ({}, {}, {}), {} positioned \
         neighbour(s): [{}]; A3 margin a3-Offset {} dB + hysteresis {} dB for {} ms; \
         horizon {} ms, dwell {} ms, at most {} attempt(s) {} ms apart; shadowing sigma {} \
         dB seed {} decorrelation {} m",
        config.nci,
        config.sim_position.x,
        config.sim_position.y,
        config.sim_position.z,
        cells.len(),
        cells.join(", "),
        config.cho_a3_offset_db,
        config.cho_hysteresis_db,
        d441d::A3_TTT_MS,
        d441d::HORIZON_MS,
        d441d::MIN_DWELL_MS,
        d441d::MAX_ATTEMPTS,
        d441d::RETRY_AFTER_MS,
        s.sigma_db,
        s.seed,
        s.decorrelation_m
    )))
}

/// D441D's startup check and line, against the installed demo state. An error
/// fails startup. Silent and `Ok` when the demo is off.
pub fn d441d_startup(config: &nextgsim_common::config::GnbConfig) -> Result<(), GnbDemoError> {
    #[cfg(feature = "demo-d441d-predictive-ho")]
    if let Some(line) =
        d441d_check_config(config, nextgsim_demo::active_mode(D441D_KEY).as_deref())?
    {
        nextgsim_demo::demo_log!(info, D441D_KEY, "{line}");
    }
    #[cfg(not(feature = "demo-d441d-predictive-ho"))]
    let _ = config;
    Ok(())
}

/// Whether D442A is active in `demo` (its feature compiled in, and both gates
/// on). Always false in a build without `demo-d442a-senf-tracking`.
pub fn d442a_active_in(demo: Option<&nextgsim_demo::DemoRuntime>) -> bool {
    cfg!(feature = "demo-d442a-senf-tracking") && demo.is_some_and(|d| d.mode(D442A_KEY).is_some())
}

/// What D442A needs of the gNB config, and the startup line it logs
/// (nextgsim#469 S2b): `isac_enabled` (the Echo goes to the ISAC task) and a
/// `sen2` block (the SEN2 client that senses the Echo scene) whose
/// `position_enu_m` is the gNB's `sim_position`, the demo's ENU frame being
/// the simulator's (e = x, n = y, u = z). The needs are
/// the same in every mode, so a runtime switch cannot break them. `Ok(None)`
/// when the demo is not active.
pub fn d442a_check_config(
    config: &nextgsim_common::config::GnbConfig,
    mode: Option<&str>,
) -> Result<Option<String>, GnbDemoError> {
    let Some(mode) = mode else {
        return Ok(None);
    };
    if !config.isac_enabled {
        return Err(GnbDemoError::D442a(
            "isac_enabled is false: the Echo scene is fed through the ISAC task".into(),
        ));
    }
    let Some(sen2) = &config.sen2 else {
        return Err(GnbDemoError::D442a(
            "no sen2 block: the SEN2 client is what senses the Echo scene".into(),
        ));
    };
    // The deployment's ENU frame is the simulator's (e = x, n = y, u = z, one
    // origin; #469): the SenE must sense from where the gNB stands, or truth
    // and tracks disagree by the difference. Compared exactly, after the
    // whole-metre sim_position is converted to f64: both come from the same
    // config, so any difference is a config error, not rounding.
    let p = config.sim_position;
    let sim = [f64::from(p.x), f64::from(p.y), f64::from(p.z)];
    if sen2.position_enu_m != sim {
        return Err(GnbDemoError::D442a(format!(
            "sen2.position_enu_m {:?} is not sim_position ({}, {}, {}): the demo's ENU frame is the \
             simulator's, so the SenE must sense from the gNB's own position",
            sen2.position_enu_m, p.x, p.y, p.z
        )));
    }
    let m = &sen2.model;
    let [e, n, u] = sen2.position_enu_m;
    Ok(Some(format!(
        "SEN2 sensing mode={mode}: sene={} at ({e}, {n}, {u}) range {} m; sigma range {} m \
         az {} deg el {} deg doppler {} m/s; pd {} fa_rate {} ghost_rate {} ghost_extra_range {} \
         m; seed {} xor nci {:#x}",
        sen2.sene_id,
        sen2.sensing_range_m,
        m.sigma_range_m,
        m.sigma_az_deg,
        m.sigma_el_deg,
        m.sigma_doppler_mps,
        m.pd,
        m.fa_rate,
        m.ghost_rate,
        m.ghost_extra_range_m,
        sen2.seed,
        config.nci
    )))
}

/// D442A's startup check and line, against the installed demo state. An error
/// fails startup. Silent and `Ok` when the demo is off.
pub fn d442a_startup(config: &nextgsim_common::config::GnbConfig) -> Result<(), GnbDemoError> {
    if let Some(line) =
        d442a_check_config(config, nextgsim_demo::active_mode(D442A_KEY).as_deref())?
    {
        nextgsim_demo::demo_log!(info, D442A_KEY, "{line}");
    }
    Ok(())
}

/// Whether D442S is active in `demo` (its feature compiled in, and both gates
/// on). Always false in a build without `demo-d442s-sense-to-connect`.
pub fn d442s_active_in(demo: Option<&nextgsim_demo::DemoRuntime>) -> bool {
    cfg!(feature = "demo-d442s-sense-to-connect")
        && demo.is_some_and(|d| d.mode(D442S_KEY).is_some())
}

/// Whether D442S is active in this process.
pub fn d442s_active() -> bool {
    d442s_active_in(nextgsim_demo::installed())
}

/// What D442S needs of the gNB config beyond D442A's, and the startup line it
/// logs (nextgsim#451 S2): a `handover_neighbours` entry, since a HINT names
/// the next SenE by its NCI and only a configured neighbour can be handed over
/// to. `sen2.link_consent` is optional (every UE then defaults to no consent).
/// The needs are the same in both modes. `Ok(None)` when the demo is not
/// active.
#[cfg(feature = "demo-d442s-sense-to-connect")]
pub fn d442s_check_config(
    config: &nextgsim_common::config::GnbConfig,
    mode: Option<&str>,
) -> Result<Option<String>, GnbDemoError> {
    let Some(mode) = mode else {
        return Ok(None);
    };
    if config.handover_neighbours.is_empty() {
        return Err(GnbDemoError::D442s(
            "no handover_neighbours: a HINT names the next SenE by its NCI, and only a \
             configured neighbour can be handed over to"
                .into(),
        ));
    }
    let consent = config
        .sen2
        .as_ref()
        .and_then(|s| s.link_consent)
        .unwrap_or_default();
    let neighbours: Vec<String> = config
        .handover_neighbours
        .iter()
        .map(|n| format!("{:#x}", n.nci & 0xF_FFFF_FFFF))
        .collect();
    Ok(Some(format!(
        "sense-to-connect mode={mode}: lead {} ms, late cap {} ms, hold-off {} ms, consent \
         default {}, neighbours [{}]",
        crate::sensing_hints::LEAD_MS,
        crate::sensing_hints::LATE_CAP_MS,
        crate::sensing_hints::HOLD_OFF.as_millis(),
        if consent.default { "on" } else { "off" },
        neighbours.join(",")
    )))
}

/// D442S's startup check and line, against the installed demo state. An error
/// fails startup. Silent and `Ok` when the demo is off.
pub fn d442s_startup(config: &nextgsim_common::config::GnbConfig) -> Result<(), GnbDemoError> {
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    if let Some(line) =
        d442s_check_config(config, nextgsim_demo::active_mode(D442S_KEY).as_deref())?
    {
        nextgsim_demo::demo_log!(info, D442S_KEY, "{line}");
    }
    #[cfg(not(feature = "demo-d442s-sense-to-connect"))]
    let _ = config;
    Ok(())
}

/// The relay D443A puts the gNB's N3 behind (nextgsim#795), `None` when the
/// demo is not active in `demo`, whatever the config says.
///
/// The `n3_relay` block is required, so that a demo run cannot go on without the
/// path its Act 3 delays, and both its addresses are loopback: a socket bound
/// there can reach nothing but the relay, so no G-PDU passes it by.
pub fn d443a_n3_relay_in(
    demo: Option<&DemoRuntime>,
    config: &nextgsim_common::config::GnbConfig,
) -> Result<Option<nextgsim_common::config::N3RelayConfig>, GnbDemoError> {
    if !cfg!(feature = "demo-d443a-edge-budget") || demo.is_none_or(|d| d.mode(D443A_KEY).is_none())
    {
        return Ok(None);
    }
    let err = |m: String| Err(GnbDemoError::D443a(m));
    let Some(relay) = config.n3_relay else {
        return err("no n3_relay block: Act 3's N3 delay is a relay's".into());
    };
    if !relay.bind_ip.is_loopback() || !relay.uplink.ip().is_loopback() {
        return err(format!(
            "n3_relay: bind_ip {} and uplink {} must both be loopback addresses",
            relay.bind_ip, relay.uplink
        ));
    }
    if relay.uplink.port() == 0 || relay.bind_ip.is_ipv4() != relay.uplink.is_ipv4() {
        return err(format!(
            "n3_relay: uplink {} needs a port and bind_ip {}'s address family",
            relay.uplink, relay.bind_ip
        ));
    }
    if relay.uplink == std::net::SocketAddr::new(relay.bind_ip, crate::gtp::GTP_U_PORT) {
        return err(format!(
            "n3_relay: uplink {} is the gNB's own socket",
            relay.uplink
        ));
    }
    if config.gtp_ip == relay.bind_ip {
        return err(format!(
            "n3_relay: bind_ip {} is gtp_ip, which the relay listens on",
            relay.bind_ip
        ));
    }
    // Path supervision is per UPF address, and an Echo Response would come from
    // the relay's: every path would be declared down.
    if config.gtpu_echo_period_secs != 0 {
        return err("n3_relay: gtpu_echo_period_secs must be 0 behind the relay".into());
    }
    Ok(Some(relay))
}

/// [`d443a_n3_relay_in`] against the installed demo state.
pub fn d443a_n3_relay(
    config: &nextgsim_common::config::GnbConfig,
) -> Result<Option<nextgsim_common::config::N3RelayConfig>, GnbDemoError> {
    d443a_n3_relay_in(nextgsim_demo::installed(), config)
}

/// D443A's startup check and line, against the installed demo state. An error
/// fails startup. Silent and `Ok` when the demo is off.
pub fn d443a_startup(config: &nextgsim_common::config::GnbConfig) -> Result<(), GnbDemoError> {
    if let Some(relay) = d443a_n3_relay(config)? {
        nextgsim_demo::demo_log!(
            info,
            D443A_KEY,
            "N3 behind a userspace relay: bound to {}:{}, uplink to {}; announced address {}",
            relay.bind_ip,
            crate::gtp::GTP_U_PORT,
            relay.uplink,
            config.n3_address()
        );
    }
    Ok(())
}

/// D440C's gNB line for a PAGING's Assistance Data for Paging (nextgsim#464):
/// `PAGING assistance: cells=[0x20,0x10] attempt 1/5 next-scope=changed`.
///
/// Cells are NR Cell Identities in the order received (the most recently
/// visited first, TS 38.413 §9.3.1.71), an E-UTRA cell as `eutra:0x..`; `cells=[]`
/// when the IE carries only the Paging Attempt Information. `attempt -` when it
/// carries none, and no `next-scope=` when the AMF signalled none (its last
/// attempt). The PLMN is not printed: amfd lists only cells of its own PLMN.
#[cfg(feature = "demo-d440c-nwdaf-paging")]
pub fn d440c_assistance_line(
    assistance: &nextgsim_ngap::procedures::paging::AssistanceDataForPagingValue,
) -> String {
    use nextgsim_ngap::procedures::paging::{NextPagingAreaScopeValue, RecommendedCellCgi};
    let cells: Vec<String> = assistance
        .recommended_cells
        .iter()
        .map(|c| match &c.cgi {
            RecommendedCellCgi::Nr {
                nr_cell_identity, ..
            } => format!("{nr_cell_identity:#x}"),
            RecommendedCellCgi::Eutra {
                eutra_cell_identity,
                ..
            } => format!("eutra:{eutra_cell_identity:#x}"),
        })
        .collect();
    let attempt = match &assistance.paging_attempt_information {
        None => "attempt -".to_string(),
        Some(pai) => {
            let scope = match pai.next_paging_area_scope {
                None => "",
                Some(NextPagingAreaScopeValue::Same) => " next-scope=same",
                Some(NextPagingAreaScopeValue::Changed) => " next-scope=changed",
            };
            format!(
                "attempt {}/{}{scope}",
                pai.paging_attempt_count, pai.intended_number_of_paging_attempts
            )
        }
    };
    format!("PAGING assistance: cells=[{}] {attempt}", cells.join(","))
}

/// What D446B needs of the gNB config, and the startup line it logs
/// (nextgsim#484). The same in every mode, so a runtime switch cannot
/// invalidate it. `Ok(None)` when the demo is off.
///
/// - The Agent task runs (`agent_enabled`).
/// - A `fair-share` and a `premium-qos` agent, each with a `mar_bw_dl` that
///   [`bit_rate_bps`](nextgsim_common::config::bit_rate_bps) reads as above zero
///   (an MBR of 0 would black-hole the flow).
/// - A `policy_authorization:` block with an `http://` PCF (h2c; this demo
///   configures no TLS), a `notif_uri`, and a downlink flow description
///   (`permit out ...`; a `permit in` names the uplink).
pub fn d446b_check_config(
    config: &nextgsim_common::config::GnbConfig,
    mode: Option<&str>,
) -> Result<Option<String>, GnbDemoError> {
    use nextgsim_common::config::{bit_rate_bps, AgentRuleKind};
    let Some(mode) = mode else {
        return Ok(None);
    };
    let err = |m: String| GnbDemoError::D446b(m);
    if !config.agent_enabled {
        return Err(err(
            "agent_enabled is false: the agents run in the Agent task".into(),
        ));
    }
    let agent = |kind: AgentRuleKind, name: &str| {
        let a = config
            .agents
            .iter()
            .find(|a| a.kind == kind)
            .ok_or_else(|| err(format!("agents: no {name} agent")))?;
        let rate = a
            .mar_bw_dl
            .as_deref()
            .ok_or_else(|| err(format!("agents[{}].mar_bw_dl is required", a.id)))?;
        bit_rate_bps(rate).map_err(|e| err(format!("agents[{}].mar_bw_dl: {e}", a.id)))?;
        Ok::<_, GnbDemoError>((a.id.clone(), a.priority(), rate.to_string()))
    };
    let fair = agent(AgentRuleKind::FairShare, "fair-share")?;
    let premium = agent(AgentRuleKind::PremiumQos, "premium-qos")?;
    let pa = config.policy_authorization.as_ref().ok_or_else(|| {
        err("policy_authorization: is required (the PCF the decision goes to)".into())
    })?;
    match pa.pcf_uri.strip_prefix("http://") {
        Some(rest) if !rest.is_empty() && !rest.starts_with('/') => {}
        _ => {
            return Err(err(format!(
                "policy_authorization.pcf_uri {:?}: an http:// URI with a host (h2c)",
                pa.pcf_uri
            )))
        }
    }
    if pa.notif_uri.trim().is_empty() {
        return Err(err("policy_authorization.notif_uri is empty".into()));
    }
    if !pa.flow_description.starts_with("permit out ") {
        return Err(err(format!(
            "policy_authorization.flow_description {:?}: a downlink \"permit out ...\" \
             IPFilterRule (TS 29.214 Flow-Description) is required",
            pa.flow_description
        )));
    }
    Ok(Some(format!(
        "agent MBR mode={mode}: {} (fair-share, priority {}, marBwDl {}) vs {} (premium-qos, \
         priority {}, marBwDl {}) on QosFlow:ue:{}/dl; PCF {}; UE address from config; \
         notifUri {} (not served); UE match by served-any, not by ue_ipv4; the app session is \
         not deleted when the demo stops",
        fair.0,
        fair.1,
        fair.2,
        premium.0,
        premium.1,
        premium.2,
        pa.ue_ipv4,
        pa.pcf_uri,
        pa.notif_uri
    )))
}

/// D446B's startup check and line, against the installed demo state. An error
/// fails startup. Silent and `Ok` when the demo is off.
pub fn d446b_startup(config: &nextgsim_common::config::GnbConfig) -> Result<(), GnbDemoError> {
    #[cfg(feature = "demo-d446b-agent-mbr")]
    if let Some(line) =
        d446b_check_config(config, nextgsim_demo::active_mode(D446B_KEY).as_deref())?
    {
        nextgsim_demo::demo_log!(info, D446B_KEY, "{line}");
    }
    #[cfg(not(feature = "demo-d446b-agent-mbr"))]
    let _ = config;
    Ok(())
}

/// What D446C needs of the gNB config, and the startup line it logs
/// (nextgsim#485): the Agent task, and an `agent_oauth` block with a usable NRF
/// and agents. `Ok(None)` when the demo is not active.
pub fn d446c_check_config(
    config: &nextgsim_common::config::GnbConfig,
    mode: Option<&str>,
) -> Result<Option<String>, GnbDemoError> {
    use nextgsim_common::config::OauthAgentBehaviour;
    let Some(mode) = mode else {
        return Ok(None);
    };
    if !config.agent_enabled {
        return Err(GnbDemoError::D446c(
            "agent_enabled is false: the agents run in the Agent task".into(),
        ));
    }
    let oauth = config.agent_oauth.as_ref().ok_or_else(|| {
        GnbDemoError::D446c("agent_oauth: is required (the NRF and the agents)".into())
    })?;
    oauth
        .validate()
        .map_err(|e| GnbDemoError::D446c(format!("agent_oauth.{e}")))?;
    let agents: Vec<String> = oauth
        .agents
        .iter()
        .map(|a| {
            let how = match a.behaviour {
                OauthAgentBehaviour::ClientCredentials => "client-credentials",
                OauthAgentBehaviour::ForgedBearer => "forged-bearer",
            };
            format!("{} ({how}, {})", a.id, a.nf_instance_id)
        })
        .collect();
    Ok(Some(format!(
        "agents mode={mode} (held by nwdafd: what the NRF grants does not depend on this gNB): \
         [{}]; NRF {}; the agents run in the gNB process as stand-ins for third parties",
        agents.join(", "),
        oauth.nrf_uri
    )))
}

/// D446C's startup check and line, against the installed demo state. Also loads
/// each agent's keys and publishes its public one, so an unusable file fails
/// startup. Silent and `Ok` when the demo is off.
pub fn d446c_startup(config: &nextgsim_common::config::GnbConfig) -> Result<(), GnbDemoError> {
    #[cfg(feature = "demo-d446c-agent-oauth")]
    if let Some(line) =
        d446c_check_config(config, nextgsim_demo::active_mode(D446C_KEY).as_deref())?
    {
        if let Some(oauth) = &config.agent_oauth {
            crate::agent::d446c::Agents::from_config(oauth).map_err(GnbDemoError::D446c)?;
        }
        nextgsim_demo::demo_log!(info, D446C_KEY, "{line}");
    }
    #[cfg(not(feature = "demo-d446c-agent-oauth"))]
    let _ = config;
    Ok(())
}

/// D446C's mode is nwdafd's: it registers the grants when it starts. A switch on
/// the gNB would change nothing but what the gNB says, so it is refused.
fn check_d446c_mode_kept(startup: &ActiveDemos, state: &ActiveDemos) -> Result<(), String> {
    if state.mode(D446C_KEY) == startup.mode(D446C_KEY) {
        return Ok(());
    }
    Err("the mode is held by nwdafd (its config, read when it starts)".into())
}

/// Whether D446A is active in this process (its feature compiled in, and both
/// gates on). Always false in a build without `demo-d446a-agent-conflict`.
pub fn d446a_active() -> bool {
    cfg!(feature = "demo-d446a-agent-conflict") && nextgsim_demo::active_mode(D446A_KEY).is_some()
}

/// A D442A runtime of its own for a test: the kill switch `on`, the key
/// enabled in `mode`.
#[cfg(all(test, feature = "demo-d442a-senf-tracking"))]
pub(crate) fn d442a_test_runtime(on: bool, mode: &str) -> &'static DemoRuntime {
    let yaml =
        format!("demo:\n  enabled: {on}\n  {D442A_KEY}:\n    enabled: true\n    mode: {mode}\n");
    let rt = DemoRuntime::from_root(&serde_yaml::from_str(&yaml).unwrap(), registry()).unwrap();
    Box::leak(Box::new(rt))
}

/// A D442S runtime of its own for a test: both gates on, D442A honest and
/// D442S in `mode`.
#[cfg(all(test, feature = "demo-d442s-sense-to-connect"))]
pub(crate) fn d442s_test_runtime(mode: &str) -> &'static DemoRuntime {
    let yaml = format!(
        "demo:\n  enabled: true\n  {D442A_KEY}:\n    enabled: true\n    mode: honest\n  \
         {D442S_KEY}:\n    enabled: true\n    mode: {mode}\n"
    );
    let rt = DemoRuntime::from_root(&serde_yaml::from_str(&yaml).unwrap(), registry()).unwrap();
    Box::leak(Box::new(rt))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// nextgsim#795: a D443A build knows the key in both modes, and a build
    /// without it fails startup on the block.
    #[test]
    fn d443a_is_registered_only_in_its_build() {
        for mode in D443A_MODES {
            let root = serde_yaml::from_str(&format!(
                "demo:\n  enabled: true\n  {D443A_KEY}:\n    enabled: true\n    mode: {mode}\n"
            ))
            .unwrap();
            assert_eq!(
                DemoRuntime::from_root(&root, registry()).is_ok(),
                cfg!(feature = "demo-d443a-edge-budget")
            );
        }
    }

    /// nextgsim#795: the relay is used only with both gates on; then a block
    /// that would let N3 pass the relay by, or that cannot work, is refused.
    #[cfg(feature = "demo-d443a-edge-budget")]
    #[test]
    fn d443a_n3_relay_needs_the_demo_and_a_loopback_relay() {
        use nextgsim_common::config::{GnbConfig, N3RelayConfig};
        let demo = |kill: bool, on: bool| {
            let yaml = format!(
                "demo:\n  enabled: {kill}\n  {D443A_KEY}:\n    enabled: {on}\n    mode: static\n"
            );
            DemoRuntime::from_root(&serde_yaml::from_str(&yaml).unwrap(), registry()).unwrap()
        };
        let relay = |bind: &str, uplink: &str| N3RelayConfig {
            bind_ip: bind.parse().unwrap(),
            uplink: uplink.parse().unwrap(),
        };
        let good = relay("127.0.0.1", "127.0.0.1:2153");
        let config = |r: Option<N3RelayConfig>| GnbConfig {
            gtp_ip: "10.0.0.5".parse().unwrap(),
            n3_relay: r,
            ..Default::default()
        };
        let on = demo(true, true);
        assert_eq!(
            d443a_n3_relay_in(Some(&on), &config(Some(good))).unwrap(),
            Some(good)
        );
        for off in [None, Some(&demo(false, true)), Some(&demo(true, false))] {
            assert_eq!(d443a_n3_relay_in(off, &config(Some(good))).unwrap(), None);
            assert_eq!(d443a_n3_relay_in(off, &config(None)).unwrap(), None);
        }
        let refused = |c: &GnbConfig, why: &str| {
            let e = d443a_n3_relay_in(Some(&on), c).unwrap_err().to_string();
            assert!(e.contains(why), "{e}");
        };
        refused(&config(None), "no n3_relay block");
        for (bind, uplink, why) in [
            ("10.0.0.5", "127.0.0.1:2153", "loopback"),
            ("127.0.0.1", "10.0.0.9:2152", "loopback"),
            ("127.0.0.1", "127.0.0.1:0", "needs a port"),
            ("127.0.0.1", "[::1]:2153", "address family"),
            ("127.0.0.1", "127.0.0.1:2152", "own socket"),
        ] {
            refused(&config(Some(relay(bind, uplink))), why);
        }
        let mut c = config(Some(good));
        c.gtp_ip = good.bind_ip;
        refused(&c, "is gtp_ip");
        let mut c = config(Some(good));
        c.gtpu_echo_period_secs = 5;
        refused(&c, "gtpu_echo_period_secs");
    }

    /// nextgsim#469 S2b: a D442A build knows d442a-senf-tracking with its
    /// three modes; a default build does not, so its block fails startup.
    #[test]
    fn d442a_is_registered_only_in_its_build() {
        let known = registry().keys().contains(&D442A_KEY);
        assert_eq!(known, cfg!(feature = "demo-d442a-senf-tracking"));
        let root: serde_yaml::Value = serde_yaml::from_str(&format!(
            "demo:\n  enabled: true\n  {D442A_KEY}:\n    enabled: true\n    mode: biased\n"
        ))
        .unwrap();
        let rt = DemoRuntime::from_root(&root, registry());
        if known {
            let rt = rt.unwrap();
            assert_eq!(rt.mode(D442A_KEY).as_deref(), Some("biased"));
            assert!(d442a_active_in(Some(&rt)));
            for mode in ["honest", "overconfident", "biased"] {
                rt.set_mode(D442A_KEY, mode, "test").unwrap();
            }
            assert!(rt.set_mode(D442A_KEY, "bogus", "test").is_err());
        } else {
            assert!(rt.is_err(), "a default build has no d442a");
        }
        assert!(!d442a_active_in(None));
    }

    /// nextgsim#451 S2: a D442S build knows d442s-sense-to-connect with its
    /// two modes, and it needs D442A on the same gNB; a default build does not
    /// know it, so its block fails startup.
    #[test]
    fn d442s_is_registered_only_in_its_build_and_needs_d442a() {
        let known = registry().keys().contains(&D442S_KEY);
        assert_eq!(known, cfg!(feature = "demo-d442s-sense-to-connect"));
        let alone =
            format!("demo:\n  enabled: true\n  {D442S_KEY}:\n    enabled: true\n    mode: act\n");
        let err =
            DemoRuntime::from_root(&serde_yaml::from_str(&alone).unwrap(), registry()).unwrap_err();
        if known {
            assert_eq!(
                err,
                DemoConfigError::MissingDependency {
                    demo: D442S_KEY.into(),
                    requires: D442A_KEY.into(),
                }
            );
            let yaml = format!(
                "demo:\n  enabled: true\n  {D442A_KEY}:\n    enabled: true\n    mode: honest\n  \
                 {D442S_KEY}:\n    enabled: true\n    mode: observe\n"
            );
            let rt =
                DemoRuntime::from_root(&serde_yaml::from_str(&yaml).unwrap(), registry()).unwrap();
            assert!(d442s_active_in(Some(&rt)));
            assert!(check_handover_demo_exclusive(&rt.snapshot()).is_ok());
            rt.set_mode(D442S_KEY, "act", "test").unwrap();
            assert!(rt.set_mode(D442S_KEY, "bogus", "test").is_err());
        }
        assert!(!d442s_active_in(None));
        assert!(!d442s_active(), "no demo state installed in the tests");
    }

    /// nextgsim#451 S2: D442S starts handovers, so each of the four other
    /// handover demos with it on one gNB fails startup by name.
    #[test]
    fn d442s_with_each_other_handover_demo_conflicts() {
        assert_eq!(HANDOVER_DEMOS.len(), 5);
        for other in HANDOVER_DEMOS.iter().filter(|k| **k != D442S_KEY) {
            let reg = DemoRegistry::new(&[
                DemoSpec {
                    key: D442A_KEY,
                    modes: &["honest"],
                    requires: &[],
                },
                DemoSpec {
                    key: D442S_KEY,
                    modes: &["act"],
                    requires: &[D442A_KEY],
                },
                DemoSpec {
                    key: other,
                    modes: &["a"],
                    requires: &[],
                },
            ]);
            let yaml = format!(
                "demo:\n  enabled: true\n  {D442A_KEY}:\n    enabled: true\n    mode: honest\n  \
                 {D442S_KEY}:\n    enabled: true\n    mode: act\n  {other}:\n    enabled: true\n    \
                 mode: a\n"
            );
            let rt = DemoRuntime::from_root(&serde_yaml::from_str(&yaml).unwrap(), reg).unwrap();
            let err = check_handover_demo_exclusive(&rt.snapshot()).unwrap_err();
            assert!(
                matches!(&err, GnbDemoError::HandoverDemoConflict { first, second }
                    if first == other && second == D442S_KEY),
                "{other}: {err}"
            );
        }
    }

    /// D442S needs a handover neighbour (a HINT names the next SenE by its
    /// NCI); its startup line carries the mode, the timing constants, the
    /// consent default and the neighbours. Off: nothing checked or logged.
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    #[test]
    fn d442s_needs_a_handover_neighbour() {
        use nextgsim_common::config::{GnbConfig, HandoverNeighbourConfig, Sen2LinkConsent};
        let mut config = GnbConfig::default();
        assert_eq!(d442s_check_config(&config, None).unwrap(), None);
        assert!(matches!(
            d442s_check_config(&config, Some("act")),
            Err(GnbDemoError::D442s(m)) if m.starts_with("no handover_neighbours")
        ));
        config.handover_neighbours = vec![HandoverNeighbourConfig {
            nci: 0x20,
            tac: 1,
            plmn: None,
            gnb_id_length: None,
            position: None,
        }];
        let line = d442s_check_config(&config, Some("observe"))
            .unwrap()
            .unwrap();
        assert_eq!(
            line,
            "sense-to-connect mode=observe: lead 1000 ms, late cap -300 ms, hold-off 5000 ms, \
             consent default off, neighbours [0x20]"
        );
        let sen2: nextgsim_common::config::Sen2Config = serde_yaml::from_str(
            "{nrf_uri: 'http://nrf', sene_id: gnb-west, position_enu_m: [-60, 0, 10], \
                 sensing_range_m: 90, seed: 7, link_consent: {default: true}}",
        )
        .unwrap();
        assert_eq!(sen2.link_consent, Some(Sen2LinkConsent { default: true }));
        assert_eq!(
            serde_yaml::from_str::<Sen2LinkConsent>("{}").unwrap(),
            Sen2LinkConsent { default: false },
            "off unless set"
        );
        assert!(serde_yaml::from_str::<Sen2LinkConsent>("{default: true, ue: 7}").is_err());
        config.sen2 = Some(sen2);
        let line = d442s_check_config(&config, Some("act")).unwrap().unwrap();
        assert!(line.contains("consent default on"), "{line}");
    }

    /// D442A needs isac_enabled and a sen2 block; with both, its startup line
    /// carries the mode, the SenE, the model (the demo's ghost values
    /// included) and the seed. Off: nothing is checked and nothing logged.
    #[test]
    fn d442a_needs_isac_and_a_sen2_block_at_the_gnb() {
        use nextgsim_common::config::{GnbConfig, Sen2Config};
        let sen2: Sen2Config = serde_yaml::from_str(
            "{nrf_uri: 'http://nrf', sene_id: gnb-west, position_enu_m: [-60, 0, 10], \
             sensing_range_m: 90, seed: 7, model: {ghost_rate: 0.05, ghost_extra_range_m: 4.0}}",
        )
        .unwrap();
        let mut config = GnbConfig {
            nci: 0x10,
            isac_enabled: true,
            sen2: Some(sen2),
            sim_position: nextgsim_common::config::SimPosition {
                x: -60,
                y: 0,
                z: 10,
            },
            ..GnbConfig::default()
        };
        let line = d442a_check_config(&config, Some("honest"))
            .unwrap()
            .unwrap();
        for part in [
            "mode=honest",
            "sene=gnb-west at (-60, 0, 10) range 90 m",
            "ghost_rate 0.05 ghost_extra_range 4 m",
            "seed 7 xor nci 0x10",
        ] {
            assert!(line.contains(part), "{part:?} in {line}");
        }
        assert_eq!(
            d442a_check_config(&GnbConfig::default(), None).unwrap(),
            None
        );
        // The SenE elsewhere than the gNB: refused (the frames would split).
        config.sim_position.z = 11;
        assert!(matches!(
            d442a_check_config(&config, Some("honest")),
            Err(GnbDemoError::D442a(m))
                if m.contains("sen2.position_enu_m [-60.0, 0.0, 10.0] is not sim_position (-60, 0, 11)")
        ));
        // Demo off: no check (the base SEN2 client may place its antenna
        // anywhere).
        assert_eq!(d442a_check_config(&config, None).unwrap(), None);
        config.sim_position.z = 10;
        config.isac_enabled = false;
        assert!(matches!(
            d442a_check_config(&config, Some("honest")),
            Err(GnbDemoError::D442a(m)) if m.contains("isac_enabled")
        ));
        config.isac_enabled = true;
        config.sen2 = None;
        assert!(matches!(
            d442a_check_config(&config, Some("biased")),
            Err(GnbDemoError::D442a(m)) if m.contains("sen2")
        ));
    }

    /// A committed config/demo-d442a file (nextgsim#469 S3), with the AF
    /// instance id its start script (gnb-start.sh) writes in for the
    /// placeholder, as text and as YAML.
    fn d442a_shipped(name: &str) -> (String, serde_yaml::Value) {
        demo_shipped("demo-d442a", name)
    }

    /// A committed config/<dir> file, as [`d442a_shipped`] reads it.
    fn demo_shipped(dir: &str, name: &str) -> (String, serde_yaml::Value) {
        let path = format!("{}/../config/{dir}/{name}", env!("CARGO_MANIFEST_DIR"));
        let text = std::fs::read_to_string(&path).expect("read").replace(
            "\"@D442A_SEN2_NF_INSTANCE_ID@\"",
            "\"6b1d7e3c-0000-4000-8000-0000000713a1\"",
        );
        let yaml = serde_yaml::from_str(&text).expect(name);
        (text, yaml)
    }

    /// nextgsim#469 S3: each config/demo-d442a file is its base config with
    /// only the D442A changes: the gNBs' ISAC on, their position, the sen2 and
    /// demo blocks; the UE's motion and truth log. Each gNB file holds the id
    /// placeholder exactly once, for gnb-start.sh.
    #[test]
    fn the_d442a_configs_change_only_what_the_demo_needs() {
        use serde_yaml::Value;
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../config");
        let load = |f: &str| -> Value {
            serde_yaml::from_str(&std::fs::read_to_string(format!("{dir}/{f}")).unwrap()).unwrap()
        };
        for (demo, base) in [
            ("gnb-west.yaml", "gnb.yaml"),
            ("gnb-east.yaml", "gnb-n2ho-target.yaml"),
        ] {
            let raw = std::fs::read_to_string(format!("{dir}/demo-d442a/{demo}")).unwrap();
            assert_eq!(
                raw.matches("nf_instance_id: \"@D442A_SEN2_NF_INSTANCE_ID@\"")
                    .count(),
                1,
                "{demo}"
            );
            let (_, mut d) = d442a_shipped(demo);
            let m = d.as_mapping_mut().unwrap();
            assert_eq!(m.get("isac_enabled"), Some(&Value::Bool(true)), "{demo}");
            m.insert("isac_enabled".into(), Value::Bool(false));
            for key in ["demo", "sen2", "sim_position"] {
                assert!(m.remove(key).is_some(), "{demo}: {key}");
            }
            let mut b = load(base);
            b.as_mapping_mut().unwrap().remove("sim_position");
            assert_eq!(d, b, "{demo} must be {base} plus the D442A changes");
        }
        let (_, mut ue) = d442a_shipped("ue.yaml");
        let mut base = load("ue-n2ho.yaml");
        for key in ["sim_position", "sim_movement", "sim_route", "sim_truth_log"] {
            ue.as_mapping_mut().unwrap().remove(key);
            base.as_mapping_mut().unwrap().remove(key);
        }
        assert_eq!(
            ue, base,
            "the D442A UE differs from ue-n2ho.yaml only in its motion and truth log"
        );
    }

    /// nextgsim#469 S3: the drone's route is the plan's (hover at (15, 0, 30)
    /// for 20 s, then 1 m/s to (105, 0, 30)), it is a valid route and not a
    /// movement too, and its truth log is where C7 mounts the AF's volume.
    #[test]
    fn the_d442a_drone_flies_the_plan_route() {
        use nextgsim_common::config::{SimPosition, UeConfig};
        let (_, yaml) = d442a_shipped("ue.yaml");
        let ue: UeConfig = serde_yaml::from_value(yaml).unwrap();
        assert_eq!(ue.sim_position, SimPosition { x: 15, y: 0, z: 30 });
        assert!(ue.sim_movement.is_none());
        let route = ue.sim_route.expect("sim_route");
        route.validate().unwrap();
        assert_eq!(
            route.waypoints,
            [SimPosition {
                x: 105,
                y: 0,
                z: 30
            }]
        );
        assert_eq!((route.speed_mps, route.start_after_secs), (1.0, 20.0));
        assert_eq!(
            ue.sim_truth_log.as_deref(),
            Some("/var/lib/nextgsim/d442a/truth.jsonl")
        );
        assert_eq!(ue.gnb_search_list, ["172.23.0.100", "172.23.0.102"]);
    }

    /// nextgsim#469 S3: the committed gNB configs start D442A in mode honest,
    /// pass its startup check (the SenE senses from where the gNB stands), and
    /// carry what C7's override needs: senf at senf:7820, the NRF over TLS,
    /// sene ids west and east, the CCA key directory C7 mounts, R = 90 m.
    #[cfg(feature = "demo-d442a-senf-tracking")]
    #[test]
    fn the_d442a_configs_start_in_honest() {
        use nextgsim_common::config::GnbConfig;
        for (name, sene, pos, nci) in [
            ("gnb-west.yaml", "west", [0.0, 22.0, 10.0], 0x10),
            ("gnb-east.yaml", "east", [120.0, -22.0, 10.0], 0x20),
        ] {
            let (text, yaml) = d442a_shipped(name);
            let config: GnbConfig = serde_yaml::from_str(&text).expect(name);
            assert_eq!(config.nci, nci, "{name}");
            let rt = DemoRuntime::from_root(&yaml, registry()).unwrap();
            assert_eq!(rt.mode(D442A_KEY).as_deref(), Some("honest"), "{name}");
            let line = d442a_check_config(&config, rt.mode(D442A_KEY).as_deref())
                .unwrap()
                .unwrap();
            assert!(line.contains(&format!("sene={sene} at (")), "{line}");
            let sen2 = config.sen2.as_ref().unwrap();
            assert_eq!(sen2.position_enu_m, pos, "{name}");
            assert_eq!(sen2.senf_uri.as_deref(), Some("http://senf:7820"));
            assert_eq!(sen2.nrf_uri, "https://nrf:7777");
            assert_eq!(sen2.sene_id, sene);
            assert_eq!(sen2.sensing_range_m, 90.0);
            assert_eq!(
                sen2.cca_public_jwk_dir.as_deref(),
                Some(std::path::Path::new("/var/lib/nextgsim/cca-public"))
            );
            assert_eq!(
                (sen2.model.ghost_rate, sen2.model.ghost_extra_range_m),
                (0.05, 4.0)
            );
        }
    }

    /// nextgsim#469: gnb-east.yaml with `mode: bogus` fails startup at config
    /// load (`runtime`, which `init` calls) with `UnknownMode` naming the demo
    /// and the mode, as the live invalid-gnb arm's restarted gnb-east does.
    #[cfg(feature = "demo-d442a-senf-tracking")]
    #[test]
    fn a_d442a_gnb_config_with_a_bogus_mode_fails_startup() {
        use nextgsim_common::config::GnbConfig;
        let (text, _) = d442a_shipped("gnb-east.yaml");
        let config: GnbConfig = serde_yaml::from_str(&text).unwrap();
        assert!(runtime(&text, &config).is_ok(), "the shipped file starts");
        assert_eq!(text.matches("    mode: honest\n").count(), 1);
        let bogus = text.replace("    mode: honest\n", "    mode: bogus\n");
        match runtime(&bogus, &config) {
            Err(GnbDemoError::Config(DemoConfigError::UnknownMode { demo, mode, known })) => {
                assert_eq!((demo.as_str(), mode.as_str()), (D442A_KEY, "bogus"));
                assert_eq!(known, D442A_MODES.to_vec());
            }
            other => panic!("expected UnknownMode, got {:?}", other.err()),
        }
    }

    /// nextgsim#451 S3: each config/demo-d442s gNB file is its
    /// config/demo-d442a file plus `sen2.link_consent` and the
    /// d442s-sense-to-connect key; each drone is the D442A drone with another
    /// route, and P2 differs from P1 only in its speed.
    #[test]
    fn the_d442s_configs_change_only_what_the_demo_needs() {
        use serde_yaml::Value;
        for name in ["gnb-west.yaml", "gnb-east.yaml"] {
            let (text, mut d) = demo_shipped("demo-d442s", name);
            assert_eq!(
                text.matches("\"6b1d7e3c-0000-4000-8000-0000000713a1\"")
                    .count(),
                1,
                "{name}: the id placeholder, once, for gnb-start.sh"
            );
            let m = d.as_mapping_mut().unwrap();
            let sen2 = m.get_mut("sen2").unwrap().as_mapping_mut().unwrap();
            let consent = sen2.remove("link_consent").expect("link_consent");
            let want: Value = serde_yaml::from_str("default: true").unwrap();
            assert_eq!(consent, want, "{name}");
            let demo = m.get_mut("demo").unwrap().as_mapping_mut().unwrap();
            let key = demo.remove(D442S_KEY).expect("the d442s key");
            let want: Value = serde_yaml::from_str("enabled: true\nmode: act").unwrap();
            assert_eq!(key, want, "{name}");
            let (_, base) = d442a_shipped(name);
            assert_eq!(
                d, base,
                "{name} must be demo-d442a/{name} plus the D442S keys"
            );
        }
        let route_keys = ["sim_position", "sim_route"];
        let (_, mut p1) = demo_shipped("demo-d442s", "ue.yaml");
        let (_, mut p2) = demo_shipped("demo-d442s", "ue-slow.yaml");
        let (_, mut base) = d442a_shipped("ue.yaml");
        let speed = |v: &mut Value| {
            v["sim_route"]
                .as_mapping_mut()
                .unwrap()
                .remove("speed_mps")
                .unwrap()
        };
        assert_eq!(speed(&mut p1), Value::from(2.5));
        assert_eq!(speed(&mut p2), Value::from(1.5));
        assert_eq!(p1, p2, "P2 differs from P1 only in its speed");
        for key in route_keys {
            p1.as_mapping_mut().unwrap().remove(key);
            base.as_mapping_mut().unwrap().remove(key);
        }
        assert_eq!(
            p1, base,
            "the D442S drone differs from D442A's only in its route"
        );
    }

    /// nextgsim#451 S3 (plan D1): the drone hovers 30 s at (30, -32, 40), out
    /// of east's 90 m by more than 3.5 m and inside west's, then flies the
    /// plan's waypoints at 2.5 (P1) or 1.5 (P2) m/s. Its truth log is D442A's,
    /// which the AF reads, and it hears both gNBs.
    #[test]
    fn the_d442s_drone_flies_the_plan_route() {
        use nextgsim_common::config::{SimPosition, UeConfig};
        let p = |x, y, z| SimPosition { x, y, z };
        let dist = |a: SimPosition, b: [f64; 3]| {
            ((f64::from(a.x) - b[0]).powi(2)
                + (f64::from(a.y) - b[1]).powi(2)
                + (f64::from(a.z) - b[2]).powi(2))
            .sqrt()
        };
        for (name, speed) in [("ue.yaml", 2.5), ("ue-slow.yaml", 1.5)] {
            let (_, yaml) = demo_shipped("demo-d442s", name);
            let ue: UeConfig = serde_yaml::from_value(yaml).unwrap();
            assert_eq!(ue.sim_position, p(30, -32, 40), "{name}");
            assert!(dist(ue.sim_position, [120.0, -22.0, 10.0]) >= 90.0 + 3.5);
            assert!(dist(ue.sim_position, [0.0, 22.0, 10.0]) <= 90.0 - 3.5);
            assert!(ue.sim_movement.is_none());
            let route = ue.sim_route.expect("sim_route");
            route.validate().unwrap();
            assert_eq!(
                route.waypoints,
                [p(48, -14, 40), p(60, -5, 40), p(72, -1, 40), p(85, 0, 40)]
            );
            assert_eq!((route.speed_mps, route.start_after_secs), (speed, 30.0));
            assert_eq!(
                ue.sim_truth_log.as_deref(),
                Some("/var/lib/nextgsim/d442a/truth.jsonl")
            );
            assert_eq!(ue.gnb_search_list, ["172.23.0.100", "172.23.0.102"]);
        }
    }

    /// nextgsim#451 S3: the committed D442S gNB configs start D442A honest and
    /// D442S in mode act, pass both startup checks, consent by default, and
    /// each names the other gNB as its one neighbour.
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    #[test]
    fn the_d442s_configs_start_in_act() {
        use nextgsim_common::config::GnbConfig;
        for (name, neighbour) in [("gnb-west.yaml", "0x20"), ("gnb-east.yaml", "0x10")] {
            let (text, yaml) = demo_shipped("demo-d442s", name);
            let config: GnbConfig = serde_yaml::from_str(&text).expect(name);
            let rt = DemoRuntime::from_root(&yaml, registry()).unwrap();
            assert_eq!(rt.mode(D442A_KEY).as_deref(), Some("honest"), "{name}");
            assert_eq!(rt.mode(D442S_KEY).as_deref(), Some("act"), "{name}");
            d442a_check_config(&config, rt.mode(D442A_KEY).as_deref())
                .unwrap()
                .unwrap();
            let line = d442s_check_config(&config, rt.mode(D442S_KEY).as_deref())
                .unwrap()
                .unwrap();
            assert!(line.starts_with("sense-to-connect mode=act: "), "{line}");
            assert!(line.contains("consent default on"), "{line}");
            assert!(
                line.ends_with(&format!("neighbours [{neighbour}]")),
                "{line}"
            );
        }
    }

    /// nextgsim#488: an `nkef-sba` build knows d447a-nkef-live with its two
    /// modes, and an unknown mode fails startup with no fallback.
    #[test]
    #[cfg(feature = "nkef-sba")]
    fn an_nkef_sba_build_registers_d447a_and_rejects_an_unknown_mode() {
        assert!(registry().keys().contains(&D447A_KEY));
        let root: serde_yaml::Value = serde_yaml::from_str(
            "demo:\n  enabled: true\n  d447a-nkef-live:\n    enabled: true\n    mode: bogus\n",
        )
        .unwrap();
        match DemoRuntime::from_root(&root, registry()) {
            Err(DemoConfigError::UnknownMode { demo, mode, .. }) => {
                assert_eq!((demo.as_str(), mode.as_str()), (D447A_KEY, "bogus"));
            }
            other => panic!("expected UnknownMode, got {other:?}"),
        }
        // The kill switch off: nothing is active even with the key enabled.
        let root: serde_yaml::Value = serde_yaml::from_str(
            "demo:\n  enabled: false\n  d447a-nkef-live:\n    enabled: true\n    mode: \"on\"\n",
        )
        .unwrap();
        let rt = DemoRuntime::from_root(&root, registry()).unwrap();
        assert!(rt.snapshot().is_empty());
        assert_eq!(rt.mode(D447A_KEY), None);
    }

    /// nextgsim#491: D447F needs d447a in mode `on`, at startup and at every
    /// switch, and a gNB config that can hold a history.
    #[test]
    #[cfg(feature = "nkef-sba")]
    fn d447f_needs_d447a_on() {
        use nextgsim_common::config::{GnbConfig, NkefConsumerConfig};
        let yaml = |d447a: &str, mode: &str| {
            format!("demo:\n  enabled: true\n{d447a}  d447f-nkef-knowledge:\n    enabled: true\n    mode: {mode}\n")
        };
        let d447a =
            |mode: &str| format!("  d447a-nkef-live:\n    enabled: true\n    mode: \"{mode}\"\n");
        let config = || GnbConfig {
            nkef_enabled: true,
            ..GnbConfig::default()
        };
        let start = |d447a: &str, mode: &str| runtime(&yaml(d447a, mode), &config());

        for missing in [String::new(), d447a("baseline")] {
            for mode in D447F_MODES {
                let err = start(&missing, &format!("\"{mode}\"")).unwrap_err();
                assert!(
                    matches!(&err, GnbDemoError::Config(DemoConfigError::MissingDependency { demo, .. })
                        if demo == D447F_KEY),
                    "{err}"
                );
            }
        }
        let err = start(&d447a("on"), "bogus").unwrap_err();
        assert!(
            matches!(&err, GnbDemoError::Config(DemoConfigError::UnknownMode { demo, mode, .. })
                if demo == D447F_KEY && mode == "bogus"),
            "{err}"
        );

        let rt = start(&d447a("on"), "\"on\"").unwrap();
        assert!(rt.set_mode(D447A_KEY, "baseline", "test").is_err());
        assert_eq!(rt.mode(D447A_KEY).as_deref(), Some("on"));
        rt.set_mode(D447F_KEY, "legacy", "test").unwrap();
        assert!(rt.set_mode(D447A_KEY, "baseline", "test").is_err());

        // The kill switch: neither is active.
        let off = yaml(&d447a("on"), "\"on\"").replacen("enabled: true", "enabled: false", 1);
        assert!(runtime(&off, &config()).unwrap().snapshot().is_empty());

        let consumer = |name: &str, class: &str, source: &str| NkefConsumerConfig {
            name: name.into(),
            class: class.into(),
            sources: vec![source.into()],
        };
        let mut bad: Vec<GnbConfig> = (0..9).map(|_| config()).collect();
        bad[4].nkef_live.max_budget_tokens = 0;
        bad[5].nkef_live.consumers = vec![consumer("a", "admin", "ran-load")];
        bad[6].nkef_live.consumers = vec![consumer("a", "internal", "ran")];
        bad[7].nkef_live.consumers = vec![consumer("a", "external", "handover-boundary")];
        bad[8].nkef_live.consumers = vec![consumer("A b", "internal", "ran-load")];
        bad[0].nkef_enabled = false;
        bad[1].nkef_live.history_max = 0;
        bad[2].nkef_live.history_subjects_max = 0;
        bad[3].nkef_live.congestion_debounce_windows = 0;
        for (i, config) in bad.iter().enumerate() {
            let err = runtime(&yaml(&d447a("on"), "\"on\""), config).unwrap_err();
            assert!(matches!(err, GnbDemoError::D447f(_)), "{i}: {err}");
        }
    }

    /// #484: the D446B build registers its key and two modes; `mode: bogus`
    /// fails startup, and D446B with D446A on one gNB is no handover conflict.
    #[cfg(feature = "demo-d446b-agent-mbr")]
    #[test]
    fn the_d446b_build_registers_its_key_and_modes() {
        let block = |on: bool, mode: &str| {
            format!(
                "demo:\n  enabled: {on}\n  d446b-agent-mbr:\n    enabled: true\n    mode: {mode}\n"
            )
        };
        let rt =
            |yaml: &str| DemoRuntime::from_root(&serde_yaml::from_str(yaml).unwrap(), registry());
        for mode in D446B_MODES {
            assert_eq!(
                rt(&block(true, mode)).unwrap().mode(D446B_KEY).as_deref(),
                Some(*mode)
            );
        }
        assert!(matches!(
            rt(&block(true, "bogus")),
            Err(DemoConfigError::UnknownMode { demo, mode, .. })
                if demo == D446B_KEY && mode == "bogus"
        ));
        assert_eq!(
            rt(&block(false, "arbitrated")).unwrap().mode(D446B_KEY),
            None,
            "kill switch"
        );
        assert!(!HANDOVER_DEMOS.contains(&D446B_KEY));
        #[cfg(feature = "demo-d446a-agent-conflict")]
        {
            let both = format!(
                "{}  d446a-agent-conflict:\n    enabled: true\n    mode: load-balancing\n",
                block(true, "arbitrated")
            );
            check_handover_demo_exclusive(&rt(&both).unwrap().snapshot()).unwrap();
        }
    }

    /// #484: D446B's startup check names what is missing or unusable, and an
    /// MBR of zero or a malformed one fails it, naming the agent's field.
    #[test]
    fn d446b_startup_check_names_the_field() {
        use nextgsim_common::config::{
            AgentRuleConfig, AgentRuleKind, GnbConfig, PolicyAuthorizationConfig,
        };
        let rule = |id: &str, kind, mbr: Option<&str>| AgentRuleConfig {
            id: id.into(),
            kind,
            cell: 0x10,
            priority: None,
            load_threshold_ues: 1,
            grace_s: 20,
            handback_hold_s: 60,
            peers: vec![],
            mar_bw_dl: mbr.map(str::to_string),
        };
        let good = || GnbConfig {
            agent_enabled: true,
            agents: vec![
                rule("fair-1", AgentRuleKind::FairShare, Some("1 Mbps")),
                rule("premium-1", AgentRuleKind::PremiumQos, Some("100 Mbps")),
            ],
            policy_authorization: Some(PolicyAuthorizationConfig {
                pcf_uri: "http://10.33.0.13:7777".into(),
                ue_ipv4: "10.45.0.2".parse().unwrap(),
                flow_description: "permit out 17 from 10.45.0.1 to 10.45.0.2".into(),
                notif_uri: "http://10.33.0.20:9/af-notify".into(),
            }),
            ..GnbConfig::default()
        };
        assert_eq!(
            d446b_check_config(&good(), None).unwrap(),
            None,
            "off: no check"
        );
        let line = d446b_check_config(&good(), Some("arbitrated"))
            .unwrap()
            .unwrap();
        assert_eq!(
            line,
            "agent MBR mode=arbitrated: fair-1 (fair-share, priority 8, marBwDl 1 Mbps) vs \
             premium-1 (premium-qos, priority 5, marBwDl 100 Mbps) on QosFlow:ue:10.45.0.2/dl; \
             PCF http://10.33.0.13:7777; UE address from config; notifUri \
             http://10.33.0.20:9/af-notify (not served); UE match by served-any, not by ue_ipv4; \
             the app session is not deleted when the demo stops"
        );
        let fails = |c: GnbConfig, want: &str| {
            let e = d446b_check_config(&c, Some("no-agents"))
                .unwrap_err()
                .to_string();
            assert!(e.starts_with("demo d446b-agent-mbr cannot start: "), "{e}");
            assert!(e.contains(want), "{e} lacks {want}");
        };
        for (mbr, want) in [
            (Some("0 bps"), "agents[fair-1].mar_bw_dl: "),
            (Some("fast"), "agents[fair-1].mar_bw_dl: "),
            (None, "agents[fair-1].mar_bw_dl is required"),
        ] {
            let mut c = good();
            c.agents[0].mar_bw_dl = mbr.map(str::to_string);
            fails(c, want);
        }
        let mut c = good();
        c.agents.remove(1);
        fails(c, "no premium-qos agent");
        let mut c = good();
        c.agent_enabled = false;
        fails(c, "agent_enabled is false");
        let mut c = good();
        c.policy_authorization = None;
        fails(c, "policy_authorization: is required");
        for uri in ["https://10.33.0.13:7777", "10.33.0.13:7777", "http://"] {
            let mut c = good();
            c.policy_authorization.as_mut().unwrap().pcf_uri = uri.into();
            fails(c, "pcf_uri");
        }
        let mut c = good();
        c.policy_authorization.as_mut().unwrap().flow_description =
            "permit in 17 from 10.45.0.2 to 10.45.0.1".into();
        fails(c, "flow_description");
        let mut c = good();
        c.policy_authorization.as_mut().unwrap().notif_uri = " ".into();
        fails(c, "notif_uri is empty");
    }

    /// #484 S484-3: config/demo-agent-mbr/gnb.yaml passes D446B's startup
    /// check in both modes, and is config/gnb-n2ho-target.yaml with only the
    /// demo's keys changed; its flow description ends at the address the POST
    /// names. ue.yaml is D446A's UE below its own header, so the UE camps on
    /// this gNB (gnb-east) as D446A's does.
    #[test]
    fn the_shipped_d446b_configs_pass_the_check_and_change_only_the_demo_keys() {
        use nextgsim_common::config::GnbConfig;
        use serde_yaml::Value;
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../config");
        let read = |f: &str| std::fs::read_to_string(format!("{dir}/{f}")).expect(f);
        let text = read("demo-agent-mbr/gnb.yaml");
        let config: GnbConfig = serde_yaml::from_str(&text).expect("gnb.yaml");
        for mode in ["arbitrated", "no-agents"] {
            let line = d446b_check_config(&config, Some(mode)).unwrap().unwrap();
            assert!(
                line.starts_with(&format!(
                    "agent MBR mode={mode}: fair-1 (fair-share, priority 8, marBwDl 1 Mbps) vs \
                     premium-1 (premium-qos, priority 5, marBwDl 100 Mbps) on \
                     QosFlow:ue:10.45.0.2/dl; PCF http://172.23.0.13:7777;"
                )),
                "{line}"
            );
        }
        let pa = config.policy_authorization.as_ref().unwrap();
        assert!(
            pa.flow_description
                .ends_with(&format!(" to {}", pa.ue_ipv4)),
            "{}",
            pa.flow_description
        );
        let mut demo: Value = serde_yaml::from_str(&text).unwrap();
        let mut base: Value = serde_yaml::from_str(&read("gnb-n2ho-target.yaml")).unwrap();
        assert_eq!(
            demo["demo"]["d446b-agent-mbr"]["mode"],
            Value::from("arbitrated")
        );
        for key in ["agent_enabled", "agents", "policy_authorization", "demo"] {
            demo.as_mapping_mut().unwrap().remove(key);
            base.as_mapping_mut().unwrap().remove(key);
        }
        assert_eq!(
            demo, base,
            "gnb.yaml differs from its base beyond the demo's keys"
        );
        let body = |t: String| {
            t[t.find("\n#\n# UE of the N2-handover scenario")
                .expect("base header")..]
                .to_string()
        };
        assert_eq!(
            body(read("demo-agent-mbr/ue.yaml")),
            body(read("demo-agent-energy/ue.yaml")),
            "ue.yaml is D446A's UE"
        );
    }

    /// #485: the D446C build registers its key with nwdafd's modes, and a runtime
    /// switch is refused: the mode is nwdafd's.
    #[cfg(feature = "demo-d446c-agent-oauth")]
    #[test]
    fn the_d446c_build_registers_its_key_and_refuses_a_switch() {
        let block = |mode: &str| {
            format!(
                "demo:\n  enabled: true\n  d446c-agent-oauth:\n    enabled: true\n    mode: {mode}\n"
            )
        };
        let config = nextgsim_common::config::GnbConfig::default();
        for mode in D446C_MODES {
            let rt = runtime(&block(mode), &config).unwrap();
            assert_eq!(rt.mode(D446C_KEY).as_deref(), Some(*mode));
        }
        assert!(matches!(
            runtime(&block("bogus"), &config),
            Err(GnbDemoError::Config(DemoConfigError::UnknownMode { demo, mode, .. }))
                if demo == D446C_KEY && mode == "bogus"
        ));
        let rt = runtime(&block("granted"), &config).unwrap();
        let e = rt
            .set_mode(D446C_KEY, "deny-default", "test")
            .unwrap_err()
            .to_string();
        assert!(e.contains("the mode is held by nwdafd"), "{e}");
        assert_eq!(rt.mode(D446C_KEY).as_deref(), Some("granted"));
        assert!(!HANDOVER_DEMOS.contains(&D446C_KEY));
    }

    /// #485: D446C's startup check names what is missing.
    #[test]
    fn d446c_startup_check_names_the_field() {
        use nextgsim_common::config::{AgentOauthConfig, GnbConfig};
        let oauth: AgentOauthConfig = serde_yaml::from_str(
            "nrf_uri: https://nrf:7777\nnrf_ca_cert: /ca.crt\nagents:\n  - id: agent-a\n    \
             nf_instance_id: 0446c000-0000-4000-8000-00000000000a\n    \
             behaviour: client-credentials\n    cca_key_file: /a.key\n    \
             client_cert: /a.crt\n    client_key: /a.pem\n  - id: agent-c\n    \
             nf_instance_id: 0446c000-0000-4000-8000-00000000000c\n    behaviour: forged-bearer\n",
        )
        .unwrap();
        let good = GnbConfig {
            agent_enabled: true,
            agent_oauth: Some(oauth),
            ..GnbConfig::default()
        };
        assert_eq!(
            d446c_check_config(&GnbConfig::default(), None).unwrap(),
            None
        );
        let line = d446c_check_config(&good, Some("granted")).unwrap().unwrap();
        assert!(
            line.starts_with("agents mode=granted (held by nwdafd")
                && line.contains(
                    "agent-a (client-credentials, 0446c000-0000-4000-8000-00000000000a), \
                     agent-c (forged-bearer, "
                ),
            "{line}"
        );
        let fails = |edit: fn(&mut GnbConfig), want: &str| {
            let mut c = good.clone();
            edit(&mut c);
            let e = d446c_check_config(&c, Some("granted"))
                .unwrap_err()
                .to_string();
            assert!(
                e.starts_with("demo d446c-agent-oauth cannot start: ") && e.contains(want),
                "{e}"
            );
        };
        fails(|c| c.agent_enabled = false, "agent_enabled is false");
        fails(|c| c.agent_oauth = None, "agent_oauth: is required");
        fails(
            |c| c.agent_oauth.as_mut().unwrap().nrf_uri = "http://nrf:7777".into(),
            "agent_oauth.nrf_uri",
        );
    }

    /// A default build knows no demo, so a `demo.<key>` block cannot switch
    /// anything on: it fails startup instead.
    #[cfg(not(any(
        feature = "demo-d441d-predictive-ho",
        feature = "demo-d440a-ai-paging",
        feature = "demo-d446a-agent-conflict",
        feature = "demo-d446b-agent-mbr",
        feature = "demo-d446c-agent-oauth",
        feature = "model-registry",
        feature = "nkef-sba",
        feature = "demo-d441a-congestion-loop",
        feature = "demo-d440c-nwdaf-paging",
        feature = "demo-d442a-senf-tracking",
        feature = "demo-d443a-edge-budget"
    )))]
    #[test]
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

    /// #462: a D440A build registers its key with its five modes; `mode:
    /// bogus` is refused with `UnknownMode`, and the kill switch leaves the
    /// demo inactive.
    #[cfg(feature = "demo-d440a-ai-paging")]
    #[test]
    fn the_d440a_build_registers_its_five_modes() {
        let parse = |y: &str| serde_yaml::from_str::<serde_yaml::Value>(y).unwrap();
        let block = |on: bool, mode: &str| {
            format!(
                "demo:\n  enabled: {on}\n  d440a-ai-paging:\n    enabled: true\n    mode: {mode}\n"
            )
        };
        for mode in ["page-all", "last-served", "ct", "lsq", "onnx"] {
            let rt = DemoRuntime::from_root(&parse(&block(true, mode)), registry()).unwrap();
            assert_eq!(rt.mode(D440A_KEY).as_deref(), Some(mode));
        }
        let err = DemoRuntime::from_root(&parse(&block(true, "bogus")), registry()).unwrap_err();
        assert_eq!(
            err,
            DemoConfigError::UnknownMode {
                demo: D440A_KEY.into(),
                mode: "bogus".into(),
                known: D440A_MODES.to_vec(),
            }
        );
        let off = DemoRuntime::from_root(&parse(&block(false, "ct")), registry()).unwrap();
        assert_eq!(off.mode(D440A_KEY), None, "the kill switch wins");
    }

    /// #462: `onnx` without d440b in mode `verify` fails startup with
    /// `MissingDependency`; with it, or in any other mode, it does not.
    #[cfg(feature = "demo-d440a-ai-paging")]
    #[test]
    fn d440a_onnx_needs_d440b_in_verify() {
        let rt = |extra: &str, mode: &str| {
            let yaml = format!(
                "demo:\n  enabled: true\n  d440a-ai-paging:\n    enabled: true\n    mode: {mode}\n{extra}"
            );
            DemoRuntime::from_root(&serde_yaml::from_str(&yaml).unwrap(), registry()).unwrap()
        };
        let d440b = |m: &str| format!("  d440b-model-verify:\n    enabled: true\n    mode: {m}\n");
        for extra in [String::new(), d440b("fallback")] {
            let err = check_d440a_dependencies(&rt(&extra, "onnx").snapshot()).unwrap_err();
            assert!(
                matches!(&err, GnbDemoError::Config(DemoConfigError::MissingDependency { demo, requires })
                    if demo == D440A_KEY && requires == "d440b-model-verify (mode verify)"),
                "{err}"
            );
        }
        assert!(check_d440a_dependencies(&rt(&d440b("verify"), "onnx").snapshot()).is_ok());
        assert!(check_d440a_dependencies(&rt("", "ct").snapshot()).is_ok());
    }

    /// #462: `nr-cli <gnb> demo d440a-ai-paging set mode=` switches the mode a
    /// release reads (the NGAP task reads it at every release, so it applies
    /// from the next one); `mode=bogus` is refused and the mode stays; `show`
    /// reports it.
    #[cfg(feature = "demo-d440a-ai-paging")]
    #[test]
    fn a_d440a_runtime_switch_is_checked() {
        let yaml = "demo:\n  enabled: true\n  d440a-ai-paging:\n    enabled: true\n    mode: ct\n";
        let rt = DemoRuntime::from_root(&serde_yaml::from_str(yaml).unwrap(), registry()).unwrap();
        let err = rt
            .handle_cli("d440a-ai-paging set mode=bogus", "test")
            .unwrap_err();
        assert!(err.to_string().contains("unknown mode \"bogus\""), "{err}");
        assert_eq!(rt.mode(D440A_KEY).as_deref(), Some("ct"));
        rt.handle_cli("d440a-ai-paging set mode=lsq", "test")
            .unwrap();
        assert_eq!(rt.mode(D440A_KEY).as_deref(), Some("lsq"));
        let show = rt.handle_cli("d440a-ai-paging show", "test").unwrap();
        assert!(show.contains("mode=lsq"), "{show}");
        let mut metrics = String::new();
        rt.render_metrics(&mut metrics);
        assert!(metrics.contains("nextg_demo_enabled{demo=\"d440a-ai-paging\",mode=\"lsq\"} 1"));
    }

    /// #537: a D440A gNB config (gnb-west: NWDAF off, a paging grid) and its
    /// demo block with `d440a` in `mode` and `extra` appended.
    #[cfg(feature = "demo-d440a-ai-paging")]
    fn d440a_runtime(
        nwdaf_enabled: bool,
        mode: &str,
        extra: &str,
    ) -> Result<DemoRuntime, GnbDemoError> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../config/demo-ai-paging");
        let text = std::fs::read_to_string(format!("{dir}/gnb-west.yaml")).unwrap();
        let mut cfg: nextgsim_common::config::GnbConfig = serde_yaml::from_str(&text).unwrap();
        cfg.nwdaf_enabled = nwdaf_enabled;
        let yaml = format!(
            "demo:\n  enabled: true\n  d440a-ai-paging:\n    enabled: true\n    mode: {mode}\n{extra}"
        );
        runtime(&yaml, &cfg)
    }

    /// #537: `set mode=onnx` without d440b in `verify` is refused like at
    /// startup, audited, and the mode stays; with d440b in `verify` it applies.
    #[cfg(feature = "demo-d440a-ai-paging")]
    #[test]
    fn a_runtime_onnx_switch_without_d440b_verify_is_refused() {
        let rt = d440a_runtime(
            true,
            "ct",
            "  d440b-model-verify:\n    enabled: true\n    mode: fallback\n",
        )
        .unwrap();
        let err = rt
            .handle_cli("d440a-ai-paging set mode=onnx", "nr-cli")
            .unwrap_err();
        assert!(
            matches!(&err, nextgsim_demo::DemoCliError::Refused { demo, mode, reason }
                if demo == D440A_KEY && mode == "onnx" && reason.contains("d440b-model-verify (mode verify)")),
            "{err}"
        );
        assert_eq!(rt.mode(D440A_KEY).as_deref(), Some("ct"));

        rt.handle_cli("d440b-model-verify set mode=verify", "nr-cli")
            .unwrap();
        rt.handle_cli("d440a-ai-paging set mode=onnx", "nr-cli")
            .unwrap();
        assert_eq!(rt.mode(D440A_KEY).as_deref(), Some("onnx"));
    }

    /// #537, the reverse direction: with D440A in `onnx`, switching d440b away
    /// from `verify` would leave `onnx` without its dependency, so it is
    /// refused and d440b stays in `verify`.
    #[cfg(feature = "demo-d440a-ai-paging")]
    #[test]
    fn a_runtime_d440b_switch_under_d440a_onnx_is_refused() {
        let rt = d440a_runtime(
            true,
            "onnx",
            "  d440b-model-verify:\n    enabled: true\n    mode: verify\n",
        )
        .unwrap();
        let err = rt
            .handle_cli("d440b-model-verify set mode=fallback", "nr-cli")
            .unwrap_err();
        assert!(
            matches!(&err, nextgsim_demo::DemoCliError::Refused { demo, .. } if demo == D440B_KEY),
            "{err}"
        );
        assert_eq!(rt.mode(D440B_KEY).as_deref(), Some("verify"));
    }

    /// #537: a gNB started in `page-all` with the NWDAF off cannot be switched
    /// to a predictor mode (startup would refuse that config); `page-all` stays,
    /// and a switch the config supports still applies.
    #[cfg(feature = "demo-d440a-ai-paging")]
    #[test]
    fn a_runtime_predictor_switch_without_the_nwdaf_is_refused() {
        let rt = d440a_runtime(false, "page-all", "").unwrap();
        for mode in ["ct", "lsq", "last-served"] {
            let err = rt
                .handle_cli(&format!("d440a-ai-paging set mode={mode}"), "nr-cli")
                .unwrap_err();
            assert!(
                matches!(&err, nextgsim_demo::DemoCliError::Refused { reason, .. }
                    if reason.contains("needs nwdaf_enabled: true")),
                "{err}"
            );
            assert_eq!(rt.mode(D440A_KEY).as_deref(), Some("page-all"));
        }
        // With the NWDAF on, the predictor modes apply.
        let rt = d440a_runtime(true, "page-all", "").unwrap();
        rt.handle_cli("d440a-ai-paging set mode=ct", "nr-cli")
            .unwrap();
        assert_eq!(rt.mode(D440A_KEY).as_deref(), Some("ct"));
        rt.handle_cli("d440a-ai-paging set mode=page-all", "nr-cli")
            .unwrap();
        assert_eq!(rt.mode(D440A_KEY).as_deref(), Some("page-all"));
    }

    /// #462: a predictor mode needs the NWDAF task and a paging grid, or
    /// startup fails by name; `page-all` needs neither (the M0 configs run it
    /// with the NWDAF off). The line names the mode and horizon.
    #[cfg(feature = "demo-d440a-ai-paging")]
    #[test]
    fn a_d440a_predictor_mode_needs_the_nwdaf_and_a_grid() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../config/demo-ai-paging");
        let text = std::fs::read_to_string(format!("{dir}/gnb-west.yaml")).unwrap();
        let mut cfg: nextgsim_common::config::GnbConfig = serde_yaml::from_str(&text).unwrap();
        assert!(!cfg.nwdaf_enabled && !cfg.paging_grid.is_empty());
        assert_eq!(d440a_check_config(&cfg, None).unwrap(), None);
        let line = d440a_check_config(&cfg, Some("page-all")).unwrap().unwrap();
        assert!(
            line.ends_with("1 neighbour cell(s): [gNB 0x2 cell 0x20 at (120, 0, 0)]"),
            "{line}"
        );
        let err = d440a_check_config(&cfg, Some("ct")).unwrap_err();
        assert!(
            err.to_string().contains("needs nwdaf_enabled: true"),
            "{err}"
        );
        cfg.nwdaf_enabled = true;
        let line = d440a_check_config(&cfg, Some("ct")).unwrap().unwrap();
        assert!(line.ends_with(", mode ct, horizon 20000 ms"), "{line}");
        cfg.paging_grid.clear();
        let err = d440a_check_config(&cfg, Some("lsq")).unwrap_err();
        assert!(err.to_string().contains("needs a paging_grid"), "{err}");
    }

    /// #462: the shipped D440A configs' demo blocks are accepted by a D440A
    /// build, in mode page-all.
    #[cfg(feature = "demo-d440a-ai-paging")]
    #[test]
    fn the_d440a_demo_configs_enable_page_all() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../config/demo-ai-paging");
        for name in ["gnb-west.yaml", "gnb-east.yaml"] {
            let text = std::fs::read_to_string(format!("{dir}/{name}")).expect("read");
            let root: serde_yaml::Value = serde_yaml::from_str(&text).expect("yaml");
            let rt = DemoRuntime::from_root(&root, registry()).expect(name);
            assert_eq!(rt.mode(D440A_KEY).as_deref(), Some("page-all"), "{name}");
        }
    }

    /// #483: the D446A build registers its key and two modes; `mode: bogus`
    /// fails with `UnknownMode`, and the kill switch leaves it inactive.
    #[cfg(feature = "demo-d446a-agent-conflict")]
    #[test]
    fn the_d446a_build_registers_its_key_and_modes() {
        let parse = |y: &str| serde_yaml::from_str::<serde_yaml::Value>(y).unwrap();
        let block = |on: bool, mode: &str| {
            format!("demo:\n  enabled: {on}\n  d446a-agent-conflict:\n    enabled: true\n    mode: {mode}\n")
        };
        for mode in D446A_MODES {
            let rt = DemoRuntime::from_root(&parse(&block(true, mode)), registry()).unwrap();
            assert_eq!(rt.mode(D446A_KEY).as_deref(), Some(*mode));
        }
        let err = DemoRuntime::from_root(&parse(&block(true, "bogus")), registry()).unwrap_err();
        assert!(
            matches!(&err, DemoConfigError::UnknownMode { demo, mode, .. }
                if demo == D446A_KEY && mode == "bogus"),
            "{err:?}"
        );
        let off =
            DemoRuntime::from_root(&parse(&block(false, "load-balancing")), registry()).unwrap();
        assert_eq!(off.mode(D446A_KEY), None, "kill switch");
    }

    /// #483: two handover-triggering demos on one gNB fail startup by name.
    #[test]
    fn two_handover_demos_on_one_gnb_conflict() {
        let reg = DemoRegistry::new(&[
            DemoSpec {
                key: HANDOVER_DEMOS[1],
                modes: &["a"],
                requires: &[],
            },
            DemoSpec {
                key: HANDOVER_DEMOS[2],
                modes: &["a"],
                requires: &[],
            },
        ]);
        let yaml = format!(
            "demo:\n  enabled: true\n  {}:\n    enabled: true\n    mode: a\n  {}:\n    enabled: true\n    mode: a\n",
            HANDOVER_DEMOS[1], HANDOVER_DEMOS[2]
        );
        let rt = DemoRuntime::from_root(&serde_yaml::from_str(&yaml).unwrap(), reg).unwrap();
        let err = check_handover_demo_exclusive(&rt.snapshot()).unwrap_err();
        assert!(err.to_string().starts_with("HandoverDemoConflict"), "{err}");
        // One alone is fine.
        assert!(check_handover_demo_exclusive(
            &DemoRuntime::from_root(&serde_yaml::from_str("nci: 1\n").unwrap(), registry())
                .unwrap()
                .snapshot()
        )
        .is_ok());
    }

    fn d440b(yaml: &str) -> Result<DemoRuntime, DemoConfigError> {
        let root: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
        DemoRuntime::from_root(&root, registry())
    }

    /// Without `model-registry` the d440b block is an unknown key: a block whose
    /// cargo feature is not built fails startup.
    #[cfg(not(feature = "model-registry"))]
    #[test]
    fn without_model_registry_the_d440b_block_fails_startup() {
        let err = d440b(
            "demo:\n  enabled: true\n  d440b-model-verify:\n    enabled: true\n    mode: verify\n",
        )
        .unwrap_err();
        assert!(
            matches!(&err, DemoConfigError::UnknownKey { key, .. } if key == D440B_KEY),
            "{err}"
        );
    }

    #[cfg(feature = "model-registry")]
    mod d440b {
        use super::*;

        #[test]
        fn each_mode_is_accepted_and_active() {
            for mode in ["verify", "fallback"] {
                let rt = d440b(&format!(
                    "demo:\n  enabled: true\n  d440b-model-verify:\n    enabled: true\n    mode: {mode}\n"
                ))
                .unwrap();
                assert_eq!(rt.mode(D440B_KEY).as_deref(), Some(mode));
                assert_eq!(
                    rt.snapshot().banner().unwrap(),
                    format!("DEMO MODE ACTIVE: d440b-model-verify={mode}")
                );
            }
        }

        /// `mode: bogus` fails startup with the named error.
        #[test]
        fn an_unknown_mode_fails_startup() {
            let err = d440b(
                "demo:\n  enabled: true\n  d440b-model-verify:\n    enabled: true\n    mode: bogus\n",
            )
            .unwrap_err();
            assert_eq!(
                err,
                DemoConfigError::UnknownMode {
                    demo: D440B_KEY.into(),
                    mode: "bogus".into(),
                    known: vec!["verify", "fallback"],
                }
            );
        }

        /// The three demo-off shapes leave nothing active, and `demo show` says
        /// so.
        #[test]
        fn every_demo_off_shape_is_inactive() {
            for yaml in [
                "nci: 16\n",
                "demo:\n  enabled: false\n",
                "demo:\n  enabled: false\n  d440b-model-verify:\n    enabled: true\n    mode: verify\n",
            ] {
                let rt = d440b(yaml).unwrap();
                assert!(rt.snapshot().is_empty(), "{yaml}");
                assert_eq!(rt.mode(D440B_KEY), None);
                let show = rt.show(D440B_KEY).unwrap();
                assert!(show.contains("active=false mode=-"), "{show}");
                let mut metrics = String::new();
                rt.render_metrics(&mut metrics);
                assert!(metrics.is_empty(), "no demo series when off: {metrics}");
            }
        }

        /// `set mode=bogus` is rejected and the mode stays; a valid switch is
        /// applied (and both are audited by the demo crate).
        #[test]
        fn a_runtime_switch_is_checked() {
            let rt = d440b(
                "demo:\n  enabled: true\n  d440b-model-verify:\n    enabled: true\n    mode: verify\n",
            )
            .unwrap();
            let err = rt
                .handle_cli("d440b-model-verify set mode=bogus", "test")
                .unwrap_err();
            assert!(err.to_string().contains("unknown mode \"bogus\""), "{err}");
            assert_eq!(rt.mode(D440B_KEY).as_deref(), Some("verify"));
            rt.handle_cli("d440b-model-verify set mode=fallback", "test")
                .unwrap();
            assert_eq!(rt.mode(D440B_KEY).as_deref(), Some("fallback"));
            let mut metrics = String::new();
            rt.render_metrics(&mut metrics);
            assert!(metrics
                .contains("nextg_demo_enabled{demo=\"d440b-model-verify\",mode=\"fallback\"} 1"));
        }
    }

    fn d441d_block(on: bool, mode: &str) -> String {
        format!(
            "demo:\n  enabled: {on}\n  d441d-predictive-ho:\n    enabled: true\n    mode: {mode}\n"
        )
    }

    /// Without its feature the d441d block is an unknown key.
    #[cfg(not(feature = "demo-d441d-predictive-ho"))]
    #[test]
    fn without_its_feature_the_d441d_block_fails_startup() {
        let root: serde_yaml::Value = serde_yaml::from_str(&d441d_block(true, "lsq")).unwrap();
        let err = DemoRuntime::from_root(&root, registry()).unwrap_err();
        assert!(
            matches!(&err, DemoConfigError::UnknownKey { key, .. } if key == D441D_KEY),
            "{err}"
        );
    }

    /// #467: the handover-demo list names D441D by the ticket's key, so the
    /// conflict check covers it.
    #[test]
    fn the_handover_demos_name_d441d_by_its_key() {
        assert!(HANDOVER_DEMOS.contains(&"d441d-predictive-ho"));
        assert!(!HANDOVER_DEMOS.contains(&"d441d-ue-mobility-handover"));
    }

    /// #467: each config/demo-predictive-ho file is its base config with only
    /// the D441D changes: the NWDAF task on, the neighbour's position, and the
    /// shadowing and demo blocks (the UE: only its motion).
    #[test]
    fn the_d441d_configs_change_only_what_the_demo_needs() {
        use serde_yaml::Value;
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../config");
        let load = |f: &str| -> Value {
            serde_yaml::from_str(&std::fs::read_to_string(format!("{dir}/{f}")).unwrap()).unwrap()
        };
        for (demo, base) in [
            ("gnb-west.yaml", "gnb.yaml"),
            ("gnb-east.yaml", "gnb-n2ho-target.yaml"),
        ] {
            let mut d = load(&format!("demo-predictive-ho/{demo}"));
            let m = d.as_mapping_mut().unwrap();
            assert_eq!(m.get("nwdaf_enabled"), Some(&Value::Bool(true)), "{demo}");
            m.insert("nwdaf_enabled".into(), Value::Bool(false));
            assert!(
                m.remove("demo").is_some() && m.remove("shadowing").is_some(),
                "{demo}"
            );
            let nb = m["handover_neighbours"][0].as_mapping_mut().unwrap();
            assert!(nb.remove("position").is_some(), "{demo}");
            assert_eq!(
                d,
                load(base),
                "{demo} must be {base} plus the D441D changes"
            );
        }
        let mut ue = load("demo-predictive-ho/ue.yaml");
        let mut base = load("ue-n2ho.yaml");
        for key in ["sim_position", "sim_movement", "sim_route"] {
            ue.as_mapping_mut().unwrap().remove(key);
            base.as_mapping_mut().unwrap().remove(key);
        }
        assert_eq!(
            ue, base,
            "the D441D UE differs from ue-n2ho.yaml only in its motion"
        );
    }

    #[cfg(feature = "demo-d441d-predictive-ho")]
    mod d441d {
        use super::*;
        use nextgsim_common::config::GnbConfig;

        fn rt(yaml: &str) -> Result<DemoRuntime, DemoConfigError> {
            DemoRuntime::from_root(&serde_yaml::from_str(yaml).unwrap(), registry())
        }

        /// Each of the three modes is accepted and active, with its banner.
        #[test]
        fn each_mode_is_accepted_and_active() {
            for mode in ["a3", "lsq"] {
                let rt = rt(&d441d_block(true, mode)).unwrap();
                assert_eq!(rt.mode(D441D_KEY).as_deref(), Some(mode));
                assert_eq!(
                    rt.snapshot().banner().unwrap(),
                    format!("DEMO MODE ACTIVE: d441d-predictive-ho={mode}")
                );
                assert!(check_d441d_dependencies(&rt.snapshot()).is_ok());
            }
            let onnx = format!(
                "{}  d440b-model-verify:\n    enabled: true\n    mode: verify\n",
                d441d_block(true, "onnx")
            );
            let rt = rt(&onnx).unwrap();
            assert_eq!(rt.mode(D441D_KEY).as_deref(), Some("onnx"));
            assert!(check_d441d_dependencies(&rt.snapshot()).is_ok());
        }

        /// `mode: bogus` fails startup with the named error.
        #[test]
        fn an_unknown_mode_fails_startup() {
            assert_eq!(
                rt(&d441d_block(true, "bogus")).unwrap_err(),
                DemoConfigError::UnknownMode {
                    demo: D441D_KEY.into(),
                    mode: "bogus".into(),
                    known: D441D_MODES.to_vec(),
                }
            );
        }

        /// `onnx` without d440b in mode `verify` (absent, or in `fallback`)
        /// fails startup with `MissingDependency`.
        #[test]
        fn onnx_needs_d440b_in_verify() {
            for extra in [
                "",
                "  d440b-model-verify:\n    enabled: true\n    mode: fallback\n",
            ] {
                let rt = rt(&format!("{}{extra}", d441d_block(true, "onnx"))).unwrap();
                let err = check_d441d_dependencies(&rt.snapshot()).unwrap_err();
                assert!(
                    matches!(&err, GnbDemoError::Config(DemoConfigError::MissingDependency { demo, requires })
                        if demo == D441D_KEY && requires.starts_with(D440B_KEY)),
                    "{err}"
                );
            }
        }

        /// #537: at runtime too, `set mode=onnx` without d440b in `verify` is
        /// refused and the mode stays, and with D441D in `onnx` d440b cannot be
        /// switched away from `verify`.
        #[test]
        fn a_runtime_onnx_switch_keeps_its_d440b_dependency() {
            let cfg = GnbConfig::default();
            let fallback = "  d440b-model-verify:\n    enabled: true\n    mode: fallback\n";
            let rt = runtime(&format!("{}{fallback}", d441d_block(true, "lsq")), &cfg).unwrap();
            let err = rt
                .handle_cli("d441d-predictive-ho set mode=onnx", "nr-cli")
                .unwrap_err();
            assert!(
                matches!(&err, nextgsim_demo::DemoCliError::Refused { demo, .. } if demo == D441D_KEY),
                "{err}"
            );
            assert_eq!(rt.mode(D441D_KEY).as_deref(), Some("lsq"));

            rt.handle_cli("d440b-model-verify set mode=verify", "nr-cli")
                .unwrap();
            rt.handle_cli("d441d-predictive-ho set mode=onnx", "nr-cli")
                .unwrap();
            let err = rt
                .handle_cli("d440b-model-verify set mode=fallback", "nr-cli")
                .unwrap_err();
            assert!(
                matches!(&err, nextgsim_demo::DemoCliError::Refused { demo, .. } if demo == D440B_KEY),
                "{err}"
            );
            assert_eq!(rt.mode(D440B_KEY).as_deref(), Some("verify"));
        }

        /// No block, the kill switch off, and the kill switch off with the key
        /// enabled: nothing active, `demo show` says so, no metric series.
        #[test]
        fn every_demo_off_shape_is_inactive() {
            for yaml in [
                "nci: 16\n".to_string(),
                "demo:\n  enabled: false\n".to_string(),
                d441d_block(false, "lsq"),
            ] {
                let rt = rt(&yaml).unwrap();
                assert!(rt.snapshot().is_empty(), "{yaml}");
                assert_eq!(rt.mode(D441D_KEY), None);
                assert!(rt.show(D441D_KEY).unwrap().contains("active=false mode=-"));
                let mut metrics = String::new();
                rt.render_metrics(&mut metrics);
                assert!(metrics.is_empty(), "{metrics}");
            }
        }

        /// `set mode=bogus` is refused and the mode stays; a valid switch applies
        /// and shows in the metric.
        #[test]
        fn a_runtime_switch_is_checked() {
            let rt = rt(&d441d_block(true, "lsq")).unwrap();
            let err = rt
                .handle_cli("d441d-predictive-ho set mode=bogus", "test")
                .unwrap_err();
            assert!(err.to_string().contains("unknown mode \"bogus\""), "{err}");
            assert_eq!(rt.mode(D441D_KEY).as_deref(), Some("lsq"));
            rt.handle_cli("d441d-predictive-ho set mode=a3", "test")
                .unwrap();
            assert_eq!(rt.mode(D441D_KEY).as_deref(), Some("a3"));
            let mut metrics = String::new();
            rt.render_metrics(&mut metrics);
            assert!(
                metrics.contains("nextg_demo_enabled{demo=\"d441d-predictive-ho\",mode=\"a3\"} 1")
            );
        }

        /// The demo with #483's D446A on one gNB fails startup with the
        /// conflict error (both call `execute_handover`).
        #[cfg(feature = "demo-d446a-agent-conflict")]
        #[test]
        fn d441d_with_d446a_on_one_gnb_conflicts() {
            let yaml = format!(
                "{}  d446a-agent-conflict:\n    enabled: true\n    mode: load-balancing\n",
                d441d_block(true, "lsq")
            );
            let err = check_handover_demo_exclusive(&rt(&yaml).unwrap().snapshot()).unwrap_err();
            assert!(
                matches!(&err, GnbDemoError::HandoverDemoConflict { first, second }
                    if first == D441D_KEY && second == D446A_KEY),
                "{err}"
            );
        }

        fn shipped(name: &str) -> (String, GnbConfig) {
            let path = format!(
                "{}/../config/demo-predictive-ho/{name}",
                env!("CARGO_MANIFEST_DIR")
            );
            let text = std::fs::read_to_string(&path).expect("read");
            let config: GnbConfig = serde_yaml::from_str(&text).expect(name);
            (text, config)
        }

        /// The shipped gNB configs are accepted, in mode lsq, and pass the
        /// startup check, which logs the neighbour each one names.
        #[test]
        fn the_shipped_configs_start_in_lsq() {
            for (name, other) in [("gnb-west.yaml", "0x20"), ("gnb-east.yaml", "0x10")] {
                let (text, config) = shipped(name);
                let rt = DemoRuntime::from_root(&serde_yaml::from_str(&text).unwrap(), registry())
                    .expect(name);
                assert_eq!(rt.mode(D441D_KEY).as_deref(), Some("lsq"), "{name}");
                let line = d441d_check_config(&config, Some("lsq")).unwrap().unwrap();
                assert!(
                    line.contains(&format!("1 positioned neighbour(s): [cell {other} at")),
                    "{line}"
                );
                assert!(config.shadowing.is_enabled(), "{name}");
            }
        }

        /// The startup check refuses a config the demo cannot run, and is silent
        /// with the demo off.
        #[test]
        fn the_startup_check_needs_the_nwdaf_and_a_positioned_neighbour() {
            let (_, config) = shipped("gnb-west.yaml");
            assert!(d441d_check_config(&config, None).unwrap().is_none());
            let mut no_nwdaf = config.clone();
            no_nwdaf.nwdaf_enabled = false;
            let err = d441d_check_config(&no_nwdaf, Some("lsq")).unwrap_err();
            assert!(err.to_string().contains("nwdaf_enabled"), "{err}");
            let mut no_pos = config;
            no_pos.handover_neighbours[0].position = None;
            let err = d441d_check_config(&no_pos, Some("a3")).unwrap_err();
            assert!(err.to_string().contains("position"), "{err}");
        }
    }

    fn d441a(yaml: &str) -> Result<DemoRuntime, DemoConfigError> {
        let root: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
        DemoRuntime::from_root(&root, registry())
    }

    fn d441a_block(on: bool, mode: &str) -> String {
        format!("demo:\n  enabled: {on}\n  d441a-congestion-loop:\n    enabled: true\n    mode: {mode}\n")
    }

    /// Without the feature the d441a block is an unknown key.
    #[cfg(not(feature = "demo-d441a-congestion-loop"))]
    #[test]
    fn without_its_feature_the_d441a_block_fails_startup() {
        let err = d441a(&d441a_block(true, "statistics")).unwrap_err();
        assert!(
            matches!(&err, DemoConfigError::UnknownKey { key, .. } if key == D441A_KEY),
            "{err}"
        );
    }

    #[cfg(feature = "demo-d441a-congestion-loop")]
    mod d441a {
        use super::*;

        /// nextgsim#465: each of the three modes is accepted and active.
        #[test]
        fn each_mode_is_accepted_and_active() {
            for mode in D441A_MODES {
                let rt = d441a(&d441a_block(true, mode)).unwrap();
                assert_eq!(rt.mode(D441A_KEY).as_deref(), Some(*mode));
                assert_eq!(
                    rt.snapshot().banner().unwrap(),
                    format!("DEMO MODE ACTIVE: d441a-congestion-loop={mode}")
                );
            }
        }

        /// `mode: bogus` fails startup with the named error.
        #[test]
        fn an_unknown_mode_fails_startup() {
            assert_eq!(
                d441a(&d441a_block(true, "bogus")).unwrap_err(),
                DemoConfigError::UnknownMode {
                    demo: D441A_KEY.into(),
                    mode: "bogus".into(),
                    known: D441A_MODES.to_vec(),
                }
            );
        }

        /// No block, the kill switch off, and the kill switch off with the key
        /// enabled: nothing active, no metric series.
        #[test]
        fn every_demo_off_shape_is_inactive() {
            for yaml in [
                "nci: 16\n".to_string(),
                "demo:\n  enabled: false\n".to_string(),
                d441a_block(false, "statistics"),
            ] {
                let rt = d441a(&yaml).unwrap();
                assert!(rt.snapshot().is_empty(), "{yaml}");
                assert_eq!(rt.mode(D441A_KEY), None);
                let mut metrics = String::new();
                rt.render_metrics(&mut metrics);
                assert!(metrics.is_empty(), "{metrics}");
            }
        }

        /// `set mode=bogus` is refused and the mode stays; a valid switch applies.
        #[test]
        fn a_runtime_switch_is_checked() {
            let rt = d441a(&d441a_block(true, "statistics")).unwrap();
            let err = rt
                .handle_cli("d441a-congestion-loop set mode=bogus", "test")
                .unwrap_err();
            assert!(err.to_string().contains("unknown mode \"bogus\""), "{err}");
            assert_eq!(rt.mode(D441A_KEY).as_deref(), Some("statistics"));
            rt.handle_cli("d441a-congestion-loop set mode=prediction", "test")
                .unwrap();
            assert_eq!(rt.mode(D441A_KEY).as_deref(), Some("prediction"));
            let mut metrics = String::new();
            rt.render_metrics(&mut metrics);
            assert!(metrics.contains(
                "nextg_demo_enabled{demo=\"d441a-congestion-loop\",mode=\"prediction\"} 1"
            ));
        }
    }

    fn d440c(yaml: &str) -> Result<DemoRuntime, DemoConfigError> {
        let root: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
        DemoRuntime::from_root(&root, registry())
    }

    fn d440c_block(on: bool, mode: &str) -> String {
        format!(
            "demo:\n  enabled: {on}\n  d440c-nwdaf-paging:\n    enabled: true\n    mode: {mode}\n"
        )
    }

    /// nextgsim#464: without its feature the d440c block is an unknown key, so a
    /// gNB built without the demo refuses a config that asks for it.
    #[cfg(not(feature = "demo-d440c-nwdaf-paging"))]
    #[test]
    fn without_its_feature_the_d440c_block_fails_startup() {
        let err = d440c(&d440c_block(true, "nwdaf-mobility")).unwrap_err();
        assert!(
            matches!(&err, DemoConfigError::UnknownKey { key, .. } if key == D440C_KEY),
            "{err}"
        );
    }

    #[cfg(feature = "demo-d440c-nwdaf-paging")]
    mod d440c {
        use super::*;

        /// nextgsim#464: amfd's two modes are accepted and active, with the
        /// banner; `bogus` and the not-yet-implemented `ran-recommendation` fail
        /// startup with `UnknownMode`, as on amfd.
        #[test]
        fn the_amfd_modes_are_accepted_and_no_other() {
            for mode in D440C_MODES {
                let rt = d440c(&d440c_block(true, mode)).unwrap();
                assert_eq!(rt.mode(D440C_KEY).as_deref(), Some(*mode));
                assert_eq!(
                    rt.snapshot().banner().unwrap(),
                    format!("DEMO MODE ACTIVE: d440c-nwdaf-paging={mode}")
                );
            }
            for mode in ["bogus", "ran-recommendation"] {
                assert_eq!(
                    d440c(&d440c_block(true, mode)).unwrap_err(),
                    DemoConfigError::UnknownMode {
                        demo: D440C_KEY.into(),
                        mode: mode.into(),
                        known: D440C_MODES.to_vec(),
                    }
                );
            }
        }

        /// No block, the kill switch off, and the kill switch off with the key
        /// enabled: nothing active, no metric series.
        #[test]
        fn every_demo_off_shape_is_inactive() {
            for yaml in [
                "nci: 16\n".to_string(),
                "demo:\n  enabled: false\n".to_string(),
                d440c_block(false, "nwdaf-mobility"),
            ] {
                let rt = d440c(&yaml).unwrap();
                assert!(rt.snapshot().is_empty(), "{yaml}");
                assert_eq!(rt.mode(D440C_KEY), None);
                let mut metrics = String::new();
                rt.render_metrics(&mut metrics);
                assert!(metrics.is_empty(), "{metrics}");
            }
        }

        /// The shipped config/demo-nwdaf-paging/ gNB configs are accepted, in
        /// mode nwdaf-mobility.
        #[test]
        fn the_d440c_demo_configs_enable_nwdaf_mobility() {
            let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../config/demo-nwdaf-paging");
            for name in ["gnb-a.yaml", "gnb-b.yaml", "gnb-c.yaml"] {
                let text = std::fs::read_to_string(format!("{dir}/{name}")).expect("read");
                let rt = d440c(&text).expect(name);
                assert_eq!(
                    rt.mode(D440C_KEY).as_deref(),
                    Some("nwdaf-mobility"),
                    "{name}"
                );
            }
        }
    }

    /// nextgsim#464: the D440C line names the cells in received order, the
    /// attempt and the next scope, and says when either part is absent.
    #[cfg(feature = "demo-d440c-nwdaf-paging")]
    #[test]
    fn the_d440c_assistance_line_names_cells_attempt_and_scope() {
        use nextgsim_ngap::procedures::paging::{
            AssistanceDataForPagingValue as A, NextPagingAreaScopeValue as S,
            PagingAttemptInfoValue as P, RecommendedCellCgi as C, RecommendedCellValue as R,
        };
        let nr = |nci| R {
            cgi: C::Nr {
                plmn_identity: [0x99, 0xF9, 0x07],
                nr_cell_identity: nci,
            },
            time_stayed_in_cell: None,
        };
        let pai = |k, n, s| {
            Some(P {
                paging_attempt_count: k,
                intended_number_of_paging_attempts: n,
                next_paging_area_scope: s,
            })
        };
        let line = |a: A| d440c_assistance_line(&a);
        assert_eq!(
            line(A {
                recommended_cells: vec![nr(0x20), nr(0x10)],
                paging_attempt_information: pai(1, 5, Some(S::Changed)),
            }),
            "PAGING assistance: cells=[0x20,0x10] attempt 1/5 next-scope=changed"
        );
        assert_eq!(
            line(A {
                recommended_cells: vec![],
                paging_attempt_information: pai(2, 5, Some(S::Same)),
            }),
            "PAGING assistance: cells=[] attempt 2/5 next-scope=same"
        );
        assert_eq!(
            line(A {
                recommended_cells: vec![R {
                    cgi: C::Eutra {
                        plmn_identity: [0x99, 0xF9, 0x07],
                        eutra_cell_identity: 0xABC,
                    },
                    time_stayed_in_cell: Some(3),
                }],
                paging_attempt_information: None,
            }),
            "PAGING assistance: cells=[eutra:0xabc] attempt -"
        );
        assert_eq!(
            line(A {
                recommended_cells: vec![nr(0x10)],
                paging_attempt_information: pai(5, 5, None),
            }),
            "PAGING assistance: cells=[0x10] attempt 5/5"
        );
    }
}
