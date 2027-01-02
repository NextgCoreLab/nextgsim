//! nextgsim UE (User Equipment) simulator
//!
//! This is the main binary for the 5G UE simulator. It implements:
//! - CLI argument parsing
//! - Configuration loading and validation
//! - Task spawning and lifecycle management
//! - Graceful shutdown handling
//!
//! # Usage
//!
//! ```bash
//! nr-ue -c config/ue.yaml
//! nr-ue -c config/ue.yaml -i 001010000000001
//! nr-ue -c config/ue.yaml -n 10 -t 100
//! ```
//!
//! # Reference
//!
//! Based on UERANSIM's `src/ue.cpp` implementation.

use std::process::ExitCode;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::Parser;
use tokio::sync::watch;
use tracing::{debug, error, info, trace, warn};

use std::net::Ipv4Addr;

use nextgsim_common::config::{UavConfig, UeConfig};
use nextgsim_ue::app::{load_ue_config, validate_ue_config, MmStatePublisher};
use nextgsim_ue::nas::mm::registration_type_for_cell_category;
use nextgsim_ue::tun::{psi_bit, TunAppMessage, TunMessage, TunTask, TunTaskConfig, UplinkBuffer};
use nextgsim_ue::wiring::UeWiring;
#[cfg(feature = "sidelink")]
use nextgsim_ue::SidelinkMessage;
use nextgsim_ue::{
    AppMessage, MintMessage, NasMessage, RlsMessage, RrcMessage, TaskManager, TaskMessage,
    UeStatusUpdate, UeTaskBase, DEFAULT_CHANNEL_CAPACITY,
};

/// nextgsim UE - 5G User Equipment Simulator
#[derive(Parser, Debug)]
#[command(name = "nr-ue")]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Path to the UE configuration file (YAML)
    #[arg(short = 'c', long = "config", value_name = "FILE")]
    config_file: String,

    /// Use specified IMSI number instead of the one in config file
    /// Format: 15 digits or "imsi-" prefix followed by 15 digits
    #[arg(short = 'i', long = "imsi", value_name = "IMSI")]
    imsi: Option<String>,

    /// Generate specified number of UEs starting from the given IMSI (1-512)
    #[arg(short = 'n', long = "num-of-UE", value_name = "NUM")]
    num_ue: Option<u32>,

    /// Starting delay in milliseconds for each of the UEs
    #[arg(short = 't', long = "tempo", value_name = "TEMPO")]
    tempo: Option<u64>,

    /// Disable CLI command interface for this instance
    #[arg(short = 'l', long = "disable-cmd")]
    disable_cmd: bool,

    /// Do not program the default route and source rule of each PDU session's
    /// TUN interface (packets from the session's address leave through it, and
    /// the kernel's reverse-path check of its downlink passes)
    #[arg(short = 'r', long = "no-routing-config")]
    no_routing_config: bool,
}

/// Parsed and validated CLI options
#[derive(Debug, Clone)]
pub struct UeOptions {
    /// Path to configuration file
    pub config_file: String,
    /// Override IMSI (without "imsi-" prefix)
    pub imsi: Option<String>,
    /// Number of UEs to spawn
    pub num_ue: u32,
    /// Delay between UE starts in milliseconds
    pub tempo: u64,
    /// Whether CLI is disabled
    pub disable_cmd: bool,
    /// Whether to skip routing configuration
    pub no_routing_config: bool,
}

impl UeOptions {
    /// Whether each PDU session's TUN interface gets its default route and
    /// source rule (#650): yes, unless the UE runs with `--no-routing-config`.
    const fn configure_routing(&self) -> bool {
        !self.no_routing_config
    }
}

impl TryFrom<Args> for UeOptions {
    type Error = anyhow::Error;

    fn try_from(args: Args) -> Result<Self> {
        // Validate and normalize IMSI
        let imsi = if let Some(imsi_arg) = args.imsi {
            let normalized = normalize_imsi(&imsi_arg)?;
            Some(normalized)
        } else {
            None
        };

        // Validate number of UEs
        let num_ue = if let Some(n) = args.num_ue {
            if n == 0 {
                bail!("Number of UEs must be at least 1");
            }
            if n > 512 {
                bail!("Number of UEs cannot exceed 512");
            }
            n
        } else {
            1
        };

        // Validate tempo
        let tempo = args.tempo.unwrap_or(0);

        Ok(UeOptions {
            config_file: args.config_file,
            imsi,
            num_ue,
            tempo,
            disable_cmd: args.disable_cmd,
            no_routing_config: args.no_routing_config,
        })
    }
}

/// Normalizes an IMSI string by removing the "imsi-" prefix if present.
/// Validates that the result is a valid 15-digit IMSI.
fn normalize_imsi(imsi: &str) -> Result<String> {
    let normalized = if imsi.len() > 5 && imsi.starts_with("imsi-") {
        imsi[5..].to_string()
    } else {
        imsi.to_string()
    };

    // Validate IMSI format (15 digits)
    if normalized.len() != 15 {
        bail!(
            "Invalid IMSI '{}': must be exactly 15 digits (got {} digits)",
            normalized,
            normalized.len()
        );
    }

    if !normalized.chars().all(|c| c.is_ascii_digit()) {
        bail!("Invalid IMSI '{normalized}': must contain only digits");
    }

    Ok(normalized)
}

/// The TUN task's configuration. `tun_name` is the interface name prefix:
/// `<tun_name><N>` (#427 review). `configure_routing` is off under
/// `--no-routing-config`: a session interface then gets no default route and no
/// source rule (#650).
/// The Remote ID the UAV tracking report carries (#599): the CAA-level UAV ID
/// when `uav_config.remote_id_enabled` is set, otherwise an empty ID, so the
/// report carries the position alone and the AMF geofence still runs on it.
///
/// This is the only thing the flag controls. Direct Remote ID broadcast (the
/// ASTM F3411 message set over PC5, TS 23.256 §5.5.1) is not implemented: the
/// `RemoteIdBroadcast` model in `rrc/uav.rs` has no encoder or transport.
fn uav_report_remote_id(uav: &UavConfig) -> String {
    if uav.remote_id_enabled {
        uav.uav_id.clone().unwrap_or_default()
    } else {
        String::new()
    }
}

fn tun_task_config(tun_name: Option<&str>, configure_routing: bool) -> TunTaskConfig {
    let mut tun_config = TunTaskConfig {
        configure_routing,
        ..TunTaskConfig::default()
    };
    if let Some(prefix) = tun_name {
        tun_config.name_prefix = prefix.to_string();
    }
    tun_config
}

/// Application state for a single UE instance
struct UeApp {
    /// UE instance ID (0-based index for multi-UE)
    instance_id: u32,
    /// Task manager for lifecycle management
    task_manager: TaskManager,
    /// Shutdown signal receiver
    #[allow(dead_code)]
    shutdown_rx: watch::Receiver<bool>,
}

impl UeApp {
    /// Creates a new UE application with the given configuration
    async fn new(
        config: UeConfig,
        instance_id: u32,
        disable_cmd: bool,
        configure_routing: bool,
    ) -> Result<Self> {
        // Log configuration summary
        if let Some(ref supi) = config.supi {
            info!("UE {}: SUPI={}", instance_id, supi);
        }
        info!(
            "UE {}: HPLMN={}-{}, gNB search list: {:?}",
            instance_id, config.hplmn.mcc, config.hplmn.mnc, config.gnb_search_list
        );

        // Read here, so that a wrong password file fails the start
        let dn_credentials = nextgsim_ue::nas::sm::DnCredentials::from_config(&config)
            .map_err(anyhow::Error::msg)?;

        // Build the task graph in the library (`nextgsim_ue::wiring`), which
        // installs the Rel-18 and 6G handles before anything clones the task
        // base (#452), and spawns the library tasks. The integration tests run
        // this same wiring.
        let wiring = UeWiring::new(config, DEFAULT_CHANNEL_CAPACITY);
        let task_base = wiring.task_base();
        let shutdown_rx = wiring.task_manager.shutdown_receiver();

        // Generate node name for CLI
        let node_name = format!("ue{instance_id}");
        let (task_manager, nas_rx) = wiring.spawn((!disable_cmd).then_some(node_name));

        // The NAS task and the TUN forwarding are binary code.
        Self::spawn_binary_tasks(task_base, nas_rx, configure_routing, dn_credentials);

        Ok(Self {
            instance_id,
            task_manager,
            shutdown_rx,
        })
    }

    /// Spawns the tasks whose code lives in the binary: the TUN task, the TUN
    /// forwarder and the NAS task. `task_base` must come from
    /// [`UeWiring::task_base`], so it already carries every optional handle.
    fn spawn_binary_tasks(
        task_base: UeTaskBase,
        nas_rx: tokio::sync::mpsc::Receiver<TaskMessage<NasMessage>>,
        configure_routing: bool,
        dn_credentials: Vec<nextgsim_ue::nas::sm::DnCredentials>,
    ) {
        // Create TUN task channel
        let (tun_tx, tun_rx) = tokio::sync::mpsc::channel::<TunMessage>(64);
        let (tun_app_tx, mut tun_app_rx) = tokio::sync::mpsc::channel::<TunAppMessage>(64);
        // The PSIs whose uplink user data can be sent, as a bitmap (bit n = PSI
        // n; issues #267, #601): written by the NAS task, which owns the CM
        // state, the service request procedure and each session's user-plane
        // state, and read by the TUN forwarder below, which holds a session's
        // data until its bit is set.
        let (up_ready_tx, mut up_ready_rx) = watch::channel(0u16);

        // Spawn TUN task (handles TUN interface for user plane data)
        let tun_config = tun_task_config(task_base.config.tun_name.as_deref(), configure_routing);
        tokio::spawn(async move {
            let mut tun_task = TunTask::new(tun_config, tun_app_tx);
            tun_task.run(tun_rx).await;
        });
        info!("TUN task spawned");

        // Spawn TUN app message handler (logs TUN events)
        let rls_tx_for_tun = task_base.rls_tx.clone();
        let nas_tx_for_tun = task_base.nas_tx.clone();
        // URSP traffic classification (issue #97), captured here because the TUN
        // forwarding closure has no access to the config afterwards.
        let ursp_classification_enabled = task_base.config.ursp_evaluation;
        let (ursp_os_id, ursp_os_app_id) =
            nextgsim_ue::nas::sm::ApplicationDescriptor::configured_os_identity(&task_base.config);
        tokio::spawn(async move {
            let mut uplink_buffer = UplinkBuffer::default();
            loop {
                let msg = tokio::select! {
                    msg = tun_app_rx.recv() => match msg {
                        Some(msg) => msg,
                        None => break,
                    },
                    changed = up_ready_rx.changed() => {
                        if changed.is_err() {
                            break;
                        }
                        let ready = *up_ready_rx.borrow_and_update();
                        if ready & uplink_buffer.held_psis() != 0 {
                            let held = uplink_buffer.drain_ready(ready);
                            info!(
                                "User plane ready (PSIs {ready:#06x}): sending {} held uplink packet(s)",
                                held.len()
                            );
                            for (psi, pdu) in held {
                                let _ = rls_tx_for_tun
                                    .send(RlsMessage::DataPduDelivery { psi, pdu })
                                    .await;
                            }
                        }
                        continue;
                    }
                };
                let app = msg
                    .ip_packet()
                    .filter(|_| ursp_classification_enabled)
                    .and_then(nextgsim_ue::nas::sm::ApplicationDescriptor::from_uplink_packet)
                    .map(|app| Box::new(app.with_os_identity(ursp_os_id, ursp_os_app_id.clone())));
                match msg {
                    TunAppMessage::InterfaceCreated { psi, name } => {
                        info!("TUN interface created: {} for PSI {}", name, psi);
                    }
                    TunAppMessage::InterfaceDestroyed { psi } => {
                        info!("TUN interface destroyed for PSI {}", psi);
                        // Its session was released: no user plane comes back
                        // for what it still holds (#601).
                        let discarded = uplink_buffer.discard(psi);
                        if discarded > 0 {
                            info!(
                                "Discarded {discarded} held uplink packet(s) of released PSI {psi}"
                            );
                        }
                    }
                    TunAppMessage::UplinkData { psi, data }
                    | TunAppMessage::UplinkFrame { psi, data } => {
                        trace!("TUN uplink data: PSI={}, len={}", psi, data.len());
                        // `app` classifies the flow for URSP evaluation (issue #97). Only
                        // when the switch is on: classification is cheap but the
                        // descriptor it produces drives session establishment, and
                        // the default build must not start sessions a URSP rule
                        // asked for when URSP is off.
                        //
                        // The packet itself still goes out on the tunnel it arrived
                        // on -- see the ceiling note on the handler.
                        //
                        // Tell the NAS task uplink data is waiting. It decides
                        // whether that needs a Service Request: none if the
                        // session's user plane is up, none while one is already
                        // in progress (T3517 running, TS 24.501 §5.6.1.2, #317)
                        // -- so a burst of packets still sends ONE request -- and
                        // none while the session's re-establishment backs off
                        // (#601).
                        //
                        // The PSI travels with the trigger: it becomes the Uplink
                        // data status bit the SERVICE REQUEST advertises
                        // (TS 24.501 §5.6.1.2). Dropping it here, as before, meant
                        // the request asked the network to reactivate a fixed PSI 13
                        // that no session ever uses.
                        let _ = nas_tx_for_tun
                            .send(NasMessage::InitiateServiceRequest {
                                app,
                                psi: u8::try_from(psi).ok(),
                            })
                            .await;
                        // Forward uplink data to RLS for transmission to gNB --
                        // or hold it while the session's user plane is down: from
                        // CM-IDLE the gNB has no context for this UE and dropped
                        // the packet that triggered the service request (#267);
                        // in CM-CONNECTED it has no tunnel for a session whose
                        // user plane was not re-established (#601).
                        let ready = *up_ready_rx.borrow();
                        let to_send = uplink_buffer.offer(ready, psi, data);
                        if ready & psi_bit(psi) == 0 {
                            debug!(
                                "User plane of PSI {psi} not ready: holding uplink packet \
                                 ({} held)",
                                uplink_buffer.len()
                            );
                        }
                        for (psi, pdu) in to_send {
                            let _ = rls_tx_for_tun
                                .send(RlsMessage::DataPduDelivery { psi, pdu })
                                .await;
                        }
                    }
                    TunAppMessage::Error { message } => {
                        warn!("TUN error: {}", message);
                    }
                }
            }
        });

        // Spawn NAS task (handles MM and SM procedures)
        let nas_task_base = task_base.clone();
        tokio::spawn(async move {
            Self::run_nas_task(nas_task_base, nas_rx, tun_tx, up_ready_tx, dn_credentials).await
        });
        info!("NAS task spawned");
    }

    /// Runs the NAS task (handles MM and SM procedures)
    async fn run_nas_task(
        task_base: UeTaskBase,
        mut rx: tokio::sync::mpsc::Receiver<TaskMessage<NasMessage>>,
        tun_tx: tokio::sync::mpsc::Sender<TunMessage>,
        up_ready_tx: watch::Sender<u16>,
        dn_credentials: Vec<nextgsim_ue::nas::sm::DnCredentials>,
    ) {
        use nextgsim_nas::ies::RegistrationType;
        use nextgsim_ue::nas::mm::{MmOrchestrator, MmUeIdentity};
        use nextgsim_ue::nas::sm::{SmOrchestrator, SmSessionParams};
        use nextgsim_ue::rrc::cell_selection::{
            parse_configured_plmn, plmn_from_bcd, plmn_to_bcd, Plmn, PlmnSelector,
        };

        info!("NAS task started");

        // MM procedure orchestrator: owns the MM state machine, the NAS
        // timers and the NAS security context (TS 24.501 Section 5)
        if let Err(e) = build_suci_from_config(&task_base.config) {
            // No fallback to the null scheme: a UE configured for ECIES
            // must not reveal its SUPI (TS 33.501 Section 6.12)
            error!("Cannot build SUCI from configuration: {e}; NAS task aborting");
            return;
        }
        let identity = MmUeIdentity::from_config(&task_base.config);
        // TS 24.501 Annex C.1: rehydrate the 5G-GUTI, last visited TAI, update
        // status and native NAS security context when the operator configured a
        // state file, so a restart registers GUTI-first with the stored ngKSI
        // instead of running a fresh authentication. With no `state_file` this
        // is `MmOrchestrator::new` and nothing touches the filesystem.
        let mut orch = MmOrchestrator::from_config(identity, &task_base.config);
        // SLPP names this UE by its application layer ID; the simulator uses the
        // ProSe Layer-2 ID for it (see `nas::slpp`, nextgcore #557).
        orch.set_slpp_application_layer_id(nextgsim_ue::nas::slpp::application_layer_id(
            u64::from(
                task_base
                    .config
                    .prose_config
                    .clone()
                    .unwrap_or_default()
                    .local_l2_id,
            ),
        ));
        // A restored snapshot may already carry a 5G-GUTI, so the AS can have a
        // paging identity before the first NAS procedure runs (TS 38.331
        // §5.3.2.3). A no-op when there is no stored GUTI.
        sync_as_identities(&mut orch, &task_base).await;

        // SM procedure orchestrator: owns the per-PSI session state, PSI /
        // PTI allocation and the SM timers (TS 24.501 Section 6). The UE only
        // accepts the spec-conformant PDU Session Establishment Accept wire
        // format (TS 24.501 Table 8.3.2.1.1); there is no legacy compat path.
        let mut sm_orch = SmOrchestrator::new();
        sm_orch.set_dn_credentials(dn_credentials);
        sm_orch.set_ims(task_base.config.ims.enabled);
        // URSP evaluation (TS 24.526 §5.2, #47): install the configured rules and
        // the switch. Inert unless `ursp_evaluation` is set, in which case a
        // matching rule's route selection descriptor overrides the static session
        // parameters below.
        sm_orch.set_ursp_policy(nextgsim_ue::nas::sm::UrspPolicy::from_config(
            &task_base.config,
        ));
        // #608: a configured session the network released by synchronisation is
        // established again, unless the config turns that off.
        sm_orch.set_reestablish_released_sessions(task_base.config.reestablish_configured_sessions);
        let sm_session_params = SmSessionParams::from_config(&task_base.config);
        let has_own_sessions = sm_session_params
            .iter()
            .any(|p| p.subscription_index == task_base.config.subscription_index());

        // MINT (Rel-18, TS 23.761, #419): every subscription is its own UE
        // instance with its own RLS identity, RRC connection, NAS and TUN
        // (`UeConfig::subscription_configs`), so this one drives its own
        // subscription only.

        // TS 23.122 PLMN selector (automatic mode), consuming the MM
        // orchestrator's forbidden-PLMN list
        let home_plmn = Plmn::new(
            task_base.config.hplmn.mcc,
            task_base.config.hplmn.mnc,
            task_base.config.hplmn.long_mnc,
        );
        let mut plmn_selector = PlmnSelector::new(home_plmn);
        // TS 23.122 §3.1: the EHPLMN list is read from the USIM (EF_EHPLMN). In
        // this simulation the USIM provides the configured HPLMN; when no
        // explicit EF_EHPLMN list is configured the HPLMN derived from the IMSI
        // is the (single) equivalent-HPLMN entry, so seed the selector with it.
        plmn_selector.set_ehplmn_list(vec![home_plmn]);
        // TS 23.122 §4.4.3.1.1 preference lists and §4.4.3.3 timer T from
        // configuration (issue #49). The setters existed and had no production
        // caller, so a configured preference could not influence selection and the
        // periodic-search interval could not be changed at all.
        //
        // An unparsable entry is DROPPED with a warning rather than silently read as
        // some other PLMN: a preference list is an ordering, and a wrong entry in it
        // sends the UE to the wrong network.
        let parse_plmn_list = |entries: &[String], label: &str| -> Vec<Plmn> {
            entries
                .iter()
                .filter_map(|entry| match parse_configured_plmn(entry) {
                    Some(plmn) => Some(plmn),
                    None => {
                        warn!("Ignoring unparsable {label} PLMN '{entry}' (expected <mcc>-<mnc>)");
                        None
                    }
                })
                .collect()
        };
        let user_preferred =
            parse_plmn_list(&task_base.config.plmn_user_preferred, "user-preferred");
        let operator_preferred = parse_plmn_list(
            &task_base.config.plmn_operator_preferred,
            "operator-preferred",
        );
        if !user_preferred.is_empty() || !operator_preferred.is_empty() {
            info!(
                "PLMN preferences: {} user-preferred, {} operator-preferred",
                user_preferred.len(),
                operator_preferred.len()
            );
        }
        plmn_selector.set_user_preferred(user_preferred);
        orch.set_configured_operator_plmns(
            operator_preferred
                .into_iter()
                .map(|plmn| plmn_to_bcd(&plmn))
                .collect(),
        );
        plmn_selector
            .set_operator_preferred(orch.operator_plmns().iter().map(plmn_from_bcd).collect());
        if let Some(secs) = task_base.config.plmn_hp_search_interval_secs {
            plmn_selector.set_hp_search_interval(secs);
            info!("Higher-priority PLMN search interval (timer T) set from config: {secs}s");
        }

        let mut pdu_counter: u32 = 0;
        // The category of the cell the UE last camped on, for the registration
        // `enable-5gs` starts there (#686). `None` until the first camp.
        let mut camped_cell_category = None;

        // UAV tracking-report cadence (Rel-18, TS 23.256). `uav_report_ticks`
        // counts NAS timer ticks once the aerial UE is registered; the report
        // position is the configured flight altitude at a fixed simulated
        // coordinate so the AMF geofence is exercised end to end.
        let mut uav_report_ticks: u64 = 0;
        let mut uav_report_due = false;
        let uav_report_position: (f64, f64, f64) = task_base
            .config
            .uav_config
            .as_ref()
            .map(|u| (37.7749, -122.4194, u.max_altitude_meters))
            .unwrap_or((0.0, 0.0, 0.0));

        // 1-second tick driving the NAS timers (T3510/T3511/T3502/T3512/
        // ..., T3580/T3581/T3582, SM back-off and the higher-priority PLMN
        // periodic search)
        let mut timer_tick = tokio::time::interval(Duration::from_secs(1));
        // The simulated position moves from here on, as it does in the RLS task,
        // which starts at the same moment.
        let started_at = std::time::Instant::now();
        timer_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        // SL-PRS transmission occasions (TS 23.586 §5.3.3, issue #136): the
        // stimulus the ranging pipeline had none of. Driven on the interval
        // `RangingConfig::interval_ms` names -- the ranging task's own maths is
        // per-occasion, so the cadence has to be the configured one and not the
        // 1 s NAS tick.
        //
        // Only when ranging is ENABLED, which it is not by default: the select arm
        // below carries the same condition as a guard, so a default UE never wakes
        // for it. The interval is still constructed because a `select!` arm needs
        // one; the parked period is long precisely so that construction costs
        // nothing if the guard is ever removed by accident.
        let sl_prs_period = task_base
            .config
            .ranging_config
            .as_ref()
            .filter(|c| c.enabled)
            // A zero interval would panic inside `interval()`, so it is clamped
            // rather than trusted.
            .map(|c| Duration::from_millis(u64::from(c.interval_ms.max(1))));
        let sl_prs_enabled = sl_prs_period.is_some();
        let mut sl_prs_tick =
            tokio::time::interval(sl_prs_period.unwrap_or(Duration::from_secs(3600)));
        sl_prs_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        // The App task gates its CLI commands on the 5GMM state, which only
        // this task holds (issue #266). Published at the top of every
        // iteration, so whatever the previous message changed -- including an
        // arm that `continue`s -- reaches the App task before the next one is
        // read.
        let mut mm_state_publisher = MmStatePublisher::new();

        loop {
            // Whatever sent the last messages: their COUNTs may be used up.
            let outs = orch.end_worn_out_context();
            if !outs.is_empty() {
                process_mm_outputs(
                    outs,
                    &mut orch,
                    &mut sm_orch,
                    &sm_session_params,
                    &mut plmn_selector,
                    &task_base,
                    &tun_tx,
                    &mut pdu_counter,
                )
                .await;
            }
            // Published at the top of every iteration, so the state change any
            // arm made (Service Accept, RRC release, ...) reaches the TUN
            // forwarder before the next message is read. send_if_modified wakes
            // the forwarder only on a real change.
            // Only sessions the UE has: a released one's held uplink waits for
            // its TUN interface to go, and is discarded then (#601).
            let ready = orch.uplink_ready_psis() & orch.active_pdu_sessions();
            // The expiry of T3324 and the end of a connection change when the UE
            // listens for a page, with no message to send (nextgcore #3632).
            orch.set_has_emergency_session(sm_orch.has_emergency_session());
            orch.set_signalling_after(sm_orch.signalling_after(has_own_sessions));
            sync_as_identities(&mut orch, &task_base).await;
            up_ready_tx.send_if_modified(|current| {
                let changed = *current != ready;
                *current = ready;
                changed
            });
            if let Some(update) = mm_state_publisher.poll(orch.state()) {
                let _ = task_base
                    .app_tx
                    .send(AppMessage::StatusUpdate(update))
                    .await;
            }
            // The CM state rides the same publisher (issue #270).
            if let Some(update) = mm_state_publisher.poll_cm(orch.state()) {
                let _ = task_base
                    .app_tx
                    .send(AppMessage::StatusUpdate(update))
                    .await;
            }
            if orch.sms().is_some() {
                if let Some(update) = mm_state_publisher.poll_sms(orch.sms_allowed()) {
                    let _ = task_base
                        .app_tx
                        .send(AppMessage::StatusUpdate(update))
                        .await;
                }
            }
            if let Some(supported) = orch.ims_voice() {
                if let Some(update) = mm_state_publisher.poll_ims_voice(supported) {
                    let _ = task_base
                        .app_tx
                        .send(AppMessage::StatusUpdate(update))
                        .await;
                }
            }
            tokio::select! {
            _ = sl_prs_tick.tick(), if sl_prs_enabled => {
                // The occasion itself is the sidelink task's business: it owns the
                // SL-PRS resources and the positioning engine, and it reports what
                // it measures to the ranging task. Feature-gated because that whole
                // module is (issue #54's increment 1), which is why the ranging
                // stimulus needs the `sidelink` feature as well as the runtime flag.
                #[cfg(feature = "sidelink")]
                if let Some(ref rel18) = task_base.rel18 {
                    // Imported here rather than at the top: the only user is this
                    // sidelink-gated block, and a default build would carry an
                    // unused import.
                    use nextgsim_ue::tasks::RangingMessage;
                    let timestamp_ms = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_millis() as u64)
                        .unwrap_or(0);
                    let _ = rel18
                        .sidelink_tx
                        .send(SidelinkMessage::SlPrsOccasion { timestamp_ms })
                        .await;
                    // Then ask the ranging task to publish what it holds toward the
                    // LMF (issue #137). No response channel: the report goes to the
                    // NAS task, which is where the SLPP endpoint lives. It therefore
                    // reflects the measurements that have ARRIVED, so it lags this
                    // occasion's by one interval -- the two travel different channels
                    // and a report cannot wait for them without blocking this loop.
                    let _ = rel18
                        .ranging_tx
                        .send(RangingMessage::ReportToLmf { response_tx: None })
                        .await;
                }
            }
            _ = timer_tick.tick() => {
                let outs = orch.tick();
                process_mm_outputs(
                    outs,
                    &mut orch,
                    &mut sm_orch,
                    &sm_session_params,
                    &mut plmn_selector,
                    &task_base,
                    &tun_tx,
                    &mut pdu_counter,
                )
                .await;
                // #409 follow-up: a 5GSM retransmission waits for a NAS
                // signalling connection, and from 5GMM-IDLE asks for one
                let (mm_outs, sm_outs) = nextgsim_ue::nas::drive_sm_timers(&mut orch, &mut sm_orch);
                process_mm_outputs(
                    mm_outs,
                    &mut orch,
                    &mut sm_orch,
                    &sm_session_params,
                    &mut plmn_selector,
                    &task_base,
                    &tun_tx,
                    &mut pdu_counter,
                )
                .await;
                process_sm_outputs(sm_outs, &mut orch, &task_base, &tun_tx, &mut pdu_counter)
                    .await;
                // #379: a configured PDU session whose establishment failed is
                // asked for again once its back-off timer expires or is
                // stopped, or after the UE's own wait (TS 24.501 §6.4.1.4.2).
                let (mm_outs, sm_outs) =
                    nextgsim_ue::nas::drive_session_retries(&mut orch, &mut sm_orch);
                process_mm_outputs(
                    mm_outs,
                    &mut orch,
                    &mut sm_orch,
                    &sm_session_params,
                    &mut plmn_selector,
                    &task_base,
                    &tun_tx,
                    &mut pdu_counter,
                )
                .await;
                process_sm_outputs(sm_outs, &mut orch, &task_base, &tun_tx, &mut pdu_counter)
                    .await;

                // The location events that the network asked for (nextgsim#974,
                // TS 23.273 §6.3.1), over the position that the heartbeats carry.
                let elapsed = started_at.elapsed();
                let position = task_base.config.sim_position_m_at(elapsed);
                let mut mm_outs =
                    nextgsim_ue::nas::drive_location_events(&mut orch, elapsed, position);
                mm_outs.extend(nextgsim_ue::nas::drive_sms(&mut orch, elapsed));
                process_mm_outputs(
                    mm_outs,
                    &mut orch,
                    &mut sm_orch,
                    &sm_session_params,
                    &mut plmn_selector,
                    &task_base,
                    &tun_tx,
                    &mut pdu_counter,
                )
                .await;

                // UAV tracking report (Rel-18, TS 23.256): once the aerial UE
                // is registered, periodically report its position so the AMF
                // can run the geofence and enforce flight authorization. The
                // report carries the UAV's Remote ID only when
                // `remote_id_enabled` is set (see `uav_report_remote_id`); the
                // gNB relays it to the AMF as Uplink NAS Transport.
                if let Some(uav) = task_base.config.uav_config.as_ref().filter(|u| u.is_aerial_ue) {
                    if orch.state().is_registered() {
                        uav_report_ticks += 1;
                        // Report at ~5 s cadence after registration.
                        uav_report_due |= uav_report_ticks.is_multiple_of(5);
                    }
                    let caa_id = uav_report_remote_id(uav);
                    // Default flight position: the configured max altitude at a
                    // fixed simulated coordinate, so the report exercises the AMF
                    // geofence end to end.
                    let (lat, lon, alt) = uav_report_position;
                    let mm_outs = nextgsim_ue::nas::drive_uav_report(
                        &mut orch,
                        &mut uav_report_due,
                        |orch| orch.build_uav_tracking_report(&caa_id, lat, lon, alt, 1),
                    );
                    process_mm_outputs(
                        mm_outs,
                        &mut orch,
                        &mut sm_orch,
                        &sm_session_params,
                        &mut plmn_selector,
                        &task_base,
                        &tun_tx,
                        &mut pdu_counter,
                    )
                    .await;
                }

                // Higher-priority PLMN periodic search (TS 23.122 4.4.3.3)
                // or steering of roaming (TS 23.122 C.2, C.3)
                if orch.plmn_search_due(&mut plmn_selector) {
                    perform_plmn_selection(
                        &mut orch,
                        &mut plmn_selector,
                        home_plmn,
                        &task_base,
                        &mut pdu_counter,
                    )
                    .await;
                }
            }
            recv = rx.recv() => match recv {
                Some(TaskMessage::Message(msg)) => {
                    match msg {
                        NasMessage::NasNotify => {
                            info!("NAS notify received");
                        }
                        NasMessage::NasDelivery { pdu } => {
                            info!("NAS delivery: len={}", pdu.len());
                            take_downlink_nas(
                                pdu.data(),
                                &mut orch,
                                &mut sm_orch,
                                &sm_session_params,
                                &mut plmn_selector,
                                &task_base,
                                &tun_tx,
                                &mut pdu_counter,
                            )
                            .await;
                        }
                        NasMessage::RrcConnectionSetup
                        | NasMessage::RrcConnectionResumed
                        | NasMessage::RrcConnectionFallback
                        | NasMessage::RrcConnectionSuspended
                        | NasMessage::RadioLinkFailure
                        | NasMessage::RrcConnectionRelease => {
                            // #642: the orchestrator hands each to its handler,
                            // where a test pins the routing. A release and a
                            // radio link failure can start a registration that
                            // waited for the connection to go (TS 24.501
                            // §5.5.2.3.2, #265); a suspend is 5GMM-CONNECTED with
                            // RRC inactive indication, the secure exchange and
                            // user plane kept for the resume (§5.3.1.4, #603,
                            // #726); a
                            // fallback enters 5GMM-IDLE and sends the message
                            // the RRCSetupComplete carries (§5.3.1.2, #669).
                            if let Some(event) = msg.rrc_connection_event() {
                                let outs = orch.on_rrc_connection_event(event);
                                process_mm_outputs(
                                    outs,
                                    &mut orch,
                                    &mut sm_orch,
                                    &sm_session_params,
                                    &mut plmn_selector,
                                    &task_base,
                                    &tun_tx,
                                    &mut pdu_counter,
                                )
                                .await;
                            }
                        }
                        NasMessage::UplinkNasNotSent { pdu } => {
                            let outs = nextgsim_ue::nas::uplink_not_sent(
                                &mut orch,
                                &mut sm_orch,
                                pdu.data(),
                            );
                            process_mm_outputs(
                                outs,
                                &mut orch,
                                &mut sm_orch,
                                &sm_session_params,
                                &mut plmn_selector,
                                &task_base,
                                &tun_tx,
                                &mut pdu_counter,
                            )
                            .await;
                        }
                        NasMessage::HandoverContainer { attempt, contents } => {
                            let keys = orch.take_handover_container(&contents).map_err(|e| {
                                warn!("The NAS container of the handover command is invalid: {e}");
                            });
                            let checked = RrcMessage::HandoverContainerChecked {
                                attempt,
                                keys: keys.ok(),
                            };
                            let _ = task_base.rrc_tx.send(checked).await;
                        }
                        NasMessage::HandoverEnded { is_complete } => {
                            orch.handover_ended(is_complete);
                        }
                        NasMessage::UserPlaneIndication { psi, established } => {
                            // TS 24.501 §5.6.1.1 NOTE 1 (#605): the TUN forwarder
                            // learns the change from the ready PSIs published at the
                            // top of the loop.
                            info!(
                                "PSI {psi}: user plane {} (lower layers)",
                                if established { "established" } else { "released" }
                            );
                            orch.on_user_plane_indication(psi, established);
                        }
                        NasMessage::RrcEstablishmentFailure => {
                            warn!("RRC establishment failure");
                            // A lower-layer failure before the service request
                            // completed aborts it (TS 24.501 §5.6.1.7 l), #316).
                            // A failed resume in RRC inactive indication enters
                            // 5GMM-IDLE and recovers the connection (§5.3.1.4,
                            // #726).
                            let outs = orch.on_rrc_establishment_failure();
                            process_mm_outputs(
                                outs,
                                &mut orch,
                                &mut sm_orch,
                                &sm_session_params,
                                &mut plmn_selector,
                                &task_base,
                                &tun_tx,
                                &mut pdu_counter,
                            )
                            .await;
                        }
                        NasMessage::RrcResumeFailure { barred, attempt } => {
                            warn!("RRC resume failure of {attempt} (access barred for {barred})");
                            // TS 24.501 §5.3.1.4 a) (#738): with access barring
                            // the UE stays in RRC inactive indication.
                            let outs = orch.on_rrc_resume_failure(barred, attempt);
                            process_mm_outputs(
                                outs,
                                &mut orch,
                                &mut sm_orch,
                                &sm_session_params,
                                &mut plmn_selector,
                                &task_base,
                                &tun_tx,
                                &mut pdu_counter,
                            )
                            .await;
                        }
                        NasMessage::AccessBarringAlleviated { categories } => {
                            // TS 38.331 §5.3.14.4 (#738): the held uplink asks again.
                            let outs = orch.on_access_barring_alleviated(categories);
                            process_mm_outputs(
                                outs,
                                &mut orch,
                                &mut sm_orch,
                                &sm_session_params,
                                &mut plmn_selector,
                                &task_base,
                                &tun_tx,
                                &mut pdu_counter,
                            )
                            .await;
                        }
                        NasMessage::AccessBarred { barred, attempt } => {
                            // TS 24.501 §5.5.1.2.7 b), ba), §5.6.1.7 (#743, #744):
                            // the procedure is not started; the alleviation starts it.
                            warn!("RRC: attempt of {attempt} failed, access barred for {barred}");
                            let outs = orch.on_access_barred(barred, attempt);
                            process_mm_outputs(
                                outs,
                                &mut orch,
                                &mut sm_orch,
                                &sm_session_params,
                                &mut plmn_selector,
                                &task_base,
                                &tun_tx,
                                &mut pdu_counter,
                            )
                            .await;
                        }
                        NasMessage::Paging { paging_s_tmsi } => {
                            info!(
                                "Paging received for {} of this UE's identities: {:02x?}",
                                paging_s_tmsi.len(),
                                paging_s_tmsi
                            );

                            // A registered UE in 5GMM-IDLE answers with a
                            // SERVICE REQUEST; in RRC inactive indication the
                            // paging moves it to 5GMM-IDLE first (TS 24.501
                            // §5.3.1.4, #739).
                            let outs = orch.on_paging();
                            process_mm_outputs(
                                outs,
                                &mut orch,
                                &mut sm_orch,
                                &sm_session_params,
                                &mut plmn_selector,
                                &task_base,
                                &tun_tx,
                                &mut pdu_counter,
                            )
                            .await;
                        }
                        NasMessage::ActiveCellChanged {
                            previous_tai,
                            serving_tai,
                            available_plmns: reported_plmns,
                            serving_plmn: reported_serving_plmn,
                            cell_category,
                        } => {
                            info!(
                                "Active cell changed from TAI: {:?} to {:?}",
                                previous_tai, serving_tai
                            );
                            orch.set_serving_tai(serving_tai.encode());
                            camped_cell_category = Some(cell_category);
                            // Refresh the selector's available-PLMN candidate set
                            // from the radio report (TS 23.122 §4.4.3); an empty
                            // report leaves the last-known set in place.
                            if !reported_plmns.is_empty() {
                                plmn_selector.set_available_plmns(reported_plmns);
                            }
                            // Remember which PLMN the UE is actually camped on, so a
                            // successful registration records the REAL RPLMN rather
                            // than the configured home PLMN (issue #49).
                            if let Some(plmn) = reported_serving_plmn {
                                plmn_selector.set_serving_plmn(Some(plmn));
                            }
                            let is_update = orch.registration_update_on_cell_change();
                            if (is_update || orch.initial_registration_on_cell_change())
                                && select_plmn_on_cell(
                                    orch.forbidden_plmns(),
                                    &mut plmn_selector,
                                    cell_category,
                                    &task_base,
                                )
                                .await
                            {
                                // RRC says what the cell selection for that PLMN gives, and
                                // the registration starts then.
                            } else if is_update {
                                // A failed update's scheduled retry (T3511/T3502)
                                // is bypassed only by a TAI change, and T3346 is
                                // respected (TS 24.501 §5.2.3.2.3 d), nextgsim
                                // #277): see the method.
                                // Mobility registration update trigger
                                // (TS 24.501 Section 5.5.1.3.2)
                                let outs = orch.start_registration(
                                    RegistrationType::MobilityRegistrationUpdating,
                                );
                                process_mm_outputs(
                                    outs,
                                    &mut orch,
                                    &mut sm_orch,
                                    &sm_session_params,
                                    &mut plmn_selector,
                                    &task_base,
                                    &tun_tx,
                                    &mut pdu_counter,
                                )
                                .await;
                            } else if orch.initial_registration_on_cell_change() {
                                // Initial registration on first camp, and the ONLY
                                // initial-attach trigger: the library RrcTask emits
                                // ActiveCellChanged when it camps on a cell, and
                                // issue #30 removed the inline loop that used to
                                // drive the attach from a NasMessage::PerformMmCycle
                                // self-message (that variant and its handler were
                                // subsequently deleted as unreachable — nothing ever
                                // sent it again). The method decides (#620): no
                                // registration from 5GMM-NULL (a switch-off, or 5GS
                                // services disabled) or without a valid USIM, and
                                // none while a retry is scheduled (T3511/T3502,
                                // nextgsim #275). Its 5GMM-REGISTERED-INITIATED term
                                // makes this one-shot: while a registration is in flight
                                // (5GMM-REGISTERED-INITIATED still reports rm_state
                                // DEREGISTERED) a re-entrant ActiveCellChanged from a
                                // mid-attach cell reselection is dropped here rather
                                // than blocking the NAS loop on the sleep below
                                // (restores the deleted loop's registration_triggered
                                // latch). Give the gNB a moment to finish NG Setup
                                // with the AMF first.
                                tokio::time::sleep(tokio::time::Duration::from_millis(1000))
                                    .await;
                                // TS 38.304 §4.4 and TS 23.122 §3.3: on an
                                // ACCEPTABLE-only cell the UE is in the
                                // limited-service state and may perform only
                                // EMERGENCY registration. It used to attempt normal
                                // initial registration on any cell it could camp on,
                                // claiming a service the cell cannot give it
                                // (issue #50).
                                let registration_type =
                                    registration_type_for_cell_category(cell_category);
                                if registration_type
                                    != RegistrationType::InitialRegistration
                                {
                                    warn!(
                                        "Camped on a {cell_category:?} cell: limited \
                                         service, so attempting {registration_type:?} \
                                         rather than normal initial registration \
                                         (TS 38.304 §4.4, TS 23.122 §3.3)"
                                    );
                                }
                                let outs = orch.start_registration(registration_type);
                                process_mm_outputs(
                                    outs,
                                    &mut orch,
                                    &mut sm_orch,
                                    &sm_session_params,
                                    &mut plmn_selector,
                                    &task_base,
                                    &tun_tx,
                                    &mut pdu_counter,
                                )
                                .await;
                            }
                        }
                        NasMessage::ServingCellMeasurement {
                            phys_cell_id,
                            rsrp_dbm,
                        } => {
                            // The raw material of an LPP E-CID report (#46). Mapped to
                            // the TS 36.133 report value here rather than at the RRC
                            // end, so the message carries the measurement itself and
                            // the encoding lives with the codec that needs it.
                            use nextgsim_ue::nas::lpp::{
                                rsrp_report_value, ServingCellMeasurements,
                            };
                            debug!(
                                "Serving cell measurement: PCI {phys_cell_id}, {rsrp_dbm} dBm"
                            );
                            orch.set_serving_cell_measurements(ServingCellMeasurements {
                                phys_cell_id,
                                arfcn: task_base.config.lpp_arfcn_eutra,
                                // A genuine value: #99's frame clock is the same one
                                // the paging-occasion calculation uses, so the SFN in
                                // a report is the SFN the UE is actually counting.
                                system_frame_number: Some(
                                    nextgsim_common::frame_clock::current_sfn(),
                                ),
                                rsrp_result: Some(rsrp_report_value(rsrp_dbm)),
                                // Not measured anywhere in this UE; see
                                // `nas::lpp`'s module documentation.
                                rsrq_result: None,
                                // NR E-CID (#330): the level itself, mapped per
                                // TS 38.133 §10.1.6.1 at report time, and the NR
                                // carrier this UE is configured for.
                                rsrp_dbm: Some(rsrp_dbm),
                                nr_arfcn: task_base.config.dl_arfcn,
                            });
                        }
                        NasMessage::ServingCell { cell } => orch.set_serving_cell(cell),
                        NasMessage::SidelinkRttMeasurements { measurements } => {
                            // The ranging task's SL-RTT measurements reaching the SLPP
                            // endpoint (nextgcore #557). Held until an LMF asks for
                            // location information, which is the direction the
                            // procedure runs (TS 38.355 §5.3).
                            debug!(
                                "SL-RTT: {} measurement(s) available to the LMF",
                                measurements.len()
                            );
                            orch.set_sl_rtt_measurements(measurements);
                        }
                        NasMessage::RrcFallbackIndication => {
                            info!("RRC fallback indication");
                        }
                        NasMessage::UplinkDataDelivery { psi, data } => {
                            // This is actually downlink data (from network to UE)
                            // Write it to the TUN interface
                            trace!("Downlink data received: psi={}, len={}", psi, data.len());
                            let _ = tun_tx.send(TunMessage::WriteData { psi, data }).await;
                        }
                        NasMessage::InitiateServiceRequest { app, psi } => {
                            // URSP steering for the classified flow (issue #97,
                            // TS 24.526 §5.2). This is the production caller
                            // `start_establishment_for_app` never had: a session
                            // matching the rule's route selection descriptor is
                            // established, or an existing one carrying those
                            // parameters is reused.
                            //
                            // CEILING: the packet that triggered this has already
                            // been forwarded on the tunnel it arrived on. Steering
                            // decides which session EXISTS and carries the rule's
                            // parameters -- which is what TS 24.526 §5.2 selects and
                            // what this issue's criterion asks for -- not which
                            // tunnel this particular packet took. Re-tunnelling a
                            // packet mid-flight would need a flow table on the data
                            // path, which is a throughput change rather than a
                            // policy one.
                            let mut steered = Vec::new();
                            if let Some(app) = app {
                                // The FIRST configured session's parameters are the
                                // base a URSP route selection descriptor overrides.
                                // A UE with no configured session has nothing to
                                // establish, and the classification is dropped
                                // rather than a session being invented for it.
                                let base = sm_session_params.first();
                                let (selected, outs) = match base {
                                    Some(base) => {
                                        sm_orch.start_establishment_for_app(&app, base)
                                    }
                                    None => (None, Vec::new()),
                                };
                                if !outs.is_empty() || selected.is_some() {
                                    info!(
                                        "URSP: flow classified (proto={:?}, port={:?}) -> PSI {:?}",
                                        app.protocol, app.port, selected
                                    );
                                }
                                steered = outs;
                            }
                            // Data-triggered Service Request (TS 24.501 §5.6.1.1,
                            // §5.6.1.2): from 5GMM-IDLE, or from CM-CONNECTED for a
                            // session whose user plane is down (#288, #601). The
                            // orchestrator decides: none while the session's user
                            // plane is up, one procedure at a time (#317), none
                            // while the session's re-establishment backs off, and
                            // the Uplink data status names the down sessions with
                            // held uplink. The PSI is the one the TUN write arrived
                            // on, not the hardcoded 0x2000 (PSI 13) this used to
                            // send.
                            let outs = orch.uplink_pending(psi);
                            process_mm_outputs(
                                outs,
                                &mut orch,
                                &mut sm_orch,
                                &sm_session_params,
                                &mut plmn_selector,
                                &task_base,
                                &tun_tx,
                                &mut pdu_counter,
                            )
                            .await;
                            // After the request above, which already asks for the
                            // connection and names the held uplink.
                            send_or_hold_sm_outputs(
                                steered,
                                &mut orch,
                                &mut sm_orch,
                                &sm_session_params,
                                &mut plmn_selector,
                                &task_base,
                                &tun_tx,
                                &mut pdu_counter,
                            )
                            .await;
                        }
                        NasMessage::NasTimerExpire { timer_id } => {
                            info!("NAS timer {} expired", timer_id);
                        }
                        NasMessage::InitiatePduSessionEstablishment {
                            psi: _,
                            pti: _,
                            session_type,
                            apn,
                            s_nssai,
                        } => {
                            // PSI and PTI are allocated by the SM
                            // orchestrator (TS 24.501 6.1.3.2 / 9.6); the
                            // CLI-provided hints are ignored
                            let params = SmSessionParams::requested(
                                &task_base.config,
                                session_type,
                                apn,
                                s_nssai,
                            );
                            info!(
                                "Initiating PDU session establishment: type={:?}, dnn={:?}, S-NSSAI {:?}",
                                params.session_type, params.dnn, params.s_nssai
                            );
                            let outs = sm_orch.start_establishment(params);
                            send_or_hold_sm_outputs(
                                outs,
                                &mut orch,
                                &mut sm_orch,
                                &sm_session_params,
                                &mut plmn_selector,
                                &task_base,
                                &tun_tx,
                                &mut pdu_counter,
                            )
                            .await;
                        }
                        NasMessage::InitiatePduSessionRelease { psi, pti: _ } => {
                            info!("Initiating PDU session release: PSI={}", psi);
                            let outs = sm_orch.start_release(psi);
                            send_or_hold_sm_outputs(
                                outs,
                                &mut orch,
                                &mut sm_orch,
                                &sm_session_params,
                                &mut plmn_selector,
                                &task_base,
                                &tun_tx,
                                &mut pdu_counter,
                            )
                            .await;
                        }
                        NasMessage::InitiateDeregistration { cause } => {
                            info!("Initiating deregistration: cause={cause}");
                            // Release the PDU sessions locally (the 5GMM
                            // deregistration implicitly releases them,
                            // TS 24.501 5.5.2.1)
                            let sm_outs = sm_orch.release_all_locally();
                            process_sm_outputs(
                                sm_outs,
                                &mut orch,
                                &task_base,
                                &tun_tx,
                                &mut pdu_counter,
                            )
                            .await;
                            let outs = orch.start_deregistration_for(cause);
                            orch.end_steering_of_roaming(cause, &mut plmn_selector);
                            process_mm_outputs(
                                outs,
                                &mut orch,
                                &mut sm_orch,
                                &sm_session_params,
                                &mut plmn_selector,
                                &task_base,
                                &tun_tx,
                                &mut pdu_counter,
                            )
                            .await;
                        }
                        NasMessage::InitiateEmergencyRegistration => {
                            // The orchestrator builds it (#625), with T3510, the
                            // pending registration type and the identity of
                            // TS 24.501 §5.5.1.2.2: the 5G-GUTI, the SUCI, or,
                            // without a valid USIM, the PEI (§5.2.2.3.5). Before,
                            // this arm built its own unprotected request with a
                            // SUCI from the config, outside the orchestrator,
                            // even with the USIM removed.
                            info!("Initiating emergency registration");
                            let outs =
                                orch.start_registration(RegistrationType::EmergencyRegistration);
                            process_mm_outputs(
                                outs,
                                &mut orch,
                                &mut sm_orch,
                                &sm_session_params,
                                &mut plmn_selector,
                                &task_base,
                                &tun_tx,
                                &mut pdu_counter,
                            )
                            .await;
                        }
                        NasMessage::UsimAuth {
                            challenge,
                            client_addr,
                        } => {
                            let answer = orch.usim_authenticate(&challenge);
                            let answer = nextgsim_ue::tasks::CliAnswer {
                                client_addr,
                                result: answer.map(|answer| answer.to_json()),
                            };
                            let _ = task_base.app_tx.send(AppMessage::CliAnswer(answer)).await;
                        }
                        NasMessage::Sms {
                            command,
                            client_addr,
                        } => {
                            let result = command.run(&mut orch);
                            let answer = nextgsim_ue::tasks::CliAnswer {
                                client_addr,
                                result,
                            };
                            let _ = task_base.app_tx.send(AppMessage::CliAnswer(answer)).await;
                            let outs =
                                nextgsim_ue::nas::drive_sms(&mut orch, started_at.elapsed());
                            process_mm_outputs(
                                outs,
                                &mut orch,
                                &mut sm_orch,
                                &sm_session_params,
                                &mut plmn_selector,
                                &task_base,
                                &tun_tx,
                                &mut pdu_counter,
                            )
                            .await;
                        }
                        NasMessage::Enable5gsServices => {
                            // #686: the way out of 5GMM-NULL. On a cell, the UE
                            // registers there as on a cell change; with none
                            // yet, the next ActiveCellChanged does it.
                            if let Some(registration_type) =
                                enable_5gs_services(&mut orch, camped_cell_category)
                            {
                                let outs = orch.start_registration(registration_type);
                                process_mm_outputs(
                                    outs,
                                    &mut orch,
                                    &mut sm_orch,
                                    &sm_session_params,
                                    &mut plmn_selector,
                                    &task_base,
                                    &tun_tx,
                                    &mut pdu_counter,
                                )
                                .await;
                            }
                        }
                        NasMessage::DownlinkDataDelivery { psi, data } => {
                            // Forward downlink data to TUN interface
                            debug!("Downlink data delivery: psi={}, len={}", psi, data.len());
                            let _ = tun_tx.send(TunMessage::WriteData { psi, data }).await;
                        }
                    }
                }
                Some(TaskMessage::Shutdown) => {
                    info!("NAS task received shutdown signal");
                    break;
                }
                None => {
                    info!("NAS task channel closed");
                    break;
                }
            }
            }
        }

        // TS 24.501 Annex C.1: persist the 5GMM parameters on the way out, so
        // the next start can register GUTI-first with the stored security
        // context. A no-op unless the operator configured `state_file`.
        //
        // Placed AFTER the loop rather than in the Shutdown arm on purpose: the
        // loop also exits when the channel closes, and a UE whose task channel
        // dropped has the same state worth keeping as one told to stop.
        orch.persist_state();

        info!("NAS task stopped");
    }

    /// Runs the main event loop until shutdown
    #[allow(dead_code)]
    async fn run(&mut self) -> Result<()> {
        info!(
            "UE {} started, waiting for shutdown signal...",
            self.instance_id
        );

        // Wait for SIGINT (Ctrl+C) or SIGTERM (a container stop, #652)
        let mut signals = nextgsim_common::ShutdownSignals::new()?;
        tokio::select! {
            signal = signals.recv() => {
                info!("Received {signal}, initiating shutdown...");
            }
            _ = async {
                loop {
                    if *self.shutdown_rx.borrow() {
                        break;
                    }
                    self.shutdown_rx.changed().await.ok();
                }
            } => {
                info!("Received shutdown signal from task manager");
            }
        }

        Ok(())
    }

    /// Performs graceful shutdown of all tasks
    async fn shutdown(mut self) -> Result<()> {
        info!("UE {}: Initiating graceful shutdown...", self.instance_id);

        match self.task_manager.shutdown().await {
            Ok(()) => {
                info!("UE {}: All tasks shut down successfully", self.instance_id);
                Ok(())
            }
            Err(e) => {
                warn!(
                    "UE {}: Some tasks failed during shutdown: {}",
                    self.instance_id, e
                );
                // Still return Ok since we're shutting down anyway
                Ok(())
            }
        }
    }
}

/// Enable 5GS services again (`enable-5gs`, #686) and return the registration
/// to start on the cell the UE is camped on: the one a cell change would start
/// there ([`MmOrchestrator::initial_registration_on_cell_change`], and
/// [`registration_type_for_cell_category`] for its type). `None` when 5GS
/// services were not disabled, when the UE has camped on no cell yet (the next
/// cell change registers), or when that rule holds it back (no valid USIM, a
/// retry timer running).
///
/// [`MmOrchestrator::initial_registration_on_cell_change`]: nextgsim_ue::nas::mm::MmOrchestrator::initial_registration_on_cell_change
fn enable_5gs_services(
    orch: &mut nextgsim_ue::nas::mm::MmOrchestrator,
    camped_cell_category: Option<nextgsim_ue::rrc::cell_selection::CellCategory>,
) -> Option<nextgsim_nas::ies::RegistrationType> {
    use nextgsim_ue::rrc::cell_selection::CellCategory;
    if !orch.enable_5gs_services() {
        return None;
    }
    // The cell of the last cell change can have become an acceptable one: its tracking area
    // is forbidden now, which NAS decided itself (#1081).
    let category = match camped_cell_category? {
        _ if orch.serving_tai_forbidden() => CellCategory::AcceptableCell,
        category => category,
    };
    orch.initial_registration_on_cell_change()
        .then(|| registration_type_for_cell_category(category))
}

/// Deliver MM orchestrator outputs: transmit NAS PDUs, react to procedure
/// outcomes and dispatch plain 5GMM messages the orchestrator does not own.
#[allow(clippy::too_many_arguments)]
async fn process_mm_outputs(
    outputs: Vec<nextgsim_ue::nas::mm::MmOutput>,
    orch: &mut nextgsim_ue::nas::mm::MmOrchestrator,
    sm_orch: &mut nextgsim_ue::nas::sm::SmOrchestrator,
    sm_session_params: &[nextgsim_ue::nas::sm::SmSessionParams],
    plmn_selector: &mut nextgsim_ue::rrc::cell_selection::PlmnSelector,
    task_base: &UeTaskBase,
    tun_tx: &tokio::sync::mpsc::Sender<TunMessage>,
    pdu_counter: &mut u32,
) {
    use nextgsim_ue::nas::mm::MmOutput;
    use nextgsim_ue::rrc::cell_selection::Plmn;

    let home_plmn = Plmn::new(
        task_base.config.hplmn.mcc,
        task_base.config.hplmn.mnc,
        task_base.config.hplmn.long_mnc,
    );

    // Before the messages, which may open an RRC connection
    sync_as_identities(orch, task_base).await;
    for output in outputs {
        match output {
            MmOutput::SendNasPdu(nas_pdu) => {
                *pdu_counter += 1;
                let _ = task_base
                    .rrc_tx
                    .send(RrcMessage::UplinkNasDelivery {
                        pdu_id: *pdu_counter,
                        pdu: nas_pdu.into(),
                        access_category: orch.access_category(),
                        nssai: orch.nssai_for_lower_layers(),
                    })
                    .await;
            }
            MmOutput::RegistrationSucceeded => {
                info!("Registration completed, MM state: {}", orch.state());
                // TS 24.501 Annex C.1: this is the moment the parameters worth
                // storing exist -- the 5G-GUTI was just assigned and the
                // security context is active. Waiting for shutdown would mean a
                // UE killed rather than stopped loses them, which is exactly the
                // power-cycling case the storage requirement is about. A no-op
                // unless `state_file` is configured.
                orch.persist_state();
                notify_rel18_registration(task_base, true).await;
                // TS 23.122: record the REGISTERED PLMN as the one the camped cell
                // broadcast (issue #49). It used to be the configured home PLMN
                // unconditionally, which meant `PlmnSelector` could never tell an
                // HPLMN from a VPLMN -- and since its periodic-search guard turns on
                // exactly that distinction, the §4.4.3.3 higher-priority search was
                // unreachable.
                //
                // The home PLMN remains the fallback for a registration that
                // completed before any SIB1 was read, which is the one case where
                // the radio has told the UE nothing better.
                let rplmn = plmn_selector.serving_plmn().unwrap_or(home_plmn);
                if plmn_selector.serving_plmn().is_none() {
                    debug!(
                        "No serving-cell PLMN reported yet; recording the home PLMN \
                         {home_plmn} as the RPLMN"
                    );
                }
                info!("Registered PLMN recorded as {rplmn}");
                plmn_selector.set_registered_plmn(Some(rplmn));
                sync_registered_plmns(plmn_selector, task_base).await;
                sm_orch.on_registered(rplmn);

                // Establish the configured default PDU sessions via the SM
                // orchestrator (PSI/PTI allocation, T3580, UL NAS Transport
                // wrapping all happen there)
                if sm_orch.active_sessions().is_empty() {
                    // At once: the REGISTRATION COMPLETE goes first on the same
                    // connection, and a wait here would hide its release (#1098).
                    // MINT (Rel-18, TS 23.761, #419): this instance establishes
                    // the sessions the DNN map routes to its subscription; the
                    // others are another subscription's, in its own instance.
                    let own = task_base.config.subscription_index();
                    let primary_params: Vec<_> = sm_session_params
                        .iter()
                        .filter(|p| p.subscription_index == own)
                        .cloned()
                        .collect();
                    let outs = sm_orch.establish_default_sessions(&primary_params);
                    process_sm_outputs(outs, orch, task_base, tun_tx, pdu_counter).await;
                }
            }
            MmOutput::EquivalentPlmnsUpdated(bcd_plmns) => {
                // TS 23.122 §4.4.3.1.1: the equivalent-PLMN list signalled in
                // Registration Accept is consulted (after the RPLMN) by
                // subsequent automatic PLMN selection. Convert the BCD triplets
                // into PLMNs and hand them to the selector.
                use nextgsim_ue::rrc::cell_selection::plmn_from_bcd;
                let plmns: Vec<Plmn> = bcd_plmns.iter().map(plmn_from_bcd).collect();
                if plmns.is_empty() {
                    info!("Equivalent-PLMN list cleared by the network");
                } else {
                    info!(
                        "Equivalent-PLMN list updated: {}",
                        plmns
                            .iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join(", ")
                    );
                }
                sm_orch.set_equivalent_plmns(plmns.clone());
                plmn_selector.set_equivalent_plmns(plmns);
                sync_registered_plmns(plmn_selector, task_base).await;
            }
            MmOutput::OperatorPlmnsUpdated(plmns) => {
                use nextgsim_ue::rrc::cell_selection::plmn_from_bcd;
                info!(
                    "The operator controlled PLMN list has {} PLMN(s) now",
                    plmns.len()
                );
                plmn_selector.set_operator_preferred(plmns.iter().map(plmn_from_bcd).collect());
            }
            MmOutput::SteeringCheckPassed => plmn_selector.on_steering_check_passed(),
            MmOutput::SteeringOfRoaming {
                failed,
                in_registration,
            } => plmn_selector.on_steering_of_roaming(failed, in_registration),
            MmOutput::RegistrationFailed(cause) => {
                warn!("Registration failed: {:?} (#{})", cause, cause as u8);
                // Only a reject that leaves the UE de-registered ends its
                // registration on the PLMN. A mobility or periodic update
                // rejected with #13, #15, #22, #27 or #62 keeps it in 5GMM-REGISTERED
                // (TS 24.501 §5.5.1.3.5, #277, #667, #854), still registered on the
                // PLMN (#685). Before, every reject cleared the registered PLMN
                // and told the MINT task the UE was not registered.
                if !orch.state().is_registered() {
                    plmn_selector.set_registered_plmn(None);
                    sync_registered_plmns(plmn_selector, task_base).await;
                    notify_rel18_registration(task_base, false).await;
                }
            }
            MmOutput::AuthenticationRejected => {
                warn!("Network rejected authentication (AUTHENTICATION REJECT)");
                notify_rel18_registration(task_base, false).await;
            }
            MmOutput::PlmnSearchNeeded => {
                // TS 23.122 Section 4.4.3.1: run PLMN selection with the
                // MM orchestrator's forbidden-PLMN list
                perform_plmn_selection(orch, plmn_selector, home_plmn, task_base, pdu_counter)
                    .await;
            }
            MmOutput::NotHandled(plain) => {
                handle_unmanaged_mm_message(plain, orch, sm_orch, task_base, tun_tx, pdu_counter)
                    .await;
            }
            MmOutput::AsSecurityKgnb(kgnb) => {
                send_kgnb(kgnb, orch, task_base).await;
            }
            MmOutput::NetworkPduSessionStatus { status, message } => {
                // TS 24.501 §5.5.1.3.4 a) / §5.6.1.4.1 a) / §5.6.1.5 a): the
                // network's PDU session status IE decides which sessions in
                // neither PDU SESSION INACTIVE nor PDU SESSION ACTIVE PENDING
                // on the UE must be released locally. The SM orchestrator owns
                // the session state, so it computes the diff and returns a
                // SessionReleased per casualty, which the normal SM output path
                // turns into a TUN teardown.
                let sm_outs = sm_orch.reconcile_pdu_session_status(status, message);
                if !sm_outs.is_empty() {
                    process_sm_outputs(sm_outs, orch, task_base, tun_tx, pdu_counter).await;
                }
            }
            MmOutput::ReleasePduSessionsLocally => {
                // TS 24.501 §5.5.2.1 / §5.5.2.3.2 (nextgsim #272): a network
                // de-registration releases the sessions locally. Each becomes a
                // SessionReleased, which tears its TUN interface down; with none
                // left, the next Registration Accept re-establishes the defaults.
                let sm_outs = sm_orch.release_all_locally();
                if !sm_outs.is_empty() {
                    info!(
                        "5GMM-DEREGISTERED (network de-registration or a reject): {} PDU session(s) \
                         released locally",
                        sm_outs.len()
                    );
                    process_sm_outputs(sm_outs, orch, task_base, tun_tx, pdu_counter).await;
                }
            }
            MmOutput::StopSessionBackoffTimers => sm_orch.stop_running_backoffs(),
            MmOutput::RequestRrcResume => {
                // TS 24.501 §5.3.1.4 b) (#726): uplink user data for a suspended
                // user plane; RRC resumes the connection (TS 38.331 §5.3.13.2).
                let _ = task_base.rrc_tx.send(RrcMessage::ResumeRrcConnection).await;
            }
            MmOutput::ReleaseConnectionAndBarCell => {
                // TS 24.501 §5.4.1.3.7 g): cell selection leaves the cell out.
                let _ = task_base
                    .rrc_tx
                    .send(RrcMessage::LocalReleaseConnection { treat_barred: true })
                    .await;
            }
            MmOutput::ReleaseConnectionLocally => {
                // TS 24.501 §5.5.1.2.7 c) / §5.5.1.3.7 c) (nextgsim #275): drop the
                // RRC connection without signalling, so the next NAS message (the
                // T3511 retry) opens a fresh one as an Initial UE Message.
                let _ = task_base
                    .rrc_tx
                    .send(RrcMessage::LocalReleaseConnection {
                        treat_barred: false,
                    })
                    .await;
            }
            MmOutput::ForbiddenTaisChanged { roaming, service } => {
                send_forbidden_tais(&roaming, &service, task_base).await;
            }
        }
    }

    // TS 38.331 §5.3.2.3: the AS matches paging records against the UE's
    // 5G-S-TMSI, which only the NAS plane knows. Any output above may have
    // assigned or deleted the 5G-GUTI it is derived from (Registration Accept,
    // deregistration, a rejected registration), so the AS is re-synchronised
    // here rather than at each of those sites; the orchestrator reports only a
    // real change.
    sync_as_identities(orch, task_base).await;
}

/// Hands the KgNB to the RRC plane, for the keys of the next AS
/// SecurityModeCommand (TS 33.501 §6.7), with the root of the NH chain (#325,
/// Annex A.10).
async fn send_kgnb(
    kgnb: [u8; 32],
    orch: &nextgsim_ue::nas::mm::MmOrchestrator,
    task_base: &UeTaskBase,
) {
    let _ = task_base
        .rrc_tx
        .send(RrcMessage::AsSecurityKey {
            kgnb,
            kamf: orch.security_context().keys().kamf().copied(),
            security_mode_kgnb: orch.security_mode_kgnb(),
            nia0_allowed: orch.allows_nia0_for_as(),
        })
        .await;
}

/// Sends what [`MmOrchestrator::start_registration`] returned: the REGISTRATION
/// REQUEST, and the KgNB of the connection it opens. For the callers that
/// [`process_mm_outputs`] itself calls.
///
/// [`MmOrchestrator::start_registration`]: nextgsim_ue::nas::mm::MmOrchestrator::start_registration
async fn send_registration(
    outputs: Vec<nextgsim_ue::nas::mm::MmOutput>,
    orch: &mut nextgsim_ue::nas::mm::MmOrchestrator,
    task_base: &UeTaskBase,
    pdu_counter: &mut u32,
) {
    use nextgsim_ue::nas::mm::MmOutput;
    // Before the request, which may open an RRC connection
    sync_as_identities(orch, task_base).await;
    for output in outputs {
        match output {
            MmOutput::SendNasPdu(nas_pdu) => {
                *pdu_counter += 1;
                let _ = task_base
                    .rrc_tx
                    .send(RrcMessage::UplinkNasDelivery {
                        pdu_id: *pdu_counter,
                        pdu: nas_pdu.into(),
                        access_category: orch.access_category(),
                        nssai: orch.nssai_for_lower_layers(),
                    })
                    .await;
            }
            MmOutput::AsSecurityKgnb(kgnb) => send_kgnb(kgnb, orch, task_base).await,
            other => warn!("Output of a registration start not handled: {other:?}"),
        }
    }
}

/// Hands RRC the lists of forbidden tracking areas.
async fn send_forbidden_tais(roaming: &[[u8; 6]], service: &[[u8; 6]], task_base: &UeTaskBase) {
    // TS 38.304 §4.5 (nextgsim #322): cell selection must not treat a
    // cell in a forbidden TA as suitable, or the UE stays in the TA it
    // was told to leave.
    use nextgsim_ue::rrc::cell_selection::{plmn_from_bcd, Tai};
    let to_tai = |t: &[u8; 6]| {
        Tai::new(
            plmn_from_bcd(&[t[0], t[1], t[2]]),
            u32::from_be_bytes([0, t[3], t[4], t[5]]),
        )
    };
    let _ = task_base
        .rrc_tx
        .send(RrcMessage::SetForbiddenTais {
            roaming: roaming.iter().map(to_tai).collect(),
            regional_service: service.iter().map(to_tai).collect(),
        })
        .await;
}

/// Hands the AS the 5G-S-TMSI to match PCCH paging records against (TS 38.331
/// §5.3.2.3), and the identity that routes an initial NAS message to the AMF of the
/// UE (TS 24.501 §5.3.1.1), and the access identities for the access barring check
/// (§4.5.2), each when it changed since it was last signalled.
async fn sync_as_identities(
    orch: &mut nextgsim_ue::nas::mm::MmOrchestrator,
    task_base: &UeTaskBase,
) {
    if let Some(s_tmsi) = orch.take_paging_identity_update() {
        match s_tmsi {
            Some(_) => info!("Handing the paging identity to RRC"),
            None => info!("Clearing the paging identity held by RRC"),
        }
        let _ = task_base
            .rrc_tx
            .send(RrcMessage::PagingIdentity { s_tmsi })
            .await;
    }
    if let Some(monitoring) = orch.take_paging_monitoring_update() {
        let _ = task_base
            .rrc_tx
            .send(RrcMessage::PagingMonitoring { monitoring })
            .await;
    }
    if let Some(identities) = orch.take_access_identities_update() {
        let _ = task_base
            .rrc_tx
            .send(RrcMessage::AccessIdentities { identities })
            .await;
    }
    if let Some(nextgsim_ue::nas::mm::MmOutput::ForbiddenTaisChanged { roaming, service }) =
        orch.take_forbidden_tais_update()
    {
        send_forbidden_tais(&roaming, &service, task_base).await;
    }
    if let Some(identity) = orch.take_registered_identity_update() {
        let _ = task_base
            .rrc_tx
            .send(RrcMessage::RegisteredIdentity { identity })
            .await;
    }
}

/// A downlink NAS message from RRC. All of them are 5GMM: a 5GSM one comes in a DL NAS
/// TRANSPORT (TS 24.501 §5.4.5). [`MmOrchestrator::handle_downlink`] discards what is none, and
/// what is too short: a plain message can have 3 octets only (#1093).
///
/// [`MmOrchestrator::handle_downlink`]: nextgsim_ue::nas::mm::MmOrchestrator::handle_downlink
#[allow(clippy::too_many_arguments)]
async fn take_downlink_nas(
    pdu: &[u8],
    orch: &mut nextgsim_ue::nas::mm::MmOrchestrator,
    sm_orch: &mut nextgsim_ue::nas::sm::SmOrchestrator,
    sm_session_params: &[nextgsim_ue::nas::sm::SmSessionParams],
    plmn_selector: &mut nextgsim_ue::rrc::cell_selection::PlmnSelector,
    task_base: &UeTaskBase,
    tun_tx: &tokio::sync::mpsc::Sender<TunMessage>,
    pdu_counter: &mut u32,
) {
    let outs = orch.handle_downlink(pdu);
    process_mm_outputs(
        outs,
        orch,
        sm_orch,
        sm_session_params,
        plmn_selector,
        task_base,
        tun_tx,
        pdu_counter,
    )
    .await;
    // A Service Accept brings the held 5GSM retransmissions out at once (#420 review).
    let held = nextgsim_ue::nas::flush_held_sm(orch, sm_orch);
    process_sm_outputs(held, orch, task_base, tun_tx, pdu_counter).await;
}

/// Deliver the outputs of a 5GSM procedure that the UE starts. Its request waits for a NAS
/// signalling connection, which a SERVICE REQUEST asks for (nextgsim#1091).
#[allow(clippy::too_many_arguments)]
async fn send_or_hold_sm_outputs(
    outputs: Vec<nextgsim_ue::nas::sm::SmOutput>,
    orch: &mut nextgsim_ue::nas::mm::MmOrchestrator,
    sm_orch: &mut nextgsim_ue::nas::sm::SmOrchestrator,
    sm_session_params: &[nextgsim_ue::nas::sm::SmSessionParams],
    plmn_selector: &mut nextgsim_ue::rrc::cell_selection::PlmnSelector,
    task_base: &UeTaskBase,
    tun_tx: &tokio::sync::mpsc::Sender<TunMessage>,
    pdu_counter: &mut u32,
) {
    let (mm_outs, sm_outs) = nextgsim_ue::nas::send_or_hold_sm(orch, sm_orch, outputs);
    process_mm_outputs(
        mm_outs,
        orch,
        sm_orch,
        sm_session_params,
        plmn_selector,
        task_base,
        tun_tx,
        pdu_counter,
    )
    .await;
    process_sm_outputs(sm_outs, orch, task_base, tun_tx, pdu_counter).await;
}

/// Deliver SM orchestrator outputs: protect and transmit UL NAS Transport
/// PDUs through the MM security context and manage the TUN interfaces for
/// session lifecycle events.
async fn process_sm_outputs(
    outputs: Vec<nextgsim_ue::nas::sm::SmOutput>,
    orch: &mut nextgsim_ue::nas::mm::MmOrchestrator,
    task_base: &UeTaskBase,
    tun_tx: &tokio::sync::mpsc::Sender<TunMessage>,
    pdu_counter: &mut u32,
) {
    use nextgsim_ue::nas::sm::SmOutput;
    use nextgsim_ue::rls::uplink_qos::UplinkClassifier;

    for output in outputs {
        match output {
            SmOutput::SendNasPdu(plain) => {
                // 5GSM messages travel inside UL NAS Transport and are
                // protected with the MM NAS security context
                // (TS 24.501 Sections 4.4 and 5.4.5)
                let pdu = orch.protect_if_active(plain);
                *pdu_counter += 1;
                let _ = task_base
                    .rrc_tx
                    .send(RrcMessage::UplinkNasDelivery {
                        pdu_id: *pdu_counter,
                        pdu: pdu.into(),
                        access_category: orch.access_category(),
                        nssai: orch.nssai_for_lower_layers(),
                    })
                    .await;
            }
            SmOutput::SessionEstablished {
                psi,
                ipv4,
                interface_id,
                s_nssai,
            } => {
                // "PDU Session" capitalised to match the 3GPP term used
                // everywhere else in these logs (and in the E2E assertions).
                info!("PDU Session {psi} is now ACTIVE (IPv4: {ipv4:?})");
                // The PDU session status IE of a registration update (#334)
                orch.on_pdu_session_established(psi);
                orch.on_session_slice(psi, s_nssai.as_deref());
                let _ = task_base
                    .app_tx
                    .send(AppMessage::StatusUpdate(
                        UeStatusUpdate::SessionEstablishment {
                            psi: i32::from(psi),
                        },
                    ))
                    .await;
                let address = ipv4.map(Ipv4Addr::from);
                if let Some(address) = address {
                    info!("PDU Session {psi} established with IP {address}");
                    info!("Creating TUN interface for PDU session {psi} with IP {address}");
                }
                if let Some(id) = interface_id {
                    let address = nextgsim_ue::tun::ipv6::link_local(id);
                    info!("PDU Session {psi} established with IPv6, link-local address {address}");
                }
                if address.is_some() || interface_id.is_some() {
                    let _ = tun_tx
                        .send(TunMessage::CreateInterface {
                            psi: i32::from(psi),
                            address,
                            netmask: Ipv4Addr::new(255, 255, 255, 0),
                            interface_id,
                        })
                        .await;
                }
            }
            SmOutput::EthernetSession { psi, payload_mtu } => {
                info!("Creating TAP interface for PDU session {psi} of type Ethernet");
                let psi = i32::from(psi);
                let _ = tun_tx
                    .send(TunMessage::CreateTap { psi, payload_mtu })
                    .await;
            }
            SmOutput::PcscfAddresses { psi, addresses } => {
                info!("PDU session {psi}: {} P-CSCF address(es)", addresses.len());
                let psi = i32::from(psi);
                let update = UeStatusUpdate::PcscfAddresses { psi, addresses };
                let _ = task_base
                    .app_tx
                    .send(AppMessage::StatusUpdate(update))
                    .await;
            }
            SmOutput::SessionEstablishmentFailed { psi, cause } => {
                warn!(
                    "PDU session {psi} establishment failed: {:?} (#{})",
                    cause, cause as u8
                );
            }
            SmOutput::SessionReleased { psi } => {
                info!("PDU session {psi} released");
                // Its held uplink bit goes too (#313 re-review).
                orch.on_pdu_session_released(psi);
                orch.on_session_slice(psi, None);
                let _ = task_base
                    .rls_tx
                    .send(RlsMessage::SetUplinkQos {
                        psi: i32::from(psi),
                        classifier: None,
                    })
                    .await;
                let _ = tun_tx
                    .send(TunMessage::DestroyInterface {
                        psi: i32::from(psi),
                    })
                    .await;
                // The App task's session list backs `ps-release-all` and
                // `status` (issue #266).
                let _ = task_base
                    .app_tx
                    .send(AppMessage::StatusUpdate(UeStatusUpdate::SessionRelease {
                        psi: i32::from(psi),
                    }))
                    .await;
            }
            SmOutput::SessionModified { psi } => {
                info!("PDU session {psi} modification completed");
            }
            SmOutput::SessionParametersChanged { psi, session_ambr } => {
                // Up to the App task (#454): the NAS layer applied the new
                // Session-AMBR already; this is what tells the layer above.
                let _ = task_base
                    .app_tx
                    .send(AppMessage::StatusUpdate(
                        UeStatusUpdate::SessionParametersChanged {
                            psi: i32::from(psi),
                            session_ambr,
                        },
                    ))
                    .await;
            }
            SmOutput::SessionModificationFailed { psi, cause } => {
                warn!(
                    "PDU session {psi} modification failed: {:?} (#{})",
                    cause, cause as u8
                );
            }
            SmOutput::SessionQosChanged {
                psi,
                session_type,
                qos,
            } => {
                let _ = task_base
                    .app_tx
                    .send(AppMessage::StatusUpdate(
                        UeStatusUpdate::SessionQosChanged {
                            psi: i32::from(psi),
                            flows: qos.flows(),
                        },
                    ))
                    .await;
                let classifier = UplinkClassifier::new(session_type, qos.rules().to_vec());
                let _ = task_base
                    .rls_tx
                    .send(RlsMessage::SetUplinkQos {
                        psi: i32::from(psi),
                        classifier: Some(classifier),
                    })
                    .await;
            }
        }
    }
}

/// Deliver a MINT secondary subscription's MM outputs (Rel-18, TS 23.761):
/// transmit its NAS PDUs over the shared radio connection, and on its
/// registration success report the subscription to the MINT task and establish
/// the PDU sessions routed to this subscription's SUPI under its own context.
/// Run TS 23.122 automatic PLMN selection: feed the selector with the MM
/// orchestrator's forbidden-PLMN list and either trigger a registration
/// attempt on the selected PLMN or enter limited service.
/// Pushes NAS's registered PLMN and equivalent-PLMN list into the RRC cell
/// selector (#567): TS 38.304 §4.5 judges a cell suitable when it is "part of
/// either the selected PLMN or the registered PLMN or PLMN of the Equivalent
/// PLMN list", "According to the latest information provided by NAS".
async fn sync_registered_plmns(
    plmn_selector: &nextgsim_ue::rrc::cell_selection::PlmnSelector,
    task_base: &UeTaskBase,
) {
    let _ = task_base
        .rrc_tx
        .send(RrcMessage::SetRegisteredPlmns {
            registered: plmn_selector.registered_plmn(),
            equivalent: plmn_selector.equivalent_plmns().to_vec(),
        })
        .await;
}

/// #1107: on an acceptable cell, select another PLMN when there is one ([`PlmnSelector::plmn_on_cell`])
/// and tell RRC. Returns whether that was so.
///
/// [`PlmnSelector::plmn_on_cell`]: nextgsim_ue::rrc::cell_selection::PlmnSelector::plmn_on_cell
async fn select_plmn_on_cell(
    forbidden: &[[u8; 3]],
    plmn_selector: &mut nextgsim_ue::rrc::cell_selection::PlmnSelector,
    category: nextgsim_ue::rrc::cell_selection::CellCategory,
    task_base: &UeTaskBase,
) -> bool {
    use nextgsim_ue::rrc::cell_selection::plmn_from_bcd;
    plmn_selector.set_forbidden(forbidden.iter().map(plmn_from_bcd).collect());
    // In an SNPN the UE looks for its SNPN, not for a PLMN.
    if task_base.config.snpn_config.is_some() {
        return false;
    }
    let Some(plmn) = plmn_selector.plmn_on_cell(category) else {
        return false;
    };
    info!("PLMN selection chose {plmn}: registering when a cell of it is suitable");
    plmn_selector.set_selected(plmn);
    // When no cell of it is suitable, the answer brings the UE here again. This PLMN is not
    // selected twice, so it goes on in limited service then.
    let message = RrcMessage::SetSelectedPlmn {
        plmn,
        is_result_wanted: true,
    };
    let _ = task_base.rrc_tx.send(message).await;
    true
}

async fn perform_plmn_selection(
    orch: &mut nextgsim_ue::nas::mm::MmOrchestrator,
    plmn_selector: &mut nextgsim_ue::rrc::cell_selection::PlmnSelector,
    home_plmn: nextgsim_ue::rrc::cell_selection::Plmn,
    task_base: &UeTaskBase,
    pdu_counter: &mut u32,
) {
    use nextgsim_nas::ies::RegistrationType;
    use nextgsim_ue::rrc::cell_selection::plmn_from_bcd;

    // Consume the MM orchestrator's forbidden-PLMN list (TS 24.501 5.3.13)
    let forbidden: Vec<_> = orch.forbidden_plmns().iter().map(plmn_from_bcd).collect();
    plmn_selector.set_forbidden(forbidden);
    plmn_selector.set_registered_plmn(None);
    sync_registered_plmns(plmn_selector, task_base).await;

    // Candidate PLMNs come from the live RRC available-PLMN report cached in
    // the selector (CellSelector::available_plmns, TS 23.122 §4.4.3); fall back
    // to the home PLMN when the radio has reported none yet.
    let candidates: Vec<_> = {
        let reported = plmn_selector.available_plmns();
        if reported.is_empty() {
            vec![home_plmn]
        } else {
            reported.to_vec()
        }
    };
    match plmn_selector.select(&candidates) {
        Some(plmn) => {
            info!("PLMN selection chose {plmn}: attempting registration");
            plmn_selector.set_selected(plmn);
            // TS 23.122 §4.4.3: the chosen PLMN is what cell selection must now
            // search for. Without this the RRC selector kept the configured home
            // PLMN and the UE could not camp on the PLMN it had just selected
            // (issue #49) -- which is what `set_selected_plmn`'s own doc comment
            // said should happen and nothing did.
            let _ = task_base
                .rrc_tx
                .send(RrcMessage::SetSelectedPlmn {
                    plmn,
                    is_result_wanted: false,
                })
                .await;
            // A UE still registered (5GMM-REGISTERED.PLMN-SEARCH after a #13
            // reject) updates its registration; a de-registered one registers
            // afresh (TS 24.501 §5.2.3.2.5). On a cell in a forbidden TA it does
            // neither: cell selection, which now excludes that TA, moves it and
            // the cell change triggers the registration (nextgsim #322). Before,
            // it registered at once in the TA just forbidden, and a #13
            // registration reject came straight back, without end.
            if orch.serving_tai_forbidden() {
                info!("Serving cell is in a forbidden TA: registering after reselection");
                return;
            }
            let registration_type = if orch.state().is_registered() {
                RegistrationType::MobilityRegistrationUpdating
            } else {
                RegistrationType::InitialRegistration
            };
            let outs = orch.start_registration(registration_type);
            send_registration(outs, orch, task_base, pdu_counter).await;
        }
        None => {
            warn!(
                "PLMN selection found no allowed PLMN ({} forbidden): limited service",
                plmn_selector.is_forbidden(home_plmn)
            );
        }
    }
}

/// Notify the Rel-18 actors of a registration-state change: the MINT task
/// tracks the primary subscription's registration (TS 23.761) and, when
/// ranging is configured, the Sidelink task starts/stops discovery.
async fn notify_rel18_registration(task_base: &UeTaskBase, registered: bool) {
    let Some(ref rel18) = task_base.rel18 else {
        return;
    };
    let serving_plmn = if registered {
        Some((task_base.config.hplmn.mcc, task_base.config.hplmn.mnc))
    } else {
        None
    };
    let _ = rel18
        .mint_tx
        .send(MintMessage::RegistrationUpdate {
            subscription_index: task_base.config.subscription_index(),
            registered,
            serving_plmn,
            guti: None,
        })
        .await;
    #[cfg(feature = "sidelink")]
    {
        let ranging_enabled = task_base
            .config
            .ranging_config
            .as_ref()
            .is_some_and(|c| c.enabled);
        if ranging_enabled {
            let msg = if registered {
                SidelinkMessage::StartDiscovery
            } else {
                SidelinkMessage::StopDiscovery
            };
            let _ = rel18.sidelink_tx.send(msg).await;
        }
    }
}

/// Handle plain (already security-unwrapped) 5GMM messages that are not
/// part of the orchestrator's procedures: identity request, DL NAS
/// transport, configuration update.
async fn handle_unmanaged_mm_message(
    plain: Vec<u8>,
    orch: &mut nextgsim_ue::nas::mm::MmOrchestrator,
    sm_orch: &mut nextgsim_ue::nas::sm::SmOrchestrator,
    task_base: &UeTaskBase,
    tun_tx: &tokio::sync::mpsc::Sender<TunMessage>,
    pdu_counter: &mut u32,
) {
    use nextgsim_nas::enums::MmMessageType;
    use nextgsim_nas::ies::RegistrationType;
    use nextgsim_nas::messages::mm::{DlNasTransport, IdentityRequest};
    use nextgsim_ue::nas::mm::{MmOutput, MmSubState};

    let Ok(msg_type) = MmMessageType::try_from(plain[2]) else {
        warn!("Unknown NAS message type: 0x{:02x}", plain[2]);
        return;
    };

    match msg_type {
        MmMessageType::IdentityRequest => {
            // Decode Identity Request (decode consumes the full message)
            match IdentityRequest::decode(&mut plain.as_slice()) {
                Ok(id_req) => {
                    let nas_pdu = orch.identity_response(id_req.identity_type.value);
                    *pdu_counter += 1;
                    let _ = task_base
                        .rrc_tx
                        .send(RrcMessage::UplinkNasDelivery {
                            pdu_id: *pdu_counter,
                            pdu: nas_pdu.into(),
                            access_category: orch.access_category(),
                            nssai: orch.nssai_for_lower_layers(),
                        })
                        .await;
                }
                Err(e) => {
                    warn!("Failed to decode Identity Request: {:?}", e);
                }
            }
        }
        MmMessageType::DlNasTransport => {
            use nextgsim_nas::ies::ie1::PayloadContainerType;
            use nextgsim_nas::messages::mm::UlNasTransport;
            use nextgsim_ue::nas::mm::UePolicyReaction;
            // DL NAS Transport (TS 24.501 8.2.11): decode through the codec.
            // A "UE policy container" (0b0101) is UPDP (TS 24.501 Annex D) and
            // is handled on the MM plane BEFORE the SM hand-off; everything
            // else (N1 SM information, etc.) goes to the SM orchestrator.
            let header_len = 3; // EPD + SecHdr + MsgType
            match DlNasTransport::decode(&mut &plain[header_len..]) {
                Ok(dl) => {
                    debug!(
                        "DL NAS Transport: container type {:?}, PSI {:?}, len={}",
                        dl.payload_container_type,
                        dl.pdu_session_id,
                        dl.payload_container.len()
                    );
                    if dl.payload_container_type == PayloadContainerType::UePolicyContainer {
                        // MANAGE UE POLICY COMMAND: decode, store sections and
                        // answer COMPLETE/REJECT (Wave-6 E8).
                        match orch.handle_ue_policy_command(&dl.payload_container) {
                            UePolicyReaction::Reply(updp) => {
                                let ul = UlNasTransport::new(
                                    PayloadContainerType::UePolicyContainer,
                                    updp,
                                );
                                let mut nas_pdu = Vec::new();
                                ul.encode(&mut nas_pdu);
                                let nas_pdu = orch.protect_if_active(nas_pdu);
                                // TS 24.526 §5.2 (#47): the rules the PCF just
                                // delivered become the URSP the SM orchestrator
                                // evaluates. Installed on every command, including
                                // a deletion, so a withdrawn section stops
                                // steering rather than lingering.
                                sm_orch.set_delivered_ursp_rules(orch.all_ursp_rules());
                                info!(
                                    "Sending UE policy delivery reply ({} sections stored, {} URSP \
                                     rule(s) installed), len={}",
                                    orch.ue_policy_section_count(),
                                    sm_orch.ursp_rule_count(),
                                    nas_pdu.len()
                                );
                                *pdu_counter += 1;
                                let _ = task_base
                                    .rrc_tx
                                    .send(RrcMessage::UplinkNasDelivery {
                                        pdu_id: *pdu_counter,
                                        pdu: nas_pdu.into(),
                                        access_category: orch.access_category(),
                                        nssai: orch.nssai_for_lower_layers(),
                                    })
                                    .await;
                            }
                            UePolicyReaction::Ignore => {
                                warn!("UE policy container undecodable and unrecoverable: dropped");
                            }
                        }
                    } else if dl.payload_container_type == PayloadContainerType::ServiceLevelAa {
                        // UUAA-MM (#58, TS 23.256 §5.2.2): a Service-level-AA
                        // container is an MM-plane exchange with the UAS NF/USS
                        // relayed by the AMF, so it must NOT reach the SM
                        // orchestrator -- which would read it as N1 SM
                        // information and reject a session that does not exist.
                        use nextgsim_ue::nas::mm::UuaaReaction;
                        match orch.handle_service_level_aa_container(&dl.payload_container) {
                            UuaaReaction::SendUplink(nas_pdu) => {
                                let nas_pdu = orch.protect_if_active(nas_pdu);
                                info!(
                                    "UUAA-MM: sending UL NAS TRANSPORT (Service-level-AA), len={}",
                                    nas_pdu.len()
                                );
                                *pdu_counter += 1;
                                let _ = task_base
                                    .rrc_tx
                                    .send(RrcMessage::UplinkNasDelivery {
                                        pdu_id: *pdu_counter,
                                        pdu: nas_pdu.into(),
                                        access_category: orch.access_category(),
                                        nssai: orch.nssai_for_lower_layers(),
                                    })
                                    .await;
                            }
                            UuaaReaction::Nothing => {
                                debug!(
                                    "UUAA-MM: container applied, nothing to send (state {:?})",
                                    orch.uuaa_state()
                                );
                            }
                        }
                    } else if dl.payload_container_type == PayloadContainerType::LppMessage {
                        // LPP positioning (#46, TS 37.355 over TS 24.501 §5.4.5.3):
                        // an LMF exchange relayed by the AMF. Like the two above it
                        // must NOT reach the SM orchestrator, which owns N1 SM
                        // information and returned an empty result for it -- so the
                        // container was dropped and the LMF's transaction timed out.
                        use nextgsim_ue::nas::lpp::LppUplink;
                        match orch.handle_lpp_container(&dl.payload_container) {
                            LppUplink::Send(nas_pdu) => {
                                let nas_pdu = orch.protect_if_active(nas_pdu);
                                info!(
                                    "LPP: sending UL NAS TRANSPORT, len={} (reply {} for this UE)",
                                    nas_pdu.len(),
                                    orch.lpp_replies_sent()
                                );
                                *pdu_counter += 1;
                                let _ = task_base
                                    .rrc_tx
                                    .send(RrcMessage::UplinkNasDelivery {
                                        pdu_id: *pdu_counter,
                                        pdu: nas_pdu.into(),
                                        access_category: orch.access_category(),
                                        nssai: orch.nssai_for_lower_layers(),
                                    })
                                    .await;
                            }
                            LppUplink::Nothing => {
                                debug!("LPP: container needed no reply or could not be answered");
                            }
                        }
                    } else if dl.payload_container_type == PayloadContainerType::LocationServices {
                        // Location events for the LMF (nextgsim#974, TS 24.571
                        // §5.2.1.3, §5.2.1.4, §5.2.2.4).
                        if let Some(cause) = dl.mm_cause {
                            // The UE's own message comes back (TS 24.501 §5.4.5.3.3
                            // j)). The report is sent again when no answer comes.
                            info!("LCS: the AMF did not forward a message (5GMM cause #{cause})");
                        } else if let Some(nas_pdu) = orch.handle_lcs_container(
                            &dl.payload_container,
                            dl.additional_info.as_deref(),
                        ) {
                            let nas_pdu = orch.protect_if_active(nas_pdu);
                            info!("LCS: sending UL NAS TRANSPORT, len={}", nas_pdu.len());
                            *pdu_counter += 1;
                            let _ = task_base
                                .rrc_tx
                                .send(RrcMessage::UplinkNasDelivery {
                                    pdu_id: *pdu_counter,
                                    pdu: nas_pdu.into(),
                                    access_category: orch.access_category(),
                                    nssai: orch.nssai_for_lower_layers(),
                                })
                                .await;
                        }
                    } else if dl.payload_container_type == PayloadContainerType::Sms
                        && orch.sms().is_some()
                    {
                        // Short messages from the SMSF (nextgcore#3865).
                        let outs = orch.handle_sms_container(&dl.payload_container, dl.mm_cause);
                        for out in outs {
                            let MmOutput::SendNasPdu(nas_pdu) = out else {
                                continue;
                            };
                            *pdu_counter += 1;
                            let _ = task_base
                                .rrc_tx
                                .send(RrcMessage::UplinkNasDelivery {
                                    pdu_id: *pdu_counter,
                                    pdu: nas_pdu.into(),
                                    access_category: orch.access_category(),
                                    nssai: orch.nssai_for_lower_layers(),
                                })
                                .await;
                        }
                    } else if dl.payload_container_type == PayloadContainerType::SlppMessage {
                        // SLPP sidelink positioning (TS 38.355 over TS 24.501
                        // §5.4.5.3.3 c1, nextgcore #557). The Additional information
                        // (the LMF's LCS correlation id) is echoed as the reply's
                        // routing information (§5.4.5.2.2 c1).
                        use nextgsim_ue::nas::slpp::SlppUplink;
                        match orch.handle_slpp_container(
                            &dl.payload_container,
                            dl.additional_info.as_deref(),
                        ) {
                            SlppUplink::Send(nas_pdu) => {
                                let nas_pdu = orch.protect_if_active(nas_pdu);
                                info!(
                                    "SLPP: sending UL NAS TRANSPORT, len={} (message {} for this UE)",
                                    nas_pdu.len(),
                                    orch.slpp_messages_sent()
                                );
                                *pdu_counter += 1;
                                let _ = task_base
                                    .rrc_tx
                                    .send(RrcMessage::UplinkNasDelivery {
                                        pdu_id: *pdu_counter,
                                        pdu: nas_pdu.into(),
                                        access_category: orch.access_category(),
                                        nssai: orch.nssai_for_lower_layers(),
                                    })
                                    .await;
                            }
                            SlppUplink::Nothing => {
                                debug!("SLPP: container needed no reply");
                            }
                        }
                    } else {
                        let outs = sm_orch.handle_dl_nas_transport(&dl);
                        process_sm_outputs(outs, orch, task_base, tun_tx, pdu_counter).await;
                    }
                }
                Err(e) => {
                    warn!("Failed to decode DL NAS Transport: {e:?}");
                }
            }
        }
        MmMessageType::ConfigurationUpdateCommand => {
            use nextgsim_ue::nas::mm::{
                ConfigUpdateProcedure, ConfigurationUpdateCommand as CuCmd,
                ConfigurationUpdateComplete as CuComplete,
            };
            let header_len = 3; // EPD + SecHdr + MsgType
            let cmd = if plain.len() > header_len {
                CuCmd::decode(&mut &plain[header_len..]).unwrap_or_default()
            } else {
                CuCmd::default()
            };
            let result = ConfigUpdateProcedure::process_command(&cmd);

            // TS 24.501 §5.4.4.2: the updated parameters are STORED. Before this
            // they were only logged, so a network-initiated 5G-GUTI
            // reallocation, registration-area change, allowed-NSSAI update or
            // T3512 change was thrown away and the next Registration Request
            // still carried the old identity.
            let t3346_stopped = orch.apply_config_update(&result);
            // The paging identity follows the 5G-GUTI (TS 38.331 §5.3.2.3).
            sync_as_identities(orch, task_base).await;

            // Send ConfigurationUpdateComplete if the ACK bit was set
            if result.send_complete {
                let mut nas_pdu = Vec::new();
                CuComplete::new().encode(&mut nas_pdu);
                let nas_pdu = orch.protect_if_active(nas_pdu);
                info!("Sending ConfigurationUpdateComplete, len={}", nas_pdu.len());
                *pdu_counter += 1;
                let _ = task_base
                    .rrc_tx
                    .send(RrcMessage::UplinkNasDelivery {
                        pdu_id: *pdu_counter,
                        pdu: nas_pdu.into(),
                        access_category: orch.access_category(),
                        nssai: orch.nssai_for_lower_layers(),
                    })
                    .await;
            }

            // A re-registration request is a mobility registration trigger
            if result.re_register {
                info!("ConfigurationUpdate: re-registration requested");
                orch.state_mut()
                    .switch_mm_state(MmSubState::RegisteredUpdateNeeded);
                let outs = orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
                send_registration(outs, orch, task_base, pdu_counter).await;
            } else if orch.registers_for_sms(&result) {
                info!("ConfigurationUpdate: SMS over NAS is available, asking for it");
                let outs = orch.start_registration(RegistrationType::MobilityRegistrationUpdating);
                send_registration(outs, orch, task_base, pdu_counter).await;
            } else if t3346_stopped {
                // What waited for T3346 starts now (TS 24.501 §5.4.4.3, §5.6.1.5
                // #22, #859). A registration started above carries the held
                // uplink itself.
                let outs = orch.on_t3346_stopped_by_config_update();
                send_registration(outs, orch, task_base, pdu_counter).await;
            }
        }
        _ => {
            info!("Unhandled NAS message type: {:?}", msg_type);
        }
    }
}

/// Build the SUCI 5GS mobile identity IE contents from the UE configuration
/// (TS 24.501 Section 9.11.3.4).
///
/// Delegates to [`nextgsim_ue::nas::mm::build_suci`], which selects the
/// protection scheme (null / ECIES Profile A / ECIES Profile B) from
/// `config.protection_scheme` and conceals the MSIN with a fresh ephemeral
/// key pair per call. Errors are fatal for identity signalling: there is no
/// silent fallback to the null scheme.
fn build_suci_from_config(
    config: &nextgsim_common::config::UeConfig,
) -> Result<Vec<u8>, nextgsim_ue::nas::mm::SuciBuildError> {
    nextgsim_ue::nas::mm::build_suci(config)
}

/// Initializes the tracing subscriber for logging.
fn init_logging() {
    use tracing_subscriber::{fmt, prelude::*, EnvFilter};

    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));

    tracing_subscriber::registry()
        .with(fmt::layer())
        .with(filter)
        .init();
}

#[tokio::main]
async fn main() -> ExitCode {
    // Initialize logging
    init_logging();

    // Parse command line arguments
    let args = Args::parse();

    // Print banner
    println!("nextgsim UE - 5G User Equipment Simulator");
    println!("==========================================");

    // Validate and convert arguments
    let options = match UeOptions::try_from(args) {
        Ok(opts) => opts,
        Err(e) => {
            error!("Invalid arguments: {:#}", e);
            return ExitCode::FAILURE;
        }
    };

    // Run the UE application
    match run_ue(options).await {
        Ok(()) => {
            info!("UE exited successfully");
            ExitCode::SUCCESS
        }
        Err(e) => {
            error!("UE failed: {:#}", e);
            ExitCode::FAILURE
        }
    }
}

/// Checks the `sim_truth_log` (nextgsim#469), if the config names one, by
/// creating it, so a path that cannot be written fails start-up; the RLS task
/// opens it again to write. One truth log is one UE's truth, so it is refused
/// for a run of more than one UE instance (`--num-ue` above 1, or MINT
/// secondary subscriptions), which would all write the one file.
fn check_sim_truth_log(config: &UeConfig, instances: usize) -> Result<()> {
    let Some(path) = config.sim_truth_log.as_deref() else {
        return Ok(());
    };
    if instances != 1 {
        bail!(
            "sim_truth_log is one UE's truth, but this run starts {instances} UE instances; \
             run the UE that logs its truth on its own"
        );
    }
    nextgsim_ue::sim_truth::SimTruthLog::create(std::path::Path::new(path))
        .with_context(|| format!("Cannot open sim_truth_log {path}"))?;
    info!(
        "sim_truth_log: one line per heartbeat round to {path} (Unix-epoch ms and the heartbeat \
         position; mode 0600; stops at {} bytes)",
        nextgsim_ue::sim_truth::SIM_TRUTH_LOG_CAP_BYTES
    );
    Ok(())
}

/// Main UE execution logic
async fn run_ue(options: UeOptions) -> Result<()> {
    // Load and validate configuration
    info!("Loading configuration from: {}", options.config_file);
    let mut base_config = load_ue_config(&options.config_file)
        .with_context(|| format!("Cannot load {}", options.config_file))?;
    // The demo toggle (nextgsim#458): an unknown demo key or mode fails startup
    // here. A default build registers no demo, so a config without a `demo:`
    // block installs an empty state and changes nothing. One state per process,
    // shared by every UE it runs.
    let config_text = std::fs::read_to_string(&options.config_file)
        .with_context(|| format!("Failed to read configuration file: {}", options.config_file))?;
    nextgsim_ue::demo::init(&config_text)
        .with_context(|| format!("Invalid demo block in {}", options.config_file))?;

    // Apply IMSI override if specified
    if let Some(ref imsi) = options.imsi {
        info!("Overriding IMSI with: {}", imsi);
        base_config.supi = Some(nextgsim_common::Supi::imsi(imsi.clone()));
    }
    // After the override, which has to fit the home PLMN too (#910).
    validate_ue_config(&base_config)
        .with_context(|| format!("Cannot use {}", options.config_file))?;

    // Log configuration summary
    if let Some(ref supi) = base_config.supi {
        info!("Base SUPI: {}", supi);
    }
    info!("HPLMN: {}-{}", base_config.hplmn.mcc, base_config.hplmn.mnc);
    info!("gNB search list: {:?}", base_config.gnb_search_list);
    if !base_config.as_security_enabled {
        warn!("{}", nextgsim_common::config::AS_SECURITY_OFF_WARNING);
    }
    info!("Number of UEs: {}", options.num_ue);
    if options.tempo > 0 {
        info!("UE start tempo: {}ms", options.tempo);
    }
    if options.disable_cmd {
        info!("CLI command interface: disabled");
    }
    if !options.configure_routing() {
        info!(
            "TUN routing configuration: disabled (no default route and no source rule for a \
             PDU session's interface)"
        );
    }

    // Create and run UE instances
    let mut ue_apps: Vec<UeApp> = Vec::new();
    let mut next_instance: u32 = 0;
    // Every instance's configuration first: two instances registering one
    // SUPI would take each other's registration over at the AMF (#427 review)
    let all_configs = all_ue_instance_configs(&base_config, options.num_ue)?;
    check_sim_truth_log(&base_config, all_configs.iter().map(Vec::len).sum())?;

    for (i, configs) in (0..options.num_ue).zip(all_configs) {
        // Apply tempo delay between UE starts
        if i > 0 && options.tempo > 0 {
            info!("Waiting {}ms before starting UE {}...", options.tempo, i);
            tokio::time::sleep(Duration::from_millis(options.tempo)).await;
        }

        // MINT (Rel-18, TS 23.761, #419): each subscription runs as its own
        // UE instance -- its own RLS identity, RRC connection, NAS and TUN --
        // as two UEs would (TS 23.501 §5.38: each USIM registers on its own).
        for sub_config in configs {
            let instance = next_instance;
            next_instance += 1;
            info!(
                "Starting UE instance {instance} (subscription {})...",
                sub_config.subscription_index()
            );
            let ue_app = UeApp::new(
                sub_config,
                instance,
                options.disable_cmd,
                options.configure_routing(),
            )
            .await?;
            ue_apps.push(ue_app);
        }
    }

    // SIGINT (Ctrl+C) or SIGTERM: `docker stop` and a pod termination send
    // SIGTERM, and take the same path (#652). Before, only Ctrl+C was awaited.
    // Installed before the line below, which says the UE is ready to be told
    // to stop.
    let mut signals = nextgsim_common::ShutdownSignals::new()?;
    info!("All {} UE instance(s) started", ue_apps.len());

    let signal = signals.recv().await;
    info!("Received {signal}, shutting down all UEs...");

    // Shutdown all UE instances
    for ue_app in ue_apps {
        ue_app.shutdown().await?;
    }

    Ok(())
}

/// Increments an IMSI string by a given offset.
/// IMSI is a 15-digit string, and we increment the numeric value.
/// The configurations of UE `i` of `num_ue`, one per MINT subscription
/// (#419): the IMSIs incremented by `i` when there are several UEs, the
/// secondary SUPIs too so two UEs share none, then
/// [`UeConfig::subscription_configs`]. Each is started as its own UE instance
/// -- its own RLS identity, RRC connection, NAS and TUN.
fn ue_instance_configs(base: &UeConfig, i: u32, num_ue: u32) -> Result<Vec<UeConfig>> {
    let mut config = base.clone();
    if num_ue > 1 {
        // Strided by the number of subscriptions per UE (#427 review): with
        // consecutive primary and secondary SUPIs (…001, …002) UE i gets
        // …001 + i·2 and …002 + i·2, so the ranges interleave rather than
        // meet. One subscription per UE keeps the stride of 1.
        let stride = 1 + config.subscription_configs().len().saturating_sub(1) as u64;
        let offset = u64::from(i) * stride;
        if let Some(ref supi) = base.supi {
            let new_imsi = increment_imsi(&supi.to_string(), offset)?;
            config.supi = Some(nextgsim_common::Supi::imsi(new_imsi));
        }
        if let Some(mint) = config.mint_config.as_mut() {
            for supi in &mut mint.secondary_supis {
                *supi = increment_imsi(supi, offset)?;
            }
        }
    }
    Ok(config.subscription_configs())
}

/// [`ue_instance_configs`] of every UE `0..num_ue`, refused when two
/// instances would register the same SUPI -- the `--num-ue` increments of
/// consecutive primary and secondary SUPIs can meet (#427 review); the AMF
/// would treat the second registration as the first UE's.
fn all_ue_instance_configs(base: &UeConfig, num_ue: u32) -> Result<Vec<Vec<UeConfig>>> {
    let all: Vec<Vec<UeConfig>> = (0..num_ue)
        .map(|i| ue_instance_configs(base, i, num_ue))
        .collect::<Result<_>>()?;
    // The increments must not have left the home PLMN (#910).
    for config in all.iter().flatten() {
        validate_ue_config(config)?;
    }
    let mut seen = std::collections::BTreeSet::new();
    for supi in all.iter().flatten().filter_map(|c| c.supi.as_ref()) {
        let supi = supi.to_string();
        if !seen.insert(supi.clone()) {
            anyhow::bail!(
                "two UE instances would register {supi}: with --num-ue {num_ue} the incremented \
                 primary and MINT secondary SUPIs overlap; space the secondary SUPIs at least \
                 {num_ue} apart from the primary's"
            );
        }
    }
    Ok(per_instance_state_files(all))
}

/// Give each UE instance its own `state_file` when one configuration runs
/// several (`--num-ue`, or MINT secondaries): `<stem>-<supi>.<ext>` beside the
/// configured path. TS 24.501 Annex C.1 binds the stored parameters to the
/// SUPI, and since #686 a UE deletes a file stored for another SUPI. With one
/// shared path, the instances wrote over each other's 5G-GUTI and keys on
/// shutdown, restored one subscriber's into all of them before #686, and
/// deleted each other's file on start after it. A single instance keeps the
/// configured path, so an existing file is still found.
fn per_instance_state_files(mut all: Vec<Vec<UeConfig>>) -> Vec<Vec<UeConfig>> {
    if all.iter().map(Vec::len).sum::<usize>() < 2 {
        return all;
    }
    for config in all.iter_mut().flatten() {
        let (Some(path), Some(supi)) = (config.state_file.as_ref(), config.supi.as_ref()) else {
            continue;
        };
        let stem = path
            .file_stem()
            .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
        let name = match path.extension() {
            Some(ext) => format!("{stem}-{supi}.{}", ext.to_string_lossy()),
            None => format!("{stem}-{supi}"),
        };
        config.state_file = Some(path.with_file_name(name));
    }
    all
}

fn increment_imsi(imsi: &str, offset: u64) -> Result<String> {
    // Remove "imsi-" prefix if present
    let digits = if let Some(stripped) = imsi.strip_prefix("imsi-") {
        stripped
    } else {
        imsi
    };

    // Parse as u64 and increment
    let value: u64 = digits
        .parse()
        .with_context(|| format!("Invalid IMSI format: {imsi}"))?;
    let new_value = value + offset;

    // As many digits as before
    Ok(format!("{new_value:0width$}", width = digits.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #599: `uav_config.remote_id_enabled` decides whether the UAV tracking
    /// report carries the UAV's Remote ID (its CAA-level ID). Before, the flag
    /// was read by nothing and the report always carried the ID.
    ///
    /// REVERT-VERIFIED (specs/evidence-599): with the ID taken regardless of
    /// the flag, this fails at "flag off".
    #[test]
    fn the_tracking_report_carries_the_remote_id_only_when_enabled_599() {
        let mut uav = UavConfig {
            is_aerial_ue: true,
            uav_id: Some("FAA-N12345".to_string()),
            remote_id_enabled: true,
            ..UavConfig::default()
        };
        assert_eq!(uav_report_remote_id(&uav), "FAA-N12345", "flag on");
        uav.remote_id_enabled = false;
        assert_eq!(uav_report_remote_id(&uav), "", "flag off");
        uav.remote_id_enabled = true;
        uav.uav_id = None;
        assert_eq!(uav_report_remote_id(&uav), "", "flag on, no ID configured");
    }

    /// #454: a `SessionParametersChanged` from the SM orchestrator reaches the
    /// App task as a status update carrying the same Session-AMBR.
    #[tokio::test]
    async fn a_session_parameters_change_is_forwarded_to_the_app_task() {
        use nextgsim_nas::messages::sm::IeSessionAmbr;
        use nextgsim_ue::nas::mm::{MmOrchestrator, MmUeIdentity};
        use nextgsim_ue::nas::sm::SmOutput;
        use nextgsim_ue::TaskManager;

        let config = UeConfig::default();
        let (task_manager, mut app_rx, _nas_rx, _rrc_rx, _rls_rx) =
            TaskManager::new(config.clone(), 16);
        let task_base = task_manager.task_base();
        let mut orch = MmOrchestrator::new(MmUeIdentity::from_config(&config));
        let (tun_tx, _tun_rx) = tokio::sync::mpsc::channel(4);
        let mut pdu_counter = 0;
        let ambr = IeSessionAmbr::new(0x06, 300, 0x06, 100);

        process_sm_outputs(
            vec![SmOutput::SessionParametersChanged {
                psi: 1,
                session_ambr: ambr.clone(),
            }],
            &mut orch,
            &task_base,
            &tun_tx,
            &mut pdu_counter,
        )
        .await;

        match app_rx.try_recv() {
            Ok(TaskMessage::Message(AppMessage::StatusUpdate(
                UeStatusUpdate::SessionParametersChanged { psi, session_ambr },
            ))) => {
                assert_eq!(psi, 1);
                assert_eq!(session_ambr, ambr);
            }
            other => panic!("expected the change on the App task's inbox, got {other:?}"),
        }
    }

    /// The QoS rules of a session go to the RLS task, which classifies the uplink, and
    /// its flows to the App task; the release takes the rules away again.
    #[tokio::test]
    async fn the_qos_rules_of_a_session_reach_the_rls_task() {
        use nextgsim_nas::messages::sm::PduSessionTypeValue;
        use nextgsim_ue::nas::mm::{MmOrchestrator, MmUeIdentity};
        use nextgsim_ue::nas::sm::qos::SessionQos;
        use nextgsim_ue::nas::sm::SmOutput;
        use nextgsim_ue::TaskManager;

        let config = UeConfig::default();
        let (task_manager, mut app_rx, _nas_rx, _rrc_rx, mut rls_rx) =
            TaskManager::new(config.clone(), 16);
        let mut orch = MmOrchestrator::new(MmUeIdentity::from_config(&config));
        let (tun_tx, _tun_rx) = tokio::sync::mpsc::channel(4);
        let session_type = PduSessionTypeValue::Ipv4;
        let rules = [1, 0, 6, 0x31, 0x31, 1, 1, 255, 9];
        let (qos, _) = SessionQos::from_accept(session_type, &rules, None).unwrap();
        process_sm_outputs(
            vec![
                SmOutput::SessionQosChanged {
                    psi: 1,
                    session_type,
                    qos,
                },
                SmOutput::SessionReleased { psi: 1 },
            ],
            &mut orch,
            &task_manager.task_base(),
            &tun_tx,
            &mut 0,
        )
        .await;

        match app_rx.try_recv() {
            Ok(TaskMessage::Message(AppMessage::StatusUpdate(
                UeStatusUpdate::SessionQosChanged { psi: 1, flows },
            ))) => assert_eq!(flows.len(), 1),
            other => panic!("expected the QoS flows, got {other:?}"),
        }
        let mut classifiers = Vec::new();
        while let Ok(TaskMessage::Message(RlsMessage::SetUplinkQos { psi: 1, classifier })) =
            rls_rx.try_recv()
        {
            classifiers.push(classifier.map(|c| c.qfi_of(&[0x45])));
        }
        assert_eq!(classifiers, [Some(Some(9)), None]);
    }

    /// #1107: a UE without its home PLMN tells RRC to search for the visited one, once. It does
    /// not when it has to stay: on a suitable cell, on one of its home PLMN or of a forbidden
    /// one, and in an SNPN.
    #[tokio::test]
    async fn a_visited_plmn_is_selected_at_the_start_1107() {
        use nextgsim_common::config::SnpnConfig;
        use nextgsim_ue::rrc::cell_selection::{CellCategory, Plmn, PlmnSelector};
        use nextgsim_ue::TaskManager;

        let (home, visited) = (Plmn::new(1, 1, false), Plmn::new(999, 70, false));
        let snpn = SnpnConfig {
            nid: "7AB01234567".to_string(),
        };
        let acceptable = CellCategory::AcceptableCell;
        for (what, there, category, snpn, forbidden, selected) in [
            ("visited", vec![visited], acceptable, None, false, true),
            (
                "suitable",
                vec![visited],
                CellCategory::SuitableCell,
                None,
                false,
                false,
            ),
            ("home", vec![visited, home], acceptable, None, false, false),
            ("none", vec![], acceptable, None, false, false),
            ("SNPN", vec![visited], acceptable, Some(snpn), false, false),
            ("forbidden", vec![visited], acceptable, None, true, false),
        ] {
            let config = UeConfig {
                snpn_config: snpn,
                ..UeConfig::default()
            };
            let (task_manager, _app_rx, _nas_rx, mut rrc_rx, _rls_rx) =
                TaskManager::new(config, 16);
            let forbidden = [[0x99, 0xF9, 0x07]].repeat(usize::from(forbidden));
            let mut selector = PlmnSelector::new(home);
            selector.set_available_plmns(there);
            let base = task_manager.task_base();
            let first = select_plmn_on_cell(&forbidden, &mut selector, category, &base).await;
            assert_eq!(first, selected, "{what}");
            assert!(
                !select_plmn_on_cell(&forbidden, &mut selector, category, &base).await,
                "{what}: once"
            );
            let mut told = Vec::new();
            while let Ok(TaskMessage::Message(RrcMessage::SetSelectedPlmn {
                plmn,
                is_result_wanted: true,
            })) = rrc_rx.try_recv()
            {
                told.push(plmn);
            }
            assert_eq!(
                told,
                if selected { vec![visited] } else { vec![] },
                "{what}"
            );
        }
    }

    /// #1107: the UE waits for RRC after it has selected the visited PLMN. It registers normally
    /// when the cell is a suitable one then, and for emergency services when it is not.
    #[tokio::test]
    async fn the_result_of_the_cell_selection_starts_the_registration_1107() {
        use nextgsim_common::types::Tai;
        use nextgsim_nas::ies::RegistrationType;
        use nextgsim_ue::rrc::cell_selection::{CellCategory, Plmn};
        use nextgsim_ue::TaskManager;

        let visited = Plmn::new(999, 70, false);
        for (result, expected) in [
            (
                CellCategory::AcceptableCell,
                RegistrationType::EmergencyRegistration,
            ),
            (
                CellCategory::SuitableCell,
                RegistrationType::InitialRegistration,
            ),
        ] {
            let config = UeConfig {
                supi: Some(nextgsim_common::Supi::imsi("001010000000001")),
                hplmn: nextgsim_common::Plmn::new(1, 1, false),
                ..UeConfig::default()
            };
            let (task_manager, _app_rx, nas_rx, mut rrc_rx, _rls_rx) = TaskManager::new(config, 64);
            let base = task_manager.task_base();
            let (tun_tx, _tun_rx) = tokio::sync::mpsc::channel(16);
            let (up_ready_tx, _up_ready_rx) = watch::channel(0);
            let nas_tx = base.nas_tx.clone();
            let nas = tokio::spawn(UeApp::run_nas_task(
                base,
                nas_rx,
                tun_tx,
                up_ready_tx,
                Vec::new(),
            ));
            let camps = |cell_category| NasMessage::ActiveCellChanged {
                previous_tai: Tai::default(),
                serving_tai: Tai {
                    plmn: nextgsim_common::Plmn::new(999, 70, false),
                    tac: 1,
                },
                available_plmns: vec![visited],
                serving_plmn: Some(visited),
                cell_category,
            };
            // The next PLMN selection (true) or NAS message that RRC gets.
            let mut next = async || loop {
                let message = tokio::time::timeout(Duration::from_secs(60), rrc_rx.recv()).await;
                match message.expect("NAS answers").expect("NAS runs") {
                    TaskMessage::Message(RrcMessage::SetSelectedPlmn {
                        plmn,
                        is_result_wanted,
                    }) => {
                        assert!(plmn == visited && is_result_wanted);
                        return None;
                    }
                    TaskMessage::Message(RrcMessage::UplinkNasDelivery { pdu, .. }) => {
                        return Some(pdu.data()[3] & 0x07);
                    }
                    _ => {}
                }
            };
            nas_tx
                .send(camps(CellCategory::AcceptableCell))
                .await
                .unwrap();
            assert_eq!(next().await, None, "it selects first");
            nas_tx.send(camps(result)).await.unwrap();
            assert_eq!(next().await, Some(expected as u8), "{result:?}");
            nas.abort();
        }
    }

    /// nextgsim#1091: RRC gets the request of a 5GSM procedure on a connection only.
    #[tokio::test]
    async fn a_5gsm_request_reaches_rrc_on_a_connection_only_1091() {
        use nextgsim_nas::messages::sm::PduSessionTypeValue;
        use nextgsim_ue::nas::mm::{CmState, MmOrchestrator, MmSubState, MmUeIdentity};
        use nextgsim_ue::nas::sm::{SmOrchestrator, SmSessionParams};
        use nextgsim_ue::rrc::cell_selection::{Plmn, PlmnSelector};
        use nextgsim_ue::TaskManager;

        let config = UeConfig::default();
        let (task_manager, _app_rx, _nas_rx, mut rrc_rx, _rls_rx) =
            TaskManager::new(config.clone(), 16);
        let (tun_tx, _tun_rx) = tokio::sync::mpsc::channel(4);
        let mut selector = PlmnSelector::new(Plmn::new(1, 1, false));
        for (cm_state, sent) in [(CmState::Idle, 0), (CmState::Connected, 1)] {
            let mut orch = MmOrchestrator::new(MmUeIdentity::from_config(&config));
            orch.state_mut()
                .switch_mm_state(MmSubState::RegisteredNormalService);
            orch.state_mut().switch_cm_state(cm_state);
            let mut sm = SmOrchestrator::new();
            let params = SmSessionParams::requested(&config, PduSessionTypeValue::Ipv4, None, None);
            let outs = sm.start_establishment(params);
            assert_eq!(outs.len(), 1);
            send_or_hold_sm_outputs(
                outs,
                &mut orch,
                &mut sm,
                &[],
                &mut selector,
                &task_manager.task_base(),
                &tun_tx,
                &mut 0,
            )
            .await;
            let mut messages = 0;
            while let Ok(message) = rrc_rx.try_recv() {
                messages += usize::from(matches!(
                    message,
                    TaskMessage::Message(RrcMessage::UplinkNasDelivery { .. })
                ));
            }
            assert_eq!(messages, sent, "{cm_state:?}");
            assert_eq!(sm.has_held_retransmission(), sent == 0, "{cm_state:?}");
        }
    }

    /// #1093, TS 24.501 §8.2.5: an AUTHENTICATION REJECT without an EAP message has 3 octets,
    /// and ends the registration that waits for the answer to an AUTHENTICATION FAILURE.
    #[tokio::test]
    async fn an_authentication_reject_of_three_octets_is_taken_1093() {
        use nextgsim_nas::ies::RegistrationType;
        use nextgsim_ue::nas::mm::{MmOrchestrator, MmUeIdentity};
        use nextgsim_ue::nas::sm::SmOrchestrator;
        use nextgsim_ue::rrc::cell_selection::{Plmn, PlmnSelector};
        use nextgsim_ue::TaskManager;

        let config = UeConfig::default();
        let (task_manager, _app_rx, _nas_rx, _rrc_rx, _rls_rx) =
            TaskManager::new(config.clone(), 16);
        let (tun_tx, _tun_rx) = tokio::sync::mpsc::channel(4);
        let mut selector = PlmnSelector::new(Plmn::new(1, 1, false));
        let mut orch = MmOrchestrator::new(MmUeIdentity::from_config(&config));
        orch.start_registration(RegistrationType::InitialRegistration);
        // An AUTN of another network: the MAC is wrong.
        let request = [
            &[0x7E, 0, 0x56, 0, 2, 0, 0, 0x21][..],
            &[1; 16],
            &[0x20, 16],
            &[2; 16],
        ];
        for (pdu, waits) in [
            (request.concat(), true),
            (vec![0x7E, 0], true),
            (vec![], true),
            (vec![0x2E, 0, 0x58, 0], true),
            (vec![0x7E, 0, 0x58], false),
        ] {
            take_downlink_nas(
                &pdu,
                &mut orch,
                &mut SmOrchestrator::new(),
                &[],
                &mut selector,
                &task_manager.task_base(),
                &tun_tx,
                &mut 0,
            )
            .await;
            let timers = orch.timers();
            let has_ended = (timers.t3520.is_running(), timers.t3247.is_running());
            assert_eq!(has_ended, (waits, !waits), "{pdu:02x?}");
        }
    }

    /// nextgcore#3865: an SMS container of a DL NAS TRANSPORT reaches the short messages of the
    /// UE, and what they answer goes to RRC. With SMS off it goes nowhere.
    #[tokio::test]
    async fn an_sms_container_is_answered_3865() {
        use nextgsim_common::config::SmsConfig;
        use nextgsim_nas::ies::ie1::PayloadContainerType;
        use nextgsim_nas::messages::mm::DlNasTransport;
        use nextgsim_ue::nas::mm::{MmOrchestrator, MmUeIdentity};
        use nextgsim_ue::nas::sm::SmOrchestrator;
        use nextgsim_ue::TaskManager;

        for enabled in [true, false] {
            let config = UeConfig {
                sms: SmsConfig {
                    enabled,
                    service_centre: "1234".into(),
                    ..SmsConfig::default()
                },
                ..UeConfig::default()
            };
            let (task_manager, _app_rx, _nas_rx, mut rrc_rx, _rls_rx) =
                TaskManager::new(config.clone(), 16);
            let identity = MmUeIdentity::from_config(&config);
            let mut orch = MmOrchestrator::from_config(identity, &config);
            let (tun_tx, _tun_rx) = tokio::sync::mpsc::channel(4);
            // CP-DATA with an RPDU of the reserved type 7
            let container = vec![0x09, 1, 2, 7, 5];
            let mut plain = Vec::new();
            DlNasTransport::new(PayloadContainerType::Sms, container).encode(&mut plain);
            handle_unmanaged_mm_message(
                plain,
                &mut orch,
                &mut SmOrchestrator::new(),
                &task_manager.task_base(),
                &tun_tx,
                &mut 0,
            )
            .await;
            let mut sent = Vec::new();
            while let Ok(message) = rrc_rx.try_recv() {
                let TaskMessage::Message(RrcMessage::UplinkNasDelivery { pdu, .. }) = message
                else {
                    panic!("{message:?}");
                };
                sent.push(pdu.data().to_vec());
            }
            let expected = [
                vec![0x7e, 0, 0x67, 2, 0, 2, 0x89, 4],
                vec![0x7e, 0, 0x67, 2, 0, 7, 0x89, 1, 4, 4, 5, 1, 97],
            ];
            assert_eq!(sent, if enabled { &expected[..] } else { &[] });
        }
    }

    /// nextgcore#3865: after a CONFIGURATION UPDATE COMMAND with "SMS over NAS available" the UE
    /// registers to ask for SMS, once, and after the CONFIGURATION UPDATE COMPLETE (TS 24.501
    /// §5.4.4.3).
    #[tokio::test]
    async fn a_registration_follows_when_sms_is_available_3865() {
        use nextgsim_common::config::SmsConfig;
        use nextgsim_ue::nas::mm::{MmOrchestrator, MmSubState, MmUeIdentity};
        use nextgsim_ue::nas::sm::SmOrchestrator;
        use nextgsim_ue::TaskManager;

        const COMPLETE: u8 = 0x55;
        const REGISTRATION_REQUEST: u8 = 0x41;
        for (enabled, ies, expected) in [
            (true, [0xd1, 0xf1], &[COMPLETE, REGISTRATION_REQUEST][..]),
            (true, [0xd1, 0xf0], &[COMPLETE]),
            (false, [0xd1, 0xf1], &[COMPLETE]),
            // The network asks for a registration itself.
            (true, [0xd3, 0xf1], &[COMPLETE, REGISTRATION_REQUEST]),
        ] {
            let config = UeConfig {
                sms: SmsConfig {
                    enabled,
                    service_centre: "1234".into(),
                    ..SmsConfig::default()
                },
                ..UeConfig::default()
            };
            let (task_manager, _app_rx, _nas_rx, mut rrc_rx, _rls_rx) =
                TaskManager::new(config.clone(), 16);
            let identity = MmUeIdentity::from_config(&config);
            let mut orch = MmOrchestrator::from_config(identity, &config);
            orch.state_mut()
                .switch_mm_state(MmSubState::RegisteredNormalService);
            let (tun_tx, _tun_rx) = tokio::sync::mpsc::channel(4);
            handle_unmanaged_mm_message(
                [&[0x7e, 0, 0x54][..], &ies].concat(),
                &mut orch,
                &mut SmOrchestrator::new(),
                &task_manager.task_base(),
                &tun_tx,
                &mut 0,
            )
            .await;
            let mut sent = Vec::new();
            while let Ok(message) = rrc_rx.try_recv() {
                if let TaskMessage::Message(RrcMessage::UplinkNasDelivery { pdu, .. }) = message {
                    sent.push(pdu.data()[2]);
                }
            }
            assert_eq!(sent, expected, "{enabled} {ies:02x?}");
        }
    }

    /// nextgcore#3866: the P-CSCF of a session goes to the App task, for `status`.
    #[tokio::test]
    async fn the_pcscf_reaches_the_app_task_3866() {
        use nextgsim_ue::nas::mm::{MmOrchestrator, MmUeIdentity};
        use nextgsim_ue::nas::sm::SmOutput;
        use nextgsim_ue::TaskManager;

        let config = UeConfig::default();
        let (task_manager, mut app_rx, _nas_rx, _rrc_rx, _rls_rx) =
            TaskManager::new(config.clone(), 16);
        let mut orch = MmOrchestrator::new(MmUeIdentity::from_config(&config));
        let (tun_tx, _tun_rx) = tokio::sync::mpsc::channel(4);
        let given = vec![Ipv4Addr::new(10, 45, 0, 1).into()];
        let output = SmOutput::PcscfAddresses {
            psi: 2,
            addresses: given.clone(),
        };
        let base = task_manager.task_base();
        process_sm_outputs(vec![output], &mut orch, &base, &tun_tx, &mut 0).await;
        let Ok(TaskMessage::Message(AppMessage::StatusUpdate(UeStatusUpdate::PcscfAddresses {
            psi: 2,
            addresses,
        }))) = app_rx.try_recv()
        else {
            panic!("no P-CSCF for the App task");
        };
        assert_eq!(addresses, given);
    }

    /// #1024: an Ethernet session gets a TAP interface with the MTU of the network, and no
    /// interface with an address.
    #[tokio::test]
    async fn an_ethernet_session_asks_for_a_tap_1024() {
        use nextgsim_ue::nas::mm::{MmOrchestrator, MmUeIdentity};
        use nextgsim_ue::nas::sm::SmOutput;
        use nextgsim_ue::TaskManager;

        let config = UeConfig::default();
        let (task_manager, _app_rx, _nas_rx, _rrc_rx, _rls_rx) =
            TaskManager::new(config.clone(), 16);
        let mut orch = MmOrchestrator::new(MmUeIdentity::from_config(&config));
        let (tun_tx, mut tun_rx) = tokio::sync::mpsc::channel(4);
        let established = SmOutput::SessionEstablished {
            psi: 3,
            ipv4: None,
            interface_id: None,
            s_nssai: None,
        };
        let payload_mtu = Some(1378);
        let ethernet = SmOutput::EthernetSession {
            psi: 3,
            payload_mtu,
        };
        process_sm_outputs(
            vec![established, ethernet],
            &mut orch,
            &task_manager.task_base(),
            &tun_tx,
            &mut 0,
        )
        .await;
        assert!(matches!(
            tun_rx.try_recv(),
            Ok(TunMessage::CreateTap {
                psi: 3,
                payload_mtu: Some(1378)
            })
        ));
        assert!(tun_rx.try_recv().is_err());
    }

    /// #419: a MINT UE runs one instance per subscription. Each has its own
    /// SUPI and subscription index and establishes the sessions the DNN map
    /// routes to it; with several UEs the secondary SUPIs are incremented
    /// with the primary, so no two instances share a SUPI.
    #[test]
    fn a_mint_ue_runs_one_instance_per_subscription() {
        use nextgsim_common::config::{DnnSubscription, MintConfig};
        use nextgsim_ue::nas::sm::SmSessionParams;
        let mut base = UeConfig {
            mint_config: Some(MintConfig {
                enabled: true,
                secondary_supis: vec!["999700000000101".to_string()],
                active_subscription: 0,
                simultaneous_registration: true,
                dnn_subscription_map: vec![DnnSubscription {
                    dnn: "enterprise".to_string(),
                    subscription_index: 1,
                }],
                disaster_roaming: false,
                disaster_plmn: None,
            }),
            ..startable_config()
        };
        base.sessions = ["internet", "enterprise"]
            .iter()
            .map(|d| nextgsim_common::config::SessionConfig {
                session_type: nextgsim_common::config::PduSessionType::Ipv4,
                s_nssai: None,
                apn: Some((*d).to_string()),
                is_emergency: false,
                secondary_auth: None,
            })
            .collect();

        let ues: Vec<Vec<UeConfig>> = (0..2)
            .map(|i| ue_instance_configs(&base, i, 2).unwrap())
            .collect();
        let supis: Vec<String> = ues
            .iter()
            .flatten()
            .map(|c| c.supi.as_ref().unwrap().to_string())
            .collect();
        assert_eq!(
            supis,
            [
                "imsi-999700000000001",
                "imsi-999700000000101",
                "imsi-999700000000003",
                "imsi-999700000000103"
            ]
        );
        for configs in &ues {
            for (index, c) in configs.iter().enumerate() {
                assert_eq!(usize::from(c.subscription_index()), index);
                // The sessions this instance establishes (main loop filter)
                let own: Vec<_> = SmSessionParams::from_config(c)
                    .into_iter()
                    .filter(|p| p.subscription_index == c.subscription_index())
                    .map(|p| p.dnn.unwrap())
                    .collect();
                assert_eq!(own, [["internet"], ["enterprise"]][index]);
            }
        }
        assert_eq!(
            ue_instance_configs(&UeConfig::default(), 0, 1)
                .unwrap()
                .len(),
            1
        );

        // #427 review: consecutive SUPIs (the shipped example, …001 and …002)
        // with --num-ue 2 are strided apart, not met
        base.mint_config.as_mut().unwrap().secondary_supis = vec!["999700000000002".into()];
        let supis: Vec<String> = all_ue_instance_configs(&base, 2)
            .unwrap()
            .iter()
            .flatten()
            .map(|c| c.supi.as_ref().unwrap().to_string())
            .collect();
        assert_eq!(
            supis,
            [
                "imsi-999700000000001",
                "imsi-999700000000002",
                "imsi-999700000000003",
                "imsi-999700000000004"
            ]
        );
        // SUPIs that would still meet (…001 and …003, stride 2) are refused
        // at startup, naming the SUPI
        base.mint_config.as_mut().unwrap().secondary_supis = vec!["999700000000003".into()];
        let err = all_ue_instance_configs(&base, 2).unwrap_err().to_string();
        assert!(err.contains("imsi-999700000000003"), "{err}");
        assert!(
            all_ue_instance_configs(&base, 1).is_ok(),
            "one UE: no overlap"
        );
    }

    /// #686 self-review: one configuration running several UE instances gives
    /// each its own state file, named for its SUPI; one instance keeps the
    /// configured path. A shared file was written by every instance, and since
    /// #686 deleted by every instance whose SUPI it did not carry.
    ///
    /// REVERT-VERIFIED: returning `all` unchanged fails at "one file per
    /// SUPI".
    #[test]
    fn several_ue_instances_get_a_state_file_each_686() {
        let mut base = UeConfig {
            state_file: Some(std::path::PathBuf::from("/var/lib/nr-ue/state.json")),
            ..startable_config()
        };
        let files = |all: Vec<Vec<UeConfig>>| -> Vec<std::path::PathBuf> {
            all.into_iter()
                .flatten()
                .map(|c| c.state_file.unwrap())
                .collect()
        };
        assert_eq!(
            files(all_ue_instance_configs(&base, 1).unwrap()),
            [std::path::PathBuf::from("/var/lib/nr-ue/state.json")],
            "one instance: the configured path"
        );
        assert_eq!(
            files(all_ue_instance_configs(&base, 2).unwrap()),
            [
                std::path::PathBuf::from("/var/lib/nr-ue/state-imsi-999700000000001.json"),
                std::path::PathBuf::from("/var/lib/nr-ue/state-imsi-999700000000002.json"),
            ],
            "one file per SUPI"
        );
        base.state_file = Some(std::path::PathBuf::from("ue-state"));
        assert_eq!(
            files(all_ue_instance_configs(&base, 2).unwrap())[1],
            std::path::PathBuf::from("ue-state-imsi-999700000000002"),
            "no extension"
        );
        base.state_file = None;
        assert!(
            all_ue_instance_configs(&base, 2)
                .unwrap()
                .iter()
                .flatten()
                .all(|c| c.state_file.is_none()),
            "no state file: none made up"
        );
    }

    /// #1023: the SM orchestrator hears of the registered PLMN and of the equivalent ones,
    /// so that a limit of the PDU session type ends on a new PLMN only.
    #[tokio::test]
    async fn the_registered_plmns_reach_the_sm_orchestrator_1023() {
        use nextgsim_ue::nas::mm::{MmOrchestrator, MmOutput, MmUeIdentity};
        use nextgsim_ue::nas::sm::SmOrchestrator;
        use nextgsim_ue::rrc::cell_selection::{plmn_from_bcd, PlmnSelector};
        use nextgsim_ue::TaskManager;

        let config = UeConfig::default();
        let (task_manager, _app_rx, _nas_rx, _rrc_rx, _rls_rx) =
            TaskManager::new(config.clone(), 16);
        let task_base = task_manager.task_base();
        let mut orch = MmOrchestrator::new(MmUeIdentity::from_config(&config));
        let mut sm_orch = SmOrchestrator::new();
        let (tun_tx, _tun_rx) = tokio::sync::mpsc::channel(4);
        let mut pdu_counter = 0;
        let equivalent = [0x99, 0xf9, 0x17];
        let home = config.hplmn;
        let mut plmn_selector = PlmnSelector::new(nextgsim_ue::rrc::cell_selection::Plmn::new(
            home.mcc,
            home.mnc,
            home.long_mnc,
        ));
        process_mm_outputs(
            vec![
                MmOutput::EquivalentPlmnsUpdated(vec![equivalent]),
                MmOutput::RegistrationSucceeded,
            ],
            &mut orch,
            &mut sm_orch,
            &[],
            &mut plmn_selector,
            &task_base,
            &tun_tx,
            &mut pdu_counter,
        )
        .await;
        assert!(plmn_selector.registered_plmn().is_some());
        assert_eq!(
            sm_orch.plmns(),
            (
                plmn_selector.registered_plmn(),
                &[plmn_from_bcd(&equivalent)][..]
            )
        );
    }

    /// **#685**: a REGISTRATION REJECT that leaves the UE in 5GMM-REGISTERED (a
    /// mobility or periodic update rejected with #15, #22 or #62, TS 24.501
    /// §5.5.1.3.5) keeps the registered PLMN; one that leaves it
    /// de-registered clears it. Before, every `RegistrationFailed` cleared it.
    ///
    /// REVERT-VERIFIED: clearing it on every `RegistrationFailed` again fails
    /// at "still registered".
    #[tokio::test]
    async fn a_reject_that_keeps_the_ue_registered_keeps_the_registered_plmn_685() {
        use nextgsim_nas::messages::mm::MmCause;
        use nextgsim_ue::nas::mm::{MmOrchestrator, MmOutput, MmSubState, MmUeIdentity};
        use nextgsim_ue::nas::sm::SmOrchestrator;
        use nextgsim_ue::rrc::cell_selection::{Plmn, PlmnSelector};
        use nextgsim_ue::TaskManager;

        let config = UeConfig::default();
        let (task_manager, _app_rx, _nas_rx, _rrc_rx, _rls_rx) =
            TaskManager::new(config.clone(), 16);
        let task_base = task_manager.task_base();
        let mut orch = MmOrchestrator::new(MmUeIdentity::from_config(&config));
        let mut sm_orch = SmOrchestrator::new();
        let (tun_tx, _tun_rx) = tokio::sync::mpsc::channel(4);
        let mut pdu_counter = 0;
        let plmn = Plmn::new(999, 70, false);
        let mut plmn_selector = PlmnSelector::new(plmn);

        for (state, kept) in [
            (MmSubState::RegisteredAttemptingRegistrationUpdate, true),
            (MmSubState::RegisteredLimitedService, true),
            (MmSubState::DeregisteredLimitedService, false),
        ] {
            plmn_selector.set_registered_plmn(Some(plmn));
            orch.state_mut().switch_mm_state(state);
            process_mm_outputs(
                vec![MmOutput::RegistrationFailed(MmCause::Congestion)],
                &mut orch,
                &mut sm_orch,
                &[],
                &mut plmn_selector,
                &task_base,
                &tun_tx,
                &mut pdu_counter,
            )
            .await;
            assert_eq!(
                plmn_selector.registered_plmn().is_some(),
                kept,
                "{state}: still registered on the PLMN only while 5GMM-REGISTERED"
            );
        }
    }

    /// #686: `enable-5gs` leaves 5GMM-NULL and, camped on a cell, starts the
    /// registration a cell change would start there: an initial registration
    /// on a suitable cell, an emergency one on an acceptable-only cell. With
    /// no cell yet, it waits for the next cell change. Outside 5GMM-NULL it
    /// starts nothing.
    ///
    /// REVERT-VERIFIED: with the registration type fixed at initial
    /// registration this fails at "acceptable-only".
    #[test]
    fn enable_5gs_starts_the_registration_a_cell_change_would_686() {
        use nextgsim_nas::ies::RegistrationType;
        use nextgsim_nas::messages::mm::{Ie5gMmCause, MmCause, RegistrationReject};
        use nextgsim_ue::nas::mm::{DeregistrationCause, MmOrchestrator, MmSubState, MmUeIdentity};
        use nextgsim_ue::rrc::cell_selection::CellCategory;

        let config = UeConfig::default();
        let switched_off = || {
            let mut orch = MmOrchestrator::new(MmUeIdentity::from_config(&config));
            orch.set_serving_tai([0x99, 0xF9, 0x07, 0, 0, 1]);
            orch.start_deregistration_for(DeregistrationCause::SwitchOff);
            assert_eq!(orch.state().mm_substate(), MmSubState::Null, "precondition");
            orch
        };

        for (what, camped, expected) in [
            (
                "suitable",
                Some(CellCategory::SuitableCell),
                Some(RegistrationType::InitialRegistration),
            ),
            (
                "acceptable-only",
                Some(CellCategory::AcceptableCell),
                Some(RegistrationType::EmergencyRegistration),
            ),
            ("no cell yet", None, None),
        ] {
            let mut orch = switched_off();
            assert_eq!(enable_5gs_services(&mut orch, camped), expected, "{what}");
            assert_ne!(
                orch.state().mm_substate(),
                MmSubState::Null,
                "{what}: enabled"
            );
        }

        // #1081: the cell was suitable until a rejection made its tracking area forbidden.
        let mut orch = MmOrchestrator::new(MmUeIdentity::from_config(&config));
        orch.set_serving_tai([0x99, 0xF9, 0x07, 0, 0, 1]);
        orch.start_registration(RegistrationType::InitialRegistration);
        let cause = Ie5gMmCause::new(MmCause::NoSuitableCellsInTa);
        let mut reject = Vec::new();
        RegistrationReject::new(cause).encode(&mut reject);
        orch.handle_downlink(&reject);
        assert!(orch.serving_tai_forbidden(), "precondition");
        orch.start_deregistration_for(DeregistrationCause::Disable5g);
        assert_eq!(
            enable_5gs_services(&mut orch, Some(CellCategory::SuitableCell)),
            Some(RegistrationType::EmergencyRegistration),
            "forbidden tracking area"
        );

        let mut orch = switched_off();
        enable_5gs_services(&mut orch, Some(CellCategory::SuitableCell));
        assert_eq!(
            enable_5gs_services(&mut orch, Some(CellCategory::SuitableCell)),
            None,
            "5GS services already enabled"
        );
    }

    use clap::CommandFactory;

    #[test]
    fn test_cli_parsing() {
        Args::command().debug_assert();
    }

    #[test]
    fn test_config_file_required() {
        let args = Args::parse_from(["nr-ue", "-c", "config/ue.yaml"]);
        assert_eq!(args.config_file, "config/ue.yaml");
    }

    #[test]
    fn test_imsi_override() {
        let args = Args::parse_from(["nr-ue", "-c", "config.yaml", "-i", "001010000000001"]);
        assert_eq!(args.imsi, Some("001010000000001".to_string()));
    }

    #[test]
    fn test_imsi_with_prefix() {
        let args = Args::parse_from(["nr-ue", "-c", "config.yaml", "-i", "imsi-001010000000001"]);
        assert_eq!(args.imsi, Some("imsi-001010000000001".to_string()));
    }

    #[test]
    fn test_num_ue() {
        let args = Args::parse_from(["nr-ue", "-c", "config.yaml", "-n", "10"]);
        assert_eq!(args.num_ue, Some(10));
    }

    #[test]
    fn test_tempo() {
        let args = Args::parse_from(["nr-ue", "-c", "config.yaml", "-t", "100"]);
        assert_eq!(args.tempo, Some(100));
    }

    #[test]
    fn test_disable_cmd() {
        let args = Args::parse_from(["nr-ue", "-c", "config.yaml", "-l"]);
        assert!(args.disable_cmd);
    }

    #[test]
    fn test_no_routing_config() {
        let args = Args::parse_from(["nr-ue", "-c", "config.yaml", "-r"]);
        assert!(args.no_routing_config);
    }

    /// #650: the flag reaches the TUN task. Before, it was only logged, and no
    /// route was programmed with or without it.
    #[test]
    fn routing_is_configured_unless_the_flag_says_not_to() {
        let options = |argv: &[&str]| UeOptions::try_from(Args::parse_from(argv)).unwrap();

        let default = options(&["nr-ue", "-c", "config.yaml"]);
        assert!(default.configure_routing());
        let config = tun_task_config(None, default.configure_routing());
        assert!(config.configure_routing);
        assert_eq!(config.name_prefix, "uesimtun");

        let off = options(&["nr-ue", "-c", "config.yaml", "--no-routing-config"]);
        assert!(!off.configure_routing());
        let config = tun_task_config(Some("uetun"), off.configure_routing());
        assert!(!config.configure_routing);
        assert_eq!(config.name_prefix, "uetun", "tun_name is still the prefix");
    }

    #[test]
    fn test_all_options() {
        let args = Args::parse_from([
            "nr-ue",
            "-c",
            "config.yaml",
            "-i",
            "001010000000001",
            "-n",
            "5",
            "-t",
            "200",
            "-l",
            "-r",
        ]);
        assert_eq!(args.config_file, "config.yaml");
        assert_eq!(args.imsi, Some("001010000000001".to_string()));
        assert_eq!(args.num_ue, Some(5));
        assert_eq!(args.tempo, Some(200));
        assert!(args.disable_cmd);
        assert!(args.no_routing_config);
    }

    #[test]
    fn test_normalize_imsi_plain() {
        let result = normalize_imsi("001010000000001").unwrap();
        assert_eq!(result, "001010000000001");
    }

    #[test]
    fn test_normalize_imsi_with_prefix() {
        let result = normalize_imsi("imsi-001010000000001").unwrap();
        assert_eq!(result, "001010000000001");
    }

    #[test]
    fn test_normalize_imsi_invalid_length() {
        let result = normalize_imsi("12345");
        assert!(result.is_err());
    }

    #[test]
    fn test_normalize_imsi_non_digits() {
        let result = normalize_imsi("00101000000000a");
        assert!(result.is_err());
    }

    #[test]
    fn test_ue_options_from_args_defaults() {
        let args = Args {
            config_file: "config.yaml".to_string(),
            imsi: None,
            num_ue: None,
            tempo: None,
            disable_cmd: false,
            no_routing_config: false,
        };
        let options = UeOptions::try_from(args).unwrap();
        assert_eq!(options.config_file, "config.yaml");
        assert_eq!(options.imsi, None);
        assert_eq!(options.num_ue, 1);
        assert_eq!(options.tempo, 0);
        assert!(!options.disable_cmd);
        assert!(!options.no_routing_config);
    }

    #[test]
    fn test_ue_options_num_ue_zero() {
        let args = Args {
            config_file: "config.yaml".to_string(),
            imsi: None,
            num_ue: Some(0),
            tempo: None,
            disable_cmd: false,
            no_routing_config: false,
        };
        let result = UeOptions::try_from(args);
        assert!(result.is_err());
    }

    #[test]
    fn test_ue_options_num_ue_too_large() {
        let args = Args {
            config_file: "config.yaml".to_string(),
            imsi: None,
            num_ue: Some(513),
            tempo: None,
            disable_cmd: false,
            no_routing_config: false,
        };
        let result = UeOptions::try_from(args);
        assert!(result.is_err());
    }

    #[test]
    fn test_ue_options_valid_num_ue() {
        let args = Args {
            config_file: "config.yaml".to_string(),
            imsi: None,
            num_ue: Some(512),
            tempo: None,
            disable_cmd: false,
            no_routing_config: false,
        };
        let options = UeOptions::try_from(args).unwrap();
        assert_eq!(options.num_ue, 512);
    }

    #[test]
    fn test_increment_imsi() {
        let result = increment_imsi("001010000000001", 0).unwrap();
        assert_eq!(result, "001010000000001");

        let result = increment_imsi("001010000000001", 1).unwrap();
        assert_eq!(result, "001010000000002");

        let result = increment_imsi("001010000000001", 10).unwrap();
        assert_eq!(result, "001010000000011");
    }

    #[test]
    fn test_increment_imsi_with_prefix() {
        let result = increment_imsi("imsi-001010000000001", 5).unwrap();
        assert_eq!(result, "001010000000006");
    }

    // -- SUCI encoding tests --
    //
    // The full SUCI wire-format coverage (null scheme byte layout, routing
    // indicator, ECIES Profile A/B concealment + TS 33.501 Annex C vectors,
    // error paths) lives in `nextgsim_ue::nas::mm::suci`; these verify the
    // delegation and the config-driven scheme selection.

    #[test]
    fn test_build_suci_from_config_null_scheme() {
        use nextgsim_common::config::{OpType, UeConfig};
        use nextgsim_common::types::{Plmn, Supi, SupiType};

        let config = UeConfig {
            hplmn: Plmn {
                mcc: 999,
                mnc: 70,
                long_mnc: false,
            },
            supi: Some(Supi {
                supi_type: SupiType::Imsi,
                value: "999700000000001".to_string(),
            }),
            key: [0x11; 16],
            op: [0x22; 16],
            op_type: OpType::Opc,
            ..Default::default()
        };
        let suci = build_suci_from_config(&config).expect("null-scheme SUCI");
        // type(1) | PLMN(3) | RI(2) | scheme(1) | key id(1) | MSIN TBCD(5)
        assert_eq!(
            suci,
            vec![0x01, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10]
        );
    }

    /// #1004: a session on an XR DNN names it. The former `requested_5qi`, which never
    /// reached the network, is refused.
    #[test]
    fn an_xr_session_names_its_dnn_1004() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../config/features/ue-xr.yaml");
        let config = nextgsim_ue::app::load_and_validate_ue_config(path).expect("valid");
        let dnns: Vec<_> = config.sessions.iter().map(|s| s.apn.as_deref()).collect();
        assert_eq!(dnns, [Some("internet"), Some("xr")]);

        let yaml = "{type: Ipv4, s_nssai: null, apn: xr, is_emergency: false}";
        let parse = serde_yaml::from_str::<nextgsim_common::config::SessionConfig>;
        assert!(parse(yaml).is_ok());
        let err = parse(&yaml.replace('}', ", requested_5qi: 82}")).expect_err("refused");
        assert!(err.to_string().contains("requested_5qi"), "{err}");
    }

    /// #462: the shipped route configs validate; a config that sets both
    /// `sim_route` and `sim_movement`, or an untravellable route, fails startup.
    #[test]
    fn startup_refuses_conflicting_or_untravellable_sim_motion() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../config");
        for name in ["ue-n2ho.yaml", "ue-d440a-m0.yaml"] {
            let config = nextgsim_ue::app::load_and_validate_ue_config(format!("{dir}/{name}"))
                .unwrap_or_else(|e| panic!("{name} must validate: {e:#}"));
            if name == "ue-d440a-m0.yaml" {
                assert!(config.sim_route.is_some() && config.sim_movement.is_none());
            }
        }
        let routed = load_ue_config(format!("{dir}/ue-d440a-m0.yaml")).expect("parses");
        let mut both = routed.clone();
        both.sim_movement = load_ue_config(format!("{dir}/ue-n2ho.yaml"))
            .expect("parses")
            .sim_movement;
        let err = validate_ue_config(&both).expect_err("both set must fail");
        assert!(format!("{err:#}").contains("not both"), "{err:#}");
        let mut stalled = routed;
        if let Some(r) = stalled.sim_route.as_mut() {
            r.speed_mps = 0.0;
        }
        let err = validate_ue_config(&stalled).expect_err("speed 0 must fail");
        assert!(format!("{err:#}").contains("speed_mps"), "{err:#}");
    }

    /// nextgsim#469 S1: a config without `sim_truth_log` passes; one with a
    /// path has it created for a single UE instance, and start-up refuses more
    /// than one instance, an empty path, and a path it cannot create.
    #[test]
    fn startup_checks_the_sim_truth_log_for_one_ue_only() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../config");
        let base = nextgsim_ue::app::load_and_validate_ue_config(format!("{dir}/ue-d440a-m0.yaml"))
            .expect("valid");
        assert!(base.sim_truth_log.is_none(), "off by default");
        check_sim_truth_log(&base, 1).expect("off is fine");

        let path = std::env::temp_dir().join(format!(
            "nextgsim-ue-main-truth-{}-{}",
            std::process::id(),
            rand::random::<u64>()
        ));
        let on = UeConfig {
            sim_truth_log: Some(path.display().to_string()),
            ..base.clone()
        };
        validate_ue_config(&on).expect("a path validates");
        let err = check_sim_truth_log(&on, 2).expect_err("two instances");
        assert!(format!("{err:#}").contains("2 UE instances"), "{err:#}");
        assert!(!path.exists(), "refused before the file is created");

        check_sim_truth_log(&on, 1).expect("one instance");
        assert!(path.exists(), "created at start-up");
        let _ = std::fs::remove_file(&path);

        let empty = UeConfig {
            sim_truth_log: Some(" ".into()),
            ..base.clone()
        };
        let err = validate_ue_config(&empty).expect_err("empty path");
        assert!(format!("{err:#}").contains("sim_truth_log"), "{err:#}");

        let unwritable = UeConfig {
            sim_truth_log: Some(path.join("no-such-dir").display().to_string()),
            ..base
        };
        let err = check_sim_truth_log(&unwritable, 1).expect_err("no such directory");
        assert!(
            format!("{err:#}").contains("Cannot open sim_truth_log"),
            "{err:#}"
        );
    }

    #[test]
    fn test_build_suci_from_config_invalid_scheme_fails() {
        use nextgsim_common::config::{OpType, UeConfig};
        use nextgsim_common::types::Plmn;

        let config = UeConfig {
            hplmn: Plmn {
                mcc: 999,
                mnc: 70,
                long_mnc: false,
            },
            supi: None,
            protection_scheme: 7, // unsupported
            key: [0x11; 16],
            op: [0x22; 16],
            op_type: OpType::Opc,
            ..Default::default()
        };
        // No fallback to the null scheme on bad configuration: both the
        // builder and the startup validation must reject it
        assert!(build_suci_from_config(&config).is_err());
        assert!(validate_ue_config(&config).is_err());
    }

    /// A configuration that the start-up check accepts.
    fn startable_config() -> UeConfig {
        UeConfig {
            hplmn: nextgsim_common::Plmn::new(999, 70, false),
            supi: Some(nextgsim_common::Supi::imsi("999700000000001")),
            key: [0x11; 16],
            gnb_search_list: vec!["127.0.0.1".into()],
            ..UeConfig::default()
        }
    }

    /// #910: without a SUPI there is no SUCI. A built-in MSIN named a subscriber that
    /// is not in the configuration.
    #[test]
    fn no_suci_without_a_supi_910() {
        use nextgsim_common::types::Plmn;

        let config = UeConfig {
            hplmn: Plmn::new(999, 70, false),
            key: [0x11; 16],
            ..Default::default()
        };
        let error = build_suci_from_config(&config).expect_err("no SUPI");
        assert!(error.to_string().contains("no IMSI"), "{error}");
    }

    /// #910: UEs started with `--num-of-UE` stay in the home PLMN.
    #[test]
    fn incremented_imsis_stay_in_the_home_plmn_910() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../config/ue.yaml");
        let mut base = load_ue_config(path).expect("loads");
        let home = base.hplmn.digits();
        base.supi = Some(nextgsim_common::Supi::imsi(format!("{home}98")));
        let two = all_ue_instance_configs(&base, 2).expect("98 and 99");
        let last = two[1][0].supi.as_ref().expect("a SUPI");
        assert_eq!(last.value, format!("{home}99"));
        let error = all_ue_instance_configs(&base, 3).expect_err("the MSIN is used up");
        assert!(error.to_string().contains("begins with"), "{error}");
    }
}
