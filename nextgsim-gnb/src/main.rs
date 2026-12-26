//! nextgsim gNB (gNodeB) simulator
//!
//! This is the main binary for the 5G gNB simulator. It implements:
//! - CLI argument parsing
//! - Configuration loading and validation
//! - Task spawning and lifecycle management
//! - Graceful shutdown handling
//!
//! # Usage
//!
//! ```bash
//! nr-gnb -c config/gnb.yaml
//! ```
//!
//! # Reference
//!
//! Based on UERANSIM's `src/gnb.cpp` implementation.

use std::process::ExitCode;

use anyhow::{bail, Context, Result};
use clap::Parser;
use tokio::sync::watch;
use tracing::{error, info, warn};

use nextgsim_gnb::{
    load_and_validate_gnb_config, GnbWiring, SctpMessage, TaskFailure, TaskManager,
    DEFAULT_CHANNEL_CAPACITY, NGAP_PPID,
};

/// nextgsim gNB - 5G gNodeB Simulator
#[derive(Parser, Debug)]
#[command(name = "nr-gnb")]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Path to the gNB configuration file (YAML)
    #[arg(short = 'c', long = "config", value_name = "FILE")]
    config_file: String,

    /// Disable CLI command interface
    #[arg(short = 'l', long = "disable-cmd")]
    disable_cmd: bool,
}

/// Application state for the gNB
struct GnbApp {
    /// Task manager for lifecycle management
    task_manager: TaskManager,
    /// Shutdown signal receiver
    shutdown_rx: watch::Receiver<bool>,
    /// The first core task that panicked or could not start, if any
    task_failure_rx: watch::Receiver<Option<TaskFailure>>,
}

impl GnbApp {
    /// Creates a new gNB application with the given configuration file
    async fn new(config_path: &str, disable_cmd: bool) -> Result<Self> {
        // Load and validate configuration
        info!("Loading configuration from: {}", config_path);
        let config = load_and_validate_gnb_config(config_path)
            .with_context(|| format!("Failed to load configuration from {config_path}"))?;
        // The demo toggle (nextgsim#458): an unknown demo key or mode fails
        // startup here. A default build registers no demo, so a config without a
        // `demo:` block installs an empty state and changes nothing.
        let config_text = std::fs::read_to_string(config_path)
            .with_context(|| format!("Failed to read configuration from {config_path}"))?;
        nextgsim_gnb::demo::init(&config_text, &config)
            .with_context(|| format!("Invalid demo block in {config_path}"))?;
        nextgsim_gnb::demo::d440a_startup(&config)
            .with_context(|| format!("Invalid D440A demo configuration in {config_path}"))?;
        // Demo D441D (#467): with the demo active, the NWDAF task and a
        // positioned neighbour are required; an unusable config fails here.
        nextgsim_gnb::demo::d441d_startup(&config)
            .with_context(|| format!("Invalid D441D configuration in {config_path}"))?;
        // Demo D442A (#469): with the demo active, isac_enabled and a sen2
        // block are required; an unusable config fails here.
        nextgsim_gnb::demo::d442a_startup(&config)
            .with_context(|| format!("Invalid D442A configuration in {config_path}"))?;
        // Demo D442S (#451): with the demo active, a handover neighbour is
        // required; an unusable config fails here.
        nextgsim_gnb::demo::d442s_startup(&config)
            .with_context(|| format!("Invalid D442S configuration in {config_path}"))?;
        // Demo D443A (#795): with the demo active, N3 runs behind a userspace
        // relay and needs the n3_relay block; an unusable one fails here.
        nextgsim_gnb::demo::d443a_startup(&config)
            .with_context(|| format!("Invalid D443A configuration in {config_path}"))?;
        // Demo D446B (#484): with the demo active, both agents need an MBR above
        // zero and the policy_authorization block must name a usable PCF.
        nextgsim_gnb::demo::d446b_startup(&config)
            .with_context(|| format!("Invalid D446B configuration in {config_path}"))?;
        // Demo D446C (#485): with the demo active, the agent_oauth block must name
        // a TLS NRF and usable agents, whose keys are made here.
        nextgsim_gnb::demo::d446c_startup(&config)
            .with_context(|| format!("Invalid D446C configuration in {config_path}"))?;
        // Demo D441A (#465): with the demo active, the congestion_export block
        // must name a capacity and an NRF, and the exporter (its CCA key and
        // JWK) must build, or startup fails.
        #[cfg(feature = "demo-d441a-congestion-loop")]
        nextgsim_gnb::congestion::prepare_startup(&config)
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("Invalid congestion_export block in {config_path}"))?;

        // SEN2 (#713): a `sen2` block must validate and its client (its CCA key
        // and JWK) must build, or startup fails. A block this build or config
        // cannot run is reported once and ignored.
        #[cfg(all(feature = "nextgsim-isac", feature = "sbi-client"))]
        nextgsim_gnb::sene::prepare_startup(&config)
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("Invalid sen2 block in {config_path}"))?;
        #[cfg(not(all(feature = "nextgsim-isac", feature = "sbi-client")))]
        if config.sen2.is_some() {
            tracing::warn!(
                "sen2 block ignored: this gNB was built without nextgsim-isac and sbi-client"
            );
        }

        // DTLS on N2 (#896): files or a kernel that cannot be used stop the start.
        nextgsim_gnb::sctp::check_n2_dtls(&config)
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("Invalid n2_security block in {config_path}"))?;

        info!(
            "Configuration loaded: NCI={:#x}, PLMN={}-{}, TAC={}",
            config.nci, config.plmn.mcc, config.plmn.mnc, config.tac
        );
        for warning in config.link_security_warnings() {
            tracing::warn!("{warning}");
        }
        if !config.as_security_enabled {
            tracing::warn!("{}", nextgsim_common::config::AS_SECURITY_OFF_WARNING);
        } else if config.si_broadcast_period_ms == 0 {
            tracing::warn!(
                "{}",
                nextgsim_common::config::NO_SIB1_WITH_AS_SECURITY_WARNING
            );
        }
        info!(
            "Network interfaces: link={}, ngap={}, gtp={}",
            config.link_ip, config.ngap_ip, config.gtp_ip
        );
        info!(
            "AMF configurations: {} AMF(s) configured",
            config.amf_configs.len()
        );

        // Build the task graph, then spawn it. Both live in the library
        // (`nextgsim_gnb::wiring`), so the integration tests run this same
        // wiring; see that module for why the optional 6G and Rel-18 handles
        // must be in place before any task clones the task base (#452).
        let wiring = GnbWiring::new(config, DEFAULT_CHANNEL_CAPACITY);
        let shutdown_rx = wiring.task_manager.shutdown_receiver();
        let task_failure_rx = wiring.task_manager.task_failure_receiver();
        let task_manager = wiring.spawn(disable_cmd);

        Ok(Self {
            task_manager,
            shutdown_rx,
            task_failure_rx,
        })
    }

    /// Initiates connections to all configured AMFs
    async fn connect_to_amfs(&self) -> Result<()> {
        let task_base = self.task_manager.task_base();
        let config = &task_base.config;

        for (i, amf_config) in config.amf_configs.iter().enumerate() {
            let client_id = i as i32;
            info!(
                "Initiating connection to AMF {}: {}:{}",
                client_id, amf_config.address, amf_config.port
            );

            let msg = SctpMessage::ConnectionRequest {
                client_id,
                local_address: config.ngap_ip.to_string(),
                local_port: 0, // Let OS assign port
                remote_address: amf_config.address.to_string(),
                remote_port: amf_config.port,
                ppid: NGAP_PPID,
            };

            if let Err(e) = task_base.sctp_tx.send(msg).await {
                error!(
                    "Failed to send connection request for AMF {}: {}",
                    client_id, e
                );
            }
        }

        Ok(())
    }

    /// Runs the main event loop until shutdown
    ///
    /// # Errors
    ///
    /// Returns an error if a core task panicked or could not start, for example
    /// because its socket did not bind (#946): the gNB cannot work without it, so
    /// the process ends and whatever supervises it can start it again.
    async fn run(&mut self) -> Result<()> {
        // SIGINT (Ctrl+C) or SIGTERM: `docker stop` and a pod termination send
        // SIGTERM, and take the same path (#652). Before, only Ctrl+C was
        // awaited. Installed before the line that says the gNB waits for one.
        let mut signals = nextgsim_common::ShutdownSignals::new()?;
        info!("gNB started, waiting for shutdown signal...");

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
            Ok(failure) = self.task_failure_rx.wait_for(Option::is_some) => {
                if let Some(failure) = failure.as_ref() {
                    bail!("{failure}");
                }
            }
        }

        Ok(())
    }

    /// Performs graceful shutdown of all tasks
    async fn shutdown(mut self) -> Result<()> {
        info!("Initiating graceful shutdown...");
        // SEN2 (#713): deregister the AF profile, if the gNB made one.
        #[cfg(all(feature = "nextgsim-isac", feature = "sbi-client"))]
        nextgsim_gnb::sene::shutdown().await;

        match self.task_manager.shutdown().await {
            Ok(()) => {
                info!("All tasks shut down successfully");
                Ok(())
            }
            Err(e) => {
                warn!("Some tasks failed during shutdown: {}", e);
                // Still return Ok since we're shutting down anyway
                Ok(())
            }
        }
    }
}

/// Initializes the tracing subscriber for logging, with a log→tracing bridge
/// so that crates using the `log` crate (e.g. ntn_gnb.rs ISL handover) are
/// captured by the same tracing pipeline.
fn init_logging() {
    use tracing_subscriber::{fmt, prelude::*, EnvFilter};

    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));

    tracing_subscriber::registry()
        .with(fmt::layer())
        .with(filter)
        .init();

    // Bridge `log` records into the tracing subscriber
    tracing_log::LogTracer::init().ok();
}

#[tokio::main]
async fn main() -> ExitCode {
    // Initialize logging
    init_logging();

    // Parse command line arguments
    let args = Args::parse();

    // Print banner
    println!("nextgsim gNB - 5G gNodeB Simulator");
    println!("==================================");

    // Create and run the gNB application
    match run_gnb(args).await {
        Ok(()) => {
            info!("gNB exited successfully");
            ExitCode::SUCCESS
        }
        Err(e) => {
            error!("gNB failed: {:#}", e);
            ExitCode::FAILURE
        }
    }
}

/// Main gNB execution logic
async fn run_gnb(args: Args) -> Result<()> {
    // Create the gNB application
    let mut app = GnbApp::new(&args.config_file, args.disable_cmd).await?;

    // Connect to configured AMFs
    app.connect_to_amfs().await?;

    // Run the main event loop
    let ended = app.run().await;

    // Perform graceful shutdown, also when a core task failed
    app.shutdown().await?;

    ended
}

#[cfg(test)]
mod tests {
    use super::*;
    use nextgsim_common::config::GnbConfig;
    use nextgsim_gnb::TaskId;

    /// A panic in a core task ends the main loop with an error naming the task,
    /// and the shutdown that follows still completes.
    #[tokio::test]
    async fn a_core_task_panic_ends_the_main_loop_with_an_error() {
        let (task_manager, ..) = TaskManager::new(GnbConfig::default(), DEFAULT_CHANNEL_CAPACITY);
        let mut app = GnbApp {
            shutdown_rx: task_manager.shutdown_receiver(),
            task_failure_rx: task_manager.task_failure_receiver(),
            task_manager,
        };
        app.task_manager
            .spawn_supervised(TaskId::Gtp, async { panic!("test") });
        let ended = tokio::time::timeout(std::time::Duration::from_secs(5), app.run())
            .await
            .expect("the main loop ends");
        assert_eq!(ended.unwrap_err().to_string(), "the GTP task panicked");
        app.shutdown().await.expect("the shutdown completes");
    }
}
