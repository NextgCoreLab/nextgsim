//! UE Application Task
//!
//! This module implements the main application task for the UE, which handles:
//! - CLI command processing via UDP server
//! - Status reporting and tracking
//! - TUN interface management
//! - Coordination between NAS and user plane
//!
//! # Reference
//!
//! Based on UERANSIM's `src/ue/app/task.cpp` implementation.

use tokio::sync::mpsc;
use tracing::{debug, error, info, warn};

use nextgsim_common::cli_server::{CliCommand, CliServer};

use crate::app::{CliHandler, NasAction, PduSessionType};
use crate::nas::mm::{MmState, MmStateMachine, MmSubState, RmState};
use crate::tasks::{
    AppMessage, CliAnswer, CmState, NasMessage, Task, TaskMessage, UeCliCommand, UeCliCommandType,
    UeStatusUpdate, UeTaskBase,
};

/// Tracks the 5GMM state last published to the App task, so the NAS task
/// sends one [`UeStatusUpdate::MmStateChanged`] per real change rather than
/// one per loop iteration (issue #266).
#[derive(Debug, Default)]
pub struct MmStatePublisher {
    last: Option<(RmState, MmState, MmSubState)>,
    /// The CM state last published (issue #270: it was never published, so the
    /// CLI `status` reported CM-IDLE forever).
    last_cm: Option<crate::nas::mm::CmState>,
    last_sms: Option<bool>,
    last_ims_voice: Option<bool>,
}

impl MmStatePublisher {
    /// Creates a publisher that has published nothing yet, so the first
    /// [`Self::poll`] always reports.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the update to send when `state` differs from what was last
    /// published, and records it as published.
    pub fn poll(&mut self, state: &MmStateMachine) -> Option<UeStatusUpdate> {
        let now = (state.rm_state(), state.mm_state(), state.mm_substate());
        if self.last == Some(now) {
            return None;
        }
        self.last = Some(now);
        Some(UeStatusUpdate::MmStateChanged {
            rm_state: now.0,
            mm_state: now.1,
            mm_sub_state: now.2,
        })
    }

    /// Returns a [`UeStatusUpdate::SmsChanged`] when `allowed` differs from what was last
    /// published, and records it.
    pub fn poll_sms(&mut self, allowed: bool) -> Option<UeStatusUpdate> {
        let changed = self.last_sms.replace(allowed) != Some(allowed);
        changed.then_some(UeStatusUpdate::SmsChanged { allowed })
    }

    /// Returns a [`UeStatusUpdate::ImsVoiceChanged`] when `supported` differs from what was last
    /// published, and records it.
    pub fn poll_ims_voice(&mut self, supported: bool) -> Option<UeStatusUpdate> {
        let changed = self.last_ims_voice.replace(supported) != Some(supported);
        changed.then_some(UeStatusUpdate::ImsVoiceChanged { supported })
    }

    /// Returns a [`UeStatusUpdate::CmStateChanged`] when the CM state in
    /// `state` differs from what was last published, and records it.
    pub fn poll_cm(&mut self, state: &MmStateMachine) -> Option<UeStatusUpdate> {
        let now = state.cm_state();
        if self.last_cm == Some(now) {
            return None;
        }
        self.last_cm = Some(now);
        Some(UeStatusUpdate::CmStateChanged {
            cm_state: match now {
                crate::nas::mm::CmState::Idle => CmState::Idle,
                crate::nas::mm::CmState::Connected => CmState::Connected,
            },
        })
    }
}

/// UE Application Task
///
/// Handles CLI commands, status updates, TUN interface, and coordination between tasks.
pub struct AppTask {
    /// Task base for inter-task communication
    task_base: UeTaskBase,
    /// CLI server for receiving commands
    cli_server: Option<CliServer>,
    /// CLI command handler
    cli_handler: CliHandler,
    /// Current RM state
    rm_state: RmState,
    /// Current MM state
    mm_state: MmState,
    /// Current MM sub-state
    mm_sub_state: MmSubState,
    /// Whether CLI is enabled
    cli_enabled: bool,
}

impl AppTask {
    /// Creates a new App task.
    pub fn new(task_base: UeTaskBase) -> Self {
        Self {
            cli_server: None,
            cli_handler: CliHandler::at(task_base.whereabouts.clone()),
            task_base,
            rm_state: RmState::Deregistered,
            mm_state: MmState::Deregistered,
            mm_sub_state: MmSubState::DeregisteredNormalService,
            cli_enabled: true,
        }
    }

    /// Creates a new App task with CLI disabled.
    pub fn new_without_cli(task_base: UeTaskBase) -> Self {
        Self {
            cli_server: None,
            cli_handler: CliHandler::at(task_base.whereabouts.clone()),
            task_base,
            rm_state: RmState::Deregistered,
            mm_state: MmState::Deregistered,
            mm_sub_state: MmSubState::DeregisteredNormalService,
            cli_enabled: false,
        }
    }

    /// Initializes the CLI server.
    ///
    /// This should be called before running the task if CLI is enabled.
    pub async fn init_cli_server(&mut self, node_names: Vec<String>) -> std::io::Result<u16> {
        if !self.cli_enabled {
            return Ok(0);
        }

        let mut server = CliServer::new().await?;
        server.register_nodes(node_names)?;
        let port = server.port();
        self.cli_server = Some(server);
        Ok(port)
    }

    /// Returns the CLI server port, or 0 if CLI is disabled.
    pub fn cli_port(&self) -> u16 {
        self.cli_server
            .as_ref()
            .map(nextgsim_common::CliServer::port)
            .unwrap_or(0)
    }

    /// Handles a status update.
    fn handle_status_update(&mut self, update: UeStatusUpdate) {
        debug!("Status update: {:?}", update);
        match update {
            UeStatusUpdate::SessionEstablishment { psi } => {
                self.cli_handler.on_session_established(psi as u8);
            }
            UeStatusUpdate::SessionRelease { psi } => {
                self.cli_handler.on_session_released(psi as u8);
            }
            UeStatusUpdate::SessionParametersChanged { psi, session_ambr } => {
                info!(
                    "PDU session {psi}: network set Session-AMBR DL {} (unit {}) / UL {} (unit {})",
                    session_ambr.downlink,
                    session_ambr.downlink_unit,
                    session_ambr.uplink,
                    session_ambr.uplink_unit
                );
                // Up to the semantic codec task as well (demo D444A, #477): the
                // application above NAS is what adapts to the new rate.
                #[cfg(feature = "nextgsim-semantic")]
                if let Some(sixg) = &self.task_base.sixg {
                    let msg = crate::tasks::SemanticCodecMessage::SessionAmbrChanged {
                        psi: psi as u8,
                        session_ambr: session_ambr.clone(),
                    };
                    if let Err(e) = sixg.semantic_codec_tx.try_send(msg) {
                        debug!("Session-AMBR not forwarded to the semantic codec task: {e}");
                    }
                }
                self.cli_handler
                    .on_session_parameters_changed(psi as u8, session_ambr);
            }
            UeStatusUpdate::SessionQosChanged { psi, flows } => {
                self.cli_handler.on_session_qos_changed(psi as u8, flows);
            }
            UeStatusUpdate::WarningReceived(message) => {
                self.cli_handler.on_warning_received(message);
            }
            UeStatusUpdate::SmsChanged { allowed } => self.cli_handler.set_sms(allowed),
            UeStatusUpdate::ImsVoiceChanged { supported } => {
                self.cli_handler.set_ims_voice(supported);
            }
            UeStatusUpdate::PcscfAddresses { psi, addresses } => {
                self.cli_handler.on_pcscf_addresses(psi as u8, addresses);
            }
            UeStatusUpdate::CmStateChanged { cm_state } => {
                info!("CM state changed to: {}", cm_state);
                self.cli_handler.set_cm_state(cm_state);
            }
            UeStatusUpdate::MmStateChanged {
                rm_state,
                mm_state,
                mm_sub_state,
            } => {
                self.rm_state = rm_state;
                self.mm_state = mm_state;
                self.mm_sub_state = mm_sub_state;
            }
        }
    }

    /// Handles a CLI command.
    async fn handle_cli_command(&mut self, command: UeCliCommand) {
        debug!("CLI command: {:?}", command.command);

        // Process the command
        let (result, action) = self.cli_handler.handle_command(
            &command,
            self.rm_state,
            self.mm_state,
            self.mm_sub_state,
        );

        // Send response if we have a CLI server and destination
        if let (Some(server), Some(addr)) = (&self.cli_server, command.response_addr) {
            let send_result = if result.success {
                server.send_result(addr, &result.message).await
            } else {
                server.send_error(addr, &result.message).await
            };

            if let Err(e) = send_result {
                warn!("Failed to send CLI response: {}", e);
            }
        }

        // Execute the NAS action if any
        self.execute_nas_action(action).await;
    }

    /// Executes a NAS action resulting from a CLI command.
    async fn execute_nas_action(&self, action: NasAction) {
        match action {
            NasAction::None => {}
            NasAction::LocationChanged => {
                info!("CLI: the UE moved");
                let msg = crate::tasks::RrcMessage::LocationChanged;
                if let Err(e) = self.task_base.rrc_tx.send(msg).await {
                    error!("Failed to tell RRC that the UE moved: {}", e);
                }
            }
            NasAction::EstablishPduSession {
                psi,
                pti,
                session_type,
                apn,
                s_nssai,
            } => {
                info!(
                    "Initiating PDU session establishment: PSI={}, PTI={}, type={:?}, apn={:?}",
                    psi, pti, session_type, apn
                );
                let msg = NasMessage::InitiatePduSessionEstablishment {
                    psi,
                    pti,
                    session_type: session_type.into(),
                    apn,
                    s_nssai,
                };
                if let Err(e) = self.task_base.nas_tx.send(msg).await {
                    error!("Failed to send PDU session establishment request: {}", e);
                }
            }
            NasAction::ReleasePduSession { psi, pti } => {
                info!("Initiating PDU session release: PSI={}, PTI={}", psi, pti);
                let msg = NasMessage::InitiatePduSessionRelease { psi, pti };
                if let Err(e) = self.task_base.nas_tx.send(msg).await {
                    error!("Failed to send PDU session release request: {}", e);
                }
            }
            NasAction::ReleaseAllPduSessions { sessions } => {
                info!("Releasing {} PDU session(s) sequentially", sessions.len());
                for (psi, pti) in sessions {
                    info!("Initiating PDU session release: PSI={}, PTI={}", psi, pti);
                    let msg = NasMessage::InitiatePduSessionRelease { psi, pti };
                    if let Err(e) = self.task_base.nas_tx.send(msg).await {
                        error!("Failed to send PDU session release for PSI={}: {}", psi, e);
                        break;
                    }
                    // Small delay between releases to avoid race conditions
                    tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;
                }
            }
            NasAction::Deregister { cause } => {
                use crate::nas::mm::DeregistrationCause;
                let switch_off = matches!(cause, DeregistrationCause::SwitchOff);
                info!(
                    "Initiating deregistration: cause={}, switch_off={}",
                    cause, switch_off
                );
                let msg = NasMessage::InitiateDeregistration { cause };
                if let Err(e) = self.task_base.nas_tx.send(msg).await {
                    error!("Failed to send deregistration request: {}", e);
                }
            }
            NasAction::EmergencyRegister => {
                info!("CLI: triggering emergency registration");
                if let Err(e) = self
                    .task_base
                    .nas_tx
                    .send(NasMessage::InitiateEmergencyRegistration)
                    .await
                {
                    error!("Failed to send emergency registration request: {}", e);
                }
            }
            NasAction::Enable5gs => {
                info!("CLI: enabling 5GS services");
                if let Err(e) = self
                    .task_base
                    .nas_tx
                    .send(NasMessage::Enable5gsServices)
                    .await
                {
                    error!("Failed to send the enable-5GS request: {}", e);
                }
            }
        }
    }

    /// Processes a raw CLI command from the server.
    async fn process_cli_command(&mut self, cmd: CliCommand) {
        // `demo ...` (nextgsim#458) is answered from the process's demo state and
        // never reaches the UE command set.
        if let Some(result) = nextgsim_demo::route_cli(&cmd.command, "nr-cli") {
            if let Some(server) = &self.cli_server {
                let sent = match result {
                    Ok(out) => server.send_result(cmd.client_addr, out).await,
                    Err(e) => server.send_error(cmd.client_addr, e.to_string()).await,
                };
                if let Err(e) = sent {
                    warn!("Failed to send CLI response: {}", e);
                }
            }
            return;
        }

        // `semantic-status` (demo D444A, #477) is answered from the stream's state.
        #[cfg(feature = "demo-d444a-ambr-adapt")]
        if let Some(out) = crate::semantic_codec::d444a::route_cli(&cmd.command) {
            if let Some(server) = &self.cli_server {
                if let Err(e) = server.send_result(cmd.client_addr, out).await {
                    warn!("Failed to send CLI response: {}", e);
                }
            }
            return;
        }

        // `fl-train` / `fl-status` (demo D445A, #480) are answered by the FL client.
        #[cfg(feature = "demo-d445a-fl-t8")]
        if let Some(out) = crate::fl_participant::d445a::route_cli(&cmd.command) {
            if let Some(server) = &self.cli_server {
                if let Err(e) = server.send_result(cmd.client_addr, out).await {
                    warn!("Failed to send CLI response: {}", e);
                }
            }
            return;
        }

        // `fl-release ...` (demo D445D, #481) is answered by the FL client's hold,
        // and only while the demo is active.
        #[cfg(feature = "demo-d445d-fl-handover")]
        if let Some(out) = crate::fl_participant::d445d::route_cli(&cmd.command) {
            if let Some(server) = &self.cli_server {
                if let Err(e) = server.send_result(cmd.client_addr, out).await {
                    warn!("Failed to send CLI response: {}", e);
                }
            }
            return;
        }

        // `she-offload ...` (demo D443A, #471) is answered by the EEC client,
        // and only while the demo is active.
        #[cfg(feature = "demo-d443a-edge-budget")]
        if let Some(out) = crate::she_client::d443a::route_cli(&cmd.command) {
            if let Some(server) = &self.cli_server {
                if let Err(e) = server.send_result(cmd.client_addr, out).await {
                    warn!("Failed to send CLI response: {}", e);
                }
            }
            return;
        }

        // `she-lifecycle ...` (demo D443B, #472): the Act 2 session's status
        // and metrics, only while the demo is active.
        #[cfg(feature = "demo-d443b-eas-lifecycle")]
        if let Some(out) = crate::she_client::d443b::route_cli(&cmd.command) {
            if let Some(server) = &self.cli_server {
                if let Err(e) = server.send_result(cmd.client_addr, out).await {
                    warn!("Failed to send CLI response: {}", e);
                }
            }
            return;
        }

        // `sms-...` is answered by the NAS task, which has the messages.
        if let Some(command) = crate::nas::sms::command::Command::parse(&cmd.command) {
            let client_addr = cmd.client_addr;
            let message = command.map(|command| NasMessage::Sms {
                command,
                client_addr,
            });
            self.forward_to_nas(message, client_addr).await;
            return;
        }

        // `usim-auth` too: it has the USIM.
        if let Some(challenge) = crate::nas::mm::UsimChallenge::parse(&cmd.command) {
            let client_addr = cmd.client_addr;
            let message = challenge.map(|challenge| NasMessage::UsimAuth {
                challenge,
                client_addr,
            });
            self.forward_to_nas(message, client_addr).await;
            return;
        }

        // Parse the command string into a UeCliCommandType
        let command_type = match parse_ue_cli_command(&cmd.command) {
            Ok(cmd_type) => cmd_type,
            Err(e) => {
                // Send error response
                if let Some(server) = &self.cli_server {
                    let _ = server.send_error(cmd.client_addr, &e).await;
                }
                return;
            }
        };

        // Create UeCliCommand and handle it
        let ue_cmd = UeCliCommand {
            command: command_type,
            response_addr: Some(cmd.client_addr),
        };

        self.handle_cli_command(ue_cmd).await;
    }

    /// Gives a command to the NAS task, or answers that it is wrong.
    async fn forward_to_nas(
        &self,
        message: Result<NasMessage, String>,
        client_addr: std::net::SocketAddr,
    ) {
        let error = match message {
            Ok(message) => match self.task_base.nas_tx.send(message).await {
                Ok(()) => return,
                Err(_) => "the NAS task has ended".to_string(),
            },
            Err(error) => error,
        };
        self.answer_cli(CliAnswer {
            client_addr,
            result: Err(error),
        })
        .await;
    }

    /// Sends an answer to the CLI client that asked.
    async fn answer_cli(&self, answer: CliAnswer) {
        let Some(server) = &self.cli_server else {
            return;
        };
        let sent = match answer.result {
            Ok(text) => server.send_result(answer.client_addr, text).await,
            Err(text) => server.send_error(answer.client_addr, text).await,
        };
        if let Err(e) = sent {
            warn!("Failed to send CLI response: {}", e);
        }
    }

    /// Polls the CLI server for incoming commands.
    ///
    /// Non-blocking, as the gNB's App task is (nextgsim #197): awaiting a
    /// datagram here parked the whole `select!` until a CLI client sent one, so
    /// no inter-task message -- the NAS task's state updates among them -- was
    /// read in between, and a full channel would back-pressure the NAS task.
    async fn poll_cli_server(&mut self) {
        let cmd = match &self.cli_server {
            Some(server) => match server.try_receive_command() {
                Ok(cmd) => cmd,
                Err(e) => {
                    warn!("CLI server error: {}", e);
                    None
                }
            },
            None => None,
        };
        if let Some(cmd) = cmd {
            self.process_cli_command(cmd).await;
        }
    }

    /// Handles TUN data delivery (uplink).
    async fn handle_tun_data(&self, psi: i32, data: nextgsim_common::OctetString) {
        debug!("TUN data delivery: psi={}, len={}", psi, data.len());
        // Forward to NAS for GTP encapsulation
        let msg = NasMessage::UplinkDataDelivery { psi, data };
        if let Err(e) = self.task_base.nas_tx.send(msg).await {
            error!("Failed to send uplink data to NAS: {}", e);
        }
    }

    /// Handles downlink data delivery (to TUN).
    ///
    /// Note: In the current architecture, downlink data forwarding to TUN is handled
    /// directly in main.rs via the `NasMessage::DownlinkDataDelivery` message, as the
    /// TUN task channel is created there.
    fn handle_downlink_data(&self, psi: i32, data: nextgsim_common::OctetString) {
        debug!("Downlink data delivery: psi={}, len={}", psi, data.len());
        // Downlink data forwarding to TUN is handled in main.rs
    }

    /// Feeds one message to the task the way its run loop does, without the
    /// loop or the CLI server. Returns `false` when the message would end the
    /// loop. Lets a test drive the App task with the NAS task's real updates.
    pub async fn handle_message(&mut self, msg: AppMessage) -> bool {
        match msg {
            AppMessage::StatusUpdate(update) => self.handle_status_update(update),
            AppMessage::CliCommand(cmd) => self.handle_cli_command(cmd).await,
            AppMessage::CliAnswer(answer) => self.answer_cli(answer).await,
            AppMessage::TunDataDelivery { psi, data } => self.handle_tun_data(psi, data).await,
            AppMessage::TunError { error } => error!("TUN error: {}", error),
            AppMessage::DownlinkDataDelivery { psi, data } => self.handle_downlink_data(psi, data),
            AppMessage::PerformSwitchOff => {
                info!("Performing switch off");
                return false;
            }
        }
        true
    }

    /// Updates the RM state.
    pub fn set_rm_state(&mut self, state: RmState) {
        self.rm_state = state;
    }

    /// Updates the MM state.
    pub fn set_mm_state(&mut self, state: MmState) {
        self.mm_state = state;
    }

    /// Updates the MM sub-state.
    pub fn set_mm_sub_state(&mut self, sub_state: MmSubState) {
        self.mm_sub_state = sub_state;
    }
}

/// Parses a CLI command string into a `UeCliCommandType`.
///
/// # Supported Commands
///
/// - `info` - Show UE information
/// - `status` - Show UE status
/// - `timers` - Show active timers
/// - `warnings` - Show the public warning messages received
/// - `deregister [normal|switch-off|disable-5g|remove-sim]` - Deregister from network (`--switch-off`/`-s` also accepted)
/// - `ps-establish [<type>] [--type <type>] [--apn <apn>] [--sst <sst> [--sd <sd>]]` -
///   Establish PDU session (`--dnn` is also accepted for `--apn`)
/// - `ps-release <psi>` - Release PDU session
/// - `ps-release-all` - Release all PDU sessions
/// - `emergency-register` - Initiate emergency registration (from DEREGISTERED state)
/// - `enable-5gs` - Enable 5GS services again (from 5GMM-NULL, after a switch-off)
/// - `location [<latitude> <longitude> [altitude_m] [speed_m_s] [heading_deg]]` - Show or
///   change where the UE is on the globe
///
/// # Returns
///
/// * `Ok(UeCliCommandType)` - Successfully parsed command
/// * `Err(String)` - Parse error with description
pub fn parse_ue_cli_command(input: &str) -> Result<UeCliCommandType, String> {
    let tokens: Vec<&str> = input.split_whitespace().collect();

    if tokens.is_empty() {
        return Err("Empty command".to_string());
    }

    match tokens[0].to_lowercase().as_str() {
        "info" => Ok(UeCliCommandType::Info),
        "status" => Ok(UeCliCommandType::Status),
        "timers" => Ok(UeCliCommandType::Timers),
        "warnings" => Ok(UeCliCommandType::Warnings),
        "deregister" => {
            // UERANSIM's nr-cli form `deregister <type>`, plus the older flag
            // spelling for switch-off. "normal" sends a de-registration the AMF
            // answers with a DEREGISTRATION ACCEPT, "switch-off" one it does
            // not answer (the TS 24.501 §9.11.3.20 switch-off bit). "disable-5g"
            // is a normal one that ends in 5GMM-NULL (§5.5.2.2.3 a)), and
            // "remove-sim" a "switch off" one for USIM removal (§5.5.2.1), which
            // drops the USIM's 5GMM data (#686). Before, both were refused.
            use crate::nas::mm::DeregistrationCause as Cause;
            let mut cause = None;
            for &t in &tokens[1..] {
                let this = match t.to_lowercase().as_str() {
                    "normal" => Cause::ExplicitDeregistration,
                    "switch-off" | "--switch-off" | "-s" => Cause::SwitchOff,
                    "disable-5g" => Cause::Disable5g,
                    "remove-sim" => Cause::UsimRemoval,
                    other => {
                        return Err(format!(
                            "Unknown de-registration type: {other} (expected normal, \
                             switch-off, disable-5g or remove-sim)"
                        ))
                    }
                };
                if cause.is_some_and(|c| c != this) {
                    return Err("Conflicting de-registration types".to_string());
                }
                cause = Some(this);
            }
            Ok(UeCliCommandType::Deregister {
                cause: cause.unwrap_or(Cause::ExplicitDeregistration),
            })
        }
        "ps-establish" => parse_ps_establish(&tokens[1..]),
        "ps-release" => {
            if tokens.len() < 2 {
                return Err("ps-release requires a PSI argument".to_string());
            }
            let psi = tokens[1]
                .parse::<i32>()
                .map_err(|_| format!("Invalid PSI: {}", tokens[1]))?;
            Ok(UeCliCommandType::PsRelease { psi })
        }
        "ps-release-all" => Ok(UeCliCommandType::PsReleaseAll),
        "emergency-register" => Ok(UeCliCommandType::EmergencyRegister),
        "enable-5gs" => Ok(UeCliCommandType::Enable5gs),
        "location" => Ok(UeCliCommandType::Location(match &tokens[1..] {
            [] => None,
            args => Some(nextgsim_common::geo::GeoLocation::parse(args)?),
        })),
        "ps-list" => {
            // Alias for status (shows PDU sessions)
            Ok(UeCliCommandType::Status)
        }
        _ => Err(format!("Unknown command: {}", tokens[0])),
    }
}

/// The options of `ps-establish` (nextgsim#1099). A value that the command cannot use is an
/// error, as the session would be another one than asked for.
fn parse_ps_establish(args: &[&str]) -> Result<UeCliCommandType, String> {
    /// Takes a value once.
    fn set<T>(slot: &mut Option<T>, value: T, what: &str) -> Result<(), String> {
        match slot.replace(value) {
            Some(_) => Err(format!("ps-establish: more than one {what}")),
            None => Ok(()),
        }
    }
    let to_type = |value: &str| {
        PduSessionType::from_str(value).ok_or_else(|| {
            format!(
                "Unknown session type: {value} (expected IPv4, IPv6, IPv4v6, Unstructured \
                 or Ethernet)"
            )
        })
    };

    let (mut session_type, mut apn, mut sst, mut sd) = (None, None, None, None);
    let mut args = args.iter();
    while let Some(&option) = args.next() {
        if !option.starts_with('-') {
            // UERANSIM's form: the type without an option
            set(&mut session_type, to_type(option)?, "session type")?;
            continue;
        }
        let mut value = || {
            args.next()
                .copied()
                .filter(|value| !value.starts_with('-'))
                .ok_or_else(|| format!("{option} needs a value"))
        };
        match option {
            "--type" | "-t" => set(&mut session_type, to_type(value()?)?, "session type")?,
            "--apn" | "-a" | "--dnn" | "-n" => set(&mut apn, value()?.to_string(), "--apn")?,
            "--sst" | "-s" => {
                let value = value()?;
                let number = value
                    .parse::<u8>()
                    .map_err(|_| format!("Invalid SST: {value} (expected 0 to 255)"))?;
                set(&mut sst, number, "--sst")?;
            }
            "--sd" => {
                let value = value()?;
                let digits = value.strip_prefix("0x").unwrap_or(value);
                let number = u32::from_str_radix(digits, 16)
                    .ok()
                    .filter(|_| digits.len() == 6 && !digits.starts_with('+'))
                    .ok_or_else(|| format!("Invalid SD: {value} (expected 6 hex digits)"))?;
                set(&mut sd, number, "--sd")?;
            }
            other => {
                return Err(format!(
                    "Unknown option of ps-establish: {other} (expected --type, --apn, --sst \
                     or --sd)"
                ))
            }
        }
    }
    let s_nssai = match (sst, sd) {
        (Some(sst), Some(sd)) => Some((u32::from(sst) << 24 | sd).to_be_bytes().to_vec()),
        (Some(sst), None) => Some(vec![sst]),
        (None, Some(_)) => return Err("--sd needs --sst".to_string()),
        (None, None) => None,
    };
    Ok(UeCliCommandType::PsEstablish {
        session_type,
        apn,
        s_nssai,
    })
}

#[async_trait::async_trait]
impl Task for AppTask {
    type Message = AppMessage;

    async fn run(&mut self, mut rx: mpsc::Receiver<TaskMessage<Self::Message>>) {
        info!("App task started");

        if self.cli_enabled {
            if let Some(server) = &self.cli_server {
                info!("CLI server listening on port {}", server.port());
            }
        }

        loop {
            tokio::select! {
                // Handle messages from other tasks
                msg = rx.recv() => {
                    match msg {
                        Some(TaskMessage::Message(app_msg)) => {
                            if !self.handle_message(app_msg).await {
                                break;
                            }
                        }
                        Some(TaskMessage::Shutdown) => {
                            info!("App task received shutdown signal");
                            break;
                        }
                        None => {
                            info!("App task channel closed");
                            break;
                        }
                    }
                }

                // Poll CLI server periodically
                _ = tokio::time::sleep(tokio::time::Duration::from_millis(100)) => {
                    self.poll_cli_server().await;
                }
            }
        }

        info!("App task stopped");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nas::mm::DeregistrationCause;
    use crate::tasks::{NasMessage, RlsMessage, RrcMessage, TaskHandle};
    use nextgsim_common::config::UeConfig;
    use std::sync::Arc;

    fn create_task_base() -> UeTaskBase {
        let config = UeConfig::default();
        let (app_tx, _) = mpsc::channel::<TaskMessage<AppMessage>>(1);
        let (nas_tx, _) = mpsc::channel::<TaskMessage<NasMessage>>(1);
        let (rrc_tx, _) = mpsc::channel::<TaskMessage<RrcMessage>>(1);
        let (rls_tx, _) = mpsc::channel::<TaskMessage<RlsMessage>>(1);

        UeTaskBase {
            config: Arc::new(config),
            app_tx: TaskHandle::new(app_tx),
            nas_tx: TaskHandle::new(nas_tx),
            rrc_tx: TaskHandle::new(rrc_tx),
            rls_tx: TaskHandle::new(rls_tx),
            whereabouts: Default::default(),
            #[cfg(any(
                feature = "nextgsim-she",
                feature = "nextgsim-nwdaf",
                feature = "nextgsim-isac",
                feature = "nextgsim-fl",
                feature = "nextgsim-semantic",
            ))]
            sixg: None,
            rel18: None,
        }
    }

    #[test]
    fn test_app_task_creation() {
        let task_base = create_task_base();
        let task = AppTask::new(task_base);
        assert!(task.cli_enabled);
    }

    #[test]
    fn test_app_task_without_cli() {
        let task_base = create_task_base();
        let task = AppTask::new_without_cli(task_base);
        assert!(!task.cli_enabled);
    }

    /// #1066: RRC hears of a new location, and of nothing when the UE is only asked.
    #[tokio::test]
    async fn rrc_hears_that_the_ue_has_moved_1066() {
        let (task_base, _app_rx, _nas_rx, mut rrc_rx, _rls_rx) =
            UeTaskBase::new(UeConfig::default(), 16);
        let mut task = AppTask::new(task_base);
        for (command, moves) in [
            ("location", false),
            ("location 99 9", false),
            ("location 48 9", true),
        ] {
            if let Ok(command) = parse_ue_cli_command(command) {
                task.handle_cli_command(UeCliCommand {
                    command,
                    response_addr: None,
                })
                .await;
            }
            let told = matches!(
                rrc_rx.try_recv(),
                Ok(TaskMessage::Message(RrcMessage::LocationChanged))
            );
            assert_eq!(told, moves, "{command}");
        }
    }

    #[test]
    fn test_parse_info_command() {
        let cmd = parse_ue_cli_command("info").unwrap();
        assert!(matches!(cmd, UeCliCommandType::Info));
    }

    #[test]
    fn test_parse_status_command() {
        let cmd = parse_ue_cli_command("status").unwrap();
        assert!(matches!(cmd, UeCliCommandType::Status));
    }

    #[test]
    fn test_parse_timers_command() {
        let cmd = parse_ue_cli_command("timers").unwrap();
        assert!(matches!(cmd, UeCliCommandType::Timers));
    }

    #[test]
    fn test_parse_deregister_command() {
        let cmd = parse_ue_cli_command("deregister").unwrap();
        assert!(matches!(
            cmd,
            UeCliCommandType::Deregister {
                cause: DeregistrationCause::ExplicitDeregistration
            }
        ));

        let cmd = parse_ue_cli_command("deregister --switch-off").unwrap();
        assert!(matches!(
            cmd,
            UeCliCommandType::Deregister {
                cause: DeregistrationCause::SwitchOff
            }
        ));

        let cmd = parse_ue_cli_command("deregister -s").unwrap();
        assert!(matches!(
            cmd,
            UeCliCommandType::Deregister {
                cause: DeregistrationCause::SwitchOff
            }
        ));
    }

    /// #1099: each option of `ps-establish` arrives, in UERANSIM's form too.
    #[test]
    fn test_parse_ps_establish_command() {
        use PduSessionType::{Ethernet, Ipv4, Ipv4v6, Ipv6, Unstructured};
        let parsed = |options: &str| match parse_ue_cli_command(&format!("ps-establish {options}"))
        {
            Ok(UeCliCommandType::PsEstablish {
                session_type,
                apn,
                s_nssai,
            }) => (session_type, apn, s_nssai),
            other => panic!("{options}: {other:?}"),
        };
        assert_eq!(parsed(""), (None, None, None));
        let internet = Some("internet".to_string());
        assert_eq!(
            parsed("--type IPv6 --apn internet --sst 2"),
            (Some(Ipv6), internet.clone(), Some(vec![2]))
        );
        assert_eq!(
            parsed("IPv4 --sst 1 --dnn internet"),
            (Some(Ipv4), internet, Some(vec![1]))
        );
        for sd in ["0a0B0c", "0x0a0b0c"] {
            let slice = parsed(&format!("--sd {sd} -s 255")).2;
            assert_eq!(slice, Some(vec![255, 0x0A, 0x0B, 0x0C]));
        }
        for (name, session_type) in [
            ("ipv4", Ipv4),
            ("IPv6", Ipv6),
            ("IPv4v6", Ipv4v6),
            ("Unstructured", Unstructured),
            ("ethernet", Ethernet),
        ] {
            assert_eq!(parsed(&format!("-t {name}")).0, Some(session_type));
        }
    }

    /// #1099: what the command cannot use is an error, which names it.
    #[test]
    fn test_parse_ps_establish_refuses_1099() {
        for (options, names) in [
            ("--type IPv5", "IPv5"),
            ("IPv5", "IPv5"),
            ("IPv4 --type IPv6", "session type"),
            ("--sst 256", "256"),
            ("--sst one", "one"),
            ("--sst", "--sst"),
            ("--apn --sst 1", "--apn"),
            ("--sst 1 --sst 2", "--sst"),
            ("--sst 1 --sd 12345", "12345"),
            ("--sst 1 --sd +12345", "+12345"),
            ("--sst 1 --sd 00000g", "00000g"),
            ("--sd 000001", "--sst"),
            ("--slice 1", "--slice"),
        ] {
            let error = parse_ue_cli_command(&format!("ps-establish {options}")).unwrap_err();
            assert!(error.contains(names), "{options}: {error}");
        }
    }

    /// #1099: the type and the slice reach the NAS as they were asked for.
    #[tokio::test]
    async fn test_ps_establish_reaches_the_nas_1099() {
        use nextgsim_nas::messages::sm::PduSessionTypeValue;

        let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) =
            UeTaskBase::new(UeConfig::default(), 16);
        let task = AppTask::new_without_cli(task_base);
        for (asked, sent) in [
            (PduSessionType::Ipv4, PduSessionTypeValue::Ipv4),
            (PduSessionType::Ipv6, PduSessionTypeValue::Ipv6),
            (PduSessionType::Ipv4v6, PduSessionTypeValue::Ipv4v6),
            (
                PduSessionType::Unstructured,
                PduSessionTypeValue::Unstructured,
            ),
            (PduSessionType::Ethernet, PduSessionTypeValue::Ethernet),
        ] {
            task.execute_nas_action(NasAction::EstablishPduSession {
                psi: 1,
                pti: 1,
                session_type: asked,
                apn: None,
                s_nssai: Some(vec![2, 0, 0, 1]),
            })
            .await;
            let Ok(TaskMessage::Message(NasMessage::InitiatePduSessionEstablishment {
                session_type,
                s_nssai,
                ..
            })) = nas_rx.try_recv()
            else {
                panic!("{asked}: no request");
            };
            assert_eq!(session_type, sent);
            assert_eq!(s_nssai, Some(vec![2, 0, 0, 1]));
        }
    }

    #[test]
    fn test_parse_ps_release_command() {
        let cmd = parse_ue_cli_command("ps-release 5").unwrap();
        assert!(matches!(cmd, UeCliCommandType::PsRelease { psi: 5 }));
    }

    #[test]
    fn test_parse_ps_release_missing_psi() {
        let result = parse_ue_cli_command("ps-release");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_ps_release_invalid_psi() {
        let result = parse_ue_cli_command("ps-release abc");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_ps_release_all_command() {
        let cmd = parse_ue_cli_command("ps-release-all").unwrap();
        assert!(matches!(cmd, UeCliCommandType::PsReleaseAll));
    }

    #[test]
    fn test_parse_ps_list_command() {
        let cmd = parse_ue_cli_command("ps-list").unwrap();
        assert!(matches!(cmd, UeCliCommandType::Status));
    }

    #[test]
    fn test_parse_empty_command() {
        let result = parse_ue_cli_command("");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_unknown_command() {
        let result = parse_ue_cli_command("unknown");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_case_insensitive() {
        assert!(parse_ue_cli_command("INFO").is_ok());
        assert!(parse_ue_cli_command("Status").is_ok());
        assert!(parse_ue_cli_command("PS-ESTABLISH").is_ok());
    }

    #[test]
    fn test_status_update_session_establishment() {
        let task_base = create_task_base();
        let mut task = AppTask::new(task_base);

        task.handle_status_update(UeStatusUpdate::SessionEstablishment { psi: 5 });
        assert_eq!(task.cli_handler.active_session_count(), 1);
        assert!(task.cli_handler.active_sessions().contains(&5));
    }

    #[test]
    fn test_status_update_session_release() {
        let task_base = create_task_base();
        let mut task = AppTask::new(task_base);

        task.handle_status_update(UeStatusUpdate::SessionEstablishment { psi: 5 });
        task.handle_status_update(UeStatusUpdate::SessionRelease { psi: 5 });
        assert_eq!(task.cli_handler.active_session_count(), 0);
    }

    /// #454: the App task keeps the Session-AMBR the network set, and drops it
    /// with the session.
    #[test]
    fn a_session_parameters_change_is_recorded_until_release() {
        use nextgsim_nas::messages::sm::IeSessionAmbr;
        let task_base = create_task_base();
        let mut task = AppTask::new(task_base);
        let ambr = IeSessionAmbr::new(0x06, 300, 0x06, 100);

        task.handle_status_update(UeStatusUpdate::SessionEstablishment { psi: 5 });
        task.handle_status_update(UeStatusUpdate::SessionParametersChanged {
            psi: 5,
            session_ambr: ambr.clone(),
        });
        assert_eq!(task.cli_handler.session_ambr(5), Some(&ambr));

        task.handle_status_update(UeStatusUpdate::SessionRelease { psi: 5 });
        assert_eq!(task.cli_handler.session_ambr(5), None);
    }

    /// A session re-established on a PSI does not inherit the old session's
    /// network-set AMBR, even if the release update never arrived.
    #[test]
    fn a_new_session_on_a_psi_starts_without_the_old_ambr() {
        use nextgsim_nas::messages::sm::IeSessionAmbr;
        let task_base = create_task_base();
        let mut task = AppTask::new(task_base);

        task.handle_status_update(UeStatusUpdate::SessionEstablishment { psi: 5 });
        task.handle_status_update(UeStatusUpdate::SessionParametersChanged {
            psi: 5,
            session_ambr: IeSessionAmbr::new(0x06, 300, 0x06, 100),
        });
        // No SessionRelease: the new establishment alone must clear it.
        task.handle_status_update(UeStatusUpdate::SessionEstablishment { psi: 5 });
        assert_eq!(task.cli_handler.session_ambr(5), None);
    }

    #[test]
    fn test_state_setters() {
        let task_base = create_task_base();
        let mut task = AppTask::new(task_base);

        task.set_rm_state(RmState::Registered);
        assert_eq!(task.rm_state, RmState::Registered);

        task.set_mm_state(MmState::Registered);
        assert_eq!(task.mm_state, MmState::Registered);

        task.set_mm_sub_state(MmSubState::RegisteredNormalService);
        assert_eq!(task.mm_sub_state, MmSubState::RegisteredNormalService);
    }

    /// A task base whose NAS receiver is kept, so a test can see what the App
    /// task asks the NAS task to do.
    fn create_task_base_with_nas_rx() -> (UeTaskBase, mpsc::Receiver<TaskMessage<NasMessage>>) {
        let mut base = create_task_base();
        let (nas_tx, nas_rx) = mpsc::channel::<TaskMessage<NasMessage>>(8);
        base.nas_tx = TaskHandle::new(nas_tx);
        (base, nas_rx)
    }

    fn cli(command: UeCliCommandType) -> AppMessage {
        AppMessage::CliCommand(UeCliCommand {
            command,
            response_addr: None,
        })
    }

    #[test]
    fn the_publisher_reports_each_5gmm_change_once() {
        let mut state = MmStateMachine::new();
        let mut publisher = MmStatePublisher::new();
        assert!(
            publisher.poll(&state).is_some(),
            "the first poll always reports"
        );
        assert!(publisher.poll(&state).is_none(), "no change, no update");

        state.switch_mm_state(MmSubState::RegisteredNormalService);
        match publisher.poll(&state) {
            Some(UeStatusUpdate::MmStateChanged {
                rm_state,
                mm_state,
                mm_sub_state,
            }) => {
                assert_eq!(rm_state, RmState::Registered);
                assert_eq!(mm_state, MmState::Registered);
                assert_eq!(mm_sub_state, MmSubState::RegisteredNormalService);
            }
            other => panic!("expected MmStateChanged, got {other:?}"),
        }
        assert!(publisher.poll(&state).is_none());
    }

    /// Issue #270: the CM state is published once per change, and `status`
    /// reports what was published: CM-CONNECTED while connected, CM-IDLE after
    /// the RRC release.
    #[tokio::test]
    async fn status_reports_the_cm_state_the_nas_task_publishes() {
        let mut task = AppTask::new_without_cli(create_task_base());
        let mut publisher = MmStatePublisher::new();
        let mut state = MmStateMachine::new();
        state.switch_mm_state(MmSubState::RegisteredNormalService);
        let status = |task: &mut AppTask| {
            let (result, _) = task.cli_handler.handle_command(
                &UeCliCommand {
                    command: UeCliCommandType::Status,
                    response_addr: None,
                },
                task.rm_state,
                task.mm_state,
                task.mm_sub_state,
            );
            assert!(result.success);
            result.message
        };

        state.switch_cm_state(crate::nas::mm::CmState::Connected);
        let update = publisher.poll_cm(&state).expect("CM change is published");
        assert!(publisher.poll_cm(&state).is_none(), "no change, no update");
        task.handle_message(AppMessage::StatusUpdate(update)).await;
        let out = status(&mut task);
        assert!(out.contains("CM-CONNECTED"), "{out}");

        state.switch_cm_state(crate::nas::mm::CmState::Idle);
        let update = publisher.poll_cm(&state).expect("CM change is published");
        task.handle_message(AppMessage::StatusUpdate(update)).await;
        let out = status(&mut task);
        assert!(out.contains("CM-IDLE"), "{out}");
    }

    /// nextgcore#3865: `sms-...` goes to the NAS task with its text as it was written, and the
    /// answer of that task, also a long one, to the client. A wrong command is answered here.
    #[tokio::test]
    async fn short_messages_are_commands_of_the_nas_task_3865() {
        use nextgsim_common::cli_server::{CliMessage, CliMessageType};

        let (base, mut nas_rx) = create_task_base_with_nas_rx();
        let mut task = AppTask::new(base);
        task.cli_server = Some(CliServer::new().await.unwrap());
        let client = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let client_addr = client.local_addr().unwrap();
        let command = |command: &str| CliCommand {
            command: command.into(),
            node_name: "ue".into(),
            client_addr,
        };
        async fn receive(
            client: &tokio::net::UdpSocket,
            buffer: &mut [u8],
        ) -> (usize, std::net::SocketAddr) {
            let limit = std::time::Duration::from_secs(10);
            let received = tokio::time::timeout(limit, client.recv_from(buffer)).await;
            received.expect("an answer in time").unwrap()
        }
        let mut buffer = [0; 8192];

        let input = "sms-send --to 1 --text a  B\n";
        task.process_cli_command(command(input)).await;
        let Ok(TaskMessage::Message(NasMessage::Sms {
            command: crate::nas::sms::command::Command::Send { text, .. },
            client_addr: to,
        })) = nas_rx.try_recv()
        else {
            panic!("no command");
        };
        assert_eq!((text.as_str(), to), ("a  B\n", client_addr));

        for (result, expected) in [
            (Ok("{}".to_string()), CliMessageType::Result),
            (Err("no".to_string()), CliMessageType::Error),
            (Ok("a".repeat(9000)), CliMessageType::Stream),
        ] {
            let answer = CliAnswer {
                client_addr,
                result,
            };
            task.handle_message(AppMessage::CliAnswer(answer)).await;
            let (length, from) = receive(&client, &mut buffer).await;
            let message = CliMessage::decode(&buffer[..length], from).unwrap();
            assert_eq!(message.msg_type, expected);
        }

        task.process_cli_command(command("sms-send")).await;
        assert!(nas_rx.try_recv().is_err());
        let (length, from) = receive(&client, &mut buffer).await;
        let message = CliMessage::decode(&buffer[..length], from).unwrap();
        assert_eq!(message.msg_type, CliMessageType::Error);
        assert!(message.value.contains("usage"), "{}", message.value);
    }

    /// nextgcore#3865: `status` has whether SMS is allowed, once the NAS task said so.
    #[tokio::test]
    async fn status_reports_whether_sms_is_allowed_3865() {
        let mut task = AppTask::new_without_cli(create_task_base());
        let mut publisher = MmStatePublisher::new();
        let status = |task: &mut AppTask| {
            let command = UeCliCommand {
                command: UeCliCommandType::Status,
                response_addr: None,
            };
            let states = (task.rm_state, task.mm_state, task.mm_sub_state);
            let handler = &mut task.cli_handler;
            let (result, _) = handler.handle_command(&command, states.0, states.1, states.2);
            result.message
        };
        assert!(!status(&mut task).contains("sms"));
        for (allowed, line) in [(false, "sms: not allowed"), (true, "sms: allowed")] {
            let update = publisher.poll_sms(allowed).expect("a change");
            assert!(publisher.poll_sms(allowed).is_none());
            task.handle_message(AppMessage::StatusUpdate(update)).await;
            let out = status(&mut task);
            assert!(out.lines().any(|l| l == line), "{out}");
        }
    }

    /// nextgcore#3866: `status` has whether the network supports voice and the P-CSCF of each
    /// session, until the session is released.
    #[tokio::test]
    async fn status_reports_voice_and_the_pcscf_3866() {
        let mut task = AppTask::new_without_cli(create_task_base());
        let mut publisher = MmStatePublisher::new();
        let status = |task: &mut AppTask| {
            let command = UeCliCommand {
                command: UeCliCommandType::Status,
                response_addr: None,
            };
            let states = (task.rm_state, task.mm_state, task.mm_sub_state);
            let handler = &mut task.cli_handler;
            let (result, _) = handler.handle_command(&command, states.0, states.1, states.2);
            result.message
        };
        let before = status(&mut task);
        assert!(!before.contains("ims") && !before.contains("p-cscf"));
        for (supported, line) in [
            (false, "ims-voice: not supported"),
            (true, "ims-voice: supported"),
        ] {
            let update = publisher.poll_ims_voice(supported).expect("a change");
            assert!(publisher.poll_ims_voice(supported).is_none());
            task.handle_message(AppMessage::StatusUpdate(update)).await;
            let out = status(&mut task);
            assert!(out.lines().any(|l| l == line), "{out}");
        }

        let addresses = ["10.45.0.1", "2001:db8::5"].map(|a| a.parse().expect("an address"));
        for (psi, addresses) in [(2, addresses.to_vec()), (1, Vec::new())] {
            for update in [
                UeStatusUpdate::SessionEstablishment { psi },
                UeStatusUpdate::PcscfAddresses { psi, addresses },
            ] {
                task.handle_message(AppMessage::StatusUpdate(update)).await;
            }
        }
        let list = "p-cscf:\n- psi: 1\n  addresses: []\n- psi: 2\n  addresses:\n  - 10.45.0.1\n  \
                    - 2001:db8::5\n";
        let out = status(&mut task);
        assert!(out.ends_with(list), "{out}");
        let release = UeStatusUpdate::SessionRelease { psi: 2 };
        task.handle_message(AppMessage::StatusUpdate(release)).await;
        let out = status(&mut task);
        assert!(
            out.ends_with("p-cscf:\n- psi: 1\n  addresses: []\n"),
            "{out}"
        );
    }

    /// Issue #266: `deregister` reached the App task, which still believed the
    /// UE DEREGISTERED because nothing ever told it otherwise, and answered
    /// "not registered" without asking the NAS task for anything.
    #[tokio::test]
    async fn deregister_reaches_the_nas_task_once_the_nas_task_reports_registered() {
        let (base, mut nas_rx) = create_task_base_with_nas_rx();
        let mut task = AppTask::new_without_cli(base);

        // What the NAS task publishes after a Registration Accept.
        let mut state = MmStateMachine::new();
        state.switch_mm_state(MmSubState::RegisteredNormalService);
        let update = MmStatePublisher::new().poll(&state).unwrap();
        assert!(task.handle_message(AppMessage::StatusUpdate(update)).await);

        assert!(
            task.handle_message(cli(parse_ue_cli_command("deregister normal").unwrap()))
                .await
        );
        match nas_rx.try_recv() {
            Ok(TaskMessage::Message(NasMessage::InitiateDeregistration { cause })) => {
                assert_eq!(
                    cause,
                    DeregistrationCause::ExplicitDeregistration,
                    "normal de-registration is not switch-off"
                );
            }
            other => panic!("expected InitiateDeregistration, got {other:?}"),
        }

        // De-registration in progress: a second command is refused.
        let mut publisher = MmStatePublisher::new();
        state.switch_mm_state(MmSubState::DeregisteredInitiated);
        let update = publisher.poll(&state).unwrap();
        task.handle_message(AppMessage::StatusUpdate(update)).await;
        task.handle_message(cli(parse_ue_cli_command("deregister switch-off").unwrap()))
            .await;
        assert!(nas_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn switch_off_reaches_the_nas_task_as_switch_off() {
        let (base, mut nas_rx) = create_task_base_with_nas_rx();
        let mut task = AppTask::new_without_cli(base);
        let mut state = MmStateMachine::new();
        state.switch_mm_state(MmSubState::RegisteredNormalService);
        let update = MmStatePublisher::new().poll(&state).unwrap();
        task.handle_message(AppMessage::StatusUpdate(update)).await;

        task.handle_message(cli(parse_ue_cli_command("deregister switch-off").unwrap()))
            .await;
        assert!(matches!(
            nas_rx.try_recv(),
            Ok(TaskMessage::Message(NasMessage::InitiateDeregistration {
                cause: DeregistrationCause::SwitchOff
            }))
        ));
    }

    /// #686: `enable-5gs` reaches the NAS task from 5GMM-NULL, the state a
    /// switch-off leaves (TS 24.501 §5.1.3.2.1.2.1), and only from there.
    ///
    /// REVERT-VERIFIED: with the 5GMM-NULL check in `handle_enable_5gs` off
    /// this fails at "registered: nothing sent".
    #[tokio::test]
    async fn enable_5gs_reaches_the_nas_task_only_from_5gmm_null_686() {
        assert!(matches!(
            parse_ue_cli_command("enable-5gs").unwrap(),
            UeCliCommandType::Enable5gs
        ));
        let (base, mut nas_rx) = create_task_base_with_nas_rx();
        let mut task = AppTask::new_without_cli(base);
        let mut state = MmStateMachine::new();
        let mut publisher = MmStatePublisher::new();

        state.switch_mm_state(MmSubState::RegisteredNormalService);
        let update = publisher.poll(&state).unwrap();
        task.handle_message(AppMessage::StatusUpdate(update)).await;
        task.handle_message(cli(UeCliCommandType::Enable5gs)).await;
        assert!(nas_rx.try_recv().is_err(), "registered: nothing sent");

        state.switch_mm_state(MmSubState::Null);
        let update = publisher.poll(&state).unwrap();
        task.handle_message(AppMessage::StatusUpdate(update)).await;
        task.handle_message(cli(UeCliCommandType::Enable5gs)).await;
        assert!(
            matches!(
                nas_rx.try_recv(),
                Ok(TaskMessage::Message(NasMessage::Enable5gsServices))
            ),
            "5GMM-NULL: sent"
        );
    }

    #[test]
    fn deregister_takes_the_nr_cli_type_argument() {
        assert!(matches!(
            parse_ue_cli_command("deregister normal").unwrap(),
            UeCliCommandType::Deregister {
                cause: DeregistrationCause::ExplicitDeregistration
            }
        ));
        assert!(matches!(
            parse_ue_cli_command("deregister switch-off").unwrap(),
            UeCliCommandType::Deregister {
                cause: DeregistrationCause::SwitchOff
            }
        ));
        // #686: the two nr-cli types that were refused.
        assert!(matches!(
            parse_ue_cli_command("deregister disable-5g").unwrap(),
            UeCliCommandType::Deregister {
                cause: DeregistrationCause::Disable5g
            }
        ));
        assert!(matches!(
            parse_ue_cli_command("deregister remove-sim").unwrap(),
            UeCliCommandType::Deregister {
                cause: DeregistrationCause::UsimRemoval
            }
        ));
        assert!(parse_ue_cli_command("deregister remove-sim switch-off").is_err());
        assert!(parse_ue_cli_command("deregister bogus").is_err());
        assert!(parse_ue_cli_command("deregister normal switch-off").is_err());
    }

    #[tokio::test]
    async fn test_cli_server_disabled() {
        let task_base = create_task_base();
        let mut task = AppTask::new_without_cli(task_base);

        let port = task.init_cli_server(vec!["ue1".to_string()]).await.unwrap();
        assert_eq!(port, 0);
        assert_eq!(task.cli_port(), 0);
    }
}
