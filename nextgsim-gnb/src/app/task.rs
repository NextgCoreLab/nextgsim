//! gNB Application Task
//!
//! This module implements the main application task for the gNB, which handles:
//! - CLI command processing via UDP server
//! - Status reporting and tracking
//! - Coordination between tasks
//!
//! # Reference
//!
//! Based on UERANSIM's `src/gnb/app/task.cpp` implementation.

use std::collections::HashMap;
use std::net::SocketAddr;

use tokio::sync::mpsc;
use tracing::{debug, error, info, warn};

use nextgsim_common::cli_server::{CliCommand, CliServer};

use crate::app::{parse_cli_command, AmfContext, GnbCmdHandler, StatusReporter, UeContext};
use crate::tasks::{
    AppMessage, GnbCliCommandType, GnbTaskBase, NgapMessage, RrcMessage, StatusUpdate, Task,
    TaskMessage, UeContextUpdate, UeReleaseRequestCause,
};

/// gNB Application Task
///
/// Handles CLI commands, status updates, and coordination between tasks.
pub struct AppTask {
    /// Task base for inter-task communication
    task_base: GnbTaskBase,
    /// CLI server for receiving commands
    cli_server: Option<CliServer>,
    /// Status reporter
    status_reporter: StatusReporter,
    /// UE contexts for CLI display, fed by [`AppMessage::UeContextUpdate`] and
    /// [`AppMessage::UeContextRemove`] from the NGAP task (issue #199).
    ///
    /// **Kept as a projection rather than unified with `NgapTask.ue_contexts`,
    /// deliberately.** The two are not duplicates of one state: the NGAP map is
    /// the authority and this one is a read-only view of three of its fields, so
    /// there is no second writer to drift. Unifying them the way #197 unified the
    /// two `CliServer`s, or #188 deleted the id-keyed MBS manager, would mean
    /// either moving the authority here — putting AS keys, PDU sessions and the
    /// RRC transaction allocator in the task that answers UDP datagrams — or
    /// making the CLI query NGAP over a request/response hop. The hop was
    /// rejected because `poll_cli_server` runs inside this task's `select!`: an
    /// await on an NGAP round trip there stalls every inter-task message until
    /// NGAP answers, and NGAP can be blocked on the very UE the query is about.
    ///
    /// The staleness that argument concedes is bounded by the removal path being
    /// wired from NGAP's single deletion point, so the worst case is a UE listed
    /// for the few microseconds between `delete_ue_context` and this task
    /// draining its inbox. An ID that survives that window would be refused by
    /// the NGAP task on arrival anyway, because NGAP re-looks-up every ue_id.
    ue_contexts: HashMap<i32, UeContext>,
    /// AMF contexts for CLI display
    amf_contexts: HashMap<i32, AmfContext>,
    /// Whether CLI is enabled
    cli_enabled: bool,
}

impl AppTask {
    /// Creates a new App task.
    pub fn new(task_base: GnbTaskBase) -> Self {
        Self {
            task_base,
            cli_server: None,
            status_reporter: StatusReporter::new(),
            ue_contexts: HashMap::new(),
            amf_contexts: HashMap::new(),
            cli_enabled: true,
        }
    }

    /// Creates a new App task with CLI disabled.
    pub fn new_without_cli(task_base: GnbTaskBase) -> Self {
        Self {
            task_base,
            cli_server: None,
            status_reporter: StatusReporter::new(),
            ue_contexts: HashMap::new(),
            amf_contexts: HashMap::new(),
            cli_enabled: false,
        }
    }

    /// Initializes the CLI server and registers the gNB in the process table.
    ///
    /// Registration is what makes the node reachable: `nr-cli` resolves a node name
    /// to a port by scanning `PROC_TABLE_DIR`, so a server that binds without
    /// registering is bound to an ephemeral port nothing can find. The gNB used to do
    /// exactly that, which left its whole command set — including `ue-suspend` and
    /// `ue-release`, the only triggers for RRC_INACTIVE and the gNB-initiated
    /// `UEContextReleaseRequest` — unreachable from outside the process (issue #197).
    pub async fn init_cli_server(&mut self, node_name: String) -> std::io::Result<u16> {
        if !self.cli_enabled {
            return Ok(0);
        }

        let mut server = CliServer::new().await?;
        server.register_nodes(vec![node_name])?;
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

    /// Handles a status update from another task.
    fn handle_status_update(&mut self, update: StatusUpdate) {
        debug!("Status update: {:?} = {}", update.status_type, update.value);
        self.status_reporter.apply_update(&update);
    }

    /// Handles a CLI command.
    async fn handle_cli_command(
        &mut self,
        command: GnbCliCommandType,
        response_addr: Option<SocketAddr>,
    ) {
        debug!("CLI command: {:?}", command);

        // Create command handler with current state
        let handler = GnbCmdHandler::new(
            &self.task_base,
            self.status_reporter.status(),
            &self.ue_contexts,
            &self.amf_contexts,
        );

        // Handle the command
        let response = handler.handle_command(&command, response_addr);

        // Arm the `up-setup-fail` test fault (nextgsim#609). The handler refused
        // it unless the config allows test faults; the NGAP task checks again.
        if let GnbCliCommandType::UpSetupFail { psi } = command {
            if !response.is_error {
                let msg = NgapMessage::ArmUpSetupFault { psi };
                if let Err(e) = self.task_base.ngap_tx.send(msg).await {
                    error!("Failed to send the up-setup-fail fault to NGAP: {e}");
                }
            }
        }

        // Handle a RAN Configuration Update request (issue #41): this is the
        // production caller `send_ran_configuration_update` did not have.
        if let GnbCliCommandType::RanConfigUpdate { amf_id } = command {
            if !response.is_error {
                info!("RAN Configuration Update requested for AMF {amf_id:?}");
                let msg = NgapMessage::SendRanConfigurationUpdate { amf_id };
                if let Err(e) = self.task_base.ngap_tx.send(msg).await {
                    error!("Failed to send RAN Configuration Update request to NGAP: {e}");
                }
            }
        }

        if let GnbCliCommandType::NgRemoval { amf_id } = command {
            if !response.is_error {
                let msg = NgapMessage::SendNgRemovalRequest { amf_id };
                if let Err(e) = self.task_base.ngap_tx.send(msg).await {
                    error!("Failed to send the NG removal to NGAP: {e}");
                }
            }
        }

        // The UEs learn of it from the system information (#1066)
        if matches!(
            command,
            GnbCliCommandType::Satellite(Some(_)) | GnbCliCommandType::Location(Some(_))
        ) && !response.is_error
        {
            let site = &self.task_base.site;
            info!(
                "The cell has moved: {}",
                site.describe().replace('\n', ", ")
            );
            if let Err(e) = self.task_base.rrc_tx.send(RrcMessage::SiteChanged).await {
                error!("Failed to tell RRC that the cell has moved: {e}");
            }
        }

        // Handle a UE suspend request (issue #38): the production trigger for
        // RRC_INACTIVE. Sent to RRC and not to NGAP, because suspension is RAN-local
        // and the AMF is deliberately not told -- see `RrcMessage::SuspendUe`.
        if let GnbCliCommandType::UeSuspend {
            ue_id,
            t380_minutes,
        } = command
        {
            if !response.is_error {
                info!("UE suspend to RRC_INACTIVE requested for UE {ue_id}");
                let msg = RrcMessage::SuspendUe {
                    ue_id,
                    t380_minutes,
                };
                if let Err(e) = self.task_base.rrc_tx.send(msg).await {
                    error!("Failed to send UE suspend request to RRC: {e}");
                }
            }
        }

        // Handle an Xn path switch request (issue #39): the production trigger
        // `send_path_switch_request` never had.
        if let GnbCliCommandType::XnPathSwitch {
            ue_id,
            source_amf_ue_ngap_id,
        } = command
        {
            if !response.is_error {
                info!("Xn PATH SWITCH REQUEST requested for UE {ue_id}");
                let msg = NgapMessage::SendPathSwitchRequest {
                    ue_id,
                    source_amf_ue_ngap_id,
                };
                if let Err(e) = self.task_base.ngap_tx.send(msg).await {
                    error!("Failed to send the path switch request to NGAP: {e}");
                }
            }
        }

        if let GnbCliCommandType::CounterCheck { ue_id } = command {
            if !response.is_error {
                let msg = RrcMessage::CounterCheck { ue_id };
                if let Err(e) = self.task_base.rrc_tx.send(msg).await {
                    error!("Failed to send the counter check to RRC: {e}");
                }
            }
        }

        // Handle UE release if requested
        if let GnbCliCommandType::UeRelease { ue_id } = command {
            if !response.is_error {
                // Send release request to NGAP task
                info!("UE release requested for UE {}", ue_id);
                let msg = NgapMessage::UeContextReleaseRequest {
                    ue_id,
                    cause: UeReleaseRequestCause::UserTriggered,
                };
                if let Err(e) = self.task_base.ngap_tx.send(msg).await {
                    error!("Failed to send UE release request to NGAP: {}", e);
                }
            }
        }

        // Send response if we have a CLI server and destination
        if let (Some(server), Some(addr)) = (&self.cli_server, response.destination) {
            let result = if response.is_error {
                server.send_error(addr, response.content).await
            } else {
                server.send_result(addr, response.content).await
            };

            if let Err(e) = result {
                warn!("Failed to send CLI response: {}", e);
            }
        }
    }

    /// Processes a raw CLI command from the server.
    async fn process_cli_command(&mut self, cmd: CliCommand) {
        // `demo ...` (nextgsim#458) is answered from the process's demo state and
        // never reaches the gNB command set.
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

        // `agent-audit [--json]` (nextgsim#483): the agent demos' audit (#484 A1).
        #[cfg(feature = "agent-demo")]
        if let Some(result) = crate::agent::audit::route_cli(&cmd.command) {
            if let Some(server) = &self.cli_server {
                let sent = match result {
                    Ok(out) => server.send_result(cmd.client_addr, out).await,
                    Err(e) => server.send_error(cmd.client_addr, e).await,
                };
                if let Err(e) = sent {
                    warn!("Failed to send CLI response: {}", e);
                }
            }
            return;
        }

        // The `nkef-*` commands (nextgsim#488, #491) are answered by the NKEF
        // task over a oneshot, never by the gNB command set.
        #[cfg(feature = "nextgsim-nkef")]
        if let Some(result) = self.route_nkef_cli(&cmd.command).await {
            if let Some(server) = &self.cli_server {
                let sent = match result {
                    Ok(out) => server.send_result(cmd.client_addr, out).await,
                    Err(e) => server.send_error(cmd.client_addr, e).await,
                };
                if let Err(e) = sent {
                    warn!("Failed to send CLI response: {}", e);
                }
            }
            return;
        }

        // `sen2-status` and `isac-config <enable|disable>` (nextgsim#713): the
        // SEN2 client's status cell and control channel.
        #[cfg(all(feature = "nextgsim-isac", feature = "sbi-client"))]
        if let Some(result) = crate::sene::route_cli(&cmd.command) {
            if let Some(server) = &self.cli_server {
                let sent = match result {
                    Ok(out) => server.send_result(cmd.client_addr, out).await,
                    Err(e) => server.send_error(cmd.client_addr, e).await,
                };
                if let Err(e) = sent {
                    warn!("Failed to send CLI response: {}", e);
                }
            }
            return;
        }

        // `isac-consent <ue> on|off` and `isac-hints` (nextgsim#451, demo
        // d442s-sense-to-connect): the shared consent and hint state. Refused,
        // with an audit line, while the demo is not active.
        #[cfg(feature = "demo-d442s-sense-to-connect")]
        if let Some(result) = crate::sensing_hints::route_cli(
            &cmd.command,
            &self.task_base.sensing_hints,
            crate::demo::d442s_active(),
            "nr-cli",
        ) {
            if let Some(server) = &self.cli_server {
                let sent = match result {
                    Ok(out) => server.send_result(cmd.client_addr, out).await,
                    Err(e) => server.send_error(cmd.client_addr, e).await,
                };
                if let Err(e) = sent {
                    warn!("Failed to send CLI response: {}", e);
                }
            }
            return;
        }

        // `congestion-status` (nextgsim#465, demo d441a-congestion-loop): the
        // exporter's state, read from its status cell.
        #[cfg(feature = "demo-d441a-congestion-loop")]
        if crate::congestion::is_status_command(&cmd.command) {
            let result = crate::congestion::status_json();
            if let Some(server) = &self.cli_server {
                let sent = match result {
                    Ok(out) => server.send_result(cmd.client_addr, out).await,
                    Err(e) => server.send_error(cmd.client_addr, e).await,
                };
                if let Err(e) = sent {
                    warn!("Failed to send CLI response: {}", e);
                }
            }
            return;
        }

        // `nwdaf-status` (nextgsim#463) is answered by the NWDAF task over its
        // channel, so it cannot go through the synchronous command handler.
        #[cfg(feature = "model-registry")]
        if cmd.command.split_whitespace().next() == Some("nwdaf-status") {
            let result = self.nwdaf_status().await;
            if let Some(server) = &self.cli_server {
                let sent = match result {
                    Ok(out) => server.send_result(cmd.client_addr, out).await,
                    Err(e) => server.send_error(cmd.client_addr, e).await,
                };
                if let Err(e) = sent {
                    warn!("Failed to send CLI response: {}", e);
                }
            }
            return;
        }

        // Parse the command
        let command = match parse_cli_command(&cmd.command) {
            Ok(parsed) => parsed,
            Err(e) => {
                // Send error response
                if let Some(server) = &self.cli_server {
                    let _ = server.send_error(cmd.client_addr, e).await;
                }
                return;
            }
        };

        // Handle the command
        self.handle_cli_command(command, Some(cmd.client_addr))
            .await;
    }

    /// Run an `nkef-*` command against the NKEF task, or `None` if `command` is
    /// not one.
    #[cfg(feature = "nextgsim-nkef")]
    pub(crate) async fn route_nkef_cli(&self, command: &str) -> Option<Result<String, String>> {
        let request = match parse_nkef_cli(command)? {
            Ok(r) => r,
            Err(e) => return Some(Err(e)),
        };
        let Some(sixg) = &self.task_base.sixg else {
            return Some(Err(
                "NKEF task not running (nkef_enabled: false)".to_string()
            ));
        };
        let answer = match request {
            NkefCli::Knowledge(ask) => {
                let (tx, rx) = tokio::sync::oneshot::channel();
                let msg = crate::tasks::NkefMessage::Knowledge { ask, reply: tx };
                if sixg.nkef_tx.send(msg).await.is_err() {
                    return Some(Err("NKEF task not running".to_string()));
                }
                tokio::time::timeout(NKEF_CLI_TIMEOUT, rx)
                    .await
                    .map_err(|_| "NKEF did not answer".to_string())
                    .and_then(|r| r.map_err(|_| "NKEF dropped the request".to_string()))
                    .and_then(|r| r)
            }
            NkefCli::Status => {
                let (tx, rx) = tokio::sync::oneshot::channel();
                if sixg
                    .nkef_tx
                    .send(crate::tasks::NkefMessage::Status { reply: tx })
                    .await
                    .is_err()
                {
                    return Some(Err("NKEF task not running".to_string()));
                }
                tokio::time::timeout(NKEF_CLI_TIMEOUT, rx)
                    .await
                    .map_err(|_| "NKEF did not answer".to_string())
                    .and_then(|r| r.map_err(|_| "NKEF dropped the request".to_string()))
            }
            NkefCli::Query { consumer, question } => {
                let (tx, rx) = tokio::sync::oneshot::channel();
                let msg = crate::tasks::NkefMessage::Query {
                    question,
                    consumer,
                    reply: tx,
                };
                if sixg.nkef_tx.send(msg).await.is_err() {
                    return Some(Err("NKEF task not running".to_string()));
                }
                tokio::time::timeout(NKEF_CLI_TIMEOUT, rx)
                    .await
                    .map_err(|_| "NKEF did not answer".to_string())
                    .and_then(|r| r.map_err(|_| "NKEF dropped the request".to_string()))
                    .and_then(|r| r)
            }
        };
        Some(answer)
    }

    /// Ask the NWDAF task for its status (nextgsim#463): the model state, the
    /// serving counters and the inventory, as JSON.
    ///
    /// Reaches the task through this task's own copy of the 6G handles, which
    /// exist here because they are installed before any task clones the base
    /// (#452).
    #[cfg(feature = "model-registry")]
    async fn nwdaf_status(&self) -> Result<String, String> {
        if !self.task_base.config.nwdaf_enabled {
            return Err(
                "nwdaf-status: the NWDAF task is not running (nwdaf_enabled: false)".into(),
            );
        }
        let sixg = self
            .task_base
            .sixg
            .as_ref()
            .ok_or("nwdaf-status: the 6G tasks are not running in this gNB")?;
        let (reply, answer) = tokio::sync::oneshot::channel();
        // Both legs bounded: under the demo the NWDAF queue can be full, and the
        // App task must answer the CLI rather than park on the send.
        let wait = std::time::Duration::from_secs(2);
        match tokio::time::timeout(
            wait,
            sixg.nwdaf_tx
                .send(crate::tasks::NwdafMessage::Status { reply }),
        )
        .await
        {
            Ok(Ok(())) => {}
            Ok(Err(_)) => return Err("nwdaf-status: the NWDAF task has stopped".into()),
            Err(_) => return Err("nwdaf-status: the NWDAF task queue stayed full for 2 s".into()),
        }
        match tokio::time::timeout(wait, answer).await {
            Ok(Ok(json)) => Ok(json),
            Ok(Err(_)) => Err("nwdaf-status: the NWDAF task dropped the request".into()),
            Err(_) => Err("nwdaf-status: the NWDAF task did not answer within 2 s".into()),
        }
    }

    /// Polls the CLI server for incoming commands.
    ///
    /// Uses the non-blocking receive so the caller's `select!` keeps servicing its
    /// other arms: awaiting a datagram here would stall every inter-task message
    /// until a CLI client happened to send one.
    async fn poll_cli_server(&mut self) {
        let cmd = if let Some(server) = &self.cli_server {
            match server.try_receive_command() {
                Ok(cmd) => cmd,
                Err(e) => {
                    warn!("CLI server error: {}", e);
                    None
                }
            }
        } else {
            None
        };

        if let Some(cmd) = cmd {
            self.process_cli_command(cmd).await;
        }
    }

    /// Records a UE the NGAP task reported, so the CLI can name it.
    ///
    /// Upserts rather than inserts, because a UE is reported twice on a normal
    /// registration: once at the Initial UE Message, when only the RAN UE NGAP ID
    /// exists, and again once the AMF has supplied an AMF UE NGAP ID. An insert
    /// would leave `amf-ngap-id` permanently absent from `ue-info`.
    fn update_ue_context(&mut self, update: UeContextUpdate) {
        debug!(
            "UE context update from NGAP: ue_id={}, ran_ue_ngap_id={}, amf_ue_ngap_id={:?}",
            update.ue_id, update.ran_ue_ngap_id, update.amf_ue_ngap_id
        );
        let context = self
            .ue_contexts
            .entry(update.ue_id)
            .or_insert_with(|| UeContext::new(update.ue_id, update.ran_ue_ngap_id));
        context.ran_ue_ngap_id = update.ran_ue_ngap_id;
        context.amf_ue_ngap_id = update.amf_ue_ngap_id;
    }

    /// Drops a UE the NGAP task has released, so the CLI stops offering its ID.
    fn remove_ue_context(&mut self, ue_id: i32) {
        if self.ue_contexts.remove(&ue_id).is_some() {
            debug!("UE context removed from the CLI registry: ue_id={ue_id}");
        }
    }
}

/// How long the CLI waits for NKEF: a query may first refresh the AMF reports.
#[cfg(feature = "nextgsim-nkef")]
const NKEF_CLI_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(8);

/// A parsed `nkef-*` command.
#[cfg(feature = "nextgsim-nkef")]
#[derive(Debug, PartialEq)]
pub(crate) enum NkefCli {
    /// `nkef-status`
    Status,
    /// `nkef-query [--as internal|external] <question>`
    Query {
        consumer: nextgsim_nkef::live::Consumer,
        question: String,
    },
    /// A command of demo d447f-nkef-knowledge (nextgsim#491).
    Knowledge(crate::nkef::cli::Ask),
}

/// Parse `nkef-status`, `nkef-query [--as internal|external] <question>` or a
/// command of [`crate::nkef::cli`]; `None` for any other command.
#[cfg(feature = "nextgsim-nkef")]
pub(crate) fn parse_nkef_cli(command: &str) -> Option<Result<NkefCli, String>> {
    use nextgsim_nkef::live::Consumer;
    let trimmed = command.trim();
    let (word, rest) = trimmed
        .split_once(char::is_whitespace)
        .unwrap_or((trimmed, ""));
    match word {
        "nkef-status" => Some(if rest.trim().is_empty() {
            Ok(NkefCli::Status)
        } else {
            Err("usage: nkef-status".to_string())
        }),
        "nkef-query" => {
            let mut rest = rest.trim();
            let mut consumer = Consumer::Internal;
            if let Some(after) = rest.strip_prefix("--as") {
                let after = after.trim_start();
                let (who, tail) = after.split_once(char::is_whitespace).unwrap_or((after, ""));
                consumer = match Consumer::parse(who) {
                    Some(c) => c,
                    None => {
                        return Some(Err(format!(
                            "nkef-query: --as takes internal or external, not {who:?}"
                        )))
                    }
                };
                rest = tail.trim();
            }
            let question = rest.trim_matches(|c| c == '"' || c == '\'').trim();
            if question.is_empty() {
                return Some(Err(
                    "usage: nkef-query [--as internal|external] <question>".to_string()
                ));
            }
            Some(Ok(NkefCli::Query {
                consumer,
                question: question.to_string(),
            }))
        }
        _ => crate::nkef::cli::parse(word, rest).map(|r| r.map(NkefCli::Knowledge)),
    }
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
                            match app_msg {
                                AppMessage::StatusUpdate(update) => {
                                    self.handle_status_update(update);
                                }
                                AppMessage::CliCommand(cmd) => {
                                    self.handle_cli_command(cmd.command, cmd.response_addr).await;
                                }
                                AppMessage::AmfList(amfs) => {
                                    self.amf_contexts =
                                        amfs.into_iter().map(|amf| (amf.amf_id, amf)).collect();
                                }
                                AppMessage::UeContextUpdate(update) => {
                                    self.update_ue_context(update);
                                }
                                AppMessage::UeContextRemove { ue_id } => {
                                    self.remove_ue_context(ue_id);
                                }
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
    use crate::tasks::{
        GtpMessage, NgapMessage, RlsMessage, RrcMessage, SctpMessage, StatusType, TaskHandle,
    };
    use nextgsim_common::config::GnbConfig;
    use nextgsim_common::Plmn;
    use std::net::{IpAddr, Ipv4Addr};
    use std::sync::Arc;

    impl AppTask {
        /// How many UEs the CLI lists.
        pub(crate) fn listed_ues(&self) -> usize {
            self.ue_contexts.len()
        }
    }

    fn test_config() -> GnbConfig {
        GnbConfig {
            nci: 0x000000010,
            gnb_id_length: 32,
            plmn: Plmn::new(310, 410, true),
            tac: 1,
            nssai: vec![],
            amf_configs: vec![],
            link_ip: IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)),
            ngap_ip: IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)),
            gtp_ip: IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)),
            gtp_advertise_ip: None,
            upf_addr: None,
            upf_port: 2152,
            pqc_config: nextgsim_common::config::PqcConfig::default(),
            ntn_config: None,
            snpn_config: None,
            ..Default::default()
        }
    }

    fn create_task_base(config: GnbConfig) -> GnbTaskBase {
        let (app_tx, _) = mpsc::channel::<TaskMessage<AppMessage>>(1);
        let (ngap_tx, _) = mpsc::channel::<TaskMessage<NgapMessage>>(1);
        let (rrc_tx, _) = mpsc::channel::<TaskMessage<RrcMessage>>(1);
        let (gtp_tx, _) = mpsc::channel::<TaskMessage<GtpMessage>>(1);
        let (rls_tx, _) = mpsc::channel::<TaskMessage<RlsMessage>>(1);
        let (sctp_tx, _) = mpsc::channel::<TaskMessage<SctpMessage>>(1);

        GnbTaskBase {
            config: Arc::new(config),
            app_tx: TaskHandle::new(app_tx),
            ngap_tx: TaskHandle::new(ngap_tx),
            rrc_tx: TaskHandle::new(rrc_tx),
            gtp_tx: TaskHandle::new(gtp_tx),
            rls_tx: TaskHandle::new(rls_tx),
            sctp_tx: TaskHandle::new(sctp_tx),
            sixg: None,
            rel18: None,
            ue_distances: crate::tasks::UeDistances::default(),
            site: Default::default(),
            user_plane_drops: crate::queues::UserPlaneDrops::default(),
            signalling_backlogs: crate::queues::SignallingBacklogs::default(),
            task_failures: crate::tasks::TaskFailures::default(),
            #[cfg(feature = "demo-d442s-sense-to-connect")]
            sensing_hints: crate::sensing_hints::SensingHints::default(),
        }
    }

    #[test]
    fn test_app_task_creation() {
        let config = test_config();
        let task_base = create_task_base(config);
        let task = AppTask::new(task_base);
        assert!(task.cli_enabled);
    }

    #[test]
    fn test_app_task_without_cli() {
        let config = test_config();
        let task_base = create_task_base(config);
        let task = AppTask::new_without_cli(task_base);
        assert!(!task.cli_enabled);
    }

    #[test]
    fn test_status_update() {
        let config = test_config();
        let task_base = create_task_base(config);
        let mut task = AppTask::new(task_base);

        let update = StatusUpdate {
            status_type: StatusType::NgapIsUp,
            value: true,
        };
        task.handle_status_update(update);

        assert!(task.status_reporter.status().is_ngap_up);
    }

    /// #1066: RRC hears that the cell has moved, so that the UEs do too. It hears nothing
    /// when the operator only looks, or when the command is refused.
    #[tokio::test]
    async fn rrc_hears_that_the_cell_has_moved_1066() {
        use crate::tasks::SatelliteSwitch;
        use nextgsim_common::geo::GeoLocation;
        let (task_base, _app_rx, _ngap_rx, mut rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = AppTask::new(task_base);
        let place = |latitude| Some(GeoLocation::new(latitude, 9.0, None));
        for (command, moves) in [
            (GnbCliCommandType::Satellite(None), false),
            (GnbCliCommandType::Location(None), false),
            (GnbCliCommandType::Location(place(99.0)), false),
            (GnbCliCommandType::Location(place(48.0)), true),
            (
                GnbCliCommandType::Satellite(Some(SatelliteSwitch::On(None))),
                true,
            ),
            (
                GnbCliCommandType::Satellite(Some(SatelliteSwitch::Off)),
                true,
            ),
        ] {
            task.handle_cli_command(command.clone(), None).await;
            let told = matches!(
                rrc_rx.try_recv(),
                Ok(TaskMessage::Message(RrcMessage::SiteChanged))
            );
            assert_eq!(told, moves, "{command:?}");
        }
    }

    /// The registry's upsert-and-remove semantics, exercised through the message
    /// shapes the NGAP task actually sends (issue #199).
    ///
    /// Unit-level on purpose: this pins the SEMANTICS (a second update for a known
    /// UE revises rather than duplicates, which is what a registration needs since
    /// the AMF UE NGAP ID arrives after the RAN one). Whether any production code
    /// ever sends these is a different property, and a test at this level cannot
    /// tell — that is precisely how this registry stayed writer-less through #198.
    /// The reachability claim is pinned by `gnb_cli_reachability`'s
    /// `a_real_registration_makes_the_ue_visible_and_suspendable`, which drives a
    /// registration instead of calling this.
    #[test]
    fn test_ue_context_management() {
        let config = test_config();
        let task_base = create_task_base(config);
        let mut task = AppTask::new(task_base);

        // Add UE context, as the NGAP task does at Initial UE Message time: the RAN
        // UE NGAP ID is known, the AMF has not answered yet.
        task.update_ue_context(UeContextUpdate {
            ue_id: 1,
            ran_ue_ngap_id: 100,
            amf_ue_ngap_id: None,
        });
        assert!(task.ue_contexts.contains_key(&1));
        assert_eq!(task.ue_contexts.get(&1).unwrap().ran_ue_ngap_id, 100);
        assert_eq!(task.ue_contexts.get(&1).unwrap().amf_ue_ngap_id, None);

        // The AMF answers: the SAME entry gains the pair rather than a duplicate
        // appearing, which is what makes the two-phase publish safe.
        task.update_ue_context(UeContextUpdate {
            ue_id: 1,
            ran_ue_ngap_id: 100,
            amf_ue_ngap_id: Some(200),
        });
        assert_eq!(task.ue_contexts.len(), 1, "an update must not duplicate");
        assert_eq!(task.ue_contexts.get(&1).unwrap().amf_ue_ngap_id, Some(200));

        // And a revised AMF UE NGAP ID (a path switch can change it) replaces it.
        task.update_ue_context(UeContextUpdate {
            ue_id: 1,
            ran_ue_ngap_id: 100,
            amf_ue_ngap_id: Some(300),
        });
        assert_eq!(task.ue_contexts.get(&1).unwrap().amf_ue_ngap_id, Some(300));

        // Remove UE context
        task.remove_ue_context(1);
        assert!(!task.ue_contexts.contains_key(&1));
    }

    #[tokio::test]
    async fn test_cli_server_init() {
        let config = test_config();
        let task_base = create_task_base(config);
        let mut task = AppTask::new(task_base);

        let port = task.init_cli_server("test-gnb".to_string()).await.unwrap();
        assert!(port > 0);
        assert_eq!(task.cli_port(), port);
    }

    #[tokio::test]
    async fn test_cli_server_disabled() {
        let config = test_config();
        let task_base = create_task_base(config);
        let mut task = AppTask::new_without_cli(task_base);

        let port = task.init_cli_server("test-gnb".to_string()).await.unwrap();
        assert_eq!(port, 0);
        assert_eq!(task.cli_port(), 0);
    }

    /// nextgsim#488: `nkef-query` / `nkef-status` are recognised here and nothing
    /// else is; `--as` takes only the two consumers.
    #[cfg(feature = "nextgsim-nkef")]
    #[test]
    fn nkef_cli_commands_parse() {
        use super::{parse_nkef_cli, NkefCli};
        use nextgsim_nkef::live::Consumer;
        assert_eq!(parse_nkef_cli("nkef-status"), Some(Ok(NkefCli::Status)));
        assert_eq!(
            parse_nkef_cli("nkef-query \"is my route congested?\""),
            Some(Ok(NkefCli::Query {
                consumer: Consumer::Internal,
                question: "is my route congested?".into()
            }))
        );
        assert_eq!(
            parse_nkef_cli("nkef-query --as external is my route congested?"),
            Some(Ok(NkefCli::Query {
                consumer: Consumer::External,
                question: "is my route congested?".into()
            }))
        );
        assert!(matches!(
            parse_nkef_cli("nkef-query --as admin q"),
            Some(Err(_))
        ));
        assert!(matches!(parse_nkef_cli("nkef-query"), Some(Err(_))));
        assert_eq!(parse_nkef_cli("ue-list"), None);
        assert_eq!(parse_nkef_cli("demo show"), None);
    }
}
